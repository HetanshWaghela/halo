"""Correctness tests for constrained exact-scoring beam search."""

import unittest

import torch
from transformers import GPT2Config, GPT2LMHeadModel
from transformers.models.gemma4.configuration_gemma4 import Gemma4Config
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

from evaluation.beam_search import (
    BeamCandidate,
    SearchWordBonus,
    _memory_update,
    batched_sequence_logprobs,
    constrained_beam_search,
    sequence_logprob,
)
from evaluation.letter_fsa import LetterFSA
from evaluation.text_units import normalize_words


class TinyTokenizer:
    def __init__(self) -> None:
        self.tokens = [
            "<pad>",
            "<eos>",
            "<bos>",
            "<turn|>",
            "A",
            "t",
            "c",
            "▁cat",
            "▁dog",
            ".",
            "!",
        ]
        self.ids = {token: index for index, token in enumerate(self.tokens)}
        self.all_special_ids = [0, 1, 2, 3]
        self.eos_token_id = 3

    def __len__(self) -> int:
        return len(self.tokens)

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self.tokens[index] for index in ids]

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.ids.get(token, -1)

    def decode(self, ids: list[int], **kwargs) -> str:
        return "".join(self.tokens[index].replace("▁", " ") for index in ids)


def tiny_model(tokenizer: TinyTokenizer) -> GPT2LMHeadModel:
    torch.manual_seed(11)
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=32,
        n_ctx=32,
        n_embd=24,
        n_layer=2,
        n_head=2,
        bos_token_id=2,
        eos_token_id=3,
    )
    return GPT2LMHeadModel(config).eval()


def exhaustive_best(model, tokenizer, fsa, prompt: list[int], letters: str, max_tokens: int) -> BeamCandidate:
    finished: list[tuple[int, ...]] = []

    def visit(state, prefix: tuple[int, ...]) -> None:
        if len(prefix) >= max_tokens:
            return
        for token_id in fsa.allowed(state):
            next_state = fsa.advance(state, token_id)
            row = (*prefix, token_id)
            if fsa.accepting(next_state):
                finished.append(row)
            else:
                visit(next_state, row)

    visit(fsa.start(letters), ())
    if not finished:
        raise AssertionError("tiny vocabulary produced no finished sequence")
    scored = [(sequence_logprob(model, prompt, ids), ids) for ids in finished]
    scored.sort(key=lambda row: (-row[0], row[1]))
    score, ids = scored[0]
    return BeamCandidate(text=tokenizer.decode(ids[:-1]).strip(), token_ids=ids, logprob=score)


def reference_beam(
    model, tokenizer, fsa, prompt: list[int], letters: str, width: int, max_tokens: int
) -> list[BeamCandidate]:
    """Small independent beam implementation using only full-forward sequence scores."""
    active = [((), fsa.start(letters), 0.0)]
    finished = []
    for _step in range(max_tokens):
        if not active:
            break
        rows = []
        for prefix, state, _score in active:
            end_state = fsa.advance(state, fsa.end_token_id)
            if end_state is not None and fsa.accepting(end_state):
                ids = (*prefix, fsa.end_token_id)
                finished.append((sequence_logprob(model, prompt, ids), ids))
            for token_id in range(len(tokenizer)):
                if token_id == fsa.end_token_id:
                    continue
                next_state = fsa.advance(state, token_id)
                if next_state is None:
                    continue
                ids = (*prefix, token_id)
                rows.append((sequence_logprob(model, prompt, ids), ids, next_state))
        rows.sort(key=lambda row: (-row[0], row[1]))
        active = [(ids, state, score) for score, ids, state in rows[:width]]
    finished.sort(key=lambda row: (-row[0], row[1]))
    output = []
    seen = set()
    for score, ids in finished:
        text = " ".join(tokenizer.decode(ids[:-1]).strip().split())
        key = normalize_words(text)
        if key in seen:
            continue
        seen.add(key)
        output.append(BeamCandidate(text=text, token_ids=ids, logprob=score))
        if len(output) >= width:
            break
    return output


def tiny_gemma4_model() -> Gemma4ForConditionalGeneration:
    torch.manual_seed(12)
    config = Gemma4Config(
        text_config={
            "vocab_size": 11,
            "hidden_size": 24,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 12,
            "max_position_embeddings": 64,
            "sliding_window": 16,
            "vocab_size_per_layer_input": 11,
            "hidden_size_per_layer_input": 12,
            "pad_token_id": 0,
            "bos_token_id": 2,
            "eos_token_id": 3,
        },
        vision_config={
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "patch_size": 4,
            "position_embedding_size": 16,
        },
        audio_config={
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "subsampling_conv_channels": [4, 2],
            "output_proj_dims": 24,
        },
    )
    return Gemma4ForConditionalGeneration(config).eval()


class BeamSearchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = TinyTokenizer()
        self.model = tiny_model(self.tokenizer)
        self.fsa = LetterFSA(self.tokenizer)
        self.prompt = [2]

    def test_beam_scores_match_full_forward_pass(self) -> None:
        result = constrained_beam_search(self.model, self.tokenizer, self.prompt, "a c", 6, 6, fsa=self.fsa)
        self.assertGreater(len(result), 0)
        for row in result:
            reference = sequence_logprob(self.model, self.prompt, row.token_ids)
            self.assertAlmostEqual(reference, row.logprob, delta=1e-4)

    def test_wide_beam_matches_exhaustive_best(self) -> None:
        result = constrained_beam_search(self.model, self.tokenizer, self.prompt, "a c", 32, 6, fsa=self.fsa)
        reference = exhaustive_best(self.model, self.tokenizer, self.fsa, self.prompt, "a c", 6)
        self.assertGreater(len(result), 0)
        self.assertEqual(reference.text, result[0].text)
        self.assertAlmostEqual(reference.logprob, result[0].logprob, delta=1e-4)

    def test_narrow_beams_match_independent_full_forward_beam(self) -> None:
        for width in (1, 2, 4):
            with self.subTest(width=width):
                result = constrained_beam_search(
                    self.model, self.tokenizer, self.prompt, "a c", width, 5, fsa=self.fsa
                )
                reference = reference_beam(self.model, self.tokenizer, self.fsa, self.prompt, "a c", width, 5)
                self.assertEqual([row.token_ids for row in reference], [row.token_ids for row in result])
                for expected, actual in zip(reference, result, strict=True):
                    self.assertAlmostEqual(expected.logprob, actual.logprob, delta=1e-4)

    def test_beam_deadline_check_can_stop_inside_a_row(self) -> None:
        calls = []

        def stop():
            calls.append(1)
            raise RuntimeError("deadline")

        with self.assertRaisesRegex(RuntimeError, "deadline"):
            constrained_beam_search(
                self.model,
                self.tokenizer,
                self.prompt,
                "a c",
                4,
                5,
                fsa=self.fsa,
                deadline_check=stop,
            )
        self.assertEqual(1, len(calls))

    def test_batched_scoring_deadline_check_can_stop_inside_a_row(self) -> None:
        def stop():
            raise RuntimeError("deadline")

        with self.assertRaisesRegex(RuntimeError, "deadline"):
            batched_sequence_logprobs(
                self.model,
                self.prompt,
                [(4, 7, 3), (4, 5, 7, 3)],
                batch_size=1,
                deadline_check=stop,
            )

    def test_batched_sequence_logprobs_match_independent_forward_passes(self) -> None:
        completions = [(4, 7, 3), (4, 5, 7, 3), (4, 7, 9, 3), (4, 5, 7, 9, 3)]
        for model in (self.model, tiny_gemma4_model()):
            with self.subTest(model=type(model).__name__):
                scores = batched_sequence_logprobs(model, self.prompt, completions, batch_size=2)
                reference = [sequence_logprob(model, self.prompt, completion) for completion in completions]
                for actual, expected in zip(scores, reference, strict=True):
                    self.assertAlmostEqual(expected, actual, delta=1e-5)

    def test_gemma4_family_cache_output_and_scores(self) -> None:
        model = tiny_gemma4_model()
        result = constrained_beam_search(model, self.tokenizer, self.prompt, "a c", 4, 5, fsa=self.fsa)
        self.assertGreater(len(result), 0)
        for row in result:
            self.assertAlmostEqual(sequence_logprob(model, self.prompt, row.token_ids), row.logprob, delta=1e-4)

    def test_word_bonus_preserves_raw_score_and_credits_completed_memory_words(self) -> None:
        bonus = SearchWordBonus(alpha_start=1, alpha_end=2, words=("cat",), credit=5.0, label="cat")
        result = constrained_beam_search(
            self.model,
            self.tokenizer,
            self.prompt,
            "a c",
            8,
            6,
            fsa=self.fsa,
            word_bonuses=(bonus,),
        )
        self.assertGreater(len(result), 0)
        first = result[0]
        self.assertEqual(("cat",), first.memory_matches)
        self.assertEqual(5.0, first.memory_credit)
        self.assertAlmostEqual(
            sequence_logprob(self.model, self.prompt, first.token_ids), first.model_logprob, delta=1e-4
        )
        self.assertAlmostEqual(first.model_logprob + 5.0, first.logprob, delta=1e-4)

    def test_overlapping_memory_bonuses_prefer_the_longer_span_once(self) -> None:
        start = self.fsa.start("a o g")
        state = type(start)(program=start.program, index=len(start.program.kinds))
        bonuses = (
            SearchWordBonus(1, 2, ("olive",), 2.0, "Olive"),
            SearchWordBonus(1, 3, ("olive", "garden"), 4.0, "Olive Garden"),
        )
        marks, credit = _memory_update("A Olive Garden", state, bonuses, frozenset())
        self.assertEqual(4.0, credit)
        self.assertEqual(frozenset({1}), marks)

    def test_banned_normalized_sentences_never_reenter_finished_results(self) -> None:
        baseline = constrained_beam_search(self.model, self.tokenizer, self.prompt, "a c", 8, 6, fsa=self.fsa)
        banned = baseline[0].text
        result = constrained_beam_search(
            self.model,
            self.tokenizer,
            self.prompt,
            "a c",
            8,
            6,
            fsa=self.fsa,
            banned_texts={banned.lower()},
        )
        self.assertGreater(len(result), 0)
        self.assertNotIn(banned, [row.text for row in result])
        self.assertNotIn(normalize_words(banned), {normalize_words(row.text) for row in result})

    def test_end_turn_token_is_scored_and_returned_once(self) -> None:
        result = constrained_beam_search(self.model, self.tokenizer, self.prompt, "a c", 8, 6, fsa=self.fsa)
        self.assertGreater(len(result), 0)
        for row in result:
            self.assertEqual(self.fsa.end_token_id, row.token_ids[-1])
            self.assertNotIn(self.fsa.end_token_id, row.token_ids[:-1])
            without_end = sequence_logprob(self.model, self.prompt, row.token_ids[:-1])
            self.assertNotAlmostEqual(without_end, row.logprob, delta=1e-5)

    def test_scores_are_not_renormalized_over_allowed_tokens(self) -> None:
        result = constrained_beam_search(self.model, self.tokenizer, self.prompt, "a c", 8, 6, fsa=self.fsa)
        self.assertGreater(len(result), 0)
        row = result[0]
        ids = torch.tensor([self.prompt + list(row.token_ids)], dtype=torch.long)
        with torch.inference_mode():
            logprobs = torch.log_softmax(self.model(input_ids=ids, use_cache=False).logits[0].float(), dim=-1)
        state = self.fsa.start("a c")
        normalized = 0.0
        for offset, token_id in enumerate(row.token_ids):
            position = len(self.prompt) + offset - 1
            allowed = torch.tensor(self.fsa.allowed(state), dtype=torch.long)
            normalized += float(
                (logprobs[position, token_id] - torch.logsumexp(logprobs[position, allowed], dim=0)).item()
            )
            state = self.fsa.advance(state, token_id)
        self.assertTrue(self.fsa.accepting(state))
        self.assertAlmostEqual(sequence_logprob(self.model, self.prompt, row.token_ids), row.logprob, delta=1e-4)
        self.assertNotAlmostEqual(normalized, row.logprob, delta=1e-4)

    def test_results_are_deduplicated_by_normalized_words(self) -> None:
        result = constrained_beam_search(self.model, self.tokenizer, self.prompt, "a c", 32, 6, fsa=self.fsa)
        keys = [row.text.lower().replace(".", " ").replace("!", " ") for row in result]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertLessEqual(len(result), 32)


if __name__ == "__main__":
    unittest.main()
