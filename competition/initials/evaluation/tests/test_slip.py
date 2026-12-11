import unittest
from itertools import product
from unittest.mock import patch

import evaluation.beam_runtime as beam_runtime
from evaluation.beam_runtime import BeamOptions
from evaluation.beam_search import BeamCandidate
from evaluation.slip import SlipLetterFSA, merge_beam_candidates, slip_alignment, slip_supported
from evaluation.tests.test_beam_search import TinyTokenizer


class SlipLetterFSATest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = TinyTokenizer()
        self.fsa = SlipLetterFSA(self.tokenizer)
        self.ids = self.tokenizer.ids

    def run_tokens(self, letters, tokens):
        state = self.fsa.start(letters)
        for token in tokens:
            state = self.fsa.advance(state, self.ids[token])
            if state is None:
                return None
        return state

    def test_neighbouring_key_is_forgiven_and_reported(self):
        state = self.run_tokens("s c", ["▁dog", "▁cat", "<turn|>"])
        self.assertTrue(self.fsa.accepting(state))
        edit = slip_alignment("s c", "dog cat")
        self.assertEqual("neighbour", edit.kind)
        self.assertEqual("s", edit.typed_letter)
        self.assertEqual("d", edit.output_letter)

    def test_dropped_output_letter_is_forgiven(self):
        state = self.run_tokens("c", ["A", "▁cat", "<turn|>"])
        self.assertTrue(self.fsa.accepting(state))
        edit = slip_alignment("c", "A cat")
        self.assertEqual("dropped", edit.kind)
        self.assertEqual("a", edit.output_letter)

    def test_alignment_metadata_uses_full_sentence_indices(self):
        edit = slip_alignment("a s", "a dog")
        self.assertEqual("neighbour", edit.kind)
        self.assertEqual((1, 1), (edit.typed_index, edit.output_index))
        dropped = slip_alignment("a c", "a big cat")
        self.assertEqual("dropped", dropped.kind)
        self.assertEqual((1, 1), (dropped.typed_index, dropped.output_index))

    def test_doubled_input_letter_is_forgiven(self):
        state = self.run_tokens("a a c", ["A", "▁cat", "<turn|>"])
        self.assertTrue(self.fsa.accepting(state))
        edit = slip_alignment("a a c", "A cat")
        self.assertEqual("doubled", edit.kind)
        self.assertEqual("a", edit.typed_letter)

    def test_two_edits_and_non_neighbour_are_rejected(self):
        self.assertIsNone(self.run_tokens("d c", ["A", "▁cat", "<turn|>"]))
        self.assertIsNone(slip_alignment("d c", "A cat"))
        self.assertIsNone(slip_alignment("q c", "cat dog"))

    def test_edit_after_trailing_punctuation_is_rejected(self):
        self.assertIsNone(self.run_tokens("c", ["c", ".", "A", "<turn|>"]))
        state = self.run_tokens("c", ["c", "▁dog", ".", "<turn|>"])
        self.assertTrue(self.fsa.accepting(state))

    def test_acceptance_matches_alignment_over_tiny_language(self):
        for token in (".A", "can't"):
            self.tokenizer.ids[token] = len(self.tokenizer.tokens)
            self.ids[token] = len(self.tokenizer.tokens)
            self.tokenizer.tokens.append(token)
        self.fsa = SlipLetterFSA(self.tokenizer)
        end = self.ids["<turn|>"]
        pieces = list(range(4, len(self.tokenizer.tokens)))
        total = 0
        for letters in ("c", "s c", "a a c", "c c", "a c"):
            for length in (1, 2, 3):
                for prefix in product(pieces, repeat=length):
                    ids = (*prefix, end)
                    total += 1
                    state = self.fsa.start(letters)
                    for token in ids:
                        state = self.fsa.advance(state, token) if state is not None else None
                    text = " ".join(self.tokenizer.decode(ids[:-1]).strip().split())
                    self.assertEqual(
                        slip_alignment(letters, text) is not None,
                        self.fsa.accepting(state),
                        (letters, text),
                    )
        self.assertEqual(4095, total)

    def test_combining_mark_stays_in_the_same_surface_word(self):
        token = "e\u0301"
        self.tokenizer.ids[token] = len(self.tokenizer.tokens)
        self.ids[token] = len(self.tokenizer.tokens)
        self.tokenizer.tokens.append(token)
        self.fsa = SlipLetterFSA(self.tokenizer)
        state = self.run_tokens("c", [token, "▁cat", "<turn|>"])
        self.assertTrue(self.fsa.accepting(state))
        edit = slip_alignment("c", "e\u0301 cat")
        self.assertEqual("dropped", edit.kind)
        self.assertEqual("e", edit.output_letter)

    def test_digit_runs_stay_exact_beside_a_slip(self):
        for token in ("2", "0"):
            self.tokenizer.ids[token] = len(self.tokenizer.tokens)
            self.ids[token] = len(self.tokenizer.tokens)
            self.tokenizer.tokens.append(token)
        self.fsa = SlipLetterFSA(self.tokenizer)
        state = self.run_tokens("s 20 c", ["▁dog", "2", "0", "▁cat", "<turn|>"])
        self.assertTrue(self.fsa.accepting(state))
        edit = slip_alignment("s 20 c", "dog 20 cat")
        self.assertEqual("neighbour", edit.kind)
        self.assertIsNone(self.run_tokens("s 20 c", ["▁dog", "2", "▁cat", "<turn|>"]))
        self.assertIsNone(self.run_tokens("s 20 c", ["▁dog", "2", "0", "0", "▁cat", "<turn|>"]))

    def test_edit_can_start_inside_a_mixed_punctuation_token(self):
        self.tokenizer.ids[".A"] = len(self.tokenizer.tokens)
        self.ids[".A"] = len(self.tokenizer.tokens)
        self.tokenizer.tokens.append(".A")
        self.fsa = SlipLetterFSA(self.tokenizer)
        state = self.run_tokens("c . s", ["c", ".A", "<turn|>"])
        self.assertTrue(self.fsa.accepting(state))
        edit = slip_alignment("c . s", "c.A")
        self.assertEqual("neighbour", edit.kind)
        self.assertEqual((2, 2), (edit.typed_index, edit.output_index))

    def test_edit_can_start_after_an_apostrophe_inside_one_token(self):
        self.tokenizer.ids["can't"] = len(self.tokenizer.tokens)
        self.ids["can't"] = len(self.tokenizer.tokens)
        self.tokenizer.tokens.append("can't")
        self.fsa = SlipLetterFSA(self.tokenizer)
        state = self.run_tokens("c r", ["can't", "<turn|>"])
        self.assertTrue(self.fsa.accepting(state))
        edit = slip_alignment("c r", "can't")
        self.assertEqual("neighbour", edit.kind)
        self.assertEqual((1, 1), (edit.typed_index, edit.output_index))
        state = self.run_tokens("c", ["can't", "<turn|>"])
        self.assertTrue(self.fsa.accepting(state))
        self.assertEqual("dropped", slip_alignment("c", "can't").kind)

    def test_dropped_letter_can_sit_between_exact_digit_runs(self):
        for token in ("2", "0", "▁A", "▁3"):
            self.tokenizer.ids[token] = len(self.tokenizer.tokens)
            self.ids[token] = len(self.tokenizer.tokens)
            self.tokenizer.tokens.append(token)
        self.fsa = SlipLetterFSA(self.tokenizer)
        state = self.run_tokens("20 30", ["2", "0", "▁A", "▁3", "0", "<turn|>"])
        self.assertTrue(self.fsa.accepting(state))
        edit = slip_alignment("20 30", "20 A 30")
        self.assertEqual("dropped", edit.kind)
        self.assertEqual((1, 1), (edit.typed_index, edit.output_index))

    def test_exact_word_slots_do_not_use_slip(self):
        self.assertFalse(slip_supported("can i", {0}))
        self.assertFalse(slip_supported("ca i"))
        self.assertTrue(slip_supported("a 20 c"))
        self.assertTrue(slip_supported("e\u0301 i"))


class SlipMergeTest(unittest.TestCase):
    def test_penalty_and_changed_letter_survive_merging(self):
        strict = [BeamCandidate("cat dog", (1, 2, 3), -0.5)]
        forgiving = [BeamCandidate("A cat", (4, 5, 3), -0.2)]
        merged = merge_beam_candidates(strict, forgiving, "c", 2.0)
        self.assertEqual("cat dog", merged[0][0].text)
        self.assertEqual(0, merged[0][1])
        self.assertAlmostEqual(-2.2, merged[1][0].logprob)
        edit = slip_alignment("c", merged[1][0].text)
        self.assertEqual("dropped", edit.kind)

    def test_penalty_is_subtracted_once_after_final_ranking(self):
        candidates = [
            {"text": "cat cat", "seqlogprob": -0.25, "first_draw": 0},
            {"text": "dog cat", "seqlogprob": -0.5, "first_draw": 1},
        ]
        edit = slip_alignment("d c", "cat cat")
        rows = beam_runtime.annotate_slip_candidates(candidates, {"cat cat": (1, edit)}, 3.05)
        self.assertEqual("dog cat", rows[0]["text"])
        self.assertEqual(-3.3, rows[1]["seqlogprob"])
        self.assertEqual(3.05, rows[1]["slip_penalty"])

    def test_beam_request_triggers_tier1_and_annotates_rows(self):
        row = {
            "id": "row-1",
            "target": "cat dog",
            "prompt": "Conversation so far: (none)\n\nLetters: d c",
        }
        strict = [BeamCandidate("dog cat", (4, 7, 3), -10.0)]
        forgiving = [BeamCandidate("cat cat", (4, 8, 3), -1.0)]

        search_kwargs = []

        def fake_search(*args, **kwargs):
            fsa = kwargs["fsa"]
            search_kwargs.append((isinstance(fsa, SlipLetterFSA), kwargs))
            stats = {
                "prompt_tokens": 1,
                "forward_tokens": 4,
                "candidate_token_visits": 2,
                "steps": 2,
                "finished": 1,
            }
            return (forgiving if isinstance(fsa, SlipLetterFSA) else strict), stats

        tokenizer = TinyTokenizer()
        tokenizer.apply_chat_template = lambda *args, **kwargs: "prompt"
        tokenizer.encode = lambda *args, **kwargs: [2]
        session = beam_runtime.BeamSession(tokenizer, None, beam_runtime.torch.device("cpu"), "tiny")
        with patch.object(beam_runtime, "constrained_beam_search", fake_search):
            result = beam_runtime.beam_request(
                row,
                row["prompt"],
                "d c",
                session,
                BeamOptions(slip="on", slip_threshold=0.0, slip_penalty=1.0, memory_mode="bonus", memory_bonus=2.0),
                [],
                banned_texts={"rejected"},
                memory_entries=[{"text": "cat", "kind": "phrase"}],
            )
        self.assertTrue(result["decode"]["slip"]["triggered"])
        self.assertEqual(-5.0, result["decode"]["slip"]["strict_confidence"])
        self.assertEqual(1, result["ranked"][0]["search_tier"])
        self.assertEqual("neighbour", result["ranked"][0]["slip_edit"]["kind"])
        self.assertEqual([False, True], [is_slip for is_slip, _kwargs in search_kwargs])
        strict_kwargs = search_kwargs[0][1]
        forgiving_kwargs = search_kwargs[1][1]
        self.assertEqual({"rejected"}, forgiving_kwargs["banned_texts"])
        self.assertEqual(strict_kwargs["word_bonuses"], forgiving_kwargs["word_bonuses"])
        self.assertEqual(("cat",), forgiving_kwargs["word_bonuses"][0].words)


if __name__ == "__main__":
    unittest.main()
