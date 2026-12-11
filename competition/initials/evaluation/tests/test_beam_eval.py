import json
import tempfile
import unittest
from unittest.mock import patch

import torch
from peft import LoraConfig, get_peft_model

import competition.initials.scripts.beam_eval as beam_eval
from competition.initials.scripts.beam_eval import candidate_rows, parse_beam_widths, prompt_without_letters
from competition.initials.scripts.rerank_offline import has_sequence_scores
from evaluation.beam_search import BeamCandidate, sequence_logprob
from evaluation.tests.test_beam_search import TinyTokenizer, tiny_model


class BeamEvalScriptTest(unittest.TestCase):
    def test_parse_beam_widths(self):
        self.assertEqual([16, 32], parse_beam_widths("32,16,32"))
        with self.assertRaises(ValueError):
            parse_beam_widths("8")

    def test_prompt_without_letters_removes_blank_line_and_letters(self):
        prompt = "Conversation so far:\nA: Hello.\n\nLetters: h t"
        self.assertEqual("Conversation so far:\nA: Hello.", prompt_without_letters(prompt))

    def test_candidate_rows_rescore_and_sort_by_mixed_prior(self):
        candidates = [
            BeamCandidate(text="low adapter", token_ids=(1, 2), logprob=-2.0),
            BeamCandidate(text="high adapter", token_ids=(3, 4), logprob=-1.0),
        ]
        rows = candidate_rows(candidates, [-1.0, -20.0], 0.5)
        self.assertEqual("low adapter", rows[0]["text"])
        self.assertAlmostEqual(-1.5, rows[0]["seqlogprob"])
        self.assertAlmostEqual(-2.0, rows[0]["adapter_seqlogprob"])
        self.assertAlmostEqual(-1.0, rows[0]["base_logprob"])
        self.assertEqual(1, rows[0]["count"])
        self.assertEqual(2, rows[0]["beam_tokens"])

    def test_cuda_loading_uses_an_explicit_single_device_map(self):
        class Args:
            base_model = "base-model"
            revision = "revision"
            adapter = None
            device = "cuda"

        model = unittest.mock.Mock()
        model.eval.return_value = model
        tokenizer = object()
        with (
            patch.object(beam_eval.torch.cuda, "is_available", return_value=True),
            patch.object(beam_eval.AutoTokenizer, "from_pretrained", return_value=tokenizer) as tokenizer_loader,
            patch.object(beam_eval.AutoModelForImageTextToText, "from_pretrained", return_value=model) as model_loader,
        ):
            loaded_tokenizer, loaded_model = beam_eval.load_peft_model(Args())
        self.assertIs(tokenizer, loaded_tokenizer)
        self.assertIs(model, loaded_model)
        self.assertEqual({"": 0}, model_loader.call_args.kwargs["device_map"])
        tokenizer_loader.assert_called_once_with("base-model", revision="revision")


if __name__ == "__main__":
    unittest.main()


class BeamEvalIntegrationTest(unittest.TestCase):
    def test_evaluate_width_writes_rerankable_candidate_schema(self):
        class PromptTokenizer:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
                return str(messages[0]["content"])

            def encode(self, text, add_special_tokens=False):
                return [1, 2]

        row = {
            "id": "row-1",
            "prompt": "Conversation so far:\nA: Hi.\n\nLetters: h t",
            "target": "Hi there.",
            "letters": "h t",
            "group": "row-1",
            "source": "test",
            "split": "test",
            "noise": "unknown",
            "wording": "new",
            "near_duplicate": False,
        }
        stats = {"prompt_tokens": 2, "forward_tokens": 14, "candidate_token_visits": 40, "steps": 3, "finished": 2}

        def fake_search(*args, **kwargs):
            return [BeamCandidate("Hi there.", (2, 3, 4), -0.5), BeamCandidate("Hi though.", (2, 5, 4), -1.5)], dict(
                stats
            )

        with tempfile.TemporaryDirectory() as tmp, patch.object(beam_eval, "constrained_beam_search", fake_search):
            summary = beam_eval.evaluate_width(
                [row], None, PromptTokenizer(), None, 16, beam_eval.Path(tmp), "system", 0.0, torch.device("cpu"), 42
            )
            self.assertEqual(1, summary["rows"])
            lines = (beam_eval.Path(tmp) / "scored-items.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(1, len(lines))
            item = json.loads(lines[0])
        self.assertTrue(item["scores"]["exact_words@1"])
        self.assertTrue(has_sequence_scores(item))
        self.assertEqual("seqlogprob", item["rank"]["mode"])
        self.assertEqual(0, item["target_index"])
        self.assertEqual(len(item["candidates"]), item["pool"]["unique_candidates"])
        self.assertEqual(0, item["pool"]["samples"])
        self.assertEqual(0, item["pool"]["letter_valid_samples"])
        self.assertEqual(0, item["pool"]["letter_mismatch_samples"])
        self.assertEqual(2, item["beam"]["returned_candidates"])


class BasePriorTest(unittest.TestCase):
    def test_base_scores_use_disable_adapter_context(self):
        tokenizer = TinyTokenizer()
        model = tiny_model(tokenizer)
        completion = (4, 7, 3)
        expected = sequence_logprob(model, [2], completion)
        peft_model = get_peft_model(
            model,
            LoraConfig(r=2, lora_alpha=4, target_modules=["c_attn"], task_type="CAUSAL_LM"),
        )
        for name, parameter in peft_model.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(parameter, std=0.1)
        candidate = BeamCandidate("A cat", completion, -1.0)
        with (
            patch.object(beam_eval, "prompt_ids", return_value=[2]),
            patch.object(beam_eval, "base_completion_ids", return_value=list(completion)),
        ):
            scores, info = beam_eval.base_scores(
                peft_model, tokenizer, "x\n\nLetters: a c", [candidate], torch.device("cpu")
            )
        self.assertAlmostEqual(expected, scores[0], delta=1e-5)
        self.assertNotAlmostEqual(sequence_logprob(peft_model, [2], completion), scores[0], delta=1e-5)
        self.assertEqual("conversation only; Letters line removed", info["prompt"])
