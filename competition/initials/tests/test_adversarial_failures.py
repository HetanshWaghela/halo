"""Regression tests for the second adversarial review."""

import unittest
from pathlib import Path

from competition.initials.evaluation.constraints import constraints_pass
from competition.initials.evaluation.rule_verifiers import rule_answer_passes
from competition.initials.scripts.replay_base_answers import BASE_MODEL, BASE_REVISION, process_prompt_responses

REPO_ROOT = Path(__file__).resolve().parents[3]


class Renderer:
    def count(self, messages):
        return 20


def response(text, finish="stop", completion=5):
    return {
        "choices": [{"message": {"content": text}, "finish_reason": finish}],
        "usage": {"completion_tokens": completion},
    }


class AdversarialFailureTest(unittest.TestCase):
    def test_exact_asterisk_bullets_reject_extra_dash_bullets(self):
        check = {"type": "detectable_format:number_bullet_lists", "num_bullets": 2, "bullet_marker": "*"}
        answer = "* alpha\n* beta\n- extra dash bullet"
        self.assertTrue(constraints_pass(answer, [{"type": check["type"], "num_bullets": 2}]) is False)
        self.assertFalse(rule_answer_passes(answer, [check]), "replay accepts a mixed-marker answer the grader rejects")

    def test_invalid_rule_free_probe_is_unknown_not_boolean_binding(self):
        prompt = {
            "id": "ir-rule-x",
            "source": "instruction-replay",
            "messages": [{"role": "user", "content": "Write at least 20 words about herbs."}],
            "checks": [{"type": "length_constraints:number_words", "relation": "at least", "num_words": 20}],
            "rule_free_task": "Write about herbs.",
            "meta": {"prompt_kind": "rule", "license": "CC0-1.0", "group": "g"},
        }
        responses = [
            ("temperature-0.0", response(" ".join("w" + str(i) for i in range(25)))),
            ("temperature-0.7", response("bad")),
            ("rule-free-temperature-0.0", response("", completion=1)),
        ]
        row, drop = process_prompt_responses(prompt, responses, BASE_MODEL, BASE_REVISION, Renderer(), 1024, 1024)
        self.assertIsNotNone(row)
        self.assertIsNone(drop)
        self.assertNotIn("rule_binding", row["meta"], "an empty rule-free probe must not become binding evidence")
        self.assertIsNone(row["meta"]["verification"]["binding"])

    def test_modal_tail_persists_training_checkpoints(self):
        modal = (REPO_ROOT / "competition/initials/scripts/modal_instruction_tail.py").read_text(encoding="utf-8")
        recipe = (REPO_ROOT / "competition/initials/recipes/initials-v3-instruction-tail.yaml").read_text(
            encoding="utf-8"
        )
        self.assertIn("output_dir: /tmp/initials-checkpoints/", recipe)
        self.assertIn("link_checkpoints", modal)
        self.assertIn('"tail.jsonl"', modal)
        self.assertIn("adapter_model.safetensors", modal)
        self.assertIn("adapter_model.bin", modal)


if __name__ == "__main__":
    unittest.main()
