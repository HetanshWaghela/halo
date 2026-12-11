import json
import tempfile
import unittest
from pathlib import Path

from competition.initials.scripts.decide_tail import decide, typing_comparison


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def panel_row(panel, index, hit, group=None):
    row_id = f"{panel}-{index}"
    return {
        "id": row_id,
        "group": group or f"group-{index % 2}",
        "prompt_sha256": f"prompt-{panel}-{index}",
        "target_sha256": f"target-{panel}-{index}",
        "letters": "h i",
        "scores": {"exact_words@1": hit, "exact_words@3": hit, "exact_words@5": hit},
        "rank": {"mode": "seqlogprob"},
    }


def write_entry(root, panel_hits, instruction_rows):
    root.mkdir(parents=True, exist_ok=True)
    (root / "evaluation-summary.json").write_text(
        json.dumps(
            {
                "panels": {panel: {} for panel in panel_hits},
                "draws": 32,
                "seed": 42,
                "rank": "seqlogprob",
                "temperature": 1.0,
                "top_p": 1.0,
            }
        ),
        encoding="utf-8",
    )
    for panel, hits in panel_hits.items():
        write_jsonl(
            root / panel / "scored-items.jsonl", [panel_row(panel, index, hit) for index, hit in enumerate(hits)]
        )
    write_jsonl(root / "general" / "general-items.jsonl", instruction_rows)


def instruction_input():
    return [
        {
            "id": "instruction-0",
            "category": "instruction",
            "checks": [{"type": "punctuation:no_comma"}],
        },
        {
            "id": "instruction-1",
            "category": "instruction",
            "checks": [{"type": "startend:end_checker", "end_phrase": "The end."}],
        },
    ]


def instruction_artifact(tuned_outputs, reference=False):
    base_outputs = ["No commas here", "A finish. The end."]
    rows = []
    for index, (base, tuned) in enumerate(zip(base_outputs, tuned_outputs, strict=True)):
        rows.append(
            {
                "id": f"instruction-{index}",
                "category": "instruction",
                "base_output": base,
                "tuned_output": tuned,
                "base_correct": True,
                "tuned_correct": tuned == base,
            }
        )
    return rows


def write_input(path):
    write_jsonl(path, instruction_input())


class DecideTailTest(unittest.TestCase):
    def make_case(self, directory, tail_panels, reference_panels, tail_outputs, reference_outputs):
        root = Path(directory)
        tail = root / "tail-entry"
        reference = root / "reference-entry"
        write_entry(tail, tail_panels, instruction_artifact(tail_outputs))
        write_entry(reference, reference_panels, instruction_artifact(reference_outputs))
        general = root / "general.jsonl"
        write_input(general)
        return tail, reference, general

    def decide_case(self, directory, tail_panels, reference_panels, tail_outputs, reference_outputs):
        tail, reference, general = self.make_case(
            directory, tail_panels, reference_panels, tail_outputs, reference_outputs
        )
        return decide(
            tail,
            reference,
            general,
            bootstrap_draws=200,
            bootstrap_seed=42,
            expected_heldout_checks=2,
            expected_heldout_items=2,
        )

    def test_synthetic_passing_tail_is_adopted(self):
        with tempfile.TemporaryDirectory() as directory:
            panels = {
                "val-long-u": [True, False],
                "val-everyday-u": [True, True, False],
                "val-short-u": [False, True, True],
            }
            result = self.decide_case(
                directory,
                panels,
                panels,
                ["No commas here", "A finish. The end."],
                ["bad, commas", "wrong ending"],
            )
        self.assertTrue(result["adopt_tail"])
        self.assertTrue(result["checks"]["overall_instruction_drop_at_most_4_points"])
        self.assertTrue(result["checks"]["heldout_family_drop_not_worse_than_v3_main"])
        self.assertEqual(0.0, result["typing"]["mean_diff_points"])
        self.assertEqual(2, result["instruction"]["tail"]["heldout_checks"])

    def test_typing_loss_and_interval_stop_adoption(self):
        with tempfile.TemporaryDirectory() as directory:
            tail_panels = {
                "val-long-u": [False, False],
                "val-everyday-u": [False, False, False],
                "val-short-u": [False, False, False],
            }
            reference_panels = {
                "val-long-u": [True, True],
                "val-everyday-u": [True, True, True],
                "val-short-u": [True, True, True],
            }
            result = self.decide_case(
                directory,
                tail_panels,
                reference_panels,
                ["No commas here", "A finish. The end."],
                ["bad, commas", "wrong ending"],
            )
        self.assertFalse(result["adopt_tail"])
        self.assertFalse(result["checks"]["typing_point_drop_at_most_1_point"])
        self.assertFalse(result["checks"]["typing_lower_bound_above_minus_2_points"])
        self.assertEqual(-100.0, result["typing"]["mean_diff_points"])

    def test_heldout_family_drop_worse_than_v3_main_stops_adoption(self):
        with tempfile.TemporaryDirectory() as directory:
            panels = {
                "val-long-u": [True, False],
                "val-everyday-u": [True, True, False],
                "val-short-u": [False, True, True],
            }
            result = self.decide_case(
                directory,
                panels,
                panels,
                ["bad, commas", "wrong ending"],
                ["No commas here", "A finish. The end."],
            )
        self.assertFalse(result["adopt_tail"])
        self.assertFalse(result["checks"]["heldout_family_drop_not_worse_than_v3_main"])
        self.assertEqual(100.0, result["instruction"]["tail"]["heldout_drop_points"])
        self.assertEqual(0.0, result["instruction"]["v3_main"]["heldout_drop_points"])

    def test_typing_mean_weights_panels_equally_not_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tail = root / "tail"
            reference = root / "reference"
            tail_panels = {
                "val-long-u": [True],
                "val-everyday-u": [False, False, False],
                "val-short-u": [False, False, False],
            }
            reference_panels = {
                "val-long-u": [False],
                "val-everyday-u": [True, True, True],
                "val-short-u": [True, True, True],
            }
            write_entry(tail, tail_panels, [])
            write_entry(reference, reference_panels, [])
            result = typing_comparison(tail, reference, 200, 42)
        self.assertAlmostEqual(-100.0 / 3.0, result["mean_diff_points"])
        raw_pooled = 100.0 * (1 - 6) / 7
        self.assertNotAlmostEqual(raw_pooled, result["mean_diff_points"])

    def test_long_sentence_claim_needs_plus_four_and_positive_lower_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tail = root / "tail"
            reference = root / "reference"
            panels = {
                "val-long-u": [True, True, False],
                "val-everyday-u": [True],
                "val-short-u": [True],
            }
            reference_panels = {
                "val-long-u": [False, False, False],
                "val-everyday-u": [True],
                "val-short-u": [True],
            }
            write_entry(tail, panels, [])
            write_entry(reference, reference_panels, [])
            result = typing_comparison(tail, reference, 500, 42)
        self.assertGreater(result["long_sentence"]["mean_diff_points"], 4.0)
        self.assertIn("claim_win", result["long_sentence"])


if __name__ == "__main__":
    unittest.main()
