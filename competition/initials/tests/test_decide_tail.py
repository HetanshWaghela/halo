import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from competition.initials.scripts import decide_tail as decide_tail_module
from competition.initials.scripts.decide_tail import (
    ADVANCE_DECISION,
    DecisionError,
    decide,
    decide_three_repeat,
    one_seed_checks,
    three_repeat_gate_checks,
    typing_comparison,
)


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


def write_entry(root, panel_hits, instruction_rows, seed=42):
    root.mkdir(parents=True, exist_ok=True)
    (root / "evaluation-summary.json").write_text(
        json.dumps(
            {
                "panels": {panel: {} for panel in panel_hits},
                "draws": 32,
                "seed": seed,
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


def instruction_artifact(tuned_outputs, base_outputs=None):
    base_outputs = base_outputs or ["No commas here", "A finish. The end."]
    rows = []
    for index, (base, tuned) in enumerate(zip(base_outputs, tuned_outputs, strict=True)):
        rows.append(
            {
                "id": f"instruction-{index}",
                "category": "instruction",
                "base_output": base,
                "tuned_output": tuned,
                "base_cap_hit": False,
                "tuned_cap_hit": False,
                "base_correct": True,
                "tuned_correct": tuned == base,
            }
        )
    return rows


def many_instruction_input(count=100):
    rows = instruction_input()
    rows.extend({"id": f"instruction-{index}", "category": "instruction", "checks": []} for index in range(2, count))
    return rows


def many_instruction_artifact(wrong_count, first_outputs=None, count=100):
    first_outputs = first_outputs or ["No commas here", "A finish. The end."]
    rows = instruction_artifact(first_outputs)
    wrong_remaining = wrong_count - sum(
        tuned != base for tuned, base in zip(first_outputs, ["No commas here", "A finish. The end."], strict=True)
    )
    for index in range(2, count):
        wrong = wrong_remaining > 0
        wrong_remaining -= int(wrong)
        rows.append(
            {
                "id": f"instruction-{index}",
                "category": "instruction",
                "base_output": "correct",
                "tuned_output": "wrong" if wrong else "correct",
                "base_cap_hit": False,
                "tuned_cap_hit": False,
                "base_correct": True,
                "tuned_correct": not wrong,
            }
        )
    return rows


def write_input(path, rows=None):
    write_jsonl(path, rows or instruction_input())


def full_general_input():
    return instruction_input() + [
        {"id": "arithmetic-0", "category": "arithmetic"},
        {"id": "knowledge-0", "category": "knowledge"},
        {"id": "tool-0", "category": "tool"},
    ]


def full_general_artifact(tuned_outputs, other_tuned_correct=True, tuned_cap_hits=0, base_cap_hits=0):
    rows = instruction_artifact(tuned_outputs)
    for category in ("arithmetic", "knowledge", "tool"):
        rows.append(
            {
                "id": f"{category}-0",
                "category": category,
                "base_output": "right",
                "tuned_output": "right" if other_tuned_correct else "wrong",
                "base_cap_hit": False,
                "tuned_cap_hit": False,
                "base_correct": True,
                "tuned_correct": other_tuned_correct,
            }
        )
    for index in range(tuned_cap_hits):
        rows[index % len(rows)]["tuned_cap_hit"] = True
    for index in range(base_cap_hits):
        rows[index % len(rows)]["base_cap_hit"] = True
    return rows


def write_general_entry(root, rows, seed):
    write_entry(root, {}, rows, seed=seed)


def identical_panels():
    return {
        "val-long-u": [True, False],
        "val-everyday-u": [True, True, False],
        "val-short-u": [False, True, True],
    }


def typing_fact(mean_diff=0.0, lower=0.0, panels=None):
    return {
        "mean_diff_points": mean_diff,
        "ci95_points": (lower, 2.0),
        "panels": panels
        or [
            {"panel": "val-long-u", "mean_diff_points": mean_diff},
            {"panel": "val-everyday-u", "mean_diff_points": mean_diff},
            {"panel": "val-short-u", "mean_diff_points": mean_diff},
        ],
    }


def instruction_fact(overall_drop=0.0, heldout_difference=0.0):
    return {
        "tail": {"overall_drop_points": overall_drop},
        "heldout_pair": {"paired_difference_points": heldout_difference},
    }


class DecideTailScreenTest(unittest.TestCase):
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

    def test_synthetic_passing_tail_advances_not_adopts(self):
        with tempfile.TemporaryDirectory() as directory:
            panels = identical_panels()
            result = self.decide_case(
                directory,
                panels,
                panels,
                ["No commas here", "A finish. The end."],
                ["bad, commas", "wrong ending"],
            )
        self.assertTrue(result["advance_to_three_repeat_full_general_check"])
        self.assertEqual(ADVANCE_DECISION, result["decision"])
        self.assertNotIn("adopt_tail", result)
        self.assertTrue(result["checks"]["overall_instruction_drop_at_most_4_8_points_on_screen"])
        self.assertTrue(result["checks"]["heldout_family_drop_within_1_5_points_of_v3_main"])
        self.assertEqual(0.0, result["typing"]["mean_diff_points"])
        self.assertEqual(2, result["instruction"]["heldout_pair"]["checks"])
        self.assertEqual(-100.0, result["instruction"]["heldout_pair"]["paired_difference_points"])
        self.assertTrue(result["instruction"]["heldout_pair"]["base_outputs_identical"])

    def test_screen_drop_between_4_and_4_8_advances(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            panels = identical_panels()
            tail = root / "tail"
            reference = root / "reference"
            write_entry(tail, panels, many_instruction_artifact(9, count=200))
            write_entry(reference, panels, many_instruction_artifact(200, ["bad, commas", "wrong ending"], count=200))
            general = root / "general.jsonl"
            write_input(general, many_instruction_input(200))
            result = decide(
                tail,
                reference,
                general,
                bootstrap_draws=200,
                bootstrap_seed=42,
                expected_heldout_checks=2,
                expected_heldout_items=2,
            )
        self.assertEqual(4.5, result["instruction"]["tail"]["overall_drop_points"])
        self.assertEqual(ADVANCE_DECISION, result["decision"])
        self.assertTrue(result["advance_to_three_repeat_full_general_check"])

    def test_typing_loss_and_interval_stop_advancement(self):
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
        self.assertFalse(result["advance_to_three_repeat_full_general_check"])
        self.assertFalse(result["checks"]["typing_equal_weight_mean_at_least_minus_1_point"])
        self.assertFalse(result["checks"]["typing_lower_bound_above_minus_2_5_points"])
        self.assertFalse(result["checks"]["no_typing_panel_below_minus_2_5_points"])
        self.assertEqual(-100.0, result["typing"]["mean_diff_points"])

    def test_heldout_family_drop_beyond_margin_stops_advancement(self):
        with tempfile.TemporaryDirectory() as directory:
            panels = identical_panels()
            result = self.decide_case(
                directory,
                panels,
                panels,
                ["bad, commas", "wrong ending"],
                ["No commas here", "A finish. The end."],
            )
        self.assertFalse(result["advance_to_three_repeat_full_general_check"])
        self.assertFalse(result["checks"]["heldout_family_drop_within_1_5_points_of_v3_main"])
        self.assertEqual(100.0, result["instruction"]["heldout_pair"]["paired_difference_points"])
        self.assertEqual(100.0, result["instruction"]["tail"]["heldout_drop_points"])
        self.assertEqual(0.0, result["instruction"]["v3_main"]["heldout_drop_points"])

    def test_heldout_pairing_refuses_different_base_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            panels = identical_panels()
            tail = root / "tail"
            reference = root / "reference"
            write_entry(tail, panels, instruction_artifact(["No commas here", "A finish. The end."]))
            write_entry(
                reference,
                panels,
                instruction_artifact(
                    ["No commas here", "A finish. The end."], base_outputs=["Different", "A finish. The end."]
                ),
            )
            general = root / "general.jsonl"
            write_input(general)
            with self.assertRaisesRegex(DecisionError, "base outputs differ"):
                decide(
                    tail,
                    reference,
                    general,
                    bootstrap_draws=200,
                    bootstrap_seed=42,
                    expected_heldout_checks=2,
                    expected_heldout_items=2,
                )

    def test_typing_tie_with_interval_below_minus_two_now_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            panels = identical_panels()
            with mock.patch.object(decide_tail_module, "dialogue_bootstrap", return_value=(-0.021, 0.021)):
                result = self.decide_case(
                    directory,
                    panels,
                    panels,
                    ["No commas here", "A finish. The end."],
                    ["bad, commas", "wrong ending"],
                )
        self.assertEqual(0.0, result["typing"]["mean_diff_points"])
        self.assertEqual(-2.1, result["typing"]["ci95_points"][0])
        self.assertTrue(result["checks"]["typing_lower_bound_above_minus_2_5_points"])
        self.assertTrue(result["advance_to_three_repeat_full_general_check"])

    def test_one_seed_rule_boundaries(self):
        cases = [
            (
                "overall 4.8 passes",
                instruction_fact(4.8),
                True,
                "overall_instruction_drop_at_most_4_8_points_on_screen",
            ),
            (
                "overall 4.81 fails",
                instruction_fact(4.81),
                False,
                "overall_instruction_drop_at_most_4_8_points_on_screen",
            ),
            (
                "heldout margin 1.5 passes",
                instruction_fact(0.0, 1.5),
                True,
                "heldout_family_drop_within_1_5_points_of_v3_main",
            ),
            (
                "heldout margin over 1.5 fails",
                instruction_fact(0.0, 1.51),
                False,
                "heldout_family_drop_within_1_5_points_of_v3_main",
            ),
        ]
        for name, instruction, expected, check in cases:
            with self.subTest(name):
                self.assertEqual(expected, one_seed_checks(typing_fact(), instruction)[check])
        typing_cases = [
            ("mean minus 1 passes", typing_fact(-1.0), True, "typing_equal_weight_mean_at_least_minus_1_point"),
            ("mean below minus 1 fails", typing_fact(-1.01), False, "typing_equal_weight_mean_at_least_minus_1_point"),
            (
                "lower above minus 2.5 passes",
                typing_fact(lower=-2.49),
                True,
                "typing_lower_bound_above_minus_2_5_points",
            ),
            ("lower at minus 2.5 fails", typing_fact(lower=-2.5), False, "typing_lower_bound_above_minus_2_5_points"),
            (
                "panel at minus 2.5 passes",
                typing_fact(panels=[{"panel": "val-long-u", "mean_diff_points": -2.5}]),
                True,
                "no_typing_panel_below_minus_2_5_points",
            ),
            (
                "panel below minus 2.5 fails",
                typing_fact(panels=[{"panel": "val-long-u", "mean_diff_points": -2.51}]),
                False,
                "no_typing_panel_below_minus_2_5_points",
            ),
        ]
        for name, typing, expected, check in typing_cases:
            with self.subTest(name):
                self.assertEqual(expected, one_seed_checks(typing, instruction_fact())[check])

    def make_checkpoint_set(self, root, tail512_wrong, tail1024_wrong, tail512_panels=None, tail1024_panels=None):
        panels = identical_panels()
        reference = root / "reference"
        tail512 = root / "tail-checkpoint-512"
        tail1024 = root / "tail-checkpoint-1024"
        write_entry(reference, panels, many_instruction_artifact(100, ["bad, commas", "wrong ending"]))
        write_entry(tail512, tail512_panels or panels, many_instruction_artifact(tail512_wrong))
        write_entry(tail1024, tail1024_panels or panels, many_instruction_artifact(tail1024_wrong))
        general = root / "general.jsonl"
        write_input(general, many_instruction_input())
        return tail512, tail1024, reference, general

    def decide_checkpoints(self, tail512, tail1024, reference, general):
        return decide(
            [tail512, tail1024],
            reference,
            general,
            bootstrap_draws=200,
            bootstrap_seed=42,
            expected_heldout_checks=2,
            expected_heldout_items=2,
        )

    def test_passing_checkpoint_with_lower_instruction_drop_wins(self):
        with tempfile.TemporaryDirectory() as directory:
            tail512, tail1024, reference, general = self.make_checkpoint_set(
                Path(directory),
                2,
                1,
            )
            result = self.decide_checkpoints(tail512, tail1024, reference, general)
        self.assertTrue(result["advance_to_three_repeat_full_general_check"])
        self.assertEqual("checkpoint-1024", result["selected_checkpoint"]["label"])
        self.assertEqual(1.0, result["selected_checkpoint"]["instruction"]["tail"]["overall_drop_points"])

    def test_a_failing_lower_drop_checkpoint_does_not_win(self):
        with tempfile.TemporaryDirectory() as directory:
            failing_panels = {
                "val-long-u": [False, False],
                "val-everyday-u": [False, False, False],
                "val-short-u": [False, False, False],
            }
            tail512, tail1024, reference, general = self.make_checkpoint_set(
                Path(directory),
                1,
                2,
                tail512_panels=failing_panels,
            )
            result = self.decide_checkpoints(tail512, tail1024, reference, general)
        self.assertTrue(result["advance_to_three_repeat_full_general_check"])
        self.assertEqual("checkpoint-1024", result["selected_checkpoint"]["label"])
        self.assertEqual(2.0, result["selected_checkpoint"]["instruction"]["tail"]["overall_drop_points"])

    def test_cli_exit_zero_reports_advancement_not_adoption(self):
        with tempfile.TemporaryDirectory() as directory:
            panels = identical_panels()
            tail, reference, general = self.make_case(
                directory,
                panels,
                panels,
                ["No commas here", "A finish. The end."],
                ["bad, commas", "wrong ending"],
            )
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "competition.initials.scripts.decide_tail",
                    "--tail-entry",
                    str(tail),
                    "--reference-entry",
                    str(reference),
                    "--general-input",
                    str(general),
                    "--bootstrap-draws",
                    "200",
                    "--expected-heldout-checks",
                    "2",
                    "--expected-heldout-items",
                    "2",
                ],
                cwd=Path(__file__).resolve().parents[3],
                text=True,
                capture_output=True,
                check=False,
            )
        self.assertEqual(0, completed.returncode, completed.stderr)
        self.assertIn("advance to the three-repeat full general check, not adoption", completed.stdout)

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


class DecideTailThreeRepeatTest(unittest.TestCase):
    def write_repeat_set(self, root, label, rows_by_seed):
        paths = []
        for seed, rows in rows_by_seed.items():
            path = root / f"{label}-seed{seed}"
            write_general_entry(path, rows, seed)
            paths.append(path)
        return paths

    def passing_rows_by_seed(self):
        return {
            seed: full_general_artifact(["No commas here", "A finish. The end."])
            for seed in decide_tail_module.EXPECTED_REPEAT_SEEDS
        }

    def reference_rows_by_seed(self):
        return {
            seed: full_general_artifact(["bad, commas", "wrong ending"])
            for seed in decide_tail_module.EXPECTED_REPEAT_SEEDS
        }

    def decide_repeat_case(self, directory, tail_rows=None, reference_rows=None):
        root = Path(directory)
        tail = self.write_repeat_set(root, "tail", tail_rows or self.passing_rows_by_seed())
        reference = self.write_repeat_set(root, "reference", reference_rows or self.reference_rows_by_seed())
        general = root / "general.jsonl"
        write_input(general, full_general_input())
        return decide_three_repeat(
            tail,
            reference,
            general,
            bootstrap_draws=200,
            bootstrap_seed=42,
            expected_heldout_checks=2,
            expected_heldout_items=2,
        )

    def test_three_repeat_passing_tail_can_be_adopted(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.decide_repeat_case(directory)
        self.assertTrue(result["adopt_tail"])
        self.assertEqual("adopt", result["decision"])
        self.assertEqual(6, result["heldout_pair"]["checks"])
        self.assertEqual(-100.0, result["heldout_pair"]["paired_difference_points"])
        self.assertEqual(0.0, result["instruction"]["mean_drop_points"])
        self.assertEqual(0.0, result["instruction"]["worst_repeat_drop_points"])

    def test_three_repeat_cap_excess_fails_in_any_repeat(self):
        rows_by_seed = self.passing_rows_by_seed()
        rows_by_seed[73] = full_general_artifact(
            ["No commas here", "A finish. The end."], tuned_cap_hits=4, base_cap_hits=0
        )
        with tempfile.TemporaryDirectory() as directory:
            result = self.decide_repeat_case(directory, tail_rows=rows_by_seed)
        self.assertFalse(result["adopt_tail"])
        self.assertFalse(result["checks"]["cap_hits_within_3_of_base_in_every_repeat"])

    def test_three_repeat_gate_boundaries(self):
        passing = three_repeat_gate_checks(
            4.0, 4.5, {"arithmetic": 2.5, "knowledge": 0.0}, [{"base": 5, "tuned": 2}], 0.5
        )
        self.assertTrue(all(passing.values()))
        cases = [
            (
                "instruction mean",
                (4.01, 4.5, {"arithmetic": 0.0}, [{"base": 5, "tuned": 8}], 0.0),
                "instruction_mean_drop_at_most_4_points",
            ),
            (
                "instruction worst",
                (4.0, 4.51, {"arithmetic": 0.0}, [{"base": 5, "tuned": 8}], 0.0),
                "instruction_worst_repeat_drop_at_most_4_5_points",
            ),
            (
                "other category",
                (4.0, 4.5, {"arithmetic": 2.51}, [{"base": 5, "tuned": 8}], 0.0),
                "other_category_mean_drops_at_most_2_5_points",
            ),
            (
                "too many cap hits",
                (4.0, 4.5, {"arithmetic": 0.0}, [{"base": 5, "tuned": 9}], 0.0),
                "cap_hits_within_3_of_base_in_every_repeat",
            ),
            (
                "too few cap hits",
                (4.0, 4.5, {"arithmetic": 0.0}, [{"base": 5, "tuned": 1}], 0.0),
                "cap_hits_within_3_of_base_in_every_repeat",
            ),
            (
                "heldout margin",
                (4.0, 4.5, {"arithmetic": 0.0}, [{"base": 5, "tuned": 8}], 0.51),
                "heldout_family_drop_within_0_5_point_of_v3_main",
            ),
        ]
        for name, args, check in cases:
            with self.subTest(name):
                self.assertFalse(three_repeat_gate_checks(*args)[check])

    def test_three_repeat_requires_the_standard_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = full_general_artifact(["No commas here", "A finish. The end."])
            bad_tail = self.write_repeat_set(root, "tail", {1: rows, 2: rows, 3: rows})
            reference = self.write_repeat_set(root, "reference", self.reference_rows_by_seed())
            general = root / "general.jsonl"
            write_input(general, full_general_input())
            with self.assertRaisesRegex(DecisionError, "seeds"):
                decide_three_repeat(
                    bad_tail,
                    reference,
                    general,
                    bootstrap_draws=200,
                    bootstrap_seed=42,
                    expected_heldout_checks=2,
                    expected_heldout_items=2,
                )


if __name__ == "__main__":
    unittest.main()
