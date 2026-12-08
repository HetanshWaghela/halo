import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from competition.initials.scripts.gate1 import evaluate_paths, format_report

METRIC = "exact_words@3"


def make_items(count=500, new_count=500):
    items = []
    for index in range(count):
        group = f"group-{index % 5}"
        items.append(
            {
                "id": f"item-{index:03d}",
                "group": group,
                "position": index // 5,
                "noise": "clean",
                "wording": "new" if index < new_count else "repeated",
            }
        )
    return items


def correct_count(spec, item):
    if isinstance(spec, dict):
        return spec.get(item["group"], 0)
    return spec


def write_result(path, system, items, correct_spec, oracle=False, rename_first=False):
    path.mkdir(parents=True)
    rows = []
    for index, item in enumerate(items):
        row_id = "renamed-000" if rename_first and index == 0 else item["id"]
        row = {
            "id": row_id,
            "system": system,
            "seed": 0,
            "group": item["group"],
            "noise": item["noise"],
            "wording": item["wording"],
            "scores": {METRIC: item["position"] < correct_count(correct_spec, item)},
        }
        if oracle:
            row["oracle_output"] = True
            row["scores"] = {}
        rows.append(row)
    with (path / "scored-items.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_general(path, drop_points):
    path.mkdir(parents=True)
    document = {
        "schema": 1,
        "categories": {
            "instructions": {"items": 100, "drop_points": drop_points},
            "arithmetic": {"items": 100, "drop_points": 0.0},
        },
    }
    (path / "summary.json").write_text(json.dumps(document, sort_keys=True) + "\n", encoding="utf-8")


def write_case(
    root,
    base_correct=0,
    tuned_correct=20,
    plain_correct=10,
    general_drop=0.0,
    new_count=500,
    rename_first=False,
    include_oracle=True,
):
    items = make_items(new_count=new_count)
    paths = {
        "base": root / "base-dev",
        "tuned": root / "tuned-dev",
        "plain": root / "plain-dev",
        "oracle": root / "oracle-dev",
        "general": root / "general",
    }
    write_result(paths["base"], "base", items, base_correct)
    write_result(paths["tuned"], "tuned", items, tuned_correct, rename_first=rename_first)
    write_result(paths["plain"], "plain-trigram", items, plain_correct)
    if include_oracle:
        write_result(paths["oracle"], "word-keyboard", items, 500, oracle=True)
    write_general(paths["general"], general_drop)
    return paths


def evaluate_case(paths, include_oracle=True):
    plain_paths = [paths["plain"]] + ([paths["oracle"]] if include_oracle else [])
    return evaluate_paths(paths["base"], paths["tuned"], plain_paths, paths["general"])


class Gate1Test(unittest.TestCase):
    def evaluate_in_directory(self, **kwargs):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        include_oracle = kwargs.pop("include_oracle", True)
        paths = write_case(root, include_oracle=include_oracle, **kwargs)
        return evaluate_case(paths, include_oracle)

    def test_passes_at_thresholds(self):
        result = self.evaluate_in_directory(tuned_correct=12, plain_correct=10, general_drop=2.0)
        self.assertTrue(result["passes"])
        self.assertEqual("new-wording", result["dev"]["population"])
        self.assertAlmostEqual(12.0, result["dev"]["gain_points"])
        self.assertIn("word-keyboard", result["dev"]["plain_skipped_oracle_or_not_applicable"])
        self.assertIn("gate1 PASS", format_report(result))

    def test_fails_below_gain_minimum(self):
        result = self.evaluate_in_directory(base_correct=15, tuned_correct=20)
        self.assertAlmostEqual(5.0, result["dev"]["gain_points"])
        self.assertFalse(result["checks"]["tuned_minus_base_at_least_8_points"]["pass"])
        self.assertFalse(result["passes"])

    def test_fails_when_paired_lower_bound_is_not_positive(self):
        result = self.evaluate_in_directory(tuned_correct={"group-0": 100})
        self.assertGreaterEqual(result["dev"]["gain_points"], 8.0)
        self.assertLessEqual(result["dev"]["paired_difference"]["ci95_points"][0], 0.0)
        self.assertFalse(result["checks"]["paired_lower_bound_positive"]["pass"])
        self.assertFalse(result["passes"])

    def test_fails_when_best_plain_tool_is_too_far_ahead(self):
        result = self.evaluate_in_directory(tuned_correct=20, plain_correct=30)
        self.assertFalse(result["checks"]["within_5_points_of_best_plain_tool"]["pass"])
        self.assertIn("plain-trigram", format_report(result))
        self.assertFalse(result["passes"])

    def test_fails_on_general_drop(self):
        result = self.evaluate_in_directory(general_drop=2.1)
        self.assertFalse(result["checks"]["worst_general_drop_at_most_2_points"]["pass"])
        self.assertIn("instructions", format_report(result))
        self.assertFalse(result["passes"])

    def test_population_under_500_new_items_uses_all_dev_rows(self):
        result = self.evaluate_in_directory(new_count=300)
        self.assertEqual("all", result["dev"]["population"])
        self.assertEqual(300, result["dev"]["new_wording_items"])
        self.assertEqual(500, result["dev"]["items"])
        report = format_report(result)
        self.assertIn("all dev turns because new-wording items=300", report)
        self.assertTrue(result["passes"])

    def test_taskmaster1_block_is_information_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = write_case(root, include_oracle=False)
            items = make_items(count=100, new_count=60)
            for name, system, correct in (
                ("base-tm1", "base", 0),
                ("tuned-tm1", "tuned", 20),
                ("plain-tm1", "plain-trigram", 30),
            ):
                write_result(root / name, system, items, correct)
            result = evaluate_paths(
                paths["base"],
                paths["tuned"],
                [paths["plain"]],
                paths["general"],
                root / "base-tm1",
                root / "tuned-tm1",
                [root / "plain-tm1"],
            )
            self.assertTrue(result["passes"])
            self.assertTrue(result["taskmaster1"]["information_only"])
            self.assertEqual(60, result["taskmaster1"]["items"])
            self.assertEqual("plain-trigram", result["taskmaster1"]["best_plain"]["system"])
            self.assertIn("Taskmaster-1 new wording, information only", format_report(result))

    def test_mismatched_item_ids_are_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = write_case(Path(directory), rename_first=True)
            with self.assertRaisesRegex(ValueError, "item ids do not match"):
                evaluate_case(paths)

    def test_cli_passes_and_json_is_machine_readable(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = write_case(Path(directory), include_oracle=False)
            script = Path(__file__).resolve().parents[1] / "scripts" / "gate1.py"
            command = [
                sys.executable,
                str(script),
                "--base-dev",
                str(paths["base"]),
                "--tuned-dev",
                str(paths["tuned"]),
                "--plain-dev",
                str(paths["plain"]),
                "--general",
                str(paths["general"]),
            ]
            text = subprocess.run(command, text=True, capture_output=True)
            self.assertEqual(0, text.returncode, text.stderr)
            self.assertIn("gate1 PASS", text.stdout)
            machine = subprocess.run(command + ["--json"], text=True, capture_output=True)
            self.assertEqual(0, machine.returncode, machine.stderr)
            document = json.loads(machine.stdout)
            self.assertTrue(document["passes"])
            self.assertEqual("exact_words@3", document["metric"])

    def test_cli_exits_one_on_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = write_case(Path(directory), base_correct=15, tuned_correct=20, include_oracle=False)
            script = Path(__file__).resolve().parents[1] / "scripts" / "gate1.py"
            result = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--base-dev",
                    str(paths["base"]),
                    "--tuned-dev",
                    str(paths["tuned"]),
                    "--plain-dev",
                    str(paths["plain"]),
                    "--general",
                    str(paths["general"]),
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(1, result.returncode)
            self.assertIn("gate1 FAIL", result.stdout)


if __name__ == "__main__":
    unittest.main()
