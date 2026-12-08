import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from competition.initials.scripts.rescore_general import rescore_general

PROMPT = (
    "What causes rain?\n\n"
    "Choices: (A) evaporation (B) condensation (C) precipitation (D) clouds\n\n"
    "Answer with only the correct choice text."
)
SUMMARY_KEYS = {
    "schema",
    "input",
    "input_sha256",
    "seed",
    "base_model",
    "tuned_model",
    "categories",
    "max_drop_points",
    "fail_drop_points",
    "failing_categories",
    "passes",
}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def write_case(root):
    prompts = [
        {
            "id": "k",
            "category": "knowledge",
            "prompt": PROMPT,
            "answer": "precipitation",
            "scoring": "containment",
        },
        {"id": "n", "category": "arithmetic", "prompt": "2 + 3", "answer": "5", "scoring": "numeric"},
    ]
    items = [
        {
            "id": "k",
            "category": "knowledge",
            "scoring": "containment",
            "base_model": "base",
            "tuned_model": "tuned",
            "base_output": "C",
            "tuned_output": "B",
            "base_correct": False,
            "tuned_correct": True,
        },
        {
            "id": "n",
            "category": "arithmetic",
            "scoring": "numeric",
            "base_model": "base",
            "tuned_model": "tuned",
            "base_output": "5",
            "tuned_output": "5",
            "base_correct": False,
            "tuned_correct": False,
        },
    ]
    prompt_path = root / "general_prompts.jsonl"
    items_path = root / "general-items.jsonl"
    write_jsonl(prompt_path, prompts)
    write_jsonl(items_path, items)
    return prompt_path, items_path


def args_for(prompt_path, items_path, output_dir, fail_drop=2.0):
    return argparse.Namespace(
        items=items_path,
        input=prompt_path,
        output_dir=output_dir,
        seed=42,
        fail_drop=fail_drop,
    )


class RescoreGeneralTest(unittest.TestCase):
    def test_rescores_outputs_and_writes_summary_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prompt_path, items_path = write_case(root)
            output_dir = root / "rescored"
            summary = rescore_general(args_for(prompt_path, items_path, output_dir))

            self.assertEqual(SUMMARY_KEYS, set(summary))
            self.assertFalse(summary["passes"])
            knowledge = summary["categories"]["knowledge"]
            self.assertEqual(1, knowledge["base_hits"])
            self.assertEqual(0, knowledge["tuned_hits"])
            self.assertEqual(100.0, knowledge["drop_points"])
            arithmetic = summary["categories"]["arithmetic"]
            self.assertEqual(1, arithmetic["base_hits"])
            self.assertEqual(1, arithmetic["tuned_hits"])

            rows = [json.loads(line) for line in (output_dir / "general-items.jsonl").read_text().splitlines()]
            self.assertTrue(rows[0]["base_correct"])
            self.assertFalse(rows[0]["tuned_correct"])
            self.assertTrue(rows[1]["base_correct"])
            self.assertTrue(rows[1]["tuned_correct"])
            self.assertTrue((output_dir / "summary.json").is_file())

    def test_repeated_rescore_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prompt_path, items_path = write_case(root)
            first = root / "first"
            second = root / "second"
            rescore_general(args_for(prompt_path, items_path, first))
            rescore_general(args_for(prompt_path, items_path, second))
            for name in ("general-items.jsonl", "summary.json"):
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())

    def test_unknown_item_id_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prompt_path, items_path = write_case(root)
            rows = [json.loads(line) for line in items_path.read_text().splitlines()]
            rows[0]["id"] = "missing"
            write_jsonl(items_path, rows)
            with self.assertRaisesRegex(ValueError, "no prompt row"):
                rescore_general(args_for(prompt_path, items_path, root / "out"))

    def test_cli_fail_drop_controls_exit_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prompt_path, items_path = write_case(root)
            script = Path(__file__).resolve().parents[1] / "scripts" / "rescore_general.py"
            command = [
                sys.executable,
                str(script),
                "--items",
                str(items_path),
                "--input",
                str(prompt_path),
                "--output-dir",
                str(root / "out"),
            ]
            failing = subprocess.run(command, text=True, capture_output=True)
            self.assertEqual(1, failing.returncode, failing.stderr)
            self.assertIn("FAIL", failing.stdout)
            passing = subprocess.run(command + ["--fail-drop", "100"], text=True, capture_output=True)
            self.assertEqual(0, passing.returncode, passing.stderr)
            self.assertIn("PASS", passing.stdout)


if __name__ == "__main__":
    unittest.main()
