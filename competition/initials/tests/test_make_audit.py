import json
import tempfile
import unittest
from pathlib import Path

from competition.initials.scripts.make_audit import flag_reasons, make_audit, recipe_data_files


def row(row_id, target, letters="o", noise="clean"):
    return {
        "id": row_id,
        "messages": [
            {"role": "user", "content": "Conversation so far: (none)\n\nLetters: " + letters},
            {"role": "assistant", "content": target},
        ],
        "meta": {"source": "test", "noise": noise, "letters": letters, "clean_letters": letters},
    }


class MakeAuditTest(unittest.TestCase):
    def test_flag_reasons(self):
        self.assertIn("very short target", flag_reasons(row("x", "Yes.")))
        self.assertIn("multiple sentences", flag_reasons(row("x", "One. Two.")))
        self.assertIn("numbers or addresses that look private", flag_reasons(row("x", "Call 555-123-4567.")))
        noisy = row("x", "one two three four five", letters="o t", noise="skipped")
        noisy["meta"]["clean_letters"] = "o t t f f"
        self.assertIn("noise removed more than 40% of letter tokens", flag_reasons(noisy))

    def test_make_audit_writes_100_and_up_to_40(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.jsonl"
            general = root / "general.jsonl"
            rows = [row(f"r{i:03d}", "Okay.") for i in range(150)]
            train.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")
            general.write_text("", encoding="utf-8")
            counts = make_audit([train, general], root / "audit.md", 42)
            self.assertEqual(counts, {"sample_rows": 100, "flagged_rows": 40, "total_rows": 140})
            text = (root / "audit.md").read_text(encoding="utf-8")
            self.assertIn("Target: **Okay.**", text)
            self.assertIn("Flagged because:", text)

    def test_recipe_data_files_reads_exact_dataset_list(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "train.jsonl"
            second = root / "general-sd.jsonl"
            first.write_text("", encoding="utf-8")
            second.write_text("", encoding="utf-8")
            recipe = root / "recipe.yaml"
            recipe.write_text("dataset:\n- /elsewhere/train.jsonl\n- /elsewhere/general-sd.jsonl\n", encoding="utf-8")
            self.assertEqual(recipe_data_files(recipe, root), [first, second])

    def test_audit_sample_uses_random_seed_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.jsonl"
            rows = [row(f"r{i:03d}", "Okay then.") for i in range(120)]
            train.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")
            counts = make_audit([train], root / "audit.md", 7)
            self.assertEqual(counts["sample_rows"], 100)
            text = (root / "audit.md").read_text(encoding="utf-8")
            self.assertIn("fixed seed 7", text)
            self.assertIn("- `train.jsonl`", text)


if __name__ == "__main__":
    unittest.main()
