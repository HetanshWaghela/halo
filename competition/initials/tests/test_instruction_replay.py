import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from competition.initials.data.instruction_replay import (
    LETTER_ROWS,
    PLAIN_ROWS,
    build_prompt_file,
    contamination_report,
    plain_prompt_rows,
)
from competition.initials.data.rule_family_split import split_general_check
from competition.initials.evaluation.jsonl import read_jsonl
from competition.initials.evaluation.rule_verifiers import HELDOUT_TYPE_FAMILY, TRAIN_TYPE_FAMILY

ROOT = Path(__file__).resolve().parents[1]
GENERAL_CHECK = ROOT / "data" / "general_prompts.jsonl"


class InstructionReplayGeneratorTest(unittest.TestCase):
    def build_small(self, directory: Path, rows: int = 20):
        return build_prompt_file(GENERAL_CHECK, directory, seed=42, rule_rows=rows)

    def test_family_split_is_frozen_and_covers_every_instruction_item(self):
        document = split_general_check(GENERAL_CHECK)
        self.assertEqual(298, document["counts"]["instruction_rows"])
        self.assertEqual(218, document["counts"]["train_touching"])
        self.assertEqual(80, document["counts"]["heldout_only"])
        self.assertEqual(0, document["counts"]["unknown"])
        self.assertEqual(298, len(document["items"]["train_touching"]) + len(document["items"]["heldout_only"]))
        self.assertEqual(
            {
                "blank_paragraphs",
                "markdown_bullets",
                "highlights",
                "lowercase",
                "capitals",
                "word_count",
                "quotation",
                "banned_words",
                "required_words",
            },
            set(document["train_families"]),
        )
        self.assertEqual(
            {"letter_frequency", "keyword_frequency", "capital_word_count", "end_phrase", "no_commas", "sections"},
            set(document["heldout_families"]),
        )

    def test_generation_is_deterministic(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            self.build_small(Path(first))
            self.build_small(Path(second))
            for name in ("instruction-replay-prompts.jsonl", "overlap-report.json", "prompt-sample-30.jsonl"):
                self.assertEqual((Path(first) / name).read_bytes(), (Path(second) / name).read_bytes(), name)
            first_manifest = json.loads((Path(first) / "instruction-replay-prompts.manifest.json").read_text())
            second_manifest = json.loads((Path(second) / "instruction-replay-prompts.manifest.json").read_text())
            self.assertEqual(first_manifest["seed"], second_manifest["seed"])
            self.assertEqual(first_manifest["counts"], second_manifest["counts"])
            self.assertEqual(first_manifest["decontamination"]["sha256"], second_manifest["decontamination"]["sha256"])

    def test_generated_rows_use_only_train_families_and_include_plain_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = self.build_small(Path(directory), rows=30)
            rows = read_jsonl(Path(directory) / "instruction-replay-prompts.jsonl")
            self.assertEqual(30 + PLAIN_ROWS, len(rows))
            rule_rows = [row for row in rows if row["meta"]["prompt_kind"] == "rule"]
            self.assertEqual(30, len(rule_rows))
            self.assertTrue(rule_rows)
            for row in rule_rows:
                self.assertIn("checks", row)
                self.assertGreaterEqual(len(row["checks"]), 1)
                self.assertLessEqual(len(row["checks"]), 2)
                for check in row["checks"]:
                    self.assertIn(check["type"], TRAIN_TYPE_FAMILY)
                    self.assertNotIn(check["type"], HELDOUT_TYPE_FAMILY)
                    if check["type"] == "length_constraints:number_paragraphs":
                        self.assertEqual("blank_line", check.get("separator"))
            kinds = Counter(row["meta"]["prompt_kind"] for row in rows)
            self.assertEqual(PLAIN_ROWS, kinds["letter-list"] + kinds["acronym"] + kinds["spelling"])
            self.assertEqual(LETTER_ROWS, kinds["letter-list"])
            self.assertEqual(len(rows), len({row["messages"][0]["content"] for row in rows}))
            self.assertEqual(rows, read_jsonl(Path(manifest["outputs"]["prompts"]["path"])))

    def test_decontamination_report_is_strict_on_the_full_build_input(self):
        rows = plain_prompt_rows(42)
        general_rows = read_jsonl(GENERAL_CHECK)
        report = contamination_report(rows, general_rows)
        self.assertEqual(0, report["counts"]["exact_prompt_matches"])
        self.assertEqual(0, report["counts"]["rows_at_or_over_jaccard_limit"])
        self.assertLess(report["max_jaccard"], 0.5)

    def test_overlap_report_written_for_rule_rows_has_no_violations(self):
        with tempfile.TemporaryDirectory() as directory:
            self.build_small(Path(directory), rows=10)
            report = json.loads((Path(directory) / "overlap-report.json").read_text(encoding="utf-8"))
            self.assertEqual(0, report["counts"]["exact_prompt_matches"])
            self.assertEqual(0, report["counts"]["rows_at_or_over_jaccard_limit"])
            self.assertLess(report["max_jaccard"], 0.5)
            self.assertEqual(10 + PLAIN_ROWS, report["counts"]["generated_rows"])
            sample = read_jsonl(Path(directory) / "prompt-sample-30.jsonl")
            self.assertEqual(30, len(sample))


if __name__ == "__main__":
    unittest.main()
