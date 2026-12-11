import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from competition.initials.data.distill_prompts import OverlapCheck
from competition.initials.data.general import normalized_key
from competition.initials.data.instruction_replay import (
    LETTER_ROWS,
    PLAIN_ROWS,
    acronym_texts,
    build_prompt_file,
    contamination_report,
    longform_check,
    plain_prompt_rows,
    prompt_kind,
    select_targeted,
    synthetic_letter_items,
    target_row,
    target_rows,
)
from competition.initials.data.rule_family_split import split_general_check
from competition.initials.evaluation.constraints import check_constraint
from competition.initials.evaluation.jsonl import read_jsonl
from competition.initials.evaluation.rule_verifiers import HELDOUT_TYPE_FAMILY, TRAIN_TYPE_FAMILY

def item(message_id, text):
    return {
        "tree_id": "tree-" + message_id,
        "message_id": message_id,
        "source_split": "train",
        "rank": 0,
        "is_root": True,
        "prompt": text,
        "dedupe_text": text,
        "prompt_kind": prompt_kind(text),
    }


class InstructionReplayTest(unittest.TestCase):
    def test_letter_list_and_acronym_detection(self):
        self.assertEqual("letter-list", prompt_kind("I drew A P N W Q V E. What can I spell?"))
        self.assertEqual("acronym", prompt_kind("Signed J. R. R. Tolkien"))
        self.assertEqual("acronym", prompt_kind("How do I set up a VPN?"))
        self.assertIsNone(prompt_kind("How do I write a cover letter?"))
        self.assertIsNone(prompt_kind("Version 2.0 is ready."))

    def test_acronym_row_stays_unmodified_and_unverified(self):
        source = item("m1", "How do I set up a VPN for work?")
        row = target_row(1, "acronym", source, 42)
        self.assertEqual("ip-acronym-000001", row["id"])
        self.assertEqual("How do I set up a VPN for work?", row["messages"][0]["content"])
        self.assertNotIn("checks", row)
        self.assertEqual("acronym", row["meta"]["prompt_kind"])
        self.assertEqual(["How do I set up a VPN for work?"], acronym_texts(source))

    def test_longform_row_has_a_verifiable_word_minimum(self):
        source = item("m2", "Explain how a bicycle works.")
        row = target_row(1, "longform", source, 42)
        check = row["checks"][0]
        self.assertEqual("length_constraints:number_words", check["type"])
        self.assertEqual("at least", check["relation"])
        self.assertGreaterEqual(check["num_words"], 200)
        self.assertIn(str(check["num_words"]), row["messages"][0]["content"])
        answer = " ".join(["word"] * int(check["num_words"]))
        self.assertTrue(check_constraint(answer, check))
        self.assertEqual(check["type"], longform_check(42, "longform:m2")["type"])

    def test_target_rows_keep_kinds_and_ids_unique(self):
        rows = target_rows(
            [item("m3", "Write a guide to planting herbs.")],
            [item("m4", "I drew A P N W Q V E. What can I spell?")],
            [item("m5", "Explain how a bicycle works.")],
            42,
        )
        self.assertEqual(3, len(rows))
        self.assertEqual(3, len({row["id"] for row in rows}))
        self.assertEqual(
            {"constraint", "letter-list", "longform"},
            {row["meta"]["prompt_kind"] for row in rows},
        )
        self.assertEqual(1, sum("checks" not in row for row in rows))

    def test_synthetic_letter_items_are_normal_word_game_prompts(self):
        items = synthetic_letter_items(3, 42, OverlapCheck([]))
        self.assertEqual(3, len(items))
        self.assertEqual(3, len({item["prompt"] for item in items}))
        for item in items:
            self.assertEqual("letter-list", item["prompt_kind"])
            self.assertNotIn("Letters:", item["prompt"])
            self.assertRegex(item["prompt"], r"(?:[A-Z] )+[A-Z]")

    def test_select_targeted_rejects_heldout_and_does_not_reuse_texts(self):
        pool = [
            item("m10", "How do I set up a VPN for work?"),
            item("m11", "I drew A P N W Q V E. What can I spell?"),
            item("m12", "Explain how a bicycle works."),
            item("m13", "Write a guide to planting herbs."),
            item("m14", "Describe the water cycle."),
        ]
        overlap = OverlapCheck(["How do I set up a VPN for work?"])
        with patch("competition.initials.data.instruction_replay.SYNTHETIC_LETTER_ROWS", 0):
            constraints, acronyms, longform, stats = select_targeted(
                pool,
                overlap,
                set(),
                set(),
                42,
                constraint_wanted=1,
                acronym_wanted=2,
                longform_wanted=1,
            )
        self.assertEqual(1, len(constraints))
        self.assertEqual(2, len(acronyms))
        self.assertEqual(1, len(longform))
        selected = {normalized_key(str(row["dedupe_text"])) for row in [*constraints, *acronyms, *longform]}
        self.assertEqual(4, len(selected))
        self.assertNotIn(normalized_key("How do I set up a VPN for work?"), selected)
        self.assertIn("m11", {row["message_id"] for row in acronyms})
        self.assertTrue(any(row["message_id"].startswith("synthetic-acronym-") for row in acronyms))
        self.assertGreater(stats["acronym_candidates"], 0)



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
