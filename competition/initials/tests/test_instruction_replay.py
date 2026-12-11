import unittest
from unittest.mock import patch

from competition.initials.data.distill_prompts import OverlapCheck
from competition.initials.data.general import normalized_key
from competition.initials.data.instruction_replay import (
    acronym_texts,
    longform_check,
    prompt_kind,
    select_targeted,
    synthetic_letter_items,
    target_row,
    target_rows,
)
from competition.initials.evaluation.constraints import check_constraint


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


if __name__ == "__main__":
    unittest.main()
