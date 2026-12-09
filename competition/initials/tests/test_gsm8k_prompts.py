import tempfile
import unittest
from pathlib import Path

from competition.initials.data.distill_prompts import NUMERIC_INSTRUCTION, OverlapCheck
from competition.initials.data.general import normalized_key
from competition.initials.data.gsm8k_prompts import (
    check_values,
    distill_gsm8k_groups,
    eval_overlap,
    prompt_rows,
    select_questions,
)
from competition.initials.evaluation.jsonl import write_jsonl


class Gsm8kPromptsTest(unittest.TestCase):
    def test_selection_is_deterministic_and_excludes_used_and_eval_questions(self):
        rows = [
            (0, {"question": "Used train question?", "answer": "work #### 5"}),
            (1, {"question": "Held out question?", "answer": "work #### 6"}),
            (2, {"question": "one two three four", "answer": "work #### 7"}),
            (3, {"question": "Fresh train question?", "answer": "work #### 8"}),
        ]
        used = {"gsm8k-train-00000"}
        eval_texts = {normalized_key("Held out question?")}
        overlap = OverlapCheck(["Held out question?", "one two three four five"])
        first, stats = select_questions(rows, used, overlap, eval_texts, 42)
        second, _ = select_questions(rows, used, overlap, eval_texts, 42)
        self.assertEqual(first, second)
        self.assertEqual([row["index"] for row in first], [3])
        self.assertEqual(first[0]["answer"], "8")
        self.assertEqual(stats["distill_group_dropped"], 1)
        self.assertEqual(stats["eval_text_dropped"], 1)
        self.assertEqual(stats["heldout_near_dropped"], 1)
        self.assertEqual(stats["questions_selected"], 1)

    def test_prompt_rows_write_both_variants_with_the_exact_numeric_instruction(self):
        questions = [
            {
                "index": 7,
                "group": "gsm8k-train-00007",
                "source_item": "gsm8k-train-7",
                "question": "What is 20 plus 22?",
                "answer": "42",
            }
        ]
        rows = prompt_rows(questions)
        self.assertEqual(len(rows), 2)
        numeric, free = rows
        self.assertEqual(numeric["id"], "gsm8k-verified-numeric-000001")
        self.assertEqual(free["id"], "gsm8k-verified-free-000001")
        self.assertTrue(numeric["messages"][0]["content"].endswith("\n\n" + NUMERIC_INSTRUCTION))
        self.assertNotIn(NUMERIC_INSTRUCTION, free["messages"][0]["content"])
        self.assertEqual(numeric["scoring"], "numeric")
        self.assertEqual(free["scoring"], "last_numeric")
        self.assertEqual(numeric["meta"]["group"], free["meta"]["group"])
        self.assertEqual(numeric["meta"]["source_item"], free["meta"]["source_item"])

    def test_eval_overlap_checks_ids_and_text(self):
        questions = [
            {
                "index": 7,
                "group": "gsm8k-train-00007",
                "source_item": "gsm8k-train-7",
                "question": "What is 20 plus 22?",
                "answer": "42",
            }
        ]
        rows = prompt_rows(questions)
        check_rows = [
            {
                "prompt": "What is 20 plus 22?\n\n" + NUMERIC_INSTRUCTION,
                "meta": {"source_item": "gsm8k-test-7"},
            }
        ]
        self.assertEqual(eval_overlap(rows, check_rows), {"id_overlap": 0, "text_overlap": 1})
        check_rows[0]["meta"]["source_item"] = "gsm8k-train-7"
        self.assertEqual(eval_overlap(rows, check_rows), {"id_overlap": 1, "text_overlap": 1})
        check_rows[0]["prompt"] = "A different question?"
        check_rows[0]["meta"]["source_item"] = "gsm8k-test-8"
        self.assertEqual(eval_overlap(rows, check_rows), {"id_overlap": 0, "text_overlap": 0})

    def test_distill_group_extraction_reads_only_gsm8k_rows(self):
        rows = [
            {"id": "a", "source": "oasst2", "meta": {"group": "other"}},
            {"id": "b", "source": "gsm8k-numeric", "meta": {"group": "gsm8k-train-00001"}},
            {"id": "c", "source": "gsm8k-free", "meta": {"group": "gsm8k-train-00002"}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "distill-prompts.jsonl"
            write_jsonl(path, rows)
            groups, counts = distill_gsm8k_groups(path)
        self.assertEqual(groups, {"gsm8k-train-00001", "gsm8k-train-00002"})
        self.assertEqual(counts["gsm8k-numeric"], 1)
        self.assertEqual(counts["gsm8k-free"], 1)

    def test_check_values_strip_the_numeric_instruction(self):
        ids, texts = check_values(
            [
                {
                    "prompt": "What is 20 plus 22?\n\n" + NUMERIC_INSTRUCTION,
                    "meta": {"source_item": "gsm8k-test-7"},
                }
            ]
        )
        self.assertEqual(ids, {"gsm8k-test-7"})
        self.assertEqual(texts, {normalized_key("What is 20 plus 22?")})


if __name__ == "__main__":
    unittest.main()
