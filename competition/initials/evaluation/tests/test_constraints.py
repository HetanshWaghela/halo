import json
import unittest
from collections import Counter
from pathlib import Path

from evaluation.constraints import constraint_results, constraints_pass

PROMPTS_PATH = Path(__file__).resolve().parents[2] / "data" / "general_prompts.jsonl"
DUPLICATE_IDS = {
    "general-instruction-014",
    "general-instruction-060",
    "general-instruction-077",
    "general-instruction-086",
    "general-instruction-123",
    "general-instruction-126",
    "general-instruction-151",
    "general-instruction-156",
    "general-instruction-179",
    "general-instruction-189",
    "general-instruction-269",
}


def prompt_rows() -> dict[str, dict]:
    rows = {}
    with PROMPTS_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rows[row["id"]] = row
    return rows


class ConstraintsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = prompt_rows()

    def test_real_duplicate_constraint_prompts_keep_one_result_per_index(self) -> None:
        self.assertEqual(11, len(DUPLICATE_IDS))
        actual = {
            row_id
            for row_id, row in self.rows.items()
            if any(count > 1 for count in Counter(str(check["type"]) for check in row.get("checks") or []).values())
        }
        self.assertEqual(DUPLICATE_IDS, actual)
        for row_id in sorted(DUPLICATE_IDS):
            row = self.rows[row_id]
            with self.subTest(row_id=row_id):
                results = constraint_results("", row["checks"])
                self.assertEqual(len(row["checks"]), len(results))
                self.assertEqual(len(row["checks"]), len(set(results)))
                type_counts = Counter(str(check["type"]) for check in row["checks"])
                for index, check in enumerate(row["checks"]):
                    kind = str(check["type"])
                    key = f"{index}:{kind}" if type_counts[kind] > 1 else kind
                    self.assertIn(key, results)

    def test_capital_word_bounds_are_both_enforced(self) -> None:
        row = self.rows["general-instruction-014"]
        output = "ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN."
        results = constraint_results(output, row["checks"])
        self.assertEqual(
            {
                "0:change_case:capital_word_frequency": False,
                "1:change_case:capital_word_frequency": True,
            },
            results,
        )
        self.assertFalse(constraints_pass(output, row["checks"]))

    def test_word_count_bounds_are_both_enforced(self) -> None:
        row = self.rows["general-instruction-123"]
        output = " ".join(["word"] * 90)
        results = constraint_results(output, row["checks"])
        self.assertEqual(
            {
                "0:length_constraints:number_words": False,
                "1:length_constraints:number_words": True,
            },
            results,
        )
        self.assertFalse(constraints_pass(output, row["checks"]))

    def test_keyword_frequency_bounds_are_both_enforced(self) -> None:
        row = self.rows["general-instruction-077"]
        output = " ".join(["unfortunately"] * 6)
        results = constraint_results(output, row["checks"])
        self.assertEqual(3, len(results))
        self.assertTrue(results["1:keywords:frequency"])
        self.assertFalse(results["2:keywords:frequency"])
        self.assertFalse(constraints_pass(output, row["checks"]))


if __name__ == "__main__":
    unittest.main()
