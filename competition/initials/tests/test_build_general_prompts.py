import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from competition.initials.data.build_general_prompts import (
    EXCLUDED_SOURCE_ITEMS,
    acceptable,
    ifeval_checks,
    read_ifeval,
)

LEGACY_PROMPT_SHA256 = "5144494ace79e7ea3c1f4632d376a1b4ca79a081ec685531c268c02ac84113fe"
CATEGORY_SHA256 = {
    "arithmetic": "7ca4c64548d350dfd59b1dd3a4350486d9aa21eeb988aa5cb801bad8e03d1135",
    "knowledge": "083f397eb905a10b235ae38f132599ce85d97230d7bf9a848c2c04bb8c179feb",
    "tool": "c4bec08cd68cf6f65b280023de97ad17e5de1cb40a1365835149d72bb81e21d6",
}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def category_payload(rows, category):
    return "".join(canonical(row) + "\n" for row in rows if row["category"] == category)


class BuildGeneralPromptsTest(unittest.TestCase):
    def test_source_exclusions_are_frozen_item_ids(self):
        self.assertEqual(
            (
                "gsm8k-test-268",
                "gsm8k-test-783",
                "gsm8k-test-837",
                "gsm8k-test-1306",
                "ifeval-3281",
            ),
            EXCLUDED_SOURCE_ITEMS,
        )
        self.assertFalse(acceptable("A short but usable prompt.", "gsm8k-test-837"))
        self.assertTrue(acceptable("A short but usable prompt.", "gsm8k-test-0"))

    def test_legacy_instruction_ids_and_prompt_text_are_still_present(self):
        path = Path(__file__).parents[1] / "data" / "general_prompts.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        instruction = [row for row in rows if row["category"] == "instruction"]
        self.assertEqual(len(instruction), 298)
        legacy = instruction[:100]
        self.assertEqual([row["id"] for row in legacy], [f"general-instruction-{index:03d}" for index in range(100)])
        prompt_rows = [{"id": row["id"], "prompt": row["prompt"]} for row in legacy]
        self.assertEqual(hashlib.sha256(canonical(prompt_rows).encode()).hexdigest(), LEGACY_PROMPT_SHA256)

    def test_other_categories_are_byte_identical(self):
        path = Path(__file__).parents[1] / "data" / "general_prompts.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        for category, expected in CATEGORY_SHA256.items():
            with self.subTest(category=category):
                payload = category_payload(rows, category)
                self.assertEqual(hashlib.sha256(payload.encode()).hexdigest(), expected)

    def test_quotation_constraint_is_accepted(self):
        self.assertEqual(ifeval_checks(["startend:quotation"], [{}]), [{"type": "startend:quotation"}])

    def test_read_ifeval_keeps_legacy_rows_in_the_first_hundred(self):
        rows = []
        for index in range(105):
            rows.append(
                {
                    "key": str(index),
                    "prompt": f"Write a short plain answer about topic {index}. Do not use commas.",
                    "instruction_id_list": ["punctuation:no_comma"],
                    "kwargs": [{}],
                }
            )
        rows.append(
            {
                "key": "quoted",
                "prompt": "Write a short plain answer and put it in quotes.",
                "instruction_id_list": ["startend:quotation"],
                "kwargs": [{}],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ifeval.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            selected = read_ifeval(path, 42, rows_wanted=101)
        self.assertEqual(len(selected), 101)
        quotation_positions = [
            index
            for index, row in enumerate(selected)
            if any(check["type"] == "startend:quotation" for check in row["checks"])
        ]
        self.assertEqual(len(quotation_positions), 1)
        self.assertGreaterEqual(quotation_positions[0], 100)


if __name__ == "__main__":
    unittest.main()
