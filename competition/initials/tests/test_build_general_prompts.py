import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from competition.initials.data.build_general_prompts import (
    EXCLUDED_SOURCE_ITEMS,
    acceptable,
    ifeval_checks,
    read_ifeval,
)
from competition.initials.data.gsm8k_prompts import eval_overlap

LEGACY_PROMPT_SHA256 = "5144494ace79e7ea3c1f4632d376a1b4ca79a081ec685531c268c02ac84113fe"
LEGACY_CATEGORY_SHA256 = {
    "arithmetic": "7ca4c64548d350dfd59b1dd3a4350486d9aa21eeb988aa5cb801bad8e03d1135",
    "knowledge": "083f397eb905a10b235ae38f132599ce85d97230d7bf9a848c2c04bb8c179feb",
}
FIXED_CATEGORY_SHA256 = {
    "instruction": "b6dc4a76cf02953a14c4ad770750de6a4554b54a84a112f64b44e38b0fbe10de",
    "tool": "c4bec08cd68cf6f65b280023de97ad17e5de1cb40a1365835149d72bb81e21d6",
}
EXPECTED_COUNTS = {"arithmetic": 600, "knowledge": 400, "instruction": 298, "tool": 130}
LEGACY_COUNTS = {"arithmetic": 150, "knowledge": 100}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def category_payload(rows, category):
    return "".join(canonical(row) + "\n" for row in rows if row["category"] == category)


def general_rows():
    path = Path(__file__).parents[1] / "data" / "general_prompts.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def category_rows(rows, category):
    return [row for row in rows if row["category"] == category]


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

    def test_counts_ids_variants_and_exclusions(self):
        rows = general_rows()
        counts = Counter(row["category"] for row in rows)
        self.assertEqual(counts, EXPECTED_COUNTS)
        for category, count in EXPECTED_COUNTS.items():
            with self.subTest(category=category):
                expected_ids = [f"general-{category}-{index:03d}" for index in range(count)]
                self.assertEqual([row["id"] for row in category_rows(rows, category)], expected_ids)
        arithmetic = category_rows(rows, "arithmetic")
        variants = Counter(row["meta"]["variant"] for row in arithmetic)
        self.assertEqual(variants, {"numeric-only": 400, "free-response": 200})
        numeric = [row for row in arithmetic if row["meta"]["variant"] == "numeric-only"]
        free = [row for row in arithmetic if row["meta"]["variant"] == "free-response"]
        instruction = "\n\nAnswer with only the final number."
        self.assertTrue(all(row["prompt"].endswith(instruction) for row in numeric))
        self.assertTrue(all(instruction not in row["prompt"] for row in free))
        self.assertTrue(all(row["meta"]["source_item"].startswith("gsm8k-test-") for row in arithmetic))
        knowledge = category_rows(rows, "knowledge")
        self.assertTrue(all(row["meta"]["source_item"].startswith("qasc-validation-") for row in knowledge))
        excluded = {row["meta"]["source_item"] for row in rows} & set(EXCLUDED_SOURCE_ITEMS)
        self.assertEqual(excluded, set())

    def test_legacy_arithmetic_and_knowledge_rows_are_unchanged(self):
        rows = general_rows()
        for category, count in LEGACY_COUNTS.items():
            with self.subTest(category=category):
                legacy = category_rows(rows, category)[:count]
                payload = "".join(canonical(row) + "\n" for row in legacy)
                self.assertEqual(hashlib.sha256(payload.encode()).hexdigest(), LEGACY_CATEGORY_SHA256[category])

    def test_instruction_and_tool_rows_are_unchanged(self):
        rows = general_rows()
        for category, expected in FIXED_CATEGORY_SHA256.items():
            with self.subTest(category=category):
                payload = category_payload(rows, category)
                self.assertEqual(hashlib.sha256(payload.encode()).hexdigest(), expected)

    def test_legacy_instruction_ids_and_prompt_text_are_still_present(self):
        instruction = category_rows(general_rows(), "instruction")
        legacy = instruction[:100]
        self.assertEqual([row["id"] for row in legacy], [f"general-instruction-{index:03d}" for index in range(100)])
        prompt_rows = [{"id": row["id"], "prompt": row["prompt"]} for row in legacy]
        self.assertEqual(hashlib.sha256(canonical(prompt_rows).encode()).hexdigest(), LEGACY_PROMPT_SHA256)

    def test_arithmetic_overlap_check_detects_new_row_text_and_ids(self):
        arithmetic = category_rows(general_rows(), "arithmetic")
        probe = next(row for row in arithmetic if row["id"] == "general-arithmetic-150")
        pool_row = {
            "messages": [{"role": "user", "content": probe["prompt"]}],
            "meta": {"source_item": "gsm8k-train-0"},
        }
        self.assertEqual(eval_overlap([pool_row], [probe]), {"id_overlap": 0, "text_overlap": 1})
        pool_row["meta"]["source_item"] = probe["meta"]["source_item"]
        self.assertEqual(eval_overlap([pool_row], [probe]), {"id_overlap": 1, "text_overlap": 1})
        pool_row["messages"][0]["content"] = "A different question?"
        pool_row["meta"]["source_item"] = "gsm8k-train-0"
        self.assertEqual(eval_overlap([pool_row], [probe]), {"id_overlap": 0, "text_overlap": 0})

    def test_qasc_is_not_in_training_pool_builders(self):
        root = Path(__file__).parents[1]
        names = (
            "data/build.py",
            "data/distill_prompts.py",
            "data/gsm8k_prompts.py",
            "data/constraint_prompts.py",
            "scripts/self_distill.py",
        )
        for name in names:
            with self.subTest(name=name):
                self.assertNotIn("qasc", (root / name).read_text(encoding="utf-8").casefold())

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
