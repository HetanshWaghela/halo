import unittest

from competition.initials.data.distill_prompts import (
    NUMERIC_INSTRUCTION,
    OverlapCheck,
    oasst2_prompt_row,
    prompt_texts,
    select_gsm8k_rows,
)


class DistillPromptsTest(unittest.TestCase):
    def test_overlap_check_matches_exact_and_near_prompts(self):
        check = OverlapCheck(
            ["How many red apples are in the basket?", "one two three four five six seven eight nine"]
        )
        self.assertEqual(check.one("How many red apples are in the basket!"), "exact")
        self.assertEqual(check.one("one two three four five six seven eight ten"), "near")
        self.assertIsNone(check.one("What is the capital of France?"))

    def test_prompt_texts_cover_every_user_turn_and_the_joined_context(self):
        messages = [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Second question"},
        ]
        self.assertEqual(
            prompt_texts(messages),
            ["First question", "Second question", "First question\nSecond question"],
        )

    def test_oasst2_prompt_row_removes_the_replaced_reply(self):
        row = {
            "id": "oasst2-en-000001",
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "follow up"},
                {"role": "assistant", "content": "replaced"},
            ],
            "meta": {"license": "Apache-2.0", "group": "g", "dialogue_id": "d", "tier": 2},
        }
        prompt = oasst2_prompt_row(row)
        self.assertEqual([message["role"] for message in prompt["messages"]], ["user", "assistant", "user"])
        self.assertNotIn("replaced", [message["content"] for message in prompt["messages"]])
        self.assertEqual(prompt["source"], "oasst2")
        self.assertEqual(prompt["meta"]["tier"], 2)

    def test_gsm8k_selection_is_deterministic_disjoint_and_formatted(self):
        rows = [(index, {"question": f"Question {index} about apples oranges and trains?"}) for index in range(12)]
        check = OverlapCheck(["nothing overlaps here"])
        first, stats = select_gsm8k_rows(rows, check, 42, 2)
        second, _ = select_gsm8k_rows(rows, check, 42, 2)
        self.assertEqual(first, second)
        self.assertEqual(stats["selected"], 4)
        numeric = [row for row in first if row["source"] == "gsm8k-numeric"]
        free = [row for row in first if row["source"] == "gsm8k-free"]
        self.assertEqual(len(numeric), 2)
        self.assertEqual(len(free), 2)
        self.assertEqual(len({row["meta"]["group"] for row in first}), 4)
        self.assertTrue(all(row["messages"][0]["content"].endswith(NUMERIC_INSTRUCTION) for row in numeric))
        self.assertFalse(any(NUMERIC_INSTRUCTION in row["messages"][0]["content"] for row in free))

    def test_gsm8k_selection_excludes_eval_prompts(self):
        rows = [(0, {"question": "How many red apples are in the basket?"})] + [
            (index, {"question": f"Completely different question number {index}?"}) for index in range(1, 8)
        ]
        check = OverlapCheck(["How many red apples are in the basket?"])
        selected, stats = select_gsm8k_rows(rows, check, 42, 2)
        self.assertEqual(stats["heldout_exact_dropped"], 1)
        self.assertNotIn("red apples", str(selected))


if __name__ == "__main__":
    unittest.main()
