import unittest

from competition.initials.data.general import (
    chain_for,
    conversation_candidates,
    near_duplicate,
    normalized_key,
    quality_ok,
    select_general_rows,
    token_set,
    toxic,
)


class ShortRenderer:
    def count(self, messages):
        return sum(len(message["content"]) for message in messages)


def message(
    message_id,
    parent_id,
    role,
    text,
    lang="en",
    rank=None,
    tree="tree-1",
    deleted=False,
    synthetic=False,
    toxicity=0.0,
):
    return {
        "message_id": message_id,
        "parent_id": parent_id,
        "message_tree_id": tree,
        "role": role,
        "text": text,
        "lang": lang,
        "rank": rank,
        "deleted": deleted,
        "synthetic": synthetic,
        "review_result": True,
        "source_split": "train",
        "detoxify": {"toxicity": toxicity},
    }


class GeneralRowsTest(unittest.TestCase):
    def test_quality_and_toxicity_filters(self):
        row = message("a", None, "assistant", "answer")
        self.assertTrue(quality_ok(row))
        self.assertFalse(toxic(row))
        self.assertTrue(toxic(message("b", None, "assistant", "answer", toxicity=0.5)))
        self.assertFalse(quality_ok(message("c", None, "assistant", "answer", synthetic=True)))

    def test_conversation_candidates_include_rank_zero_second_turn(self):
        rows = [
            message("p1", None, "prompter", "Question one."),
            message("a1", "p1", "assistant", "First answer.", rank=0),
            message("p2", "a1", "prompter", "Follow up."),
            message("a2", "p2", "assistant", "Second answer.", rank=0),
        ]
        candidates, stats = conversation_candidates(rows, ShortRenderer())
        self.assertEqual([row["tier"] for row in candidates], [1, 2])
        self.assertEqual(candidates[1]["messages"][0]["content"], "Question one.")
        self.assertEqual(stats["candidates_after_source_filters"], 2)

    def test_chain_rejects_repeated_roles(self):
        rows = [message("p1", None, "prompter", "Question."), message("a1", "p1", "assistant", "Answer.", rank=0)]
        chain = chain_for(rows[1], {row["message_id"]: row for row in rows})
        self.assertEqual([row["message_id"] for row in chain], ["p1", "a1"])

    def test_disjointness_duplicate_filtering_and_tier_order(self):
        candidates = [
            {
                "message_id": "late",
                "tier": 3,
                "tree_id": "t9",
                "source_split": "train",
                "prompt": "Fresh",
                "reply": "Answer.",
            },
            {
                "message_id": "a1",
                "tier": 1,
                "tree_id": "t1",
                "source_split": "train",
                "prompt": "What is gravity?",
                "reply": "A force.",
            },
            {
                "message_id": "a2",
                "tier": 1,
                "tree_id": "t2",
                "source_split": "train",
                "prompt": "What is gravity?",
                "reply": "A force.",
            },
            {
                "message_id": "a3",
                "tier": 1,
                "tree_id": "t3",
                "source_split": "train",
                "prompt": "Held out exact",
                "reply": "Answer.",
            },
            {
                "message_id": "a4",
                "tier": 1,
                "tree_id": "t4",
                "source_split": "train",
                "prompt": "one two three four five",
                "reply": "Answer.",
            },
            {
                "message_id": "a5",
                "tier": 1,
                "tree_id": "t5",
                "source_split": "train",
                "prompt": "Fresh question",
                "reply": "Answer.",
            },
        ]
        selected, stats = select_general_rows(candidates, ["held out exact!", "one two three four"], {"t5"}, 10, 42)
        self.assertEqual([row["message_id"] for row in selected], ["a1", "late"])
        self.assertEqual(stats["duplicate_pairs_dropped"], 1)
        self.assertEqual(stats["heldout_exact_dropped"], 1)
        self.assertEqual(stats["heldout_near_dropped"], 1)
        self.assertEqual(stats["spanish_tree_dropped"], 1)

    def test_near_duplicate_threshold(self):
        self.assertEqual(normalized_key("Hello, WORLD!"), "hello world")
        self.assertTrue(near_duplicate(token_set("one two three four"), token_set("one two three four five")))
        self.assertFalse(near_duplicate(token_set("one two"), token_set("three four five six")))


if __name__ == "__main__":
    unittest.main()
