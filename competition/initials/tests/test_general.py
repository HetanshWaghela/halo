import unittest

from competition.initials.data.general import (
    english_single_turn_candidates,
    near_duplicate,
    normalized_key,
    select_general_rows,
    token_set,
)


def message(message_id, parent_id, role, text, lang="en", rank=None, tree="tree-1", deleted=False, synthetic=False):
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
    }


class GeneralRowsTest(unittest.TestCase):
    def test_english_single_turn_candidates(self):
        rows = [
            message("p1", None, "prompter", "Explain photosynthesis."),
            message("a1", "p1", "assistant", "Photosynthesis turns light into stored chemical energy.", rank=0),
            message("p2", None, "prompter", "Write a long answer."),
            message("a2", "p2", "assistant", "word " * 301, rank=0),
            message("p3", None, "prompter", "Lower ranked."),
            message("a3", "p3", "assistant", "Not rank zero.", rank=1),
        ]
        candidates = english_single_turn_candidates(rows)
        self.assertEqual([row["message_id"] for row in candidates], ["a1"])
        self.assertEqual(candidates[0]["prompt"], "Explain photosynthesis.")

    def test_disjointness_and_duplicate_filtering(self):
        candidates = [
            {
                "message_id": "a1",
                "tree_id": "t1",
                "source_split": "train",
                "prompt": "What is gravity?",
                "reply": "A force.",
            },
            {
                "message_id": "a2",
                "tree_id": "t2",
                "source_split": "train",
                "prompt": "What is gravity?",
                "reply": "A force.",
            },
            {
                "message_id": "a3",
                "tree_id": "t3",
                "source_split": "train",
                "prompt": "Held out exact",
                "reply": "Answer.",
            },
            {
                "message_id": "a4",
                "tree_id": "t4",
                "source_split": "train",
                "prompt": "one two three four five",
                "reply": "Answer.",
            },
            {
                "message_id": "a5",
                "tree_id": "t5",
                "source_split": "train",
                "prompt": "Fresh question",
                "reply": "Answer.",
            },
        ]
        selected, stats = select_general_rows(
            candidates,
            ["held out exact!", "one two three four"],
            {"t5"},
            10,
            42,
        )
        self.assertEqual([row["message_id"] for row in selected], ["a1"])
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
