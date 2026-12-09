import unittest

from competition.initials.evaluation.aggregate import average_by_item, paired_difference, system_stats
from competition.initials.evaluation.constraints import check_constraint
from competition.initials.evaluation.general import summarize_categories
from competition.initials.evaluation.scoring import summarize_scores


def scored(row_id, wording, near, hit):
    return {
        "id": row_id,
        "system": "tuned",
        "group": "g",
        "wording": wording,
        "near_duplicate": near,
        "noise": "clean",
        "scores": {"exact_words@3": hit},
    }


class ScoringFixesTest(unittest.TestCase):
    def test_strict_bucket_is_new_and_not_near_duplicate(self):
        items = [scored("a", "new", False, True), scored("b", "new", True, True), scored("c", "repeated", False, True)]
        summary = summarize_scores(items)
        self.assertEqual(summary["strict"]["items"], 1)
        self.assertEqual(summary["strict"]["exact_words@3"]["hits"], 1)
        stats = system_stats(average_by_item(items)["tuned"])
        self.assertEqual(stats["exact_words@3"]["strict"]["items"], 1)
        self.assertEqual(stats["exact_words@3"]["new"]["items"], 2)
        self.assertEqual(stats["exact_words@3"]["all"]["items"], 3)

    def test_paired_difference_defaults_to_new_wording(self):
        rows = []
        for system, hits in (("base", {"a": False, "b": True}), ("tuned", {"a": True, "b": True})):
            rows.extend(
                {
                    "id": row_id,
                    "system": system,
                    "group": "g",
                    "wording": "new" if row_id == "a" else "repeated",
                    "noise": "clean",
                    "scores": {"exact_words@3": hit},
                }
                for row_id, hit in hits.items()
            )
        items = average_by_item(rows)
        paired = paired_difference(items["tuned"], items["base"])
        self.assertEqual(paired["items"], 1)
        self.assertEqual(paired["mean_difference"], 1.0)
        unrestricted = paired_difference(items["tuned"], items["base"], wording=None)
        self.assertEqual(unrestricted["items"], 2)
        self.assertEqual(unrestricted["mean_difference"], 0.5)

    def test_keyword_checks_use_word_boundaries(self):
        forbidden = {"type": "keywords:forbidden_words", "forbidden_words": ["no"]}
        self.assertTrue(check_constraint("Do not use negative wording", forbidden))
        self.assertFalse(check_constraint("No commas here", forbidden))
        frequency = {"type": "keywords:frequency", "keyword": "president", "relation": "at least", "frequency": 1}
        self.assertFalse(check_constraint("Presidential systems differ", frequency))
        self.assertTrue(check_constraint("The president signed it", frequency))

    def test_single_letter_capital_words_count(self):
        check = {"type": "change_case:capital_word_frequency", "capital_relation": "at least", "capital_frequency": 1}
        self.assertTrue(check_constraint("I am HERE", check))
        self.assertFalse(check_constraint("i am here", check))

    def test_general_summary_states_detection_resolution(self):
        rows = [
            {"category": "instruction", "base_correct": index % 2 == 0, "tuned_correct": index % 3 == 0}
            for index in range(20)
        ]
        categories, _, _ = summarize_categories(rows, 42, 2.0)
        self.assertIn("tuned_minus_base_points_ci95", categories["instruction"])
        self.assertIn("minimum_detectable_points_at_95", categories["instruction"])
        self.assertGreaterEqual(categories["instruction"]["minimum_detectable_points_at_95"], 0.0)


if __name__ == "__main__":
    unittest.main()
