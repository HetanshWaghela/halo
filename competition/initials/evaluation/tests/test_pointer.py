import unittest

from evaluation.pointer import (
    calibration_summary,
    lowest_support_position,
    one_word_difference,
    pointer_accuracy,
    top3_probability,
)


class PointerTest(unittest.TestCase):
    def test_lowest_support_points_to_single_wrong_word(self):
        item = {
            "id": "row",
            "wording": "new",
            "near_duplicate": False,
            "scores": {"exact_words@3": False},
            "ranked": [{"text": "I want coffee"}],
            "candidates": [
                {"text": "I want coffee"},
                {"text": "I need coffee"},
                {"text": "I want tea"},
            ],
        }
        position, supports = lowest_support_position("I want coffee", item["candidates"])
        self.assertEqual(1, position)
        self.assertEqual([1.0, 2 / 3, 2 / 3], supports)
        result = pointer_accuracy([item], {"row": "I need coffee"})
        self.assertEqual((1, 1, 0, 1), (result.rows, result.hits, result.unique_hits, result.tied_rows))
        self.assertEqual(1.0, result.rate)

    def test_pointer_strict_filter_excludes_near_duplicates(self):
        item = {
            "id": "row",
            "wording": "new",
            "near_duplicate": True,
            "scores": {"exact_words@3": False},
            "ranked": [{"text": "I want coffee"}],
            "candidates": [{"text": "I want coffee"}, {"text": "I need coffee"}],
        }
        strict = pointer_accuracy([item], {"row": "I need coffee"})
        all_rows = pointer_accuracy([item], {"row": "I need coffee"}, strict_only=False)
        self.assertEqual(0, strict.rows)
        self.assertEqual(1, all_rows.rows)

    def test_one_word_difference_requires_a_single_substitution(self):
        self.assertEqual(1, one_word_difference("I need coffee", "I want coffee"))
        self.assertIsNone(one_word_difference("I need coffee", "I want tea"))
        self.assertIsNone(one_word_difference("I need more coffee", "I want coffee"))

    def test_temperature_fit_and_transfer_error(self):
        fit_items = [
            {"candidates": [{"seqlogprob": -0.1}, {"seqlogprob": -1.0}, {"seqlogprob": -2.0}, {"seqlogprob": -4.0}]},
            {"candidates": [{"seqlogprob": -0.2}, {"seqlogprob": -3.0}, {"seqlogprob": -4.0}]},
        ]
        eval_items = [
            {"candidates": [{"seqlogprob": -0.1}, {"seqlogprob": -0.2}, {"seqlogprob": -0.3}]},
            {"candidates": [{"seqlogprob": -4.0}, {"seqlogprob": -5.0}]},
        ]
        summary = calibration_summary(fit_items, [True, False], eval_items, [True, False])
        self.assertGreater(summary["temperature"], 0)
        self.assertGreaterEqual(summary["fit_predicted"], 0.5)
        self.assertEqual(2, summary["eval_rows"])
        self.assertIn("eval_error", summary)

    def test_top3_probability_uses_sequence_posterior(self):
        item = {
            "candidates": [
                {"seqlogprob": 0.0},
                {"seqlogprob": -10.0},
                {"seqlogprob": -20.0},
                {"seqlogprob": -30.0},
            ]
        }
        self.assertGreater(top3_probability(item, 1.0), 0.999)
        self.assertLess(top3_probability(item, 10.0), 1.0)


if __name__ == "__main__":
    unittest.main()
