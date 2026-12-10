import unittest

from evaluation.slip_fit import fit_confidence_threshold, fit_penalty, frequency_scores, strict_confidences


class SlipFitTest(unittest.TestCase):
    def test_threshold_allows_the_clean_trigger_budget(self):
        threshold = fit_confidence_threshold([-float(index) for index in range(1, 101)], 0.03)
        self.assertEqual(-97.0, threshold)
        self.assertEqual(3, sum(score < threshold for score in [-float(index) for index in range(1, 101)]))

    def test_penalty_keeps_only_allowed_slip_wins(self):
        strict = {"a": -1.0, "b": -2.0, "c": -3.0}
        slip = {"a": -0.5, "b": -0.5, "c": -5.0}
        penalty = fit_penalty(strict, slip, allowed_regressions=1)
        self.assertGreater(penalty, 0.5)
        self.assertLessEqual(penalty, 0.51)

    def test_stored_confidences_normalize_by_words(self):
        item = {
            "letters": "a c",
            "ranked": [
                {"text": "A cat", "seqlogprob": -4.0},
                {"text": "dog", "seqlogprob": -0.1},
            ],
        }
        self.assertEqual([-2.0], strict_confidences([item]))

    def test_confidence_uses_the_raw_best_candidate_not_the_normalized_best(self):
        item = {
            "letters": "a b",
            "candidates": [
                {"text": "a b", "seqlogprob": -4.0},
                {"text": "alphabetically backwards", "seqlogprob": -4.5},
            ],
        }
        lengths = {"a b": 2, "alphabetically backwards": 10}
        self.assertEqual([-2.0], strict_confidences([item], lengths.__getitem__))

    def test_frequency_scores_use_the_best_matching_surface_count(self):
        item = {
            "id": "row",
            "letters": "c",
            "draws": ["cat", "cat", "cat", "A cat", "A cat", "A dog"],
        }
        self.assertAlmostEqual(1.0986122886681098, frequency_scores([item], forgiving=False)["row"])
        self.assertAlmostEqual(0.6931471805599453, frequency_scores([item], forgiving=True)["row"])


if __name__ == "__main__":
    unittest.main()
