import unittest

from competition.initials.scripts.one_guess_against_128 import (
    cluster_counts,
    normalized_surface,
    row_outcome,
)


def source(strict=True):
    return {
        "id": "row-1",
        "target": "pass the salt",
        "letters": "p t s",
        "group": "dialogue-1",
        "wording": "new" if strict else "repeated",
        "near_duplicate": not strict,
    }


def item(draws, candidates, ranked):
    return {
        "id": "row-1",
        "letters": "p t s",
        "draws": draws,
        "candidates": candidates,
        "ranked": ranked,
        "rank": {"mode": "seqlogprob", "mix_weight": 1.0},
        "decode": {"mode": "filter"},
    }


class OneGuessAgainst128Test(unittest.TestCase):
    def test_first_raw_draw_counts_an_invalid_first_draw_as_a_miss(self):
        outcome = row_outcome(
            item(
                ["wrong letters", "pass the salt", "pass the salt"],
                [{"text": "pass the salt", "count": 2, "first_draw": 1, "seqlogprob": -1.0}],
                [{"text": "pass the salt"}],
            ),
            source(),
            "test",
            expected_draws=3,
        )
        self.assertFalse(outcome["first_raw"])
        self.assertTrue(outcome["first3_raw"])
        self.assertTrue(outcome["top3_final"])
        self.assertTrue(outcome["pool_valid"])
        self.assertTrue(outcome["pool_any"])
        self.assertEqual("dialogue-1", outcome["cluster"])

    def test_valid_and_violating_pool_are_distinct(self):
        outcome = row_outcome(
            item(
                ["pass, the salt", "pass the sugar"],
                [{"text": "pass the sugar", "count": 1, "first_draw": 1, "seqlogprob": -1.0}],
                [{"text": "pass the sugar"}],
            ),
            source(),
            "test",
            expected_draws=2,
        )
        self.assertFalse(outcome["first_raw"])
        self.assertFalse(outcome["pool_valid"])
        self.assertTrue(outcome["pool_any"])

    def test_first3_is_limited_to_the_first_three_raw_draws(self):
        outcome = row_outcome(
            item(
                ["bad", "please type soon", "please type slowly", "pass the sugar", "pass the salt"],
                [
                    {"text": "please type soon", "count": 1, "first_draw": 1, "seqlogprob": -1.0},
                    {"text": "please type slowly", "count": 1, "first_draw": 2, "seqlogprob": -2.0},
                    {"text": "pass the sugar", "count": 1, "first_draw": 3, "seqlogprob": -3.0},
                    {"text": "pass the salt", "count": 1, "first_draw": 4, "seqlogprob": -4.0},
                ],
                [
                    {"text": "please type soon"},
                    {"text": "please type slowly"},
                    {"text": "pass the sugar"},
                    {"text": "pass the salt"},
                ],
            ),
            source(),
            "test",
            expected_draws=5,
        )
        self.assertFalse(outcome["first3_raw"])
        self.assertTrue(outcome["pool_valid"])

    def test_normalized_surface_matches_word_normalization(self):
        self.assertEqual(normalized_surface("  Pass   the salt! "), normalized_surface("pass the salt"))

    def test_cluster_counts_strict_totals(self):
        rows = [
            {"cluster": "a", "strict": True, "first_raw": True},
            {"cluster": "a", "strict": False, "first_raw": False},
            {"cluster": "b", "strict": True, "first_raw": False},
        ]
        counts = cluster_counts(rows, "first_raw")
        self.assertEqual([1, 0], counts["all_hits"].tolist())
        self.assertEqual([2, 1], counts["all_items"].tolist())
        self.assertEqual([1, 0], counts["strict_hits"].tolist())
        self.assertEqual([1, 1], counts["strict_items"].tolist())


if __name__ == "__main__":
    unittest.main()
