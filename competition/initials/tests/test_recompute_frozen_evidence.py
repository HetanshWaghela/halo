import unittest

from competition.initials.scripts.recompute_frozen_evidence import reconstructed_ranked


def item(candidates, ranked, rank=None):
    return {
        "candidates": candidates,
        "ranked": ranked,
        "rank": rank or {"mode": "seqlogprob", "mix_weight": 1.0},
        "decode": {"mode": "filter"},
    }


class RecomputedRankingTest(unittest.TestCase):
    def test_rebuilds_seqlogprob_ranking_from_candidate_pool(self):
        candidates = [
            {"text": "hello world", "count": 2, "first_draw": 0, "seqlogprob": -2.0},
            {"text": "happy winter", "count": 3, "first_draw": 1, "seqlogprob": -1.0},
        ]
        ranked = [{"text": "happy winter"}, {"text": "hello world"}]
        rebuilt = reconstructed_ranked(item(candidates, ranked), "h w", 5, "test")
        self.assertEqual(["happy winter", "hello world"], [row["text"] for row in rebuilt])

    def test_rejects_candidate_pool_that_does_not_cover_valid_draws(self):
        candidates = [{"text": "hello world", "count": 2, "first_draw": 0, "seqlogprob": -2.0}]
        with self.assertRaisesRegex(ValueError, "candidate counts"):
            reconstructed_ranked(item(candidates, [{"text": "hello world"}]), "h w", 3, "test")

    def test_rejects_order_mismatch(self):
        candidates = [
            {"text": "hello world", "count": 2, "first_draw": 0, "seqlogprob": -2.0},
            {"text": "happy winter", "count": 1, "first_draw": 1, "seqlogprob": -1.0},
        ]
        with self.assertRaisesRegex(ValueError, "does not match"):
            reconstructed_ranked(item(candidates, [{"text": "hello world"}, {"text": "happy winter"}]), "h w", 3, "test")


if __name__ == "__main__":
    unittest.main()
