import tempfile
import unittest
from pathlib import Path

from competition.initials.scripts.pick_checkpoint import checkpoint_step, find_checkpoints, rank_results


class PickCheckpointTest(unittest.TestCase):
    def test_find_checkpoints_in_step_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("checkpoint-150", "checkpoint-75", "not-a-checkpoint"):
                (root / name).mkdir()
            self.assertEqual([75, 150], [checkpoint_step(path) for path in find_checkpoints(root)])

    def test_rank_results_prefers_metric_then_earlier_step(self):
        rows = [
            {"step": 150, "exact_words@1": {"rate": 1.0}, "exact_words@3": {"hits": 2, "rate": 1.0}},
            {"step": 75, "exact_words@1": {"rate": 1.0}, "exact_words@3": {"hits": 2, "rate": 1.0}},
            {"step": 225, "exact_words@1": {"rate": 0.0}, "exact_words@3": {"hits": 1, "rate": 0.5}},
        ]
        ranked = rank_results(rows)
        self.assertEqual([75, 150, 225], [row["step"] for row in ranked])
        self.assertEqual([1, 2, 3], [row["rank"] for row in ranked])

    def test_failed_general_gate_ranks_last(self):
        rows = [
            {"step": 75, "exact_words@1": {"rate": 0.0}, "exact_words@3": {"hits": 1, "rate": 0.5}},
            {
                "step": 150,
                "exact_words@1": {"rate": 1.0},
                "exact_words@3": {"hits": 2, "rate": 1.0},
                "general_rejected": True,
            },
        ]
        ranked = rank_results(rows)
        self.assertEqual([75, 150], [row["step"] for row in ranked])


if __name__ == "__main__":
    unittest.main()
