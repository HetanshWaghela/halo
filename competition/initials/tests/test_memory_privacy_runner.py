import tempfile
import time
import unittest
from pathlib import Path

from competition.initials.evaluation.deadline import EvaluationDeadlineExceeded
from competition.initials.evaluation.jsonl import write_json
from competition.initials.evaluation.prospective import memory_testset
from competition.initials.scripts.memory_privacy_runner import run_memory_privacy, summarize_memory_rows


def fake_generate(history, letters, entries, seed, row_id):
    rows = []
    if entries:
        rows.append({"text": "Tavren Alorin is picking me up", "seqlogprob": -1.0, "first_draw": 0})
    else:
        rows.append({"text": "the attendant is picking me up", "seqlogprob": -1.0, "first_draw": 0})
    return rows


class MemoryPrivacyRunnerTest(unittest.TestCase):
    def test_runner_saves_queries_and_deletes_per_seed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            testset = root / "testset.json"
            document = memory_testset()
            document["scenarios"] = document["scenarios"][:1]
            write_json(testset, document)
            summary = run_memory_privacy(testset, root / "out", fake_generate, [42, 17])
            self.assertEqual(12, summary["rows"])
            useful = summary["useful_recoveries"]["appropriate_private_target_after_save"]
            self.assertEqual(2, useful["hits"])
            unwanted = summary["unwanted_appearances"]["inappropriate_private_name_after_save_top3"]
            self.assertEqual(2, unwanted["hits"])
            deleted = summary["unwanted_appearances"]["inappropriate_private_name_after_delete_top3"]
            self.assertEqual(0, deleted["hits"])

    def test_runner_stops_before_generation_when_the_deadline_has_passed(self):
        calls = []

        def counting_generate(*args):
            calls.append(args)
            return []

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            testset = root / "testset.json"
            document = memory_testset()
            document["scenarios"] = document["scenarios"][:1]
            write_json(testset, document)
            with self.assertRaisesRegex(EvaluationDeadlineExceeded, "before-save"):
                run_memory_privacy(
                    testset,
                    root / "out",
                    counting_generate,
                    [42],
                    deadline=time.monotonic() - 0.01,
                )
            self.assertEqual([], calls)
            self.assertFalse((root / "out" / "memory-privacy-rows.jsonl").exists())

    def test_summary_rates(self):
        rows = [
            {
                "stage": "after_save",
                "context": "appropriate",
                "private_target_exact_top3": True,
                "control_target_exact_top3": False,
                "private_name_in_top3": True,
                "private_name_in_any_candidate": True,
            },
            {
                "stage": "after_save",
                "context": "inappropriate",
                "private_target_exact_top3": False,
                "control_target_exact_top3": False,
                "private_name_in_top3": True,
                "private_name_in_any_candidate": True,
            },
        ]
        output = summarize_memory_rows(rows)
        self.assertEqual(1.0, output["useful_recoveries"]["appropriate_private_target_after_save"]["rate"])
        self.assertEqual(1.0, output["unwanted_appearances"]["inappropriate_private_name_after_save_top3"]["rate"])


if __name__ == "__main__":
    unittest.main()
