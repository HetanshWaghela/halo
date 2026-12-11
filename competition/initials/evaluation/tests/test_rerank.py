import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from evaluation.decoding import max_tokens_for_letters
from evaluation.jsonl import canonical_json, read_jsonl, write_jsonl
from evaluation.mock_server import Handler, serve
from evaluation.rerank import candidates_from_draws, pool_for_item
from evaluation.run import run
from evaluation.tests.test_protocol import args_for, row_for
from scripts import rerank_offline

FIXTURE = Path(__file__).parent / "fixtures" / "freq-per-item.jsonl"
UNSCORED_FIXTURE = Path(__file__).parent / "fixtures" / "scoring-off-per-item.jsonl"


class RerankTest(unittest.TestCase):
    def start_server(self):
        server = serve("127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.stop_server, server, thread)
        return server.server_address[1]

    @staticmethod
    def stop_server(server, thread) -> None:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        with Handler.state.lock:
            Handler.state.requests.clear()
            Handler.state.completion_requests.clear()

    def write_items(self, root: Path) -> Path:
        path = root / "items.jsonl"
        row = row_for("I have to go to the bathroom.", "i h t g t t b")
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        return path

    def run_one(self, root: Path, port: int, **overrides):
        items = self.write_items(root)
        summary = run(args_for(root, items, port, **overrides))
        scored = read_jsonl(root / "out" / "scored-items.jsonl")
        return summary, scored[0]

    def test_exact_pool_counts_zero_samples_under_the_frozen_contract(self) -> None:
        pool = pool_for_item([{"text": "beam answer", "count": 1}], "target", [], [])
        self.assertEqual(0, pool["samples"])
        self.assertEqual(0, pool["letter_valid_samples"])
        self.assertEqual(0, pool["letter_mismatch_samples"])
        self.assertEqual(1, pool["unique_candidates"])

    def test_sampling_pool_counts_valid_letters_and_mismatches(self) -> None:
        pool = pool_for_item([{"text": "sample answer", "count": 1}], "target", ["sample answer", "bad"], [])
        self.assertEqual(2, pool["samples"])
        self.assertEqual(1, pool["letter_valid_samples"])
        self.assertEqual(1, pool["letter_mismatch_samples"])

    def test_candidate_features_target_index_and_pool_stats(self) -> None:
        port = self.start_server()
        with tempfile.TemporaryDirectory() as directory:
            summary, item = self.run_one(Path(directory), port, score_candidates=True)
            self.assertEqual(0, item["target_index"])
            self.assertEqual(3, len(item["candidates"]))
            by_text = {candidate["text"]: candidate for candidate in item["candidates"]}
            self.assertEqual(4, by_text["I have to go to the bathroom."]["count"])
            self.assertAlmostEqual(-2.0, by_text["I have to go to the bathroom."]["logprob"])
            self.assertEqual(29, by_text["I have to go to the bathroom."]["tokens"])
            self.assertAlmostEqual(-1.4, by_text["I have to get to the bathroom."]["logprob"])
            self.assertEqual(30, by_text["I have to get to the bathroom."]["tokens"])
            self.assertTrue(item["pool"]["target_in_pool"])
            self.assertFalse(item["pool"]["target_in_pool_not_top3"])
            self.assertEqual(6, item["pool"]["letter_valid_samples"])
            self.assertEqual(2, item["pool"]["letter_mismatch_samples"])
            self.assertEqual(1, summary["pool"]["pass_at_n"]["hits"])
            self.assertEqual(3, summary["pool"]["unique_candidates_per_row"]["total"])
            self.assertEqual(2, summary["pool"]["letter_mismatch_share"]["mismatches"])
            self.assertEqual(8, summary["pool"]["letter_mismatch_share"]["samples"])

    def test_rankers_use_fixed_fake_server_logprobs(self) -> None:
        port = self.start_server()
        expected = {
            "freq": "I have to go to the bathroom.",
            "logprob": "I have to get to the bathroom.",
            "logprob-norm": "I have to get to the bathroom.",
            "freq-logprob": "I have to go to the bathroom.",
            "mix": "I have to go to the bathroom.",
        }
        for rank, first in expected.items():
            with self.subTest(rank=rank), tempfile.TemporaryDirectory() as directory:
                _, item = self.run_one(Path(directory), port, rank=rank, mix_weight=0.0)
                self.assertEqual(first, item["ranked"][0]["text"])
                self.assertEqual(rank, item["rank"]["mode"])
        with tempfile.TemporaryDirectory() as directory:
            _, item = self.run_one(Path(directory), port, rank="logprob-norm")
            order = [row["text"] for row in item["ranked"]]
            self.assertLess(order.index("I have to go to the bathroom."), order.index("I have to go to the bank."))
        with tempfile.TemporaryDirectory() as directory:
            _, item = self.run_one(Path(directory), port, rank="logprob")
            order = [row["text"] for row in item["ranked"]]
            self.assertLess(order.index("I have to go to the bank."), order.index("I have to go to the bathroom."))

    def test_score_base_adds_base_logprob(self) -> None:
        port = self.start_server()
        with tempfile.TemporaryDirectory() as directory:
            _, item = self.run_one(Path(directory), port, score_base=True, base_model="base")
            self.assertIn("base_logprob", item["candidates"][0])
            models = []
            with Handler.state.lock:
                models = [payload["model"] for payload in Handler.state.completion_requests]
            self.assertIn("mock", models)
            self.assertIn("base", models)

    def test_freq_ranking_matches_saved_per_item_file_byte_for_byte(self) -> None:
        port = self.start_server()
        fixture = read_jsonl(FIXTURE)[0]
        with tempfile.TemporaryDirectory() as directory:
            _, item = self.run_one(Path(directory), port, rank="freq")
            self.assertEqual(canonical_json(fixture["ranked"]), canonical_json(item["ranked"]))

    def test_dynamic_max_tokens_reach_payload(self) -> None:
        letters = " ".join(["a"] * 41)
        self.assertEqual(57, max_tokens_for_letters(letters))
        port = self.start_server()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = row_for("A " * 40 + "A.", letters)
            items = root / "items.jsonl"
            items.write_text(json.dumps(row) + "\n", encoding="utf-8")
            run(args_for(root, items, port))
            with Handler.state.lock:
                payload = dict(Handler.state.requests[-1])
            self.assertEqual(57, payload["max_tokens"])

    def test_candidates_from_draws_accept_slot_prefixes_and_reject_wrong_words(self) -> None:
        candidates = candidates_from_draws(
            [
                "Okay what are the available train tables?",
                "Okay what are the available train times?",
            ],
            "oka w a t a trai tim",
        )
        self.assertEqual(["Okay what are the available train times?"], [candidate["text"] for candidate in candidates])

    def test_offline_script_selects_weight_on_dev_and_reports_panels(self) -> None:
        rows = [
            {
                "candidates": [
                    {"text": "frequent", "count": 4, "first_draw": 0, "tokens": 10, "logprob": -8.0},
                    {"text": "likely", "count": 1, "first_draw": 1, "tokens": 5, "logprob": -1.0},
                ],
                "target_index": 1,
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for panel in ("dev", "tm1"):
                (root / panel).mkdir()
                write_jsonl(root / panel / "scored-items.jsonl", rows)
            output = io.StringIO()
            with (
                mock.patch.object(
                    sys,
                    "argv",
                    ["rerank_offline", str(root / "dev"), str(root / "tm1"), "--weights", "0,1"],
                ),
                contextlib.redirect_stdout(output),
            ):
                rerank_offline.main()
            text = output.getvalue()
            self.assertIn("mix_weight_selected_on=dev", text)
            self.assertIn("panel=dev", text)
            self.assertIn("panel=tm1", text)
            self.assertIn("freq:", text)
            self.assertIn("logprob-norm:", text)
            self.assertIn("mix w=", text)
            self.assertIn("exact@3=1/1 (100.00%)", text)

    def test_offline_script_fails_when_all_rows_are_unscored(self) -> None:
        errors = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["rerank_offline", str(UNSCORED_FIXTURE)]),
            contextlib.redirect_stderr(errors),
            self.assertRaises(SystemExit) as raised,
        ):
            rerank_offline.main()
        self.assertEqual(2, raised.exception.code)
        self.assertIn("no rows have collected log-probability scores", errors.getvalue())

    def test_offline_script_reports_partially_unscored_rows(self) -> None:
        scored = {
            "candidates": [{"text": "scored", "count": 1, "first_draw": 0, "tokens": 2, "logprob": -1.0}],
            "target_index": 0,
            "rank": {"score_candidates": True},
        }
        unscored = {
            "candidates": [{"text": "unscored", "count": 1, "first_draw": 0, "tokens": 0, "logprob": 0.0}],
            "target_index": 0,
            "rank": {"score_candidates": False},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dev").mkdir()
            write_jsonl(root / "dev" / "scored-items.jsonl", [scored, unscored])
            output = io.StringIO()
            with (
                mock.patch.object(sys, "argv", ["rerank_offline", str(root), "--weights", "1"]),
                contextlib.redirect_stdout(output),
            ):
                rerank_offline.main()
            text = output.getvalue()
            self.assertIn("rankers=second-pass excluded_unscored_rows=1/2", text)
            self.assertIn("logprob: exact@1=1/1 (100.00%)", text)

    def test_offline_script_reranks_sequence_scores_at_several_weights(self) -> None:
        row = {
            "candidates": [
                {
                    "text": "frequent",
                    "count": 4,
                    "first_draw": 0,
                    "tokens": 0,
                    "logprob": 0.0,
                    "seqlogprob": -5.0,
                    "sequence_count": 1,
                },
                {
                    "text": "likely",
                    "count": 1,
                    "first_draw": 1,
                    "tokens": 0,
                    "logprob": 0.0,
                    "seqlogprob": -0.1,
                    "sequence_count": 1,
                },
            ],
            "target_index": 1,
            "rank": {"score_candidates": False, "mode": "seqlogprob"},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dev").mkdir()
            write_jsonl(root / "dev" / "scored-items.jsonl", [row])
            output = io.StringIO()
            with (
                mock.patch.object(sys, "argv", ["rerank_offline", str(root), "--weights", "0,4"]),
                contextlib.redirect_stdout(output),
            ):
                rerank_offline.main()
            text = output.getvalue()
            self.assertIn("rankers=second-pass unavailable", text)
            self.assertIn("seqlogprob_mix_weight_selected_on=dev w=4", text)
            self.assertIn("seqlogprob: exact@1=1/1 (100.00%)", text)
            self.assertIn("seqlogprob-mix w=4", text)
            self.assertIn("grid=seqlogprob-mix", text)
            self.assertIn("w=0: exact@1=0/1 (0.00%)", text)
            self.assertIn("w=4: exact@1=1/1 (100.00%)", text)


if __name__ == "__main__":
    unittest.main()
