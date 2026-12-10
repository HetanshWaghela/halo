import json
import math
import tempfile
import threading
import unittest
from pathlib import Path

from evaluation.jsonl import read_jsonl
from evaluation.mock_server import END_OF_TURN_TOKEN, Handler, serve
from evaluation.rerank import rank_candidates
from evaluation.run import run
from evaluation.seqlogprob import candidates_from_sequences, logsumexp, require_raw_logprobs, sampled_sequence
from evaluation.tests.test_protocol import args_for, row_for


def sequence(text: str, token_ids: tuple[int, ...], seqlogprob: float) -> dict:
    return {"text": text, "token_ids": token_ids, "seqlogprob": seqlogprob}


class SeqlogprobTest(unittest.TestCase):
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
            Handler.state.logprobs_mode = "raw_logprobs"

    def run_one(self, root: Path, port: int, target: str, letters: str, **overrides):
        items = root / "items.jsonl"
        items.write_text(json.dumps(row_for(target, letters)) + "\n", encoding="utf-8")
        run(args_for(root, items, port, **overrides))
        return read_jsonl(root / "out" / "per-item.jsonl")[0]

    def test_deduplicates_token_ids_and_logsumexp_surface_variants(self) -> None:
        candidates = candidates_from_sequences(
            [
                sequence("I have to go to the vest.", (10, 11, 256), -3.0),
                sequence("i have to go to the vest?", (10, 12, 256), -2.8),
                sequence("I have to go to the vest.", (10, 11, 256), -3.0),
                sequence("I have to go to the valley.", (10, 13, 256), -3.2),
            ],
            "i h t g t t v",
        )
        vest = next(candidate for candidate in candidates if candidate["text"] == "I have to go to the vest.")
        self.assertEqual(3, vest["count"])
        self.assertEqual(2, vest["sequence_count"])
        self.assertAlmostEqual(logsumexp([-3.0, -2.8]), vest["seqlogprob"], places=12)

    def test_candidates_from_sequences_use_slot_matching(self) -> None:
        candidates = candidates_from_sequences(
            [
                sequence("Okay what are the available train tables?", (1, 2), -0.2),
                sequence("Okay what are the available train times?", (1, 3), -0.3),
            ],
            "oka w a t a trai tim",
        )
        self.assertEqual(["Okay what are the available train times?"], [candidate["text"] for candidate in candidates])
        self.assertIn("seqlogprob", candidates[0])

    def test_end_of_turn_token_logprob_is_included(self) -> None:
        choice = {
            "message": {"role": "assistant", "content": "A."},
            "token_ids": [65, END_OF_TURN_TOKEN],
            "logprobs": {
                "content": [
                    {"token": "A", "logprob": -0.5, "bytes": [65], "top_logprobs": []},
                    {"token": "<eot>", "logprob": -0.25, "bytes": [], "top_logprobs": []},
                ]
            },
        }
        self.assertEqual(-0.75, sampled_sequence(choice, 0)["seqlogprob"])

    def test_full_mock_path_uses_sampled_logprobs_without_second_pass(self) -> None:
        port = self.start_server()
        with tempfile.TemporaryDirectory() as directory:
            item = self.run_one(Path(directory), port, "I have to go to the vest.", "i h t g t t v", rank="seqlogprob")
            self.assertEqual("I have to go to the vest.", item["ranked"][0]["text"])
            self.assertEqual(2, item["ranked"][0]["sequence_count"])
            self.assertAlmostEqual(-2.201861130618408, item["ranked"][0]["seqlogprob"], places=12)
            self.assertFalse(item["rank"]["score_candidates"])
            with Handler.state.lock:
                self.assertEqual([], Handler.state.completion_requests)
                payload = Handler.state.requests[0]
            self.assertTrue(payload["logprobs"])
            self.assertEqual(0, payload["top_logprobs"])

    def test_raw_logprobs_are_accepted_with_sampler_filters(self) -> None:
        port = self.start_server()
        with tempfile.TemporaryDirectory() as directory:
            item = self.run_one(
                Path(directory),
                port,
                "I have to go to the vest.",
                "i h t g t t v",
                rank="seqlogprob",
                temperature=1.2,
                top_p=0.5,
                top_k=7,
                min_p=0.05,
            )
            self.assertEqual("I have to go to the vest.", item["ranked"][0]["text"])
            with Handler.state.lock:
                payload = Handler.state.requests[0]
            self.assertEqual(1.2, payload["temperature"])
            self.assertEqual(0.5, payload["top_p"])
            self.assertEqual(7, payload["top_k"])
            self.assertEqual(0.05, payload["min_p"])
            self.assertTrue(payload["logprobs"])

    def test_configured_logprobs_mode_is_authoritative(self) -> None:
        self.assertEqual("raw_logprobs", require_raw_logprobs("http://invalid", 0.1, "raw_logprobs"))
        with self.assertRaisesRegex(RuntimeError, "raw_logprobs"):
            require_raw_logprobs("http://invalid", 0.1, "processed_logprobs")

    def test_refuses_processed_logprobs(self) -> None:
        port = self.start_server()
        Handler.state.logprobs_mode = "processed_logprobs"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = root / "items.jsonl"
            items.write_text(
                json.dumps(row_for("I have to go to the vest.", "i h t g t t v")) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(RuntimeError, "raw_logprobs"):
                run(args_for(root, items, port, rank="seqlogprob"))

    def test_rejects_regex_decode_before_generation(self) -> None:
        port = self.start_server()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = root / "items.jsonl"
            items.write_text(
                json.dumps(row_for("I have to go to the vest.", "i h t g t t v")) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "decode=regex"):
                run(args_for(root, items, port, rank="seqlogprob", decode="regex"))
            with Handler.state.lock:
                self.assertEqual([], Handler.state.requests)

    def test_seqlogprob_mix_uses_frequency_share_and_sequence_score(self) -> None:
        candidates = [
            {"text": "frequent", "count": 3, "first_draw": 0, "seqlogprob": -4.0},
            {"text": "likely", "count": 1, "first_draw": 1, "seqlogprob": -0.1},
        ]
        ranked = rank_candidates(candidates, "seqlogprob-mix", 1.0)
        self.assertEqual("likely", ranked[0]["text"])
        frequent = math.log(3 / 4) - 4.0
        likely = math.log(1 / 4) - 0.1
        self.assertGreater(likely, frequent)

    def test_logprob_response_with_128_choices_round_trips(self) -> None:
        port = self.start_server()
        with tempfile.TemporaryDirectory() as directory:
            item = self.run_one(
                Path(directory),
                port,
                "I have to go to the vest.",
                "i h t g t t v",
                rank="seqlogprob",
                draws=128,
                batch_size=1,
                workers=1,
            )
            self.assertEqual(128, len(item["draws"]))
            self.assertGreater(item["draw_request"]["usage"]["completion_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
