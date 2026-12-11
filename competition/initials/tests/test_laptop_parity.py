import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from competition.initials.evaluation.jsonl import write_jsonl
from competition.initials.export import laptop_parity


class LaptopParityTest(unittest.TestCase):
    def test_llama_command_uses_loopback_and_parallel_slots(self):
        command = laptop_parity.llama_server_command(Path("/bin/llama-server"), Path("/m.gguf"), 8899, parallel=128)
        self.assertEqual("127.0.0.1", command[command.index("--host") + 1])
        self.assertEqual("8899", command[command.index("--port") + 1])
        self.assertEqual(128, int(command[command.index("-np") + 1]))
        self.assertEqual(65536, int(command[command.index("-c") + 1]))
        explicit = laptop_parity.llama_server_command(Path("/bin/llama-server"), Path("/m.gguf"), 8899, context=12345)
        self.assertEqual(12345, int(explicit[explicit.index("-c") + 1]))

    def test_paired_bound_is_row_paired_and_one_sided(self):
        bound = laptop_parity.paired_bound([1, 0, 1, 0], [1, 1, 0, 0])
        self.assertEqual(4, bound["rows"])
        self.assertAlmostEqual(0.0, bound["mean"])
        self.assertLess(bound["lower95"], 0.0)
        self.assertEqual(1, bound["laptop_better"])
        self.assertEqual(1, bound["server_better"])

    def test_grammar_decoder_sends_a_gbnf_constraint(self):
        row = {"prompt": "Conversation so far: (none)\n\nLetters: d c", "letters": "d c"}
        payload = laptop_parity.laptop_payload(row, "stub", 42, "sample-grammar", 8)
        self.assertIn("grammar", payload)
        self.assertIn("root ::= ", payload["grammar"])
        self.assertIn("[Dd]", payload["grammar"])
        self.assertEqual(8, payload["n"])

    def test_unconstrained_sample_ranking_filters_before_fallback(self):
        response = {
            "choices": [
                {"message": {"content": "dog cat"}, "logprobs": {"content": [{"id": 1, "logprob": -0.1}]}},
                {"message": {"content": "cat dog"}, "logprobs": {"content": [{"id": 2, "logprob": -2.0}]}},
            ]
        }
        ranked, ranking = laptop_parity.rank_laptop_response(response, "c d", "sample")
        self.assertEqual("seqlogprob", ranking)
        self.assertEqual(["cat dog"], [row["text"] for row in ranked])

    def test_sequence_logprob_ranking_deduplicates_tokenizations(self):
        sequences = [
            {"text": "cat dog", "token_ids": (1, 2), "seqlogprob": -2.0},
            {"text": "cat dog", "token_ids": (3, 4), "seqlogprob": -2.2},
            {"text": "cat door", "token_ids": (1, 5), "seqlogprob": -1.0},
        ]
        ranked = laptop_parity.rank_laptop_sequences(sequences, "c d")
        self.assertEqual("cat door", ranked[0]["text"])
        self.assertAlmostEqual(-1.0, ranked[0]["seqlogprob"])
        self.assertGreater(ranked[1]["seqlogprob"], -2.0)

    def test_stub_model_exercises_the_full_harness(self):
        row = {
            "id": "row-1",
            "messages": [
                {"role": "user", "content": "Conversation so far: (none)\n\nLetters: c d"},
                {"role": "assistant", "content": "cat dog"},
            ],
            "meta": {"letters": "c d"},
        }
        server_item = {"id": "row-1", "ranked": [{"text": "cat dog"}, {"text": "cat dug"}, {"text": "cut dog"}]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows_path = root / "rows.jsonl"
            server_path = root / "server.jsonl"
            output = root / "out"
            write_jsonl(rows_path, [row])
            write_jsonl(server_path, [server_item])
            argv = [
                "laptop_parity.py",
                "--rows",
                str(rows_path),
                "--server-items",
                str(server_path),
                "--output",
                str(output),
                "--items",
                "1",
                "--warmup",
                "1",
                "--stub-model",
            ]
            with patch.object(sys, "argv", argv):
                self.assertEqual(0, laptop_parity.main())
            summary = json.loads((output / "laptop-parity.json").read_text())
            items = (output / "laptop-parity-items.jsonl").read_text()
        self.assertEqual(1, summary["paired"]["rows"])
        self.assertEqual(1, summary["paired"]["ties"])
        self.assertEqual("loopback-only", summary["network"]["mode"])
        self.assertIn("machine", summary["hardware"])
        self.assertEqual(0.7, summary["sampler"]["temperature"])
        self.assertEqual(8, summary["sampler"]["draws"])
        self.assertIn('"target":"cat dog"', items)
        self.assertIn("cat dog", items)


if __name__ == "__main__":
    unittest.main()
