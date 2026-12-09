import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from scripts.keystroke_sim import simulate_unigram_keyboard

from evaluation.jsonl import read_jsonl
from evaluation.panels import tm1_cai_rows, turk_corrected_rows
from evaluation.paper_noise import apply_paper_noise, key_at_point, noisy_letters
from evaluation.repair import simulate_strategy1
from evaluation.run import run
from evaluation.tests.test_protocol import args_for, row_for


class PaperPanelsTest(unittest.TestCase):
    def test_tm1_cai_selects_second_utterance(self) -> None:
        dialogues = [
            {
                "conversation_id": "dlg-test",
                "instruction_id": "pizza-1",
                "utterances": [
                    {"speaker": "USER", "text": "Can I order dinner?"},
                    {"speaker": "ASSISTANT", "text": "Sure, what would you like? Then tell me."},
                    {"speaker": "USER", "text": "Pizza."},
                ],
            },
            {
                "conversation_id": "dlg-train",
                "instruction_id": "pizza-2",
                "utterances": [
                    {"speaker": "USER", "text": "Hello?"},
                    {"speaker": "ASSISTANT", "text": "Hi."},
                ],
            },
        ]
        rows = tm1_cai_rows(dialogues, {"dlg-test"}, {"sure what would you like"})
        self.assertEqual(1, len(rows))
        row = rows[0]
        self.assertEqual("Sure, what would you like?", row["messages"][1]["content"])
        self.assertEqual("s , w w y l", row["meta"]["letters"])
        self.assertEqual("ASSISTANT", row["meta"]["speaker"])
        self.assertEqual("tm1-cai", row["meta"]["panel"])
        self.assertEqual("repeated", row["meta"]["wording"])
        self.assertTrue(row["meta"]["near_duplicate"])
        self.assertIn("A: Can I order dinner?", row["messages"][0]["content"])

    def test_turk_corrected_json_selection(self) -> None:
        document = [
            {
                "dialog": "dlg-1",
                "turns": [
                    {"turn": "Would you like to sit down?"},
                    {"turn": "No, I'm fine standing up. Thanks anyway."},
                ],
            }
        ]
        rows = turk_corrected_rows(json.dumps(document))
        self.assertEqual(1, len(rows))
        self.assertEqual("No, I'm fine standing up.", rows[0]["messages"][1]["content"])
        self.assertEqual("turk-corrected", rows[0]["meta"]["panel"])
        self.assertEqual("CC-BY-4.0", rows[0]["meta"]["license"])

    def test_noise_key_map_and_determinism(self) -> None:
        self.assertEqual("q", key_at_point(0.5, 0.5))
        self.assertEqual("w", key_at_point(1.01, 0.5))
        self.assertEqual("!", key_at_point(9.5, 1.5))
        self.assertEqual("?", key_at_point(20.0, 20.0))
        first = noisy_letters("a b c", 42)
        self.assertEqual(first, noisy_letters("a b c", 42))
        self.assertEqual("a b c", noisy_letters("a b c", 42, sigma=0.0))
        rows = [row_for("I go.", "i g")]
        noisy, stats = apply_paper_noise(rows, seed=42)
        self.assertEqual(noisy, apply_paper_noise(rows, seed=42)[0])
        self.assertIn("Letters: ", noisy[0]["messages"][0]["content"])
        self.assertEqual(rows[0]["meta"]["letters"], noisy[0]["meta"]["clean_letters"])
        self.assertIn(stats["changed_rows"], {0, 1})

    def test_strategy1_hand_worked_presses_and_stop(self) -> None:
        calls = []

        def query(letters):
            calls.append(letters)
            return ["Go home."] if letters.endswith("h o") else ["Go store."]

        result = simulate_strategy1(
            "Go home.",
            "g h",
            ["Go store."],
            query,
            lambda target, candidate: target == candidate,
            3,
            4,
        )
        self.assertTrue(result["success"])
        self.assertEqual(1, result["success_step"])
        self.assertEqual(3, result["key_presses"])
        self.assertEqual(4, result["actions"])
        self.assertEqual(8, result["target_characters"])
        self.assertAlmostEqual(0.5, result["keystroke_saving"])
        self.assertEqual(["g h o"], calls)

    def test_strategy1_fake_server_writes_counts(self) -> None:
        class RepairHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                data = json.dumps({"data": [{"id": "mock"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                letters = payload["messages"][-1]["content"].rsplit("\nLetters: ", 1)[1]
                text = "I zero." if letters == "i z e" else "I zoom."
                choices = [{"message": {"content": text}, "finish_reason": "stop"} for _ in range(int(payload["n"]))]
                data = json.dumps({"choices": choices}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = ThreadingHTTPServer(("127.0.0.1", 0), RepairHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        port = server.server_address[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = root / "items.jsonl"
            items.write_text(json.dumps(row_for("I zero.", "i z")) + "\n", encoding="utf-8")
            run(args_for(root, items, port, draws=2, repair_sim="strategy1", repair_max_steps=4))
            item = read_jsonl(root / "out" / "per-item.jsonl")[0]
            for key in ("top3", "top5"):
                result = item["repair_sim"]["runs"][key]
                self.assertTrue(result["success"])
                self.assertEqual(1, result["success_step"])
                self.assertEqual(3, result["key_presses"])
                self.assertEqual(4, result["actions"])
                self.assertEqual("i z e", result["steps"][0]["letters"])
        server.shutdown()
        thread.join(timeout=5)

    def test_unigram_keyboard_hand_worked_case(self) -> None:
        result = simulate_unigram_keyboard("Go home.", ["go", "home"], suggestion_limit=3)
        self.assertEqual(5, result["actions"])
        self.assertEqual(8, result["target_characters"])
        self.assertAlmostEqual(0.375, result["keystroke_saving"])
        self.assertEqual(2, result["selected_words"])
        self.assertEqual(0, result["manual_words"])


if __name__ == "__main__":
    unittest.main()
