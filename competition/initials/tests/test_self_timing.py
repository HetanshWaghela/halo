import json
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from competition.initials.aac.controller import AACController
from competition.initials.aac.decoder import StubDecoder
from competition.initials.aac.server import make_server
from competition.initials.evaluation.memory import MemoryStore
from competition.initials.scripts.self_timing import MESSAGES, capture_app, make_schedule, summarize_trials


class SelfTimingTest(unittest.TestCase):
    def test_schedule_is_counterbalanced_and_complete(self):
        trials = make_schedule(list(MESSAGES), 42)
        self.assertEqual(40, len(trials))
        self.assertEqual(20, len({row["message"] for row in trials}))
        for message in MESSAGES:
            rows = [row for row in trials if row["message"] == message]
            self.assertEqual(2, len(rows))
            self.assertEqual({"keyboard", "app"}, {row["method"] for row in rows})
        first_pass = [row for row in trials if row["pass"] == 1]
        self.assertEqual(20, len(first_pass))
        self.assertEqual(10, sum(row["method"] == "keyboard" for row in first_pass))
        self.assertEqual(10, sum(row["method"] == "app" for row in first_pass))

    def test_same_seed_reproduces_schedule(self):
        self.assertEqual(make_schedule(list(MESSAGES), 42), make_schedule(list(MESSAGES), 42))

    def test_capture_app_records_explicit_speech_and_timing_events(self):
        def post(url, body):
            request = urllib.request.Request(
                url,
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=2) as response:
                return json.loads(response.read().decode())

        with tempfile.TemporaryDirectory() as temporary:
            controller = AACController(StubDecoder(), MemoryStore(Path(temporary) / "memory.json"))
            server = make_server("127.0.0.1", 0, controller)
            server_thread = threading.Thread(target=server.serve_forever, daemon=True)
            server_thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_address[1]}"
                ready = threading.Event()
                result_holder = {}

                def run_capture():
                    with mock.patch("builtins.input", lambda _prompt="": (ready.set(), "")[1]):
                        result_holder["result"] = capture_app("I need some help please", base, timeout=5.0)

                capture_thread = threading.Thread(target=run_capture)
                capture_thread.start()
                self.assertTrue(ready.wait(2))
                time.sleep(0.15)
                post(base + "/api/timing/event", {"kind": "key", "details": {"field": "letters", "key": "i"}})
                post(base + "/api/timing/event", {"kind": "list_shown", "details": {"choices": 1, "words": 5}})
                post(base + "/api/draft", {"text": "I need some help please"})
                post(base + "/api/speak", {})
                capture_thread.join(3)
                self.assertFalse(capture_thread.is_alive())
                result = result_holder["result"]
                self.assertTrue(result["exact"])
                self.assertEqual("I need some help please", result["utterance"])
                self.assertEqual(1, result["key_actions"])
                self.assertEqual(1, result["list_reads"])
                self.assertEqual(5, result["suggestion_words_read"])
                self.assertGreaterEqual(result["seconds"], 0.0)
            finally:
                server.shutdown()
                server.server_close()
                server_thread.join(timeout=2)

    def test_summary_by_method(self):
        rows = [
            {"method": "keyboard", "seconds": 10.0, "actions": 20, "list_reads": 0, "suggestion_words_read": 0, "exact": True},
            {"method": "app", "seconds": 20.0, "actions": 8, "list_reads": 2, "suggestion_words_read": 12, "exact": False},
        ]
        output = summarize_trials(rows)
        self.assertEqual(10.0, output["methods"]["keyboard"]["seconds"]["mean"])
        self.assertEqual(8.0, output["methods"]["app"]["actions"]["mean"])
        self.assertEqual(0, output["methods"]["app"]["exact"]["hits"])


if __name__ == "__main__":
    unittest.main()
