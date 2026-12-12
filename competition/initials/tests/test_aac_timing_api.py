import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from competition.initials.aac.controller import AACController
from competition.initials.aac.decoder import StubDecoder
from competition.initials.aac.server import make_server
from competition.initials.evaluation.memory import MemoryStore


def post(url, body):
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=2) as response:
        return json.loads(response.read().decode())


def get(url):
    with urllib.request.urlopen(url, timeout=2) as response:
        return json.loads(response.read().decode())


class AACTimingApiTest(unittest.TestCase):

    def test_empty_memory_file_is_treated_as_a_new_store(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "memory.json"
            path.touch()
            store = MemoryStore(path)
            self.assertEqual([], store.entries())

    def test_timing_reset_event_and_conversation_reset(self):
        with tempfile.TemporaryDirectory() as temporary:
            controller = AACController(StubDecoder(), MemoryStore(Path(temporary) / "memory.json"))
            server = make_server("127.0.0.1", 0, controller)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_address[1]}"
                self.assertTrue(post(base + "/api/timing/event", {"kind": "key", "details": {"key": "s"}})["ok"])
                timing = get(base + "/api/timing")["timing"]
                self.assertEqual(1, len(timing["events"]))
                self.assertEqual("key", timing["events"][0]["kind"])
                controller.type_letters("s")
                self.assertTrue(post(base + "/api/reset", {})["ok"])
                state = get(base + "/api/state")["state"]
                self.assertEqual("", state["letters_input"])
                self.assertTrue(post(base + "/api/timing/reset", {})["ok"])
                self.assertEqual([], get(base + "/api/timing")["timing"]["events"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
