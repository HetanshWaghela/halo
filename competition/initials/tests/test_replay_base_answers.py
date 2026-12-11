import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from competition.initials.evaluation.jsonl import read_jsonl, write_jsonl
from competition.initials.scripts.replay_base_answers import (
    BASE_REVISION,
    evaluate_candidate,
    generate_answers,
    payload,
    response_hit_cap,
)


class ReplayHandler(BaseHTTPRequestHandler):
    requests = []

    def log_message(self, _format, *args):
        return

    def send_json(self, status, value):
        body = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/server_info" or self.path == "/version":
            self.send_json(200, {"version": "0.0-test"})
        else:
            self.send_json(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.endswith("/chat/completions"):
            self.send_json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).requests.append(request)
        content = request["messages"][-1]["content"]
        temperature = float(request["temperature"])
        finish = "stop"
        if "loop-case" in content:
            answer = " ".join(["loop"] * 12)
        elif "rule-pass" in content and temperature == 0.7:
            answer = "A lantern lights the careful plan."
        elif "plain-case" in content:
            answer = "VPN stands for a virtual private network."
        else:
            answer = "This answer does not name the required object."
        self.send_json(
            200,
            {
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": finish}
                ],
                "usage": {"completion_tokens": 10},
            },
        )


class SmallRenderer:
    def count(self, messages):
        return 20


def prompt(row_id, content, kind, checks=None):
    row = {
        "id": row_id,
        "source": "instruction-replay",
        "messages": [{"role": "user", "content": content}],
        "meta": {"license": "CC0-1.0", "group": row_id, "prompt_kind": kind},
    }
    if checks is not None:
        row["checks"] = checks
    return row


class ReplayBaseAnswersTest(unittest.TestCase):
    def setUp(self):
        ReplayHandler.requests = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), ReplayHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.endpoint = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def test_payload_matches_general_check_settings(self):
        row = prompt("p", "question", "acronym")
        greedy = payload(row, "model", 42, 0.0, 1024)
        sampled = payload(row, "model", 42, 0.7, 1024)
        for request, temperature in ((greedy, 0.0), (sampled, 0.7)):
            self.assertEqual(temperature, request["temperature"])
            self.assertEqual(1, request["n"])
            self.assertEqual(1.0, request["top_p"])
            self.assertEqual(1024, request["max_tokens"])
            self.assertEqual(42, request["seed"])
            self.assertEqual({"enable_thinking": False}, request["chat_template_kwargs"])

    def test_completion_token_count_at_the_cap_counts_as_a_cap_hit(self):
        response = {
            "choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 1024},
        }
        self.assertTrue(response_hit_cap(response, "stop", 1024))
        self.assertFalse(response_hit_cap(response, "stop", 1025))
        candidate = evaluate_candidate(
            prompt("p", "question", "acronym"),
            "test",
            "answer",
            "stop",
            SmallRenderer(),
            1024,
            {},
            cap_hit=response_hit_cap(response, "stop", 1024),
        )
        self.assertEqual("length_cap", candidate["drop_reason"])

    def test_looping_candidate_is_dropped_before_rule_scoring(self):
        row = prompt("p", "question", "rule", [{"type": "keywords:existence", "keywords": ["loop"]}])
        candidate = evaluate_candidate(
            row,
            "test",
            " ".join(["loop"] * 12),
            "stop",
            SmallRenderer(),
            1024,
            {},
        )
        self.assertEqual("repeated_8gram", candidate["drop_reason"])
        self.assertEqual({}, candidate["constraint_results"])

    def test_two_temperature_samples_are_verified_and_selected(self):
        required = [{"type": "keywords:existence", "keywords": ["lantern"]}]
        rows = [
            prompt("rule-pass", "rule-pass please", "rule", required),
            prompt("rule-never", "rule-never please", "rule", required),
            prompt("plain", "plain-case VPN", "acronym"),
            prompt("loop", "loop-case", "letter-list"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "prompts.jsonl"
            write_jsonl(input_path, rows)
            manifest = generate_answers(
                input_path,
                root / "out",
                self.endpoint,
                "test-model",
                BASE_REVISION,
                None,
                workers=1,
                batch_size=2,
                renderer=SmallRenderer(),
            )
            kept = read_jsonl(root / "out" / "instruction-replay-answers.jsonl")
            dropped = read_jsonl(root / "out" / "instruction-replay-answers-dropped.jsonl")
            self.assertEqual(["rule-pass", "plain"], [row["id"] for row in kept])
            self.assertEqual(["loop", "rule-never"], sorted(row["id"] for row in dropped))
            self.assertEqual(4, manifest["counts"]["rows"] + manifest["counts"]["dropped"])
            self.assertEqual(2, manifest["counts"]["rows"])
            selected = (kept[0]["meta"]["verification"]["candidates"])[1]
            self.assertEqual("temperature-0.7", selected["name"])
            self.assertTrue(selected["selected"])
            self.assertEqual(BASE_REVISION, kept[0]["meta"]["model_revision"])
            self.assertEqual("", kept[-1]["meta"]["letters"])

            requests = list(ReplayHandler.requests)
            self.assertEqual(8, len(requests))
            self.assertEqual([0.0, 0.7] * 4, [float(request["temperature"]) for request in requests])
            for request in requests:
                self.assertEqual(1, request["n"])
                self.assertEqual(1024, request["max_tokens"])
                self.assertEqual({"enable_thinking": False}, request["chat_template_kwargs"])


if __name__ == "__main__":
    unittest.main()
