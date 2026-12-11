import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from competition.initials.evaluation.client import ChatServerError
from competition.initials.evaluation.jsonl import read_jsonl, write_jsonl
from competition.initials.scripts.replay_base_answers import (
    BASE_MODEL,
    BASE_REVISION,
    completion_with_retries,
    evaluate_candidate,
    generate_answers,
    payload,
    process_prompt_responses,
    response_hit_cap,
    verification_summary,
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


def completion_response(text, finish="stop", completion_tokens=10):
    return {
        "choices": [{"message": {"content": text}, "finish_reason": finish}],
        "usage": {"completion_tokens": completion_tokens},
    }


def prompt(row_id, content, kind, checks=None):
    row = {
        "id": row_id,
        "source": "instruction-replay",
        "messages": [{"role": "user", "content": content}],
        "meta": {"license": "CC0-1.0", "group": row_id, "prompt_kind": kind},
    }
    if checks is not None:
        row["checks"] = checks
        row["rule_free_task"] = content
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

    def test_invalid_or_missing_rule_free_probe_binding_is_unknown(self):
        rule_prompt = prompt(
            "rule-unknown",
            "write with lantern",
            "rule",
            [{"type": "keywords:existence", "keywords": ["lantern"]}],
        )
        valid = completion_response("A lantern lights the careful plan.")
        probe_cases = [
            ("empty", completion_response("", completion_tokens=1), "empty_answer"),
            ("capped", completion_response("capped answer", finish="length", completion_tokens=1024), "length_cap"),
            ("looping", completion_response(" ".join(["loop"] * 12)), "repeated_8gram"),
            ("thinking", completion_response("<think>hidden</think> answer"), "thinking_tags"),
            ("missing", None, None),
        ]
        unknown_rows = []
        for label, probe, expected_drop in probe_cases:
            with self.subTest(label=label):
                responses = [("temperature-0.0", valid), ("temperature-0.7", valid)]
                if probe is not None:
                    responses.append(("rule-free-temperature-0.0", probe))
                row, drop = process_prompt_responses(
                    rule_prompt, responses, BASE_MODEL, BASE_REVISION, SmallRenderer(), 1024, 1024
                )
                self.assertIsNotNone(row)
                self.assertIsNone(drop)
                unknown_rows.append(row)
                verification = row["meta"]["verification"]
                self.assertIsNone(verification["binding"])
                self.assertNotIn("rule_binding", row["meta"])
                if expected_drop is None:
                    self.assertNotIn("rule_free", verification)
                else:
                    self.assertEqual(expected_drop, verification["rule_free"]["drop_reason"])
        summary = verification_summary(unknown_rows, [])
        self.assertEqual(5, summary["binding_rows"]["unknown"])
        self.assertEqual(5, summary["accepted_rule_distribution"]["binding_rows"]["unknown"])

    def test_valid_rule_free_probe_binding_is_boolean(self):
        rule_prompt = prompt(
            "rule-binding",
            "write with lantern",
            "rule",
            [{"type": "keywords:existence", "keywords": ["lantern"]}],
        )
        valid = completion_response("A lantern lights the careful plan.")
        for probe_answer, expected in (
            ("The object is never named.", True),
            ("A lantern appears in the probe.", False),
        ):
            with self.subTest(expected=expected):
                responses = [
                    ("temperature-0.0", valid),
                    ("temperature-0.7", valid),
                    ("rule-free-temperature-0.0", completion_response(probe_answer)),
                ]
                row, drop = process_prompt_responses(
                    rule_prompt, responses, BASE_MODEL, BASE_REVISION, SmallRenderer(), 1024, 1024
                )
                self.assertIsNotNone(row)
                self.assertIsNone(drop)
                self.assertIs(row["meta"]["verification"]["binding"], expected)
                self.assertIs(row["meta"]["rule_binding"], expected)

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
            self.assertTrue(kept[0]["meta"]["rule_binding"])
            self.assertIn("rule_free", kept[0]["meta"]["verification"])
            self.assertIn("prompt_sha256", kept[0]["meta"])
            self.assertEqual(BASE_REVISION, kept[0]["meta"]["model_revision"])
            self.assertEqual("", kept[-1]["meta"]["letters"])
            self.assertIn("accepted_rule_distribution", manifest["verification"])
            self.assertIn("binding_rows", manifest["verification"]["accepted_rule_distribution"])
            self.assertIn("length_cap_candidates_by_requested_word_minimum", manifest["verification"])

            requests = list(ReplayHandler.requests)
            self.assertEqual(10, len(requests))
            self.assertEqual(6, len([request for request in requests if float(request["temperature"]) == 0.0]))
            self.assertEqual(4, len([request for request in requests if float(request["temperature"]) == 0.7]))
            for request in requests:
                self.assertEqual(1, request["n"])
                self.assertEqual(1024, request["max_tokens"])
                self.assertEqual({"enable_thinking": False}, request["chat_template_kwargs"])

    def test_resume_refuses_a_row_written_under_a_different_prompt_hash(self):
        rows = [prompt("plain", "plain-case VPN", "acronym")]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "prompts.jsonl"
            write_jsonl(input_path, rows)
            generate_answers(
                input_path,
                root / "out",
                self.endpoint,
                "test-model",
                BASE_REVISION,
                None,
                workers=1,
                batch_size=1,
                renderer=SmallRenderer(),
            )
            calls_after_first = len(ReplayHandler.requests)
            changed = [prompt("plain", "plain-case VPN changed", "acronym")]
            write_jsonl(input_path, changed)
            with self.assertRaisesRegex(ValueError, "different prompt hash"):
                generate_answers(
                    input_path,
                    root / "out",
                    self.endpoint,
                    "test-model",
                    BASE_REVISION,
                    None,
                    workers=1,
                    batch_size=1,
                    renderer=SmallRenderer(),
                )
            self.assertEqual(calls_after_first, len(ReplayHandler.requests))

    def test_expected_input_hash_is_enforced_before_any_server_request(self):
        rows = [prompt("plain", "plain-case VPN", "acronym")]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "prompts.jsonl"
            write_jsonl(input_path, rows)
            before = len(ReplayHandler.requests)
            with self.assertRaisesRegex(ValueError, "prompt input sha256 mismatch"):
                generate_answers(
                    input_path,
                    root / "out",
                    self.endpoint,
                    "test-model",
                    BASE_REVISION,
                    None,
                    workers=1,
                    batch_size=1,
                    renderer=SmallRenderer(),
                    expected_input_sha256="0" * 64,
                )
            self.assertEqual(before, len(ReplayHandler.requests))

    def test_transient_requests_get_at_most_two_retries(self):
        class FlakyClient:
            def __init__(self):
                self.calls = 0

            def chat_completion(self, request):
                self.calls += 1
                if self.calls < 3:
                    raise ChatServerError("server returned HTTP 503", status=503, transient=True)
                return {"ok": True}

        client = FlakyClient()
        self.assertEqual({"ok": True}, completion_with_retries(client, {}, max_retries=2))
        self.assertEqual(3, client.calls)

        class PermanentClient:
            def __init__(self):
                self.calls = 0

            def chat_completion(self, request):
                self.calls += 1
                raise ChatServerError("server returned HTTP 400", status=400, transient=False)

        permanent = PermanentClient()
        with self.assertRaises(ChatServerError):
            completion_with_retries(permanent, {}, max_retries=2)
        self.assertEqual(1, permanent.calls)


if __name__ == "__main__":
    unittest.main()
