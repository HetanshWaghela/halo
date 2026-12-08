import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

from competition.initials.data.build import generated_split_files
from competition.initials.evaluation.jsonl import read_jsonl, write_jsonl
from competition.initials.evaluation.mock_server import Handler, MockState
from competition.initials.scripts.self_distill import distill, stratified_split


class DistillHandler(Handler):
    state = MockState()

    def do_GET(self):
        if self.path == "/server_info":
            self._send(200, {"vllm_env": {"VLLM_HALO_PATCHES": "0.0-test|test-patch"}})
        elif self.path == "/version":
            self._send(200, {"version": "wrong-version"})
        else:
            super().do_GET()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except json.JSONDecodeError:
            self._send(400, {"error": "invalid JSON"})
            return
        if not self.path.endswith("/chat/completions"):
            self._send(404, {"error": "not found"})
            return
        with self.state.lock:
            self.state.requests.append(payload)
        content = str(payload["messages"][-1]["content"])
        finish = "stop"
        if "length-case" in content:
            answer, finish = "truncated answer", "length"
        elif "empty-case" in content:
            answer = ""
        elif "thinking-case" in content:
            answer = "<|think|>scratch<|think|> answer"
        else:
            answer = f"Base answer to {content}"
        self._send(
            200,
            {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": str(payload.get("model", "test-model")),
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": finish}
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            },
        )


class LengthRenderer:
    def count(self, messages):
        return 2000 if any("render-case" in str(message["content"]) for message in messages) else 10


def prompt_row(row_id, source, content):
    licenses = {"oasst2": "Apache-2.0", "gsm8k-numeric": "MIT", "gsm8k-free": "MIT"}
    return {
        "id": row_id,
        "source": source,
        "messages": [{"role": "user", "content": content}],
        "meta": {
            "license": licenses[source],
            "dataset": "test",
            "revision": "test-revision",
            "group": f"group-{row_id}",
        },
    }


def prompt_rows():
    specs = [
        ("p01", "oasst2", "ordinary question"),
        ("p02", "gsm8k-numeric", "length-case question"),
        ("p03", "gsm8k-free", "empty-case question"),
        ("p04", "oasst2", "thinking-case question"),
        ("p05", "gsm8k-numeric", "render-case question"),
        ("p06", "gsm8k-free", "free question"),
        ("p07", "oasst2", "follow up"),
        ("p08", "oasst2", "another follow up"),
        ("p09", "gsm8k-numeric", "numeric question"),
        ("p10", "gsm8k-free", "second free question"),
    ]
    return [prompt_row(*spec) for spec in specs]


class SelfDistillTest(unittest.TestCase):
    def setUp(self):
        DistillHandler.state = MockState()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), DistillHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.endpoint = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def run_distill(self, root: Path, max_items=None, split_sizes=None):
        input_path = root / "prompts.jsonl"
        write_jsonl(input_path, prompt_rows())
        output = root / "out"
        manifest = distill(
            input_path,
            output,
            self.endpoint,
            "test-model",
            "test-revision",
            None,
            workers=3,
            batch_size=3,
            split_sizes=split_sizes or {"pilot5": 2, "pilot20": 4},
            max_items=max_items,
            renderer=LengthRenderer(),
        )
        return input_path, output, manifest

    def test_mock_server_format_payload_and_drop_rules(self):
        with tempfile.TemporaryDirectory() as directory:
            _input_path, output, manifest = self.run_distill(Path(directory))
            rows = read_jsonl(output / "general-sd.jsonl")
            drops = read_jsonl(output / "general-sd-dropped.jsonl")
            self.assertEqual(len(rows), 6)
            self.assertEqual(len(drops), 4)
            self.assertEqual([row["id"] for row in rows], ["p01", "p06", "p07", "p08", "p09", "p10"])
            self.assertEqual(
                {row["reason"] for row in drops},
                {"length", "empty_answer", "thinking_tags", "over_max_rendered_tokens"},
            )
            row = rows[0]
            self.assertEqual(row["messages"][-1]["role"], "assistant")
            self.assertTrue(row["messages"][-1]["content"].startswith("Base answer to"))
            self.assertEqual(row["meta"]["split"], "train")
            self.assertEqual(row["meta"]["model"], "test-model")
            self.assertEqual(row["meta"]["model_revision"], "test-revision")
            self.assertTrue(row["meta"]["distilled"])
            self.assertEqual(manifest["server"]["vllm_version"], "0.0-test")
            self.assertEqual(manifest["server"]["vllm_halo_patches"], "0.0-test|test-patch")
            self.assertEqual(len(read_jsonl(output / "general-sd-pilot5.jsonl")), 2)
            self.assertEqual(len(read_jsonl(output / "general-sd-pilot20.jsonl")), 4)

            requests = list(DistillHandler.state.requests)
            self.assertEqual(len(requests), 10)
            for request in requests:
                self.assertEqual(request["temperature"], 0.0)
                self.assertEqual(request["max_tokens"], 1024)
                self.assertEqual(request["chat_template_kwargs"], {"enable_thinking": False})
                self.assertEqual(request["n"], 1)

    def test_resume_and_deterministic_outputs(self):
        with (
            tempfile.TemporaryDirectory() as first,
            tempfile.TemporaryDirectory() as second,
            tempfile.TemporaryDirectory() as resumed,
        ):
            _fresh_input, fresh_output, _fresh = self.run_distill(Path(first))
            _repeat_input, repeat_output, _repeat = self.run_distill(Path(second))
            self.assertEqual(
                (fresh_output / "general-sd.jsonl").read_bytes(), (repeat_output / "general-sd.jsonl").read_bytes()
            )
            self.assertEqual(
                (fresh_output / "general-sd-pilot20.jsonl").read_bytes(),
                (repeat_output / "general-sd-pilot20.jsonl").read_bytes(),
            )
            rebuilt = Path(second) / "rebuilt"
            rebuilt.mkdir()
            generated_split_files(
                (fresh_output / "general-sd.jsonl").read_bytes(), rebuilt, {"pilot5": 2, "pilot20": 4}
            )
            self.assertEqual(
                (fresh_output / "general-sd-pilot20.jsonl").read_bytes(),
                (rebuilt / "general-sd-pilot20.jsonl").read_bytes(),
            )

            _resume_input, _resume_output, _partial = self.run_distill(
                Path(resumed), max_items=2, split_sizes={"pilot5": 1, "pilot20": 1}
            )
            with open(_resume_output / "general-sd.jsonl", "ab") as handle:
                handle.write(b'{"id":"p03","messages"')
            with DistillHandler.state.lock:
                DistillHandler.state.requests.clear()
            _input, full_output, _full = self.run_distill(Path(resumed))
            with DistillHandler.state.lock:
                resumed_requests = list(DistillHandler.state.requests)
            self.assertEqual(len(resumed_requests), 8)
            self.assertNotIn("ordinary question", str(resumed_requests))
            self.assertNotIn("length-case question", str(resumed_requests))
            self.assertEqual(
                (fresh_output / "general-sd.jsonl").read_bytes(), (full_output / "general-sd.jsonl").read_bytes()
            )
            self.assertEqual(
                (fresh_output / "general-sd-dropped.jsonl").read_bytes(),
                (full_output / "general-sd-dropped.jsonl").read_bytes(),
            )

    def test_stratified_split_is_deterministic_and_keeps_source_order(self):
        rows = []
        for source, count in (("oasst2", 8), ("gsm8k-numeric", 4), ("gsm8k-free", 4)):
            for index in range(count):
                rows.append({"id": f"{source}-{index}", "meta": {"source": source}})
        first = stratified_split(rows, 42, 8)
        second = stratified_split(rows, 42, 8)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 8)
        self.assertEqual({row["meta"]["source"] for row in first}, {"oasst2", "gsm8k-numeric", "gsm8k-free"})
        smaller = stratified_split(rows, 42, 4)
        larger = stratified_split(rows, 42, 8)
        self.assertTrue({row["id"] for row in smaller}.issubset({row["id"] for row in larger}))


if __name__ == "__main__":
    unittest.main()
