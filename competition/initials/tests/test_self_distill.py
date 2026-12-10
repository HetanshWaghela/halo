import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

from competition.initials.data.build import generated_split_files
from competition.initials.evaluation.jsonl import read_jsonl, write_jsonl
from competition.initials.evaluation.mock_server import Handler, MockState
from competition.initials.scripts.self_distill import (
    distill,
    evaluate_candidate,
    selectable,
    stratified_split,
    verification_summary,
)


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
        count = int(payload.get("n", 1))
        temperature = float(payload.get("temperature", 0.0))

        def answer_for(sampled):
            finish = "stop"
            if "length-case" in content:
                return "truncated answer", "length"
            if "empty-case" in content:
                return "", finish
            if "thinking-case" in content:
                return "<|think|>scratch<|think|> answer", finish
            if not sampled:
                if "math-greedy" in content:
                    return "42", finish
                if "math-sample" in content or "math-first-sample" in content or "math-none" in content:
                    return "41", finish
                if "math-free-greedy" in content:
                    return "The total starts at 41 but ends at 42", finish
                if "cf-pass-sample" in content or "cf-none-pass" in content:
                    return "a failing, answer", finish
                if "cf-pass-greedy" in content:
                    return "a clean answer", finish
                return f"Base answer to {content}", finish
            if "math-greedy" in content:
                return "41", finish
            if "math-sample" in content:
                return ["41 again", "42"][min(sampled - 1, 1)], finish
            if "math-first-sample" in content:
                return ["42 first and 43 later", "42"][min(sampled - 1, 1)], finish
            if "math-free-greedy" in content:
                return "41", finish
            if "math-none" in content:
                return ["42 then 41", "no number"][min(sampled - 1, 1)], finish
            if "cf-pass-sample" in content:
                return ["another failing, answer", "a clean answer"][min(sampled - 1, 1)], finish
            if "cf-none-pass" in content:
                return "a failing, answer", finish
            return "a sampled, answer", finish

        choices = []
        for index in range(count):
            answer, finish = answer_for(index + 1 if temperature else 0)
            choices.append(
                {"index": index, "message": {"role": "assistant", "content": answer}, "finish_reason": finish}
            )
        self._send(
            200,
            {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": str(payload.get("model", "test-model")),
                "choices": choices,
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


def math_prompt_row(row_id, source, content, scoring, variant):
    row = prompt_row(row_id, source, content)
    row["answer"] = "42"
    row["scoring"] = scoring
    row["meta"]["variant"] = variant
    return row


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
            self.assertNotIn("output_stem", manifest)
            self.assertNotIn("samples", manifest["settings"])
            self.assertNotIn("verify", manifest["settings"])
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
            generated_rows = [
                json.loads(line)
                for line in (fresh_output / "general-sd.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            generated_split_files(generated_rows, rebuilt, {"pilot5": 2, "pilot20": 4})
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

    def test_constraint_verification_prefers_greedy_then_first_passing_sample(self):
        def row(row_id, content):
            value = prompt_row(row_id, "oasst2", content)
            value["checks"] = [{"type": "punctuation:no_comma"}]
            return value

        specs = [
            row("c01", "cf-pass-greedy question"),
            row("c02", "cf-pass-sample question"),
            row("c03", "cf-none-pass question"),
            row("c04", "length-case question"),
            row("c05", "empty-case question"),
            row("c06", "thinking-case question"),
            row("c07", "render-case question"),
        ]
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            manifests = []
            outputs = []
            for directory in (Path(first), Path(second)):
                input_path = directory / "constraint-prompts.jsonl"
                write_jsonl(input_path, specs)
                output = directory / "out"
                manifest = distill(
                    input_path,
                    output,
                    self.endpoint,
                    "test-model",
                    "test-revision",
                    None,
                    workers=3,
                    batch_size=4,
                    samples=2,
                    temperature=0.7,
                    verify="constraint",
                    renderer=LengthRenderer(),
                )
                manifests.append(manifest)
                outputs.append(output)
            manifest = manifests[0]
            output = outputs[0]
            rows = read_jsonl(output / "general-cf.jsonl")
            drops = read_jsonl(output / "general-cf-dropped.jsonl")
            self.assertEqual([row["id"] for row in rows], ["c01", "c02"])
            self.assertEqual(rows[0]["messages"][-1]["content"], "a clean answer")
            self.assertEqual(rows[1]["messages"][-1]["content"], "a clean answer")
            verification0 = rows[0]["meta"]["verification"]
            verification1 = rows[1]["meta"]["verification"]
            self.assertTrue(verification0["candidates"][0]["selected"])
            self.assertFalse(verification1["candidates"][0]["selected"])
            self.assertTrue(verification1["candidates"][2]["selected"])
            self.assertEqual(rows[0]["meta"]["checks"], [{"type": "punctuation:no_comma"}])
            reasons = {drop["id"]: drop["reason"] for drop in drops}
            self.assertEqual(
                reasons,
                {
                    "c03": "constraint_failed",
                    "c04": "length",
                    "c05": "empty_answer",
                    "c06": "thinking_tags",
                    "c07": "over_max_rendered_tokens",
                },
            )
            families = manifest["verification"]["families"]["punctuation:no_comma"]
            self.assertEqual(families["prompts"], 7)
            self.assertEqual(families["answers"], 12)
            self.assertEqual(families["passing"], 3)
            self.assertEqual(manifest["verification"]["selected_by"], {"greedy": 1, "sample": 1})
            self.assertEqual(manifest["output_stem"], "general-cf")
            self.assertEqual(
                (outputs[0] / "general-cf.jsonl").read_bytes(), (outputs[1] / "general-cf.jsonl").read_bytes()
            )
            requests = list(DistillHandler.state.requests)
            self.assertTrue(any(request["n"] == 2 and request["temperature"] == 0.7 for request in requests))
            self.assertTrue(any(request["n"] == 1 and request["temperature"] == 0.0 for request in requests))

    def test_gsm8k_verification_prefers_correct_greedy_then_first_correct_sample(self):
        specs = [
            math_prompt_row("m01", "gsm8k-numeric", "math-greedy question", "numeric", "numeric-only"),
            math_prompt_row("m02", "gsm8k-numeric", "math-sample question", "numeric", "numeric-only"),
            math_prompt_row("m03", "gsm8k-numeric", "math-first-sample question", "numeric", "numeric-only"),
            math_prompt_row("m04", "gsm8k-free", "math-free-greedy question", "last_numeric", "free-response"),
            math_prompt_row("m05", "gsm8k-free", "math-none question", "last_numeric", "free-response"),
        ]
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            manifests = []
            outputs = []
            for directory in (Path(first), Path(second)):
                input_path = directory / "gsm8k-prompts.jsonl"
                write_jsonl(input_path, specs)
                output = directory / "out"
                manifest = distill(
                    input_path,
                    output,
                    self.endpoint,
                    "test-model",
                    "test-revision",
                    None,
                    workers=3,
                    batch_size=4,
                    samples=2,
                    temperature=0.7,
                    verify="gsm8k",
                    renderer=LengthRenderer(),
                )
                manifests.append(manifest)
                outputs.append(output)

            manifest = manifests[0]
            output = outputs[0]
            rows = read_jsonl(output / "general-math.jsonl")
            drops = read_jsonl(output / "general-math-dropped.jsonl")
            self.assertEqual([row["id"] for row in rows], ["m01", "m02", "m03", "m04"])
            self.assertEqual(rows[0]["messages"][-1]["content"], "42")
            self.assertEqual(rows[1]["messages"][-1]["content"], "42")
            self.assertEqual(rows[2]["messages"][-1]["content"], "42 first and 43 later")
            self.assertEqual(rows[3]["messages"][-1]["content"], "The total starts at 41 but ends at 42")
            self.assertNotIn("answer", rows[0])
            self.assertNotIn("scoring", rows[0])

            verification1 = rows[0]["meta"]["verification"]
            verification2 = rows[1]["meta"]["verification"]
            verification3 = rows[2]["meta"]["verification"]
            self.assertTrue(verification1["candidates"][0]["selected"])
            self.assertFalse(verification2["candidates"][0]["correct"])
            self.assertTrue(verification2["candidates"][2]["selected"])
            self.assertTrue(verification3["candidates"][1]["selected"])
            self.assertEqual(verification1["variant"], "numeric-only")
            self.assertEqual(rows[3]["meta"]["verification"]["variant"], "free-response")

            self.assertEqual([drop["id"] for drop in drops], ["m05"])
            self.assertEqual(drops[0]["reason"], "incorrect_answer")
            self.assertEqual(manifest["output_stem"], "general-math")
            variants = manifest["verification"]["variants"]
            self.assertEqual(variants["numeric-only"]["prompts"], 3)
            self.assertEqual(variants["numeric-only"]["rows"], 3)
            self.assertEqual(variants["numeric-only"]["row_rate"], 1.0)
            self.assertEqual(variants["numeric-only"]["correct_candidates"], 4)
            self.assertEqual(variants["free-response"]["prompts"], 2)
            self.assertEqual(variants["free-response"]["rows"], 1)
            self.assertEqual(variants["free-response"]["row_rate"], 0.5)
            self.assertEqual(manifest["verification"]["selected_by"], {"greedy": 2, "sample": 2})
            self.assertEqual(
                (outputs[0] / "general-math.jsonl").read_bytes(), (outputs[1] / "general-math.jsonl").read_bytes()
            )
            self.assertEqual(
                (outputs[0] / "general-math-dropped.jsonl").read_bytes(),
                (outputs[1] / "general-math-dropped.jsonl").read_bytes(),
            )

    def test_gsm8k_existing_drop_rules_take_precedence_over_correctness(self):
        prompt = math_prompt_row("m01", "gsm8k-numeric", "math question", "numeric", "numeric-only")
        cases = [
            ("42", "length", 1600, "length", False),
            ("<think>42</think>", "stop", 1600, "thinking_tags", False),
            ("", "stop", 1600, "empty_answer", False),
            ("42", "stop", 9, "over_max_rendered_tokens", True),
        ]
        for answer, finish_reason, max_rendered_tokens, reason, correct in cases:
            with self.subTest(reason=reason):
                candidate = evaluate_candidate(
                    prompt,
                    "greedy",
                    answer,
                    finish_reason,
                    LengthRenderer(),
                    max_rendered_tokens,
                    {},
                    "gsm8k",
                )
                self.assertEqual(candidate["reason"], reason)
                self.assertEqual(candidate["correct"], correct)
                self.assertFalse(selectable(candidate, "gsm8k"))

    def test_mixed_verification_checks_only_rows_that_declare_checks(self):
        plain = {
            "id": "ip1",
            "messages": [{"role": "user", "content": "What does VPN mean?"}],
            "meta": {"prompt_kind": "acronym"},
        }
        constrained = {
            "id": "ip2",
            "messages": [{"role": "user", "content": "Answer without commas."}],
            "checks": [{"type": "punctuation:no_comma"}],
            "meta": {"prompt_kind": "constraint"},
        }
        renderer = LengthRenderer()
        plain_candidate = evaluate_candidate(plain, "greedy", "a normal answer", "stop", renderer, 1024, {}, "mixed")
        self.assertTrue(selectable(plain_candidate, "mixed"))
        constrained_candidate = evaluate_candidate(
            constrained, "greedy", "a bad, answer", "stop", renderer, 1024, {}, "mixed"
        )
        self.assertFalse(selectable(constrained_candidate, "mixed"))

    def test_mixed_verification_summary_counts_unchecked_prompts(self):
        detail = {
            "checks": [],
            "candidates": [
                {
                    "name": "greedy",
                    "drop_reason": None,
                    "scored": True,
                    "rendered_tokens": 20,
                    "constraints": {},
                    "correct": False,
                    "selected": True,
                }
            ],
        }
        rows = [{"id": "ip1", "meta": {"verification": detail}}]
        summary = verification_summary(rows, [], 1, 0.7, mode="mixed")
        self.assertEqual("mixed", summary["mode"])
        self.assertEqual(1, summary["unchecked_prompts"])
        self.assertEqual(0, summary["constraint_checked_candidates"])
        self.assertEqual(1, summary["passing_candidates"])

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
