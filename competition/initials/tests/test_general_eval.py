import argparse
import json
import tempfile
import threading
import unittest
from pathlib import Path

from competition.initials.evaluation.general import (
    DEFAULT_MAX_TOKENS,
    _response_output,
    check_constraint,
    evaluate_general,
    paired_bootstrap_interval,
    score_answer,
    summarize_categories,
)
from competition.initials.evaluation.mock_server import Handler, serve


def row(row_id, category, letters, answer, scoring, extra=None):
    value = {
        "id": row_id,
        "category": category,
        "prompt": f"test prompt\n\nLetters: {letters}",
        "answer": answer,
        "scoring": scoring,
    }
    if extra:
        value.update(extra)
    return value


def choice_row(answer="precipitation"):
    prompt = (
        "What causes rain?\n\n"
        "Choices: (A) evaporation (B) condensation (C) precipitation (D) clouds\n\n"
        "Answer with only the correct choice text."
    )
    return {
        "id": "knowledge-test",
        "category": "knowledge",
        "prompt": prompt,
        "answer": answer,
        "scoring": "containment",
    }


def speedometer_row():
    prompt = (
        "What measures miles per hour?\n\n"
        "Choices: (A) visibility (B) a ruler (C) a speedometer (D) a microscope\n\n"
        "Answer with only the correct choice text."
    )
    return {
        "id": "knowledge-article",
        "category": "knowledge",
        "prompt": prompt,
        "answer": "a speedometer",
        "scoring": "containment",
    }


class GeneralEvalTest(unittest.TestCase):
    def test_numeric_modes(self):
        self.assertTrue(score_answer("42", "42", "numeric"))
        self.assertTrue(score_answer("because 2 + 3 = 5", "5", "last_numeric"))
        self.assertFalse(score_answer("51", "5", "numeric"))
        self.assertFalse(score_answer("the answer is 5 then 6", "5", "last_numeric"))

    def test_default_answer_length_cap_is_1024(self):
        self.assertEqual(DEFAULT_MAX_TOKENS, 1024)

    def test_response_output_marks_length_cap_hits(self):
        def response(finish_reason, completion_tokens=0):
            choice = {"message": {"role": "assistant", "content": "partial answer"}}
            if finish_reason is not None:
                choice["finish_reason"] = finish_reason
            return {"choices": [choice], "usage": {"completion_tokens": completion_tokens}}

        self.assertEqual(_response_output(response("length"), 64), ("partial answer", True))
        self.assertEqual(_response_output(response("stop"), 64), ("partial answer", False))
        self.assertEqual(_response_output(response(None, 64), 64), ("partial answer", True))
        self.assertEqual(_response_output(response(None, 63), 64), ("partial answer", False))

    def test_cap_hits_are_counted_per_model_and_category(self):
        rows = [
            {
                "category": "arithmetic",
                "base_correct": True,
                "tuned_correct": False,
                "base_cap_hit": True,
                "tuned_cap_hit": False,
            },
            {
                "category": "arithmetic",
                "base_correct": False,
                "tuned_correct": True,
                "base_cap_hit": False,
                "tuned_cap_hit": True,
            },
            {
                "category": "knowledge",
                "base_correct": True,
                "tuned_correct": True,
            },
        ]
        categories, _, _ = summarize_categories(rows, 42, 2.0)
        self.assertEqual(categories["arithmetic"]["base_cap_hits"], 1)
        self.assertEqual(categories["arithmetic"]["tuned_cap_hits"], 1)
        self.assertEqual(categories["arithmetic"]["base_cap_hit_records"], 2)
        self.assertEqual(categories["arithmetic"]["tuned_cap_hit_records"], 2)
        self.assertEqual(categories["knowledge"]["base_cap_hits"], 0)
        self.assertEqual(categories["knowledge"]["tuned_cap_hits"], 0)
        self.assertEqual(categories["knowledge"]["base_cap_hit_records"], 0)
        self.assertEqual(categories["knowledge"]["tuned_cap_hit_records"], 0)

    def test_containment_json_and_tool_call(self):
        self.assertTrue(
            score_answer("The answer is local weather conditions.", "local weather conditions", "containment")
        )
        self.assertTrue(score_answer('{"b": 2, "a": 1}', '{"a":1,"b":2}', "json"))
        self.assertTrue(
            score_answer('{"name":"f","arguments":{"x":1}}.', '{"arguments":{"x":1},"name":"f"}', "tool_call")
        )

    def test_knowledge_correct_choice_letters(self):
        row = choice_row()
        for output in ("C", "(C)", "C.", "C)", "c"):
            with self.subTest(output=output):
                self.assertTrue(score_answer(output, "precipitation", "containment", row))

    def test_knowledge_choice_letter_with_text(self):
        row = choice_row()
        for output in ("C precipitation", "(C) precipitation", "C. precipitation", "C) precipitation"):
            with self.subTest(output=output):
                self.assertTrue(score_answer(output, "precipitation", "containment", row))

    def test_knowledge_wrong_or_repeated_choice_letter(self):
        row = choice_row()
        for output in ("B", "(B) precipitation", "C B", "(C) (B) precipitation"):
            with self.subTest(output=output):
                self.assertFalse(score_answer(output, "precipitation", "containment", row))

    def test_knowledge_choice_text_alone(self):
        self.assertTrue(score_answer("precipitation", "precipitation", "containment", choice_row()))
        self.assertTrue(score_answer("The answer is precipitation.", "precipitation", "containment", choice_row()))
        self.assertTrue(score_answer("X precipitation", "precipitation", "containment", choice_row()))

    def test_knowledge_single_letter_word_scores_by_text(self):
        row = speedometer_row()
        self.assertTrue(score_answer("A speedometer", "a speedometer", "containment", row))
        self.assertFalse(score_answer("A ruler", "a speedometer", "containment", row))
        self.assertFalse(score_answer("(B) a speedometer", "a speedometer", "containment", row))

    def test_ifeval_constraints(self):
        self.assertTrue(check_constraint("no commas here", {"type": "punctuation:no_comma"}))
        self.assertTrue(
            check_constraint(
                "one two three", {"type": "length_constraints:number_words", "relation": "at least", "num_words": 3}
            )
        )
        self.assertTrue(
            check_constraint("* one\n* two", {"type": "detectable_format:number_bullet_lists", "num_bullets": 2})
        )
        self.assertTrue(
            check_constraint(
                "first\n***\nsecond", {"type": "length_constraints:number_paragraphs", "num_paragraphs": 2}
            )
        )
        self.assertTrue(check_constraint("lower case", {"type": "change_case:english_lowercase"}))
        self.assertTrue(check_constraint("UPPER CASE", {"type": "change_case:english_capital"}))
        self.assertTrue(check_constraint("The end.", {"type": "startend:end_checker", "end_phrase": "The end."}))
        self.assertTrue(check_constraint('"quoted"', {"type": "startend:quotation"}))
        self.assertTrue(score_answer("anything", "", "ifeval", {"checks": []}))
        self.assertFalse(score_answer("anything", "", "ifeval", {"checks": [{"type": "unknown"}]}))

    def test_paired_bootstrap_is_deterministic(self):
        rows = [{"base_correct": index % 2 == 0, "tuned_correct": index % 3 == 0} for index in range(20)]
        self.assertEqual(paired_bootstrap_interval(rows, 42, "x"), paired_bootstrap_interval(rows, 42, "x"))

    def test_mock_server_end_to_end_and_tool_payload(self):
        with Handler.state.lock:
            Handler.state.requests.clear()
        server = serve("127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            rows = [
                row("a", "arithmetic", "42", "42", "numeric"),
                row("k", "knowledge", "alpha beta", "alpha beta", "containment"),
                row("i", "instruction", "z", "{}", "ifeval", {"checks": [{"type": "punctuation:no_comma"}]}),
                row(
                    "t",
                    "tool",
                    '{"name":"f","arguments":{}}',
                    '{"name":"f","arguments":{}}',
                    "tool_call",
                    {"tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]},
                ),
            ]
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                input_path = root / "general.jsonl"
                input_path.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")
                args = argparse.Namespace(
                    input=input_path,
                    base_model="base",
                    tuned_model="tuned",
                    output_dir=root / "out",
                    seed=42,
                    endpoint=f"http://127.0.0.1:{port}",
                    workers=2,
                    timeout=10.0,
                    max_tokens=64,
                    max_items=None,
                    fail_drop=2.0,
                )
                summary = evaluate_general(args)
                self.assertTrue(summary["passes"])
                self.assertEqual(set(summary["categories"]), {"arithmetic", "knowledge", "instruction", "tool"})
                self.assertEqual(summary["max_tokens"], 64)
                self.assertEqual(summary["cap_hits"], {"base": 0, "tuned": 0})
                for data in summary["categories"].values():
                    self.assertEqual(data["base_cap_hits"], 0)
                    self.assertEqual(data["tuned_cap_hits"], 0)
                    self.assertEqual(data["base_cap_hit_records"], 1)
                    self.assertEqual(data["tuned_cap_hit_records"], 1)
            with Handler.state.lock:
                self.assertEqual(8, len(Handler.state.requests))
                self.assertTrue(all(request["max_tokens"] == 64 for request in Handler.state.requests))
                native = [
                    request
                    for request in Handler.state.requests
                    if request.get("model") == "base" and request.get("tools")
                ]
                self.assertEqual(1, len(native))
                self.assertIn("chat_template_kwargs", native[0])
                self.assertEqual(0.0, native[0]["temperature"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
            with Handler.state.lock:
                Handler.state.requests.clear()


if __name__ == "__main__":
    unittest.main()
