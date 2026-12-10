import argparse
import json
import tempfile
import threading
import unittest
from pathlib import Path

from evaluation._compat import letters_for, slots_match
from evaluation.jsonl import read_jsonl
from evaluation.mock_server import Handler, serve
from evaluation.panels import abbreviation_length, tm1_user2_rows, turk_dialogue_rows
from evaluation.repair import (
    first_wrong_alpha_run,
    letters_with_spelled_words,
    simulate_strategy1,
    spelled_word_actions,
)
from evaluation.run import completion_draws, load_instructed_examples, run


def row_for(target: str, letters: str, row_id: str = "x") -> dict:
    prompt = f"Conversation so far: (none)\n\nLetters: {letters}"
    return {
        "id": row_id,
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": target}],
        "meta": {"letters": letters, "group": "g", "wording": "new", "noise": "clean"},
    }


def args_for(root: Path, items: Path, port: int, **overrides) -> argparse.Namespace:
    values = {
        "input_file": items,
        "input_sha256": None,
        "answers": None,
        "cache": None,
        "split": "test",
        "max_items": None,
        "output_dir": root / "out",
        "endpoint": f"http://127.0.0.1:{port}",
        "model": "mock",
        "base_model": None,
        "server_command": None,
        "seed": 42,
        "batch_size": 1,
        "workers": 1,
        "timeout": 10.0,
        "wording": None,
        "decode": "free",
        "draws": 8,
        "temperature": 0.7,
        "top_k": None,
        "top_p": 0.9,
        "min_p": 0.0,
        "prompt_variant": "plain",
        "repair_words": 0,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


class ProtocolTest(unittest.TestCase):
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

    def write_items(self, root: Path, rows: list[dict]) -> Path:
        path = root / "items.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_sampler_flags_reach_payload_and_summary(self) -> None:
        port = self.start_server()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = self.write_items(root, [row_for("I have to go to the bathroom.", "i h t g t t b")])
            with Handler.state.lock:
                Handler.state.requests.clear()
            summary = run(args_for(root, items, port, draws=4, temperature=1.2, top_k=7, top_p=0.5, min_p=0.05))
            with Handler.state.lock:
                payload = dict(Handler.state.requests[-1])
            self.assertEqual(4, payload["n"])
            self.assertEqual(1.2, payload["temperature"])
            self.assertEqual(7, payload["top_k"])
            self.assertEqual(0.5, payload["top_p"])
            self.assertEqual(0.05, payload["min_p"])
            self.assertEqual(4, summary["sampler"]["draws"])
            self.assertEqual(1.2, summary["sampler"]["temperature"])
            self.assertEqual(7, summary["sampler"]["top_k"])
            self.assertEqual(0.5, summary["sampler"]["top_p"])
            self.assertEqual(0.05, summary["sampler"]["min_p"])
            self.assertEqual(4, summary["decode"]["draws"])

    def test_large_draw_count_uses_one_request_when_server_allows(self) -> None:
        port = self.start_server()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = self.write_items(root, [row_for("I have to go to the bathroom.", "i h t g t t b")])
            with Handler.state.lock:
                Handler.state.requests.clear()
            run(args_for(root, items, port, draws=128))
            with Handler.state.lock:
                requests = [dict(payload) for payload in Handler.state.requests]
            self.assertEqual(1, len(requests))
            self.assertEqual(128, requests[0]["n"])
            item = read_jsonl(root / "out" / "per-item.jsonl")[0]
            self.assertEqual(1, item["draw_request"]["requests"])
            self.assertFalse(item["draw_request"]["batched"])
            self.assertEqual(128, item["draw_request"]["batch_size"])
            self.assertIn("rendered_prompt_sha256", item["draw_request"])
            self.assertIn("usage", item["draw_request"])

    def test_defaults_keep_plain_single_message_and_are_byte_deterministic(self) -> None:
        port = self.start_server()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = self.write_items(root, [row_for("I have to go to the bathroom.", "i h t g t t b")])
            first = root / "first"
            second = root / "second"
            run(args_for(root, items, port, output_dir=first))
            run(args_for(root, items, port, output_dir=second))
            self.assertEqual((first / "per-item.jsonl").read_bytes(), (second / "per-item.jsonl").read_bytes())
            self.assertEqual((first / "summary.json").read_bytes(), (second / "summary.json").read_bytes())
            with Handler.state.lock:
                payload = dict(Handler.state.requests[-1])
            self.assertEqual(1, len(payload["messages"]))
            self.assertEqual("user", payload["messages"][0]["role"])
            self.assertNotIn("Write the full sentence", payload["messages"][0]["content"])
            self.assertNotIn("top_k", payload)
            self.assertNotIn("min_p", payload)
            self.assertEqual(8, payload["n"])
            self.assertEqual(0.7, payload["temperature"])
            self.assertEqual(0.9, payload["top_p"])

    def test_instructed_prompt_uses_four_train_examples(self) -> None:
        port = self.start_server()
        examples = load_instructed_examples()
        self.assertEqual(4, len(examples))
        self.assertTrue(all(example["split"] == "train" for example in examples))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = self.write_items(root, [row_for("I have to go to the bathroom.", "i h t g t t b")])
            with Handler.state.lock:
                Handler.state.requests.clear()
            summary = run(args_for(root, items, port, prompt_variant="instructed"))
            with Handler.state.lock:
                payload = dict(Handler.state.requests[-1])
            messages = payload["messages"]
            self.assertEqual(9, len(messages))
            self.assertEqual(["user", "assistant"] * 4 + ["user"], [message["role"] for message in messages])
            self.assertTrue(
                messages[-1]["content"].startswith("Write the full sentence meant by the spaced first letters")
            )
            self.assertIn("Letters: i h t g t t b", messages[-1]["content"])
            self.assertEqual([example["source_id"] for example in examples], summary["prompt"]["example_source_ids"])

    def test_tm1_paper_panel_selection(self) -> None:
        long_target = "I would like to order a pizza from Domino's. Then we can eat it."
        rows = [
            {
                "id": "tm1-000001-t01-clean",
                "messages": [
                    {
                        "role": "user",
                        "content": "Conversation so far:\nB: Hi.\nA: What pizza?\n\nLetters: i w l t o a p f d s . t w c e i",
                    },
                    {"role": "assistant", "content": long_target},
                ],
                "meta": {"turn_index": 1, "letters": "i w l t o a p f d s . t w c e i", "group": "tm1-000001"},
            },
            {
                "id": "tm1-000001-t00-clean",
                "messages": [
                    {"role": "user", "content": "Conversation so far: (none)\n\nLetters: h"},
                    {"role": "assistant", "content": "Hi."},
                ],
                "meta": {"turn_index": 0, "letters": "h", "group": "tm1-000001"},
            },
        ]
        panel = tm1_user2_rows(rows)
        self.assertEqual(1, len(panel))
        self.assertEqual("I would like to order a pizza from Domino's.", panel[0]["messages"][1]["content"])
        self.assertEqual("i w l t o a p f d s", panel[0]["meta"]["letters"])
        self.assertIn("Letters: i w l t o a p f d s", panel[0]["messages"][0]["content"])
        self.assertEqual("tm1-user2", panel[0]["meta"]["panel"])
        self.assertLessEqual(abbreviation_length(panel[0]["meta"]["letters"]), 10)

    def test_turk_panel_selection(self) -> None:
        tsv = (
            "set\tid\tturn1\tturn2\tturn3\tturn4\tturn5\tturn6\n"
            "test\td1\tWould you like to sit down?\tNo, I'm fine standing up. Thanks anyway.\tx\tx\tx\tx\n"
            "train\td2\tTrain?\tNot in the test.\tx\tx\tx\tx\n"
            "test\td3\tLong?\tThis reply has far too many words for the paper panel.\tx\tx\tx\tx\n"
        )
        rows = turk_dialogue_rows(tsv, "test-license")
        self.assertEqual(1, len(rows))
        self.assertEqual("No, I'm fine standing up.", rows[0]["messages"][1]["content"])
        self.assertEqual("n , i m f s u", rows[0]["meta"]["letters"])
        self.assertIn("A: Would you like to sit down?", rows[0]["messages"][0]["content"])
        self.assertEqual("turk", rows[0]["meta"]["panel"])

    def test_repair_format_and_first_wrong_word(self) -> None:
        target = "I have to go to the bathroom."
        candidate = "I have to go to the store."
        wrong = first_wrong_alpha_run(target, candidate)
        self.assertIsNotNone(wrong)
        self.assertEqual((6, "bathroom"), (wrong.index, wrong.word))
        repaired = letters_with_spelled_words("i h t g t t b", {wrong.index: "bath"})
        self.assertEqual("i h t g t t bath", repaired)
        self.assertTrue(slots_match(target, repaired))
        whole_word = letters_with_spelled_words("i h t g t t b", {wrong.index: wrong.word})
        self.assertEqual("i h t g t t bathroom", whole_word)
        self.assertEqual("oka wha a", letters_with_spelled_words("oka w a", {1: "wha"}))
        self.assertEqual(7, spelled_word_actions("bathroom"))

    def test_strategy1_repair_prompts_are_valid_target_slots(self) -> None:
        target = "I'm ready, version 2.5 isn't ready."
        letters = letters_for(target)
        prompts = []

        def query(spelled_letters: str) -> list[str]:
            prompts.append(spelled_letters)
            return []

        result = simulate_strategy1(target, letters, ["Wrong words entirely."], query, lambda a, b: False, 3, 5)
        self.assertFalse(result["success"])
        self.assertGreaterEqual(len(prompts), 1)
        for prompt in prompts:
            with self.subTest(prompt=prompt):
                self.assertTrue(slots_match(target, prompt))
        self.assertEqual(prompts, [step["letters"] for step in result["steps"]])

    def test_repair_request_uses_training_word_slot_format(self) -> None:
        port = self.start_server()
        target = "I have to go to the zebra."
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = self.write_items(root, [row_for(target, "i h t g t t z")])
            with Handler.state.lock:
                Handler.state.requests.clear()
            summary = run(args_for(root, items, port, repair_words=1))
            with Handler.state.lock:
                requests = [dict(payload) for payload in Handler.state.requests]
            self.assertGreaterEqual(len(requests), 2)
            self.assertIn("Letters: i h t g t t z", requests[0]["messages"][-1]["content"])
            self.assertIn("Letters: i h t g t t zebra", requests[1]["messages"][-1]["content"])
            item = read_jsonl(root / "out" / "per-item.jsonl")[0]
            self.assertEqual("zebra", item["repair"]["rounds"][0]["word"])
            self.assertEqual(4, item["repair"]["extra_letter_actions"])
            self.assertIn("agreement", item)
            self.assertIn("bands", summary["agreement"])
            self.assertEqual(2, len(summary["repair"]["stages"]))

    def test_completion_draws_batches_short_server_replies(self) -> None:
        class ShortClient:
            def __init__(self) -> None:
                self.requests = []

            def chat_completion(self, payload):
                self.requests.append(dict(payload))
                count = min(3, int(payload["n"]))
                return {
                    "choices": [
                        {"message": {"content": f"draw-{len(self.requests)}-{index}"}} for index in range(count)
                    ]
                }

        client = ShortClient()
        draws, info = completion_draws(client, {"n": 8, "seed": 42}, 8)
        self.assertEqual(8, len(draws))
        self.assertTrue(info["batched"])
        self.assertEqual(3, len(client.requests))
        self.assertEqual([8, 3, 2], [request["n"] for request in client.requests])


if __name__ == "__main__":
    unittest.main()
