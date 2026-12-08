"""Tests for the fewkeys integration helpers."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    from .initials_client import InitialsClient, exact_prompt, history_from_context, typed_letters
except (ImportError, ValueError):
    from initials_client import InitialsClient, exact_prompt, history_from_context, typed_letters


class HelperTests(unittest.TestCase):
    def test_spaced_letters_are_preserved(self) -> None:
        self.assertEqual(typed_letters("i h t g t t b"), "i h t g t t b")

    def test_compact_letters_are_spaced(self) -> None:
        self.assertEqual(typed_letters("iwsw"), "i w s w")

    def test_mid_sentence_punctuation_can_be_typed(self) -> None:
        self.assertEqual(typed_letters("t s i . i a i"), "t s i . i a i")

    def test_compact_digits_stay_together(self) -> None:
        self.assertEqual(typed_letters("een5000"), "e e n 5000")

    def test_compact_opening_punctuation_is_a_token(self) -> None:
        self.assertEqual(typed_letters("¿qhe"), "¿ q h e")

    def test_apostrophes_are_not_letter_tokens(self) -> None:
        self.assertEqual(typed_letters("i'mr"), "i m r")
        self.assertEqual(typed_letters("i ' m r"), "i m r")

    def test_keywords_are_not_part_of_the_letter_line(self) -> None:
        self.assertEqual(typed_letters("ishpitb/bedroom"), "i s h p i t b")

    def test_fewkeys_turns_map_the_writer_to_b(self) -> None:
        history = history_from_context(["Them: Where are you?", "Me: At home."])
        self.assertEqual(history, [("A", "Where are you?"), ("B", "At home.")])

    def test_model_candidate_match_uses_the_shared_letter_rule(self) -> None:
        client = InitialsClient("http://127.0.0.1:8899", "initials")
        self.assertTrue(client.matches_letters("I'm ready.", "imr", []))
        self.assertTrue(client.matches_letters("Yes, please.", "y,p", []))
        self.assertFalse(client.matches_letters("Yes please.", "y,p", []))

    def test_model_candidate_match_keeps_keywords(self) -> None:
        client = InitialsClient("http://127.0.0.1:8899", "initials")
        self.assertTrue(client.matches_letters("I saw him play in the bedroom.", "ishpitb/bed", ["bed"]))
        self.assertFalse(client.matches_letters("I saw him play in the bedroom.", "ishpitb/kitchen", ["kitchen"]))

    def test_exact_prompt(self) -> None:
        prompt = exact_prompt("i h t g t t b", ["Them: What should I bring?", "Me: Just yourself."])
        self.assertEqual(
            prompt,
            "Conversation so far:\nA: What should I bring?\nB: Just yourself.\n\nLetters: i h t g t t b",
        )


class ClientTests(unittest.TestCase):
    def test_generate_posts_fixed_settings_and_ranks_draws(self) -> None:
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                requests.append((self.path, json.loads(self.rfile.read(length).decode("utf-8"))))
                texts = ["I will sometimes wait.", "I want some water.", "I want some water."]
                payload = {"choices": [{"message": {"content": text}} for text in texts]}
                data = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            client = InitialsClient(url, "initials", draws=4)
            prompt = exact_prompt("iwsw", ["Them: What would you like?"])
            result = client.generate(prompt)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

        self.assertEqual(len(requests), 1)
        path, payload = requests[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(payload["model"], "initials")
        self.assertEqual(payload["messages"], [{"role": "user", "content": prompt}])
        self.assertEqual(payload["n"], 4)
        self.assertEqual(payload["temperature"], 0.7)
        self.assertEqual(payload["top_p"], 0.9)
        self.assertEqual(payload["max_tokens"], 40)
        self.assertEqual(payload["seed"], 42)
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(result.splitlines()[:2], ["I want some water.", "I will sometimes wait."])


class PatchTests(unittest.TestCase):
    def test_patch_contains_the_safety_controls(self) -> None:
        patch = (Path(__file__).parent / "fewkeys-openai.patch").read_text(encoding="utf-8")
        for marker in ('id="speak"', 'id="preview"', "requestNumber", "Letters changed; keeping", "matches_letters"):
            self.assertIn(marker, patch)
        self.assertIn('$("preview").value = s.text;', patch)


if __name__ == "__main__":
    unittest.main()
