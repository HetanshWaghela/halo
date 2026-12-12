"""Decoder tests for the local AAC application."""

import unittest

from competition.initials.aac.decoder import DecodeRequest, HybridDecoder, LlamaCppDecoder, StubDecoder
from competition.initials.evaluation.decoding import letters_match


class FakeChatClient:
    def __init__(self, response: dict) -> None:
        self.response = response
        self.payloads = []

    def chat_completion(self, payload: dict) -> dict:
        self.payloads.append(payload)
        return self.response


def choice(text: str, token_id: int, logprob: float) -> dict:
    return {"message": {"content": text}, "logprobs": {"content": [{"id": token_id, "logprob": logprob}]}}


class LlamaCppDecoderTest(unittest.TestCase):
    def test_fast_request_uses_grammar_and_ranks_valid_draws_by_sequence_probability(self) -> None:
        response = {
            "choices": [
                choice("water first", 1, -0.01),
                choice("I water", 2, -0.20),
                choice("I wait", 3, -0.05),
            ]
        }
        decoder = LlamaCppDecoder("http://127.0.0.1:8899", "gguf")
        fake = FakeChatClient(response)
        decoder.client = fake
        result = decoder.generate(DecodeRequest("i w", (), (), 8, "fast", 42))
        payload = fake.payloads[0]
        self.assertIn("grammar", payload)
        self.assertIn("root ::= ", payload["grammar"])
        self.assertIn("[Ii]", payload["grammar"])
        self.assertIn("[Ww]", payload["grammar"])
        self.assertEqual(8, payload["n"])
        self.assertEqual("seqlogprob", result["ranking"])
        self.assertEqual(["I wait", "I water"], [row["text"] for row in result["candidates"]])
        self.assertTrue(all(letters_match(row["text"], "i w") for row in result["candidates"]))

    def test_frequency_fallback_is_an_error_in_the_app(self) -> None:
        response = {"choices": [{"message": {"content": "I wait"}}]}
        decoder = LlamaCppDecoder("http://127.0.0.1:8899", "gguf")
        decoder.client = FakeChatClient(response)
        with self.assertRaisesRegex(RuntimeError, "sequence logprobs"):
            decoder.generate(DecodeRequest("i w", (), (), 8, "fast", 42))

    def test_deep_request_uses_more_draws_and_is_labelled_sampled_without_exact_backend(self) -> None:
        response = {"choices": [choice("I wait", 1, -0.05)]}
        decoder = HybridDecoder(LlamaCppDecoder("http://127.0.0.1:8899", "gguf"))
        fake = FakeChatClient(response)
        decoder.sampled.client = fake
        result = decoder.generate(DecodeRequest("i w", (), (), 32, "deep", 42))
        self.assertEqual(32, fake.payloads[0]["n"])
        self.assertEqual("sampled-grammar-deep", result["algorithm"])
        self.assertEqual("not-configured", result["exact_backend"])

    def test_stub_candidates_satisfy_the_shared_letter_rule(self) -> None:
        for letters in ("i w s w", "i h t g t t b", "c y t v u a l"):
            result = StubDecoder().generate(DecodeRequest(letters, (), (), 8, "fast", 42))
            self.assertGreaterEqual(len(result["candidates"]), 3)
            self.assertTrue(all(letters_match(row["text"], letters) for row in result["candidates"]))
            scores = [float(row["seqlogprob"]) for row in result["candidates"]]
            self.assertTrue(all(isinstance(score, float) and score < 0 for score in scores))


if __name__ == "__main__":
    unittest.main()
