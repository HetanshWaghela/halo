import unittest

from evaluation.letter_fsa import LetterFSA
from evaluation.preflight import check_gold_rows, determinism_check
from evaluation.tests.test_beam_search import TinyTokenizer


class TemplateTinyTokenizer(TinyTokenizer):
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        if len(messages) == 1:
            return "<bos>"
        return "<bos>" + str(messages[-1]["content"]) + "<turn|>\n"

    def encode(self, text, add_special_tokens=False):
        if text == "<bos>":
            return [2]
        if "A cat." in text:
            return [2, self.ids["A"], self.ids["▁cat"], self.ids["."], 3, 0]
        return [3, 0]


class PreflightTest(unittest.TestCase):
    def test_determinism_check_passes_on_the_tiny_model(self):
        result = determinism_check()
        self.assertTrue(result["passed"])
        self.assertGreater(result["candidates"], 0)

    def test_gold_rejection_is_reported(self):
        tokenizer = TemplateTinyTokenizer()
        rows = [
            {
                "id": "row-1",
                "prompt": "p",
                "target": "A cat.",
                "letters": "a c",
                "noise": "clean",
            },
            {
                "id": "row-2",
                "prompt": "p",
                "target": "A cat.",
                "letters": "zzz",
                "noise": "clean",
            },
        ]
        result = check_gold_rows(tokenizer, LetterFSA(tokenizer), rows)
        self.assertEqual(2, result["rows"])
        self.assertEqual(1, result["accepted"])
        self.assertEqual("row-2", result["rejections"][0]["id"])


if __name__ == "__main__":
    unittest.main()
