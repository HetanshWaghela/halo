import json
import tempfile
import unittest
from pathlib import Path

from competition.initials.data.contamination import normalize_words, training_texts_from_files


class ContaminationTest(unittest.TestCase):
    def test_empty_letters_rows_are_indexed_as_ordinary_messages(self):
        rows = [
            {
                "id": "first-letter",
                "messages": [
                    {"role": "user", "content": "Conversation so far:\nA: visible context\n\nLetters: h"},
                    {"role": "assistant", "content": "hello"},
                ],
                "meta": {"letters": "h"},
            },
            {
                "id": "replay",
                "messages": [
                    {"role": "user", "content": "replay prompt text"},
                    {"role": "assistant", "content": "replay middle answer"},
                    {"role": "user", "content": "replay followup"},
                    {"role": "assistant", "content": "replay final answer"},
                ],
                "meta": {"letters": ""},
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            texts = training_texts_from_files([path])
        self.assertIn(normalize_words("hello"), texts)
        self.assertIn(normalize_words("visible context"), texts)
        self.assertIn(normalize_words("replay prompt text"), texts)
        self.assertIn(normalize_words("replay middle answer"), texts)
        self.assertIn(normalize_words("replay followup"), texts)
        self.assertIn(normalize_words("replay final answer"), texts)


if __name__ == "__main__":
    unittest.main()
