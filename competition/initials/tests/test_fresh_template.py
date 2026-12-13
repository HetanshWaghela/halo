import json
import tempfile
import unittest
from pathlib import Path

from competition.initials.evaluation.fresh_template import (
    convert_fresh_template,
    parse_fresh_template,
    validate_context_pairs,
)
from competition.initials.evaluation.jsonl import read_jsonl

TEMPLATE = """# Comment lines are ignored.
ID: main-1
A: Dinner is ready.
B: What do you need?
TARGET: pass the salt

ID: pair-1a
PAIR: dining
A: The food is bland.
TARGET: pass the salt

ID: pair-1b
PAIR: dining
A: The tea is bitter.
TARGET: pass the sugar
"""


class FreshTemplateTest(unittest.TestCase):
    def test_parse_blocks_history_and_pairs(self):
        rows = parse_fresh_template(TEMPLATE)
        self.assertEqual(3, len(rows))
        self.assertEqual("main-1", rows[0]["id"])
        self.assertEqual([{"speaker": "A", "text": "Dinner is ready."}, {"speaker": "B", "text": "What do you need?"}], rows[0]["history"])
        self.assertEqual("pass the salt", rows[0]["sentence"])
        pairs = validate_context_pairs(rows)
        self.assertEqual(1, len(pairs))
        self.assertEqual("dining", pairs[0]["pair"])
        self.assertEqual(["pair-1a", "pair-1b"], pairs[0]["ids"])

    def test_rejects_placeholder_and_mismatched_pair(self):
        with self.assertRaisesRegex(ValueError, "placeholder"):
            parse_fresh_template("TARGET: <write the sentence here>\n")
        bad = TEMPLATE.replace("pass the sugar", "bring the sugar")
        with self.assertRaisesRegex(ValueError, "same initials"):
            validate_context_pairs(parse_fresh_template(bad))

    def test_rejects_duplicate_labels(self):
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            parse_fresh_template("ID: one\nID: two\nTARGET: hello there\n")
        with self.assertRaisesRegex(ValueError, "duplicate PAIR"):
            parse_fresh_template("PAIR: one\nPAIR: two\nTARGET: hello there\n")

    def test_rejects_target_and_counterpart_leakage_in_history(self):
        own = TEMPLATE.replace("Dinner is ready.", "Please pass the salt")
        with self.assertRaisesRegex(ValueError, "target appears in a history turn"):
            validate_context_pairs(parse_fresh_template(own))
        counterpart = TEMPLATE.replace("The food is bland.", "Please pass the sugar")
        with self.assertRaisesRegex(ValueError, "counterpart target appears in a history turn"):
            validate_context_pairs(parse_fresh_template(counterpart))

    def test_rejects_identical_pair_histories(self):
        identical = TEMPLATE.replace("The tea is bitter.", "The food is bland.")
        with self.assertRaisesRegex(ValueError, "two histories must differ"):
            validate_context_pairs(parse_fresh_template(identical))

    def test_rejects_exact_few_shot_target_overlap(self):
        overlap = "ID: main-1\nA: Are you leaving?\nTARGET: Have fun!\n"
        with self.assertRaisesRegex(ValueError, "few-shot example"):
            validate_context_pairs(parse_fresh_template(overlap))

    def test_convert_writes_main_and_diagnostic_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template = root / "entries.txt"
            output = root / "build"
            template.write_text(TEMPLATE, encoding="utf-8")
            manifest = convert_fresh_template(template, output)
            self.assertEqual(3, manifest["rows"])
            self.assertEqual(1, manifest["context_pairs"])
            self.assertEqual(2, manifest["context_rows"])
            dialogs = read_jsonl(output / "dialogs.jsonl")
            diagnostic = read_jsonl(output / "context-diagnostic.jsonl")
            self.assertEqual(3, len(dialogs))
            self.assertEqual(2, len(diagnostic))
            self.assertTrue(all(row.get("pair") == "dining" for row in diagnostic))
            pairs = json.loads((output / "context-pairs.json").read_text(encoding="utf-8"))
            self.assertEqual("p t s", pairs["pairs"][0]["letters"])


if __name__ == "__main__":
    unittest.main()
