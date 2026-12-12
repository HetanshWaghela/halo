import json
import tempfile
import unittest
from pathlib import Path

from competition.initials.scripts.compare_frozen_rows import PANEL_ORDER
from competition.initials.scripts.overlap_report import build_training_index, overlap_summary, report_markdown


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def training_row(prompt, target):
    return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": target}]}


def panel_row(row_id, prompt, target):
    return {"id": row_id, "prompt": prompt, "target": target}


class OverlapReportTest(unittest.TestCase):
    def test_flags_full_target_near_and_short_reply_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            write_rows(
                path,
                [
                    training_row("Conversation so far:\nA: hi\n\nLetters: s", "Sure."),
                    training_row("Conversation so far:\nA: help\n\nLetters: i c h y", "I can help you."),
                ],
            )
            index = build_training_index("stage", path)
        rows = [
            panel_row("full", "Conversation so far:\nA: hi\n\nLetters: s", "Sure."),
            panel_row("near", "Conversation so far:\nA: other\n\nLetters: c i h y", "Can I help you?"),
            panel_row("new", "Conversation so far:\nA: other\n\nLetters: n", "No."),
        ]
        summary = overlap_summary(rows, index)
        self.assertEqual(1, summary["exact_full_item_overlap_rows"])
        self.assertEqual(1, summary["exact_target_overlap_rows"])
        self.assertEqual(2, summary["near_duplicate_target_rows"])
        self.assertEqual(1, summary["short_exact_overlap_rows"])
        self.assertEqual(0, summary["long_exact_overlap_rows"])
        self.assertIn("`sure`", summary["short_examples"])

    def test_report_has_required_columns_and_honest_short_reply_warning(self):
        empty = {panel: {"rows": 0, "exact_full_item_overlap_rows": 0, "exact_target_overlap_rows": 0, "near_duplicate_target_rows": 0, "short_exact_overlap_rows": 0, "word_counts": {}, "short_examples": "none"} for panel in PANEL_ORDER}
        markdown = report_markdown([{"label": "union of all training rows", "files": [], "panels": empty}], {})
        self.assertIn("exact full item", markdown)
        self.assertIn("exact target string", markdown)
        self.assertIn("near duplicate", markdown)
        self.assertIn("short reply examples", markdown)
        self.assertIn("corresponding short letter completion", markdown)


if __name__ == "__main__":
    unittest.main()
