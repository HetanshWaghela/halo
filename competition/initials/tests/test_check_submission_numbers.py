import tempfile
import unittest
from pathlib import Path

from competition.initials.scripts.check_submission_numbers import (
    covered,
    extract_numbers,
    manifest_numbers,
    violations,
)


def decimal_map(text):
    return {use.text: use for use in extract_numbers(text)}


class SubmissionNumbersTest(unittest.TestCase):
    def write_pair(self, directory, manifest, submission):
        root = Path(directory)
        manifest_path = root / "submission.yaml"
        submission_path = root / "SUBMISSION.md"
        manifest_path.write_text(manifest, encoding="utf-8")
        submission_path.write_text(submission, encoding="utf-8")
        return submission_path, manifest_path

    def test_flags_a_number_absent_from_the_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            submission_path, manifest_path = self.write_pair(
                directory,
                "result:\n  value: 59.1514\n",
                "The adapter scores 59.15 percent and the four-shot base scores 7.71 percent.\n",
            )
            missing = violations(submission_path, manifest_path)
        self.assertEqual(["7.71"], [row.text for row in missing])

    def test_two_decimal_prose_is_covered_by_the_exact_manifest_value(self):
        uses = decimal_map("The means are 0.78 and 7.71 percent.")
        with tempfile.TemporaryDirectory() as directory:
            submission_path, manifest_path = self.write_pair(
                directory,
                "result:\n  baseline: 0.7841520453166038\n  points:\n    - {label: x, baseline: 7.711301362340593, value: 59.15142514199475}\n",
                "The means are 0.78 and 7.71 percent.\n",
            )
            self.assertEqual([], violations(submission_path, manifest_path))
            self.assertTrue(covered(uses["0.78"], manifest_numbers(manifest_path)))

    def test_conservatively_rounded_prose_is_covered_within_one_unit(self):
        manifest = "result:\n  baseline: 0.7841520453166038\n  points:\n    - {label: x, baseline: 7.711301362340593, value: 11.046511627906977}\n"
        with tempfile.TemporaryDirectory() as directory:
            submission_path, manifest_path = self.write_pair(
                directory, manifest, "Base 0.79 and 7.72 percent; adapter 11.04 percent.\n"
            )
            self.assertEqual([], violations(submission_path, manifest_path))
        with tempfile.TemporaryDirectory() as directory:
            submission_path, manifest_path = self.write_pair(directory, manifest, "Base 7.73 percent.\n")
            self.assertEqual(["7.73"], [row.text for row in violations(submission_path, manifest_path)])

    def test_ignores_dates_versions_list_numbering_hashes_and_zero_allowlist(self):
        text = (
            "1. On Dec 13, 2026 at 11:59 PM, v1.3.0 and hopper-1.3.0 are versions.\n"
            "Commit d18283633f241412d888c2d9a3c3858698be38bd is pinned. Nemotron 3.5 is the model. "
            "Use exact@3 here.\n"
        )
        self.assertEqual([], extract_numbers(text))

    def test_a_decimal_result_after_an_ordinary_capitalized_word_is_not_a_version(self):
        self.assertEqual(["0.78"], [use.text for use in extract_numbers("The 0.78 percent result is measured.")])

    def test_hyphenated_hyperparameter_is_a_positive_number(self):
        uses = decimal_map("A rank-16 adapter trains checkpoint-1024.")
        self.assertEqual("16", uses["16"].text)
        self.assertEqual(16, uses["16"].value)
        self.assertEqual(1024, uses["1024"].value)

    def test_repository_submission_currently_satisfies_the_rule(self):
        root = Path(__file__).resolve().parents[3]
        self.assertEqual([], violations(root / "competition/SUBMISSION.md", root / "competition/submission.yaml"))

    def test_comma_separated_seed_lists_and_thousands_separators(self):
        uses = decimal_map("Seeds 42,17,73 evaluate 200,000 rows.")
        self.assertEqual([42, 17, 73, 200000], [uses[token].value for token in ("42", "17", "73", "200,000")])


if __name__ == "__main__":
    unittest.main()
