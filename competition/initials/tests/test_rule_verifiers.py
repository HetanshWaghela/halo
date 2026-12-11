import unittest
from pathlib import Path

from competition.initials.evaluation.constraints import check_constraint
from competition.initials.evaluation.rule_verifiers import (
    has_repeated_ngram,
    repeated_ngram,
    rule_answer_passes,
    validate_replay_checks,
)


class RuleVerifierTest(unittest.TestCase):
    def assert_pass_fail(self, check, passing, failing):
        self.assertTrue(check_constraint(passing, check), check)
        self.assertFalse(check_constraint(failing, check), check)

    def test_blank_line_paragraphs(self):
        check = {"type": "length_constraints:number_paragraphs", "num_paragraphs": 2, "separator": "blank_line"}
        self.assert_pass_fail(check, "First paragraph.\n\nSecond paragraph.", "One block only.")
        legacy = {"type": "length_constraints:number_paragraphs", "num_paragraphs": 2}
        self.assertTrue(check_constraint("First.\n***\nSecond.", legacy))
        self.assertFalse(check_constraint("First.\n\nSecond.", legacy))

    def test_markdown_bullets_and_headers(self):
        bullets = {"type": "detectable_format:number_bullet_lists", "num_bullets": 2}
        self.assert_pass_fail(bullets, "- one\n- two", "- one\n- two\n- three")
        headers = {"type": "detectable_format:number_markdown_headers", "num_headers": 2}
        self.assert_pass_fail(headers, "## One\ntext\n## Two\ntext", "## One\ntext")
        self.assertFalse(
            check_constraint("# One\ntext", {"type": "detectable_format:number_markdown_headers", "num_headers": 2})
        )

    def test_highlights(self):
        check = {"type": "detectable_format:number_highlighted_sections", "num_highlights": 2}
        self.assert_pass_fail(check, "Use *one* and *two* here.", "Use *one* here.")

    def test_lowercase_and_capitals(self):
        lower = {"type": "change_case:english_lowercase"}
        self.assert_pass_fail(lower, "every letter is small.", "This has a Capital.")
        capital = {"type": "change_case:english_capital"}
        self.assert_pass_fail(capital, "EVERY LETTER IS LARGE.", "THIS HAS one")

    def test_word_minimum_and_maximum(self):
        minimum = {"type": "length_constraints:number_words", "relation": "at least", "num_words": 3}
        self.assert_pass_fail(minimum, "one two three", "one two")
        maximum = {"type": "length_constraints:number_words", "relation": "less than", "num_words": 3}
        self.assert_pass_fail(maximum, "one two", "one two three")

    def test_quotation(self):
        check = {"type": "startend:quotation"}
        self.assert_pass_fail(check, '"The whole answer."', "The whole answer.")

    def test_banned_and_required_words(self):
        banned = {"type": "keywords:forbidden_words", "forbidden_words": ["very"]}
        self.assert_pass_fail(banned, "a calm answer", "a very calm answer")
        required = {"type": "keywords:existence", "keywords": ["lantern"]}
        self.assert_pass_fail(required, "A lantern glows.", "A lamp glows.")

    def test_heldout_rule_is_rejected_for_replay_generation(self):
        for check in (
            {"type": "punctuation:no_comma"},
            {"type": "keywords:frequency", "keyword": "step", "frequency": 2, "relation": "at least"},
            {"type": "keywords:letter_frequency", "letter": "e", "let_frequency": 2, "let_relation": "at least"},
            {"type": "change_case:capital_word_frequency", "capital_frequency": 1, "capital_relation": "at least"},
            {"type": "startend:end_checker", "end_phrase": "Done."},
            {"type": "detectable_format:multiple_sections", "section_spliter": "SECTION", "num_sections": 2},
        ):
            with self.assertRaises(ValueError, msg=check):
                validate_replay_checks([check])

    def test_incompatible_case_combination_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_replay_checks(
                [{"type": "change_case:english_lowercase"}, {"type": "change_case:english_capital"}]
            )

    def test_rule_answer_passes_two_rules(self):
        checks = [
            {"type": "keywords:existence", "keywords": ["lantern"]},
            {"type": "length_constraints:number_words", "relation": "at least", "num_words": 3},
        ]
        self.assertTrue(rule_answer_passes("The lantern is bright.", checks))
        self.assertFalse(rule_answer_passes("The lamp is bright.", checks))

    def test_repeated_eightgram_detects_overlapping_loop(self):
        repeated = " ".join(["loop"] * 12)
        gram, count = repeated_ngram(repeated)
        self.assertEqual(("loop",) * 8, gram)
        self.assertGreaterEqual(count, 3)
        self.assertTrue(has_repeated_ngram(repeated))
        self.assertFalse(has_repeated_ngram("one two three four five six seven eight one two three"))


if __name__ == "__main__":
    unittest.main()


class ReplayExactMarkerTest(unittest.TestCase):
    def test_dash_separator_counts_only_dash_marked_paragraphs(self):
        checks = [{"type": "length_constraints:number_paragraphs", "num_paragraphs": 3, "separator": "---"}]
        self.assertTrue(rule_answer_passes("one\n---\ntwo\n---\nthree", checks))
        self.assertFalse(rule_answer_passes("one\n\ntwo\n\nthree", checks))

    def test_explicit_asterisk_bullets_do_not_count_dash_bullets(self):
        checks = [{"type": "detectable_format:number_bullet_lists", "num_bullets": 2, "bullet_marker": "*"}]
        self.assertTrue(rule_answer_passes("* one\n* two", checks))
        self.assertFalse(rule_answer_passes("- one\n* two", checks))

    def test_exact_asterisk_bullets_reject_extra_dash_bullets(self):
        checks = [{"type": "detectable_format:number_bullet_lists", "num_bullets": 2, "bullet_marker": "*"}]
        answer = "* alpha\n* beta\n- extra dash bullet"
        self.assertFalse(check_constraint(answer, {"type": checks[0]["type"], "num_bullets": 2}))
        self.assertFalse(rule_answer_passes(answer, checks))

    def test_highlight_styles_are_exact_when_named(self):
        single = [
            {"type": "detectable_format:number_highlighted_sections", "num_highlights": 1, "highlight_style": "single"}
        ]
        double = [
            {"type": "detectable_format:number_highlighted_sections", "num_highlights": 1, "highlight_style": "double"}
        ]
        self.assertTrue(rule_answer_passes("a *marked* phrase", single))
        self.assertFalse(rule_answer_passes("a **marked** phrase", single))
        self.assertTrue(rule_answer_passes("a **marked** phrase", double))
        self.assertFalse(rule_answer_passes("a *marked* phrase", double))

    def test_general_checker_file_is_not_required_for_replay_only_markers(self):
        constraints_source = Path("competition/initials/evaluation/constraints.py").read_text(encoding="utf-8")
        self.assertNotIn("highlight_style", constraints_source)
        self.assertNotIn("bullet_marker", constraints_source)
        self.assertNotIn('separator == "---"', constraints_source)
