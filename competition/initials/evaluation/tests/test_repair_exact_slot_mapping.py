"""Regression tests for converting repair word ordinals to automaton symbol indices."""

import unittest

from evaluation.letter_fsa import LetterFSA
from evaluation.repair import exact_alpha_slots, first_wrong_alpha_run, letters_with_spelled_words
from evaluation.tests.test_beam_search import TinyTokenizer


class RepairExactSlotMappingTest(unittest.TestCase):
    def test_word_after_digit_locks_the_alpha_symbol_not_the_digit_symbol(self) -> None:
        letters = "i h 20 . 50 d"
        target = "I have 20.50 euros."
        candidate = "I have 20.50 dollars."
        wrong = first_wrong_alpha_run(target, candidate, set())
        self.assertIsNotNone(wrong)
        self.assertEqual("euros", wrong.word)
        self.assertEqual(2, wrong.index)

        repair_letters = letters_with_spelled_words(letters, {wrong.index: wrong.word})
        self.assertEqual("i h 20 . 50 euros", repair_letters)
        exact_slots = exact_alpha_slots(letters, {wrong.index})
        self.assertEqual({5}, exact_slots)

        fsa = LetterFSA(TinyTokenizer())
        state = fsa.start(repair_letters, exact_slots=exact_slots)
        self.assertEqual("alpha", state.program.kinds[5])
        with self.assertRaisesRegex(ValueError, "alphabetic word slots"):
            fsa.start(repair_letters, exact_slots={wrong.index})

    def test_exact_slot_conversion_skips_modifier_apostrophe_tokens(self) -> None:
        letters = "i ʼ e\u0301 m"
        self.assertEqual({2}, exact_alpha_slots(letters, {1}))
        rendered = letters_with_spelled_words(letters, {1: "e\u0301xample"})
        self.assertEqual("i ʼ e\u0301xample m", rendered)

    def test_whole_word_correction_locks_skip_comma_symbols(self) -> None:
        letters = "i n , c n"
        exact_slots = exact_alpha_slots(letters, {0, 2})
        self.assertEqual({0, 3}, exact_slots)
        fsa = LetterFSA(TinyTokenizer())
        state = fsa.start("i need , coffee n", exact_slots=exact_slots)
        self.assertEqual("i", state.program.symbols[0])
        self.assertEqual("coffee", state.program.symbols[3])


if __name__ == "__main__":
    unittest.main()
