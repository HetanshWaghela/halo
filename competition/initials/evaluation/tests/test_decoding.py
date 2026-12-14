import random
import re
import unicodedata
import unittest

from evaluation import decoding
from evaluation._compat import letters_for
from evaluation.decoding import (
    draws_for_ranking,
    letters_match,
    letters_prefix_match,
    letters_regex,
    matching_draws,
    parse_decode_mode,
    visible_ranked_candidates,
)
from evaluation.scoring import rank_draws


class DecodingTest(unittest.TestCase):
    def test_regex_accepts_contractions_digits_punctuation_and_capitals(self):
        cases = [
            ("can't", "c t"),
            ("I'm ready.", "i m r"),
            ("Version 2.5 is out.", "v 2 . 5 i o"),
            ("No... not now.", "n . . . n n"),
            ("well-known fact", "w - k f"),
            ("email@example.com", "e @ e . c"),
            ("3rd time", "3 r t"),
            ("abc123 x", "a 123 x"),
            ("Ōsaka 多好多.", "ō 多"),
            ("Thanks !", "t"),
            ("a \u0308", "a \u0308"),
        ]
        for text, letters in cases:
            with self.subTest(text=text):
                self.assertEqual(letters, letters_for(text))
                self.assertIsNotNone(re.fullmatch(letters_regex(letters), text))

    def test_regex_rejects_merged_or_wrong_words(self):
        rejected = [
            ("cant", "c t"),
            ("Ihave to go.", "i h t g"),
            ("I have to go.", "i h t c"),
            ("123", "1 23"),
            ("word$", "w"),
            ("a\u0308", "a \u0308"),
        ]
        for text, letters in rejected:
            with self.subTest(text=text):
                self.assertIsNone(re.fullmatch(letters_regex(letters), text))

    def test_non_roundtrip_uppercase_variant_is_not_used(self):
        pattern = re.compile(letters_regex("µ"))
        self.assertIsNone(pattern.fullmatch("Μ"))

    def test_regex_property_accepted_random_strings_match_letters(self):
        rng = random.Random(17)
        cases = [
            ("c t", "can't"),
            ("i h t g", "I have to go."),
            ("v 2 . 5 i o", "Version 2.5 is out."),
            ("3 r t", "3rd time."),
        ]
        alphabet = "abcxyzAI123 .,?!-'’\n"
        for letters, correct in cases:
            pattern = re.compile(letters_regex(letters))
            accepted = 0
            candidates = [correct, correct.upper()]
            candidates.extend("".join(rng.choice(alphabet) for _ in range(rng.randrange(30))) for _ in range(200))
            for text in candidates:
                if pattern.fullmatch(text):
                    accepted += 1
                    self.assertEqual(letters, letters_for(text))
            self.assertGreaterEqual(accepted, 2)

    def test_regex_character_ranges_stay_inside_scanner_classes(self):
        def ranges(pattern):
            for first, last in re.findall(r"\\u([0-9a-f]{4})(?:-\\u([0-9a-f]{4}))?", pattern):
                yield int(first, 16), int(last or first, 16)

        for start, end in ranges(decoding._LETTER_CONTINUATION):
            for codepoint in range(start, end + 1):
                self.assertTrue(unicodedata.category(chr(codepoint)).startswith(("L", "M")))
        for start, end in ranges(decoding._FINAL_PUNCTUATION):
            for codepoint in range(start, end + 1):
                self.assertTrue(unicodedata.category(chr(codepoint)).startswith("P"))

    def test_filter_ranks_only_exact_letter_matches_and_reports_fallback(self):
        letters = "i h t g t t b"
        draws = [
            "I have to go to the store.",
            "I have to go to the store.",
            "I have to go to the store.",
            "I have to go to the bathroom.",
        ]
        free_ranked = rank_draws(draws, letters)
        self.assertEqual("I have to go to the store.", free_ranked[0]["text"])
        selected, fallback = draws_for_ranking(draws, letters, "filter")
        self.assertFalse(fallback)
        filtered_ranked = rank_draws(selected, letters)
        self.assertEqual("I have to go to the bathroom.", filtered_ranked[0]["text"])

        mismatched = ["I want water."]
        selected, fallback = draws_for_ranking(mismatched, letters, "filter")
        self.assertTrue(fallback)
        self.assertEqual(mismatched, selected)
        self.assertEqual(mismatched, draws_for_ranking(mismatched, letters, "free")[0])
        ranked = rank_draws(selected, letters)
        self.assertEqual([], visible_ranked_candidates(ranked, letters, "filter"))
        self.assertEqual(ranked, visible_ranked_candidates(ranked, letters, "free"))

    def test_word_slots_match_prefixes_instead_of_exact_initials(self):
        letters = "oka w a t a trai tim"
        target = "Okay what are the available train times?"
        same_initials = "Okay what are the available train tables?"
        self.assertTrue(letters_match(target, letters))
        self.assertFalse(letters_match(same_initials, letters))
        self.assertEqual([target], matching_draws([same_initials, target], letters))
        selected, fallback = draws_for_ranking([same_initials, target], letters, "filter")
        self.assertFalse(fallback)
        self.assertEqual([target], selected)
        ranked = rank_draws([same_initials, target], letters)
        self.assertEqual(target, ranked[0]["text"])
        self.assertEqual(0, ranked[0]["letter_fit"])
        pattern = letters_regex(letters)
        self.assertIsNotNone(re.fullmatch(pattern, target))
        self.assertIsNone(re.fullmatch(pattern, same_initials))

    def test_digit_slots_require_exact_integer_equality(self):
        self.assertTrue(letters_match("Room 10 is ready.", "r 10 i r"))
        self.assertFalse(letters_match("Room 100 is ready.", "r 10 i r"))
        self.assertFalse(letters_match("Room 10 is ready.", "r 100 i r"))
        self.assertEqual(["Room 10 is ready."], matching_draws(["Room 100 is ready.", "Room 10 is ready."], "r 10 i r"))
        self.assertIsNotNone(re.fullmatch(letters_regex("r 10 i r"), "Room 10 is ready."))
        self.assertIsNone(re.fullmatch(letters_regex("r 10 i r"), "Room 100 is ready."))

    def test_digit_slot_prefixes_reject_overlong_integer_units(self):
        self.assertTrue(letters_prefix_match("Room 1", "r 10 i r"))
        self.assertTrue(letters_prefix_match("Room 10", "r 10 i r"))
        self.assertFalse(letters_prefix_match("Room 100", "r 10 i r"))
        self.assertFalse(letters_prefix_match("Room 1 ", "r 10 i r"))

    def test_truncated_surface_prefixes_stay_compatible_with_slot_completions(self):
        accepted = [
            ("", "su w c g"),
            ("s", "su w c g"),
            ("su ", "su w c g"),
            ("surely", "su w c g"),
            ("surely we", "su w c g"),
            ("surely we can go.", "su w c g"),
            ("surely!?", "su"),
            ("Version 2.", "v 2 . 5 i o"),
        ]
        for text, letters in accepted:
            with self.subTest(text=text):
                self.assertTrue(letters_prefix_match(text, letters))

        rejected = [
            ("wrong", "su w c g"),
            ("sa", "su w c g"),
            ("s ", "su w c g"),
            ("surely x", "su w c g"),
            ("surely extra", "su"),
            ("Version 3", "v 2 . 5 i o"),
        ]
        for text, letters in rejected:
            with self.subTest(text=text):
                self.assertFalse(letters_prefix_match(text, letters))

    def test_parse_decode_mode(self):
        self.assertEqual("regex", parse_decode_mode("regex"))
        with self.assertRaises(ValueError):
            parse_decode_mode("strict")


if __name__ == "__main__":
    unittest.main()
