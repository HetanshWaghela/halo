"""Tests for Spanish letter and text handling."""

import unittest

from competition.initials.common.letters import letters_for

from .build import clean_text, is_single_sentence, normalized_key


class SpanishTextTests(unittest.TestCase):
    def test_opening_question_mark_is_a_letter_token(self) -> None:
        self.assertEqual(letters_for("¿Qué hora es?"), "¿ q h e")

    def test_opening_exclamation_mark_is_a_letter_token(self) -> None:
        self.assertEqual(letters_for("¡Órale!"), "¡ ó")

    def test_accented_initial_is_lower_cased_with_accent(self) -> None:
        self.assertEqual(letters_for("Ésta es única."), "é e ú")

    def test_nfc_normalization_keeps_accented_initial(self) -> None:
        text = clean_text("E\u0301sta es única.")
        self.assertEqual(letters_for(text), "é e ú")

    def test_single_sentence_allows_final_punctuation(self) -> None:
        self.assertTrue(is_single_sentence("¿Qué hora es?"))
        self.assertTrue(is_single_sentence("Me llamo Ana."))

    def test_single_sentence_rejects_internal_terminal_punctuation(self) -> None:
        self.assertFalse(is_single_sentence("Hola. ¿Cómo estás?"))

    def test_normalized_key_strips_punctuation_not_accents(self) -> None:
        self.assertEqual(normalized_key("¿Qué, hola?"), "qué hola")


if __name__ == "__main__":
    unittest.main()
