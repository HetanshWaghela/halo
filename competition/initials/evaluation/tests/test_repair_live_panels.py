"""Live-row regression tests for exact-slot positions on Friday's repair panels."""

import unittest

from evaluation.letter_fsa import LetterFSA
from evaluation.repair import exact_alpha_slots, letters_with_spelled_words
from evaluation.tests.test_beam_search import TinyTokenizer
from evaluation.tests.test_exact_slot_fix import alpha_symbol_positions, load_friday_repair_fixture


class RepairLivePanelsTest(unittest.TestCase):
    def test_comma_exposure_is_real_and_corrected_mapping_covers_it(self) -> None:
        fixture = load_friday_repair_fixture()
        expected_exposure = {"tm1-cai": 15, "turk-corrected": 21, "turk": 16}
        fsa = LetterFSA(TinyTokenizer())
        for panel in fixture["panels"]:
            exposed = []
            for row in panel["rows"]:
                letters = row["letters"]
                tokens = letters.split()
                positions = alpha_symbol_positions(letters)
                has_nonalpha_before_later_alpha = any(
                    not token.isalpha() and any(position > index for position in positions)
                    for index, token in enumerate(tokens)
                )
                if has_nonalpha_before_later_alpha:
                    exposed.append(row)
                for ordinal, symbol_index in enumerate(positions):
                    mapped = exact_alpha_slots(letters, {ordinal})
                    self.assertEqual({symbol_index}, mapped, row["id"])
                    fsa.start(letters, exact_slots=mapped)
            self.assertEqual(expected_exposure[panel["panel"]], len(exposed), panel["panel"])

    def test_real_row_ordinal_one_is_the_alpha_symbol_after_a_comma(self) -> None:
        letters = "o , l m h y"
        self.assertEqual({2}, exact_alpha_slots(letters, {1}))
        rendered = letters_with_spelled_words(letters, {2: "mine"})
        self.assertEqual("o , l mine h y", rendered)
        fsa = LetterFSA(TinyTokenizer())
        state = fsa.start(rendered, exact_slots=exact_alpha_slots(letters, {2}))
        self.assertEqual("mine", state.program.symbols[3])
        with self.assertRaisesRegex(ValueError, "alphabetic word slots"):
            fsa.start(letters, exact_slots={1})


if __name__ == "__main__":
    unittest.main()
