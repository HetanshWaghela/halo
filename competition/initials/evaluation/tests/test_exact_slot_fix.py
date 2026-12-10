"""Regression coverage for exact-word slot positions on Friday's repair panels."""

import json
import unittest
from pathlib import Path

from evaluation.letter_fsa import LetterFSA
from evaluation.repair import exact_alpha_slots
from evaluation.tests.test_beam_search import TinyTokenizer


def load_friday_repair_fixture() -> dict:
    path = Path(__file__).parent / "fixtures" / "friday-repair-panels.json"
    return json.loads(path.read_text(encoding="utf-8"))


def alpha_symbol_positions(letters: str) -> list[int]:
    return [index for index, token in enumerate(letters.split()) if token.isalpha()]


class ExactSlotFixTest(unittest.TestCase):
    def test_every_friday_repair_alpha_ordinal_maps_to_its_symbol_index(self) -> None:
        fixture = load_friday_repair_fixture()
        fsa = LetterFSA(TinyTokenizer())
        checked = 0
        for panel in fixture["panels"]:
            for row in panel["rows"]:
                letters = row["letters"]
                positions = alpha_symbol_positions(letters)
                for ordinal, symbol_index in enumerate(positions):
                    mapped = exact_alpha_slots(letters, {ordinal})
                    self.assertEqual({symbol_index}, mapped, row["id"])
                    state = fsa.start(letters, exact_slots=mapped)
                    self.assertEqual(frozenset({symbol_index}), state.program.exact_slots)
                    checked += 1
        self.assertEqual(758, checked)


if __name__ == "__main__":
    unittest.main()
