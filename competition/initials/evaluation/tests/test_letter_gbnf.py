import unittest

from evaluation.letter_gbnf import letters_gbnf


class LetterGBNFTest(unittest.TestCase):
    def test_strict_grammar_contains_root_separator_and_initial_classes(self):
        grammar = letters_gbnf("i 20 . r")
        self.assertIn("root ::= sentence0", grammar)
        self.assertIn("[Ii]", grammar)
        self.assertIn('"20"', grammar)
        self.assertIn('"."', grammar)
        self.assertIn("sep ::= ", grammar)
        self.assertIn("final-punct ::= ", grammar)

    def test_forgiving_grammar_adds_edit_alternatives(self):
        strict = letters_gbnf("d c")
        forgiving = letters_gbnf("d c", forgiving=True)
        self.assertIn("root ::= sentence0", strict)
        self.assertIn("sentence1", forgiving)
        self.assertIn(" | ", forgiving)
        self.assertIn("[Dd]", forgiving)
        self.assertIn("[Cc]", forgiving)
        self.assertIn("[Ss]", forgiving)

    def test_doubled_input_gets_a_deleted_alternative(self):
        grammar = letters_gbnf("a a c", forgiving=True)
        self.assertIn("root ::= ", grammar)
        self.assertGreaterEqual(grammar.count("sentence"), 3)

    def test_neighbour_alternatives_and_initial_case_are_case_insensitive(self):
        grammar = letters_gbnf("Q c", forgiving=True)
        self.assertIn("[Qq]", grammar)
        self.assertIn("[Aa]", grammar)
        self.assertIn("[Ww]", grammar)

    def test_invalid_symbol_is_rejected(self):
        with self.assertRaises(ValueError):
            letters_gbnf("a ab/cd")


if __name__ == "__main__":
    unittest.main()
