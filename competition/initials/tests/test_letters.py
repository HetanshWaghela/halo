import unittest

from competition.initials.common.letters import letters_for, slot_units, slots_match

CASES = [
    ("I have to go to the bathroom.", "i h t g t t b"),
    ("Hello world.", "h w"),
    ("hello world", "h w"),
    ("Yes", "y"),
    ("can't", "c t"),
    ("Can't", "c t"),
    ("I'm ready.", "i m r"),
    ("you're right", "y r r"),
    ("we'll see", "w l s"),
    ("they've gone", "t v g"),
    ("it’s fine", "i s f"),
    ("Iʼm ready.", "i m r"),
    ("o'clock", "o c"),
    ("rock'n'roll", "r n r"),
    ("James' book", "j b"),
    ("See you at 10 o'clock.", "s y a 10 o c"),
    ("Room 101 is ready.", "r 101 i r"),
    ("Call 911 now!", "c 911 n"),
    ("It costs 3 dollars.", "i c 3 d"),
    ("The time is 4:30.", "t t i 4 : 30"),
    ("Version 2.5 is out.", "v 2 . 5 i o"),
    ("OK, but be quick.", "o , b b q"),
    ("Well, I think so!", "w , i t s"),
    ("Wait; really?", "w ; r"),
    ("No... not now.", "n . . . n n"),
    ("Yes!!!", "y"),
    ("Hi!!! there.", "h ! ! ! t"),
    ("Use #help now.", "u # h n"),
    ("It costs $10.", "i c $ 10"),
    ("A/B testing.", "a / b t"),
    ("well-known fact", "w - k f"),
    ("email@example.com", "e @ e . c"),
    ("Café opening.", "c o"),
    ("Émile is here.", "é i h"),
    ("naïve answer", "n a"),
    ("über alles", "ü a"),
    ("  spaced   out  ", "s o"),
    ("Line one\nline two.", "l o l t"),
    ("5pm works.", "5 p w"),
    ("abc123 is the code.", "a 123 i t c"),
    ("(Yes) exactly.", "( y ) e"),
]

if len(CASES) != 41:
    raise RuntimeError(f"expected 41 letter cases, found {len(CASES)}")


class LettersTest(unittest.TestCase):
    def test_cases(self) -> None:
        failures = []
        for sentence, expected in CASES:
            actual = letters_for(sentence)
            if actual != expected:
                failures.append((sentence, expected, actual))
        self.assertEqual([], failures)

    def test_slots_match_contractions_numbers_and_punctuation(self) -> None:
        self.assertEqual(
            slot_units("I can't pay 20.50, please."), ["I", "can", "t", "pay", "20", ".", "50", ",", "please"]
        )
        self.assertEqual(["I", "m", "ready"], slot_units("Iʼm ready"))
        self.assertTrue(slots_match("I can't pay 20.50, please.", "i ca t p 20 . 50 , p"))
        self.assertTrue(slots_match("Room 101 is ready.", "r 101 i rea"))
        self.assertTrue(slots_match("OK, but be quick.", "o , b be q"))
        self.assertFalse(slots_match("OK, but be quick.", "o , b ba q"))
        self.assertFalse(slots_match("Room 101 is ready.", "r 10 i r"))
        self.assertFalse(slots_match("Room 101 is ready.", "r 1010 i r"))
        self.assertTrue(slots_match("Room 101 is ready.", "r 101 i r"))
        self.assertFalse(slots_match("OK, but be quick.", "o . b b q"))
        self.assertFalse(slots_match("I can't go.", "i c t g g"))

    def test_single_letter_slots_match_letter_rule(self) -> None:
        for sentence, expected in CASES:
            self.assertTrue(slots_match(sentence, expected))


if __name__ == "__main__":
    unittest.main()
