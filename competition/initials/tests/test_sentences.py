import unittest

from competition.initials.data.sentences import split_sentences


class SentencesTest(unittest.TestCase):
    def test_abbreviations_decimals_and_times(self):
        cases = [
            ("Dr. Smith is here.", ["Dr. Smith is here."]),
            ("I live in St. Louis. It is cold.", ["I live in St. Louis.", "It is cold."]),
            ("It costs $7.50. Thanks.", ["It costs $7.50.", "Thanks."]),
            ("Meet me at 7.30 p.m. tomorrow.", ["Meet me at 7.30 p.m. tomorrow."]),
            ("The U.S. office is closed. Call tomorrow.", ["The U.S. office is closed.", "Call tomorrow."]),
            ("Bring fruit, e.g. apples. We leave soon.", ["Bring fruit, e.g. apples.", "We leave soon."]),
            ("Wait... what happened? Then go.", ["Wait... what happened?", "Then go."]),
            ("Use No. 5. It is ready.", ["Use No. 5.", "It is ready."]),
            ("I need help", ["I need help"]),
        ]
        for text, expected in cases:
            self.assertEqual(split_sentences(text), expected)


if __name__ == "__main__":
    unittest.main()
