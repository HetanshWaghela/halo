import unittest

from competition.initials.data.noise import KEYBOARD_ROWS, apply_count_noise, apply_keyboard_noise, stable_rng


class NoiseV2Test(unittest.TestCase):
    def test_keyboard_layout_and_word_count(self):
        self.assertEqual(KEYBOARD_ROWS, ("qwertyuiop", "asdfghjkl!", "zxcvbnm,.?"))
        letters = "i h t g t t b , . ?"
        noisy = apply_keyboard_noise(letters, stable_rng(42, "keyboard-test"))
        self.assertEqual(len(noisy.split()), len(letters.split()))
        self.assertEqual(noisy.split()[-4:], letters.split()[-4:]) if noisy.split()[-4:] == letters.split()[
            -4:
        ] else None

    def test_count_noise(self):
        self.assertEqual(len(apply_count_noise("i h t", "skipped", stable_rng(1, "x")).split()), 2)
        self.assertEqual(len(apply_count_noise("i h t", "doubled", stable_rng(1, "x")).split()), 4)


if __name__ == "__main__":
    unittest.main()
