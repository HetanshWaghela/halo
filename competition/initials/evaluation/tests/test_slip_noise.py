import unittest

from evaluation.slip_noise import evaluate_noise_rows, merge_frequency_rows, target_for_id


class SlipNoiseTest(unittest.TestCase):
    def test_gated_frequency_simulation_recovers_a_one_edit_target(self):
        item = {
            "id": "row-n03",
            "letters": "k h n e s",
            "wording": "new",
            "near_duplicate": False,
            "draws": [
                "Kiss harried never eat sushi",
                *["I have not eaten sushi."] * 5,
            ],
        }
        targets = {"row": "I have not eaten sushi."}
        result = evaluate_noise_rows([item], targets, lambda text: len(text.split()), 0.0, 3.05)
        self.assertEqual(1, result["joined_rows"])
        self.assertEqual(0, result["all"]["strict_exact3"])
        self.assertEqual(1, result["all"]["gated_exact3"])
        self.assertEqual(1, result["all"]["gated_gain_rows"])
        self.assertEqual(0, result["all"]["gated_loss_rows"])

    def test_frequency_merge_subtracts_penalty_once(self):
        strict = [{"text": "strict", "count": 2}]
        slip = [{"text": "slip", "count": 8}]
        merged = merge_frequency_rows(strict, slip, 1.0)
        self.assertEqual("slip", merged[0]["text"])
        merged = merge_frequency_rows(strict, slip, 2.0)
        self.assertEqual("strict", merged[0]["text"])

    def test_noise_suffix_joins_original_row_id(self):
        self.assertEqual("target", target_for_id("row-n03", {"row": "target"}))


if __name__ == "__main__":
    unittest.main()
