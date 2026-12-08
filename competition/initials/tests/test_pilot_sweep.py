import unittest
from pathlib import Path

import yaml

RECIPES = Path(__file__).resolve().parents[1] / "recipes"


class PilotSweepTest(unittest.TestCase):
    def test_sweep_values_and_invariant_settings(self):
        expected = {
            "pilot-a.yaml": (16, 32, 1e-4, "/tmp/initials-checkpoints/initials-pilot-a"),
            "pilot-b.yaml": (16, 32, 2e-4, "/tmp/initials-checkpoints/initials-pilot-b"),
            "pilot-c.yaml": (32, 64, 1e-4, "/tmp/initials-checkpoints/initials-pilot-c"),
        }
        for filename, (rank, alpha, rate, output_dir) in expected.items():
            with self.subTest(filename=filename):
                recipe = yaml.safe_load((RECIPES / filename).read_text())
                self.assertEqual(rank, recipe["lora_r"])
                self.assertEqual(alpha, recipe["lora_alpha"])
                self.assertEqual(rate, recipe["learning_rate"])
                self.assertEqual(output_dir, recipe["output_dir"])
                self.assertEqual(0.01, recipe["weight_decay"])
                self.assertEqual(0.95, recipe["adam_beta2"])
                # Transformers' length-grouped sampler needs pre-tokenized rows; Halo tokenizes in the collator.
                self.assertNotIn("train_sampling_strategy", recipe)
                self.assertEqual(
                    [
                        "competition/initials/data/processed/pilot-5k.jsonl",
                        "competition/initials/data/processed/general-pilot.jsonl",
                    ],
                    recipe["dataset"],
                )
                self.assertTrue(recipe["train_on_completions_only"])
                self.assertEqual("<|turn>model\n", recipe["assistant_message_template"])
                self.assertEqual("sdpa", recipe["attn_implementation"])
                self.assertFalse(recipe["packing"])
                self.assertEqual(42, recipe["seed"])
                self.assertEqual(75, recipe["save_steps"])
                self.assertEqual(5, recipe["save_total_limit"])


if __name__ == "__main__":
    unittest.main()
