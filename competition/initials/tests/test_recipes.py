import unittest
from pathlib import Path

import yaml

RECIPES = Path(__file__).resolve().parents[1] / "recipes"


class RecipesTest(unittest.TestCase):
    def test_checkpointing_and_data_paths(self):
        pilot = yaml.safe_load((RECIPES / "pilot.yaml").read_text())
        main = yaml.safe_load((RECIPES / "initials.yaml").read_text())
        self.assertEqual(75, pilot["save_steps"])
        self.assertEqual(5, pilot["save_total_limit"])
        self.assertEqual(1500, main["save_steps"])
        self.assertEqual(10, main["save_total_limit"])
        self.assertEqual(
            [
                "competition/initials/data/processed/pilot-5k.jsonl",
                "competition/initials/data/processed/general-pilot.jsonl",
            ],
            pilot["dataset"],
        )
        self.assertEqual(
            [
                "competition/initials/data/processed/train.jsonl",
                "/mnt/halo/distill/sd-v1/general-sd.jsonl",
            ],
            main["dataset"],
        )
        for recipe in (pilot, main):
            self.assertTrue(recipe["output_dir"].startswith("/tmp/initials-checkpoints/"))
            self.assertEqual(42, recipe["seed"])
            self.assertFalse(recipe["packing"])
        self.assertEqual(2e-4, main["learning_rate"])
        self.assertEqual(0.01, main["weight_decay"])
        self.assertEqual(0.95, main["adam_beta2"])
        self.assertNotIn("train_sampling_strategy", main)


if __name__ == "__main__":
    unittest.main()
