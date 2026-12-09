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
                "/tmp/initials-data/processed/pilot-5k.jsonl",
                "/tmp/initials-data/processed/general-pilot.jsonl",
            ],
            pilot["dataset"],
        )
        self.assertEqual(
            [
                "/tmp/initials-data/processed/train.jsonl",
                "/tmp/initials-data/processed/general-sd.jsonl",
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

    def test_v3_recipe_differs_from_v2_only_in_data_and_output_paths(self):
        v2 = yaml.safe_load((RECIPES / "initials-v2.yaml").read_text())
        v3 = yaml.safe_load((RECIPES / "initials-v3.yaml").read_text())
        self.assertEqual(
            [
                "/tmp/initials-data/processed-v3/train.jsonl",
                "/tmp/initials-data/processed-v3/general-sd.jsonl",
            ],
            v3["dataset"],
        )
        self.assertEqual("/tmp/initials-checkpoints/initials-v3", v3["output_dir"])
        self.assertTrue(v3["resume_from_checkpoint"])
        v3_normalized = dict(v3)
        v2_normalized = dict(v2)
        v3_normalized["dataset"] = [path.replace("processed-v3", "processed-v2") for path in v3["dataset"]]
        v3_normalized["output_dir"] = v3["output_dir"].replace("initials-v3", "initials-v2")
        self.assertEqual(v2_normalized, v3_normalized)


if __name__ == "__main__":
    unittest.main()
