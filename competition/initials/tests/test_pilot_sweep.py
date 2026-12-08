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

    def test_self_distilled_recipes_copy_their_source_pilot_settings(self):
        cases = {
            "pilot-sd-a.yaml": ("pilot-a.yaml", "/mnt/halo/distill/sd-v1/general-sd-pilot20.jsonl", 1e-4),
            "pilot-sd-b.yaml": ("pilot-b.yaml", "/mnt/halo/distill/sd-v1/general-sd-pilot20.jsonl", 2e-4),
            "pilot-sd-b5.yaml": ("pilot-b.yaml", "/mnt/halo/distill/sd-v1/general-sd-pilot5.jsonl", 2e-4),
        }
        for filename, (source_name, split_path, rate) in cases.items():
            with self.subTest(filename=filename):
                recipe = yaml.safe_load((RECIPES / filename).read_text())
                source = yaml.safe_load((RECIPES / source_name).read_text())
                changed = {key for key in set(recipe) | set(source) if recipe.get(key) != source.get(key)}
                self.assertEqual({"dataset", "output_dir"}, changed)
                self.assertEqual(
                    ["competition/initials/data/processed/pilot-5k.jsonl", split_path],
                    recipe["dataset"],
                )
                self.assertEqual(16, recipe["lora_r"])
                self.assertEqual(rate, recipe["learning_rate"])
                self.assertNotIn("train_sampling_strategy", recipe)
                self.assertTrue(recipe["train_on_completions_only"])
                self.assertEqual("<|turn>model\n", recipe["assistant_message_template"])
                self.assertFalse(recipe["packing"])


if __name__ == "__main__":
    unittest.main()
