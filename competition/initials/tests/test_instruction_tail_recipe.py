import unittest
from pathlib import Path

import yaml

RECIPES = Path(__file__).resolve().parents[1] / "recipes"


class InstructionTailRecipeTest(unittest.TestCase):
    def setUp(self):
        self.recipe = yaml.safe_load((RECIPES / "initials-v3-instruction-tail.yaml").read_text())
        self.parent = yaml.safe_load((RECIPES / "initials-v3.yaml").read_text())

    def test_tail_schedule_learning_rate_and_checkpoints(self):
        self.assertEqual(3.5e-5, self.recipe["learning_rate"])
        self.assertNotEqual(1.5e-5, self.recipe["learning_rate"])
        self.assertEqual(1024, self.recipe["max_steps"])
        self.assertEqual(32, self.recipe["warmup_steps"])
        self.assertEqual("cosine", self.recipe["lr_scheduler_type"])
        self.assertEqual("steps", self.recipe["save_strategy"])
        self.assertEqual(512, self.recipe["save_steps"])
        self.assertEqual(0, self.recipe["max_steps"] % self.recipe["save_steps"])
        self.assertEqual(
            [512, 1024],
            list(range(self.recipe["save_steps"], self.recipe["max_steps"] + 1, self.recipe["save_steps"])),
        )

    def test_sequential_layout_and_last_assistant_loss_are_enabled(self):
        self.assertEqual("sequential", self.recipe["train_sampling_strategy"])
        self.assertTrue(self.recipe["train_on_completions_only"])
        self.assertTrue(self.recipe["train_on_last_assistant_only"])
        self.assertEqual(8, self.recipe["per_device_train_batch_size"])
        self.assertEqual(2, self.recipe["gradient_accumulation_steps"])
        self.assertEqual(16, self.recipe["per_device_train_batch_size"] * self.recipe["gradient_accumulation_steps"])
        self.assertEqual(16_384, self.recipe["max_steps"] * 16)

    def test_lora_and_base_match_the_parent(self):
        for key in (
            "model_name_or_path",
            "model_revision",
            "use_peft",
            "lora_r",
            "lora_alpha",
            "lora_dropout",
            "lora_target_modules",
            "attn_implementation",
            "max_length",
            "assistant_message_template",
            "weight_decay",
            "adam_beta2",
            "seed",
            "data_seed",
        ):
            self.assertEqual(self.parent[key], self.recipe[key], key)
        self.assertEqual(16, self.recipe["lora_r"])
        self.assertEqual(["/tmp/initials-data/instruction-tail/tail.jsonl"], self.recipe["dataset"])
        self.assertEqual("/tmp/initials-checkpoints/initials-v3-instruction-tail", self.recipe["output_dir"])
        self.assertNotIn("resume_from_checkpoint", self.recipe)


if __name__ == "__main__":
    unittest.main()
