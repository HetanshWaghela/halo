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

    def test_cooldown_recipe_is_short_sequential_and_matches_main_lora(self):
        main = yaml.safe_load((RECIPES / "initials-lr1.yaml").read_text())
        cooldown = yaml.safe_load((RECIPES / "initials-cooldown.yaml").read_text())
        self.assertEqual(["/tmp/initials-data/processed/cooldown-mix.jsonl"], cooldown["dataset"])
        self.assertEqual(300, cooldown["max_steps"])
        self.assertEqual(1.5e-5, cooldown["learning_rate"])
        self.assertEqual("cosine", cooldown["lr_scheduler_type"])
        self.assertEqual(20, cooldown["warmup_steps"])
        self.assertEqual("sequential", cooldown["train_sampling_strategy"])
        self.assertEqual(42, cooldown["seed"])
        self.assertEqual(42, cooldown["data_seed"])
        self.assertEqual("/tmp/initials-checkpoints/initials-cooldown", cooldown["output_dir"])
        for key in (
            "model_name_or_path",
            "model_revision",
            "lora_r",
            "lora_alpha",
            "lora_dropout",
            "lora_target_modules",
            "per_device_train_batch_size",
            "gradient_accumulation_steps",
            "max_length",
        ):
            self.assertEqual(main[key], cooldown[key], key)

    def test_v3_cooldown_recipe_matches_cooldown_and_v3_lora(self):
        cooldown = yaml.safe_load((RECIPES / "initials-cooldown.yaml").read_text())
        v3 = yaml.safe_load((RECIPES / "initials-v3.yaml").read_text())
        v3_cooldown = yaml.safe_load((RECIPES / "initials-v3-cooldown.yaml").read_text())
        expected = dict(cooldown)
        expected["dataset"] = ["/tmp/initials-data/processed-v3/cooldown-mix.jsonl"]
        expected["output_dir"] = "/tmp/initials-checkpoints/initials-v3-cooldown"
        self.assertEqual(expected, v3_cooldown)
        self.assertIn(
            "# labels-from: initials-v3.yaml", (RECIPES / "initials-v3-cooldown.yaml").read_text().splitlines()
        )
        for key in ("use_peft", "lora_r", "lora_alpha", "lora_dropout", "lora_target_modules"):
            self.assertEqual(v3[key], v3_cooldown[key], key)

    def test_length_repair_pilots_share_parent_budget_replay_seed_and_lora(self):
        pilot_a = yaml.safe_load((RECIPES / "pilot-length-a.yaml").read_text())
        pilot_b = yaml.safe_load((RECIPES / "pilot-length-b.yaml").read_text())
        parent = yaml.safe_load((RECIPES / "initials-v3.yaml").read_text())
        for key in (
            "model_name_or_path",
            "model_revision",
            "conversation_field",
            "train_on_completions_only",
            "train_on_last_assistant_only",
            "assistant_message_template",
            "use_peft",
            "lora_r",
            "lora_alpha",
            "lora_dropout",
            "lora_target_modules",
            "attn_implementation",
            "packing",
            "padding_free",
            "max_length",
            "per_device_train_batch_size",
            "gradient_accumulation_steps",
            "max_steps",
            "learning_rate",
            "weight_decay",
            "adam_beta2",
            "lr_scheduler_type",
            "warmup_steps",
            "seed",
            "data_seed",
        ):
            self.assertEqual(pilot_a[key], pilot_b[key], key)
        self.assertEqual(parent["lora_r"], pilot_a["lora_r"])
        self.assertEqual(parent["lora_r"], pilot_b["lora_r"])
        self.assertEqual(3000, pilot_a["max_steps"])
        self.assertEqual(42, pilot_a["seed"])
        replay = "/tmp/initials-data/pilot-length/general-sd-pilot.jsonl"
        self.assertIn(replay, pilot_a["dataset"])
        self.assertIn(replay, pilot_b["dataset"])
        self.assertEqual(["/tmp/initials-data/pilot-length/human-only-a.jsonl", replay], pilot_a["dataset"])
        self.assertEqual(
            [
                "/tmp/initials-data/pilot-length/human-shared-b.jsonl",
                "/tmp/initials-data/teacher/tranche-1.jsonl",
                replay,
            ],
            pilot_b["dataset"],
        )
        self.assertNotIn("teacher", " ".join(pilot_a["dataset"]))
        self.assertNotEqual(pilot_a["output_dir"], pilot_b["output_dir"])
        for recipe_name in ("pilot-length-a.yaml", "pilot-length-b.yaml"):
            first_lines = (RECIPES / recipe_name).read_text().splitlines()[:4]
            self.assertIn("/mnt/halo/checkpoints/PARENT_ADAPTER", " ".join(first_lines))
    def test_plan_v3_tail_template_matches_the_tail_contract(self):
        tail = yaml.safe_load((RECIPES / "tail-plan-v3.yaml").read_text())
        parent = yaml.safe_load((RECIPES / "initials-v3.yaml").read_text())
        self.assertEqual(["TAIL_TYPING_DATA_PATH_PLACEHOLDER", "TAIL_REPLAY_DATA_PATH_PLACEHOLDER"], tail["dataset"])
        self.assertTrue(tail["train_on_completions_only"])
        self.assertTrue(tail["train_on_last_assistant_only"])
        self.assertEqual(8, tail["per_device_train_batch_size"])
        self.assertEqual(2, tail["gradient_accumulation_steps"])
        self.assertEqual(1024, tail["max_steps"])
        self.assertNotIn("num_train_epochs", tail)
        self.assertEqual(1.5e-5, tail["learning_rate"])
        self.assertEqual(32, tail["warmup_steps"])
        self.assertEqual("cosine", tail["lr_scheduler_type"])
        self.assertEqual(16, tail["lora_r"])
        self.assertEqual(32, tail["lora_alpha"])
        self.assertEqual(parent["lora_target_modules"], tail["lora_target_modules"])
        self.assertFalse(tail["packing"])
        self.assertFalse(tail["padding_free"])
        self.assertEqual(512, tail["save_steps"])
        self.assertNotIn("resume_from_checkpoint", tail)
        hashes = yaml.safe_load((RECIPES / "tail-plan-v3.data-sha256.json").read_text())
        self.assertEqual(
            {
                "TAIL_REPLAY_DATA_PATH_PLACEHOLDER": "TAIL_REPLAY_SHA256_PLACEHOLDER",
                "TAIL_TYPING_DATA_PATH_PLACEHOLDER": "TAIL_TYPING_SHA256_PLACEHOLDER",
            },
            hashes,
        )
        self.assertEqual(
            "TAIL_ORDERED_MANIFEST_SHA256_PLACEHOLDER",
            (RECIPES / "tail-plan-v3.data-manifest-sha256").read_text().strip(),
        )


if __name__ == "__main__":
    unittest.main()
