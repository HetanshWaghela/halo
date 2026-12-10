import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from competition.initials.scripts import modal_app


class ModalAppTest(unittest.TestCase):
    def test_train_command_single_stage(self):
        command = modal_app.train_command("competition/initials/recipes/initials-v3.yaml")
        self.assertEqual(
            ["bash", "competition/initials/scripts/train.sh", "competition/initials/recipes/initials-v3.yaml"],
            command,
        )

    def test_train_command_with_cooldown(self):
        command = modal_app.train_command(
            "competition/initials/recipes/initials-v3.yaml",
            "competition/initials/recipes/initials-v3-cooldown.yaml",
        )
        self.assertEqual(
            [
                "bash",
                "competition/initials/scripts/train.sh",
                "competition/initials/recipes/initials-v3.yaml",
                "competition/initials/recipes/initials-v3-cooldown.yaml",
            ],
            command,
        )

    def test_klrescue_command_uses_the_distillation_stage_two_wrapper(self):
        command = modal_app.klrescue_command(
            "competition/initials/recipes/initials-v4-klrescue.yaml",
            "/mnt/halo/checkpoints/abcd1234/tail/checkpoint-1024",
        )
        self.assertEqual(
            [
                "python",
                "competition/initials/scripts/train_stage2_distill.py",
                "competition/initials/recipes/initials-v4-klrescue.yaml",
                "--initial-adapter",
                "/mnt/halo/checkpoints/abcd1234/tail/checkpoint-1024",
            ],
            command,
        )

    def test_relative_volume_path_is_resolved_under_the_modal_volume(self):
        self.assertEqual(
            "/mnt/halo/checkpoints/abcd1234/tail/checkpoint-1024",
            modal_app.run_volume_path("checkpoints/abcd1234/tail/checkpoint-1024"),
        )
        absolute = "/mnt/halo/checkpoints/abcd1234/tail/checkpoint-1024"
        self.assertEqual(absolute, modal_app.run_volume_path(absolute))
        with self.assertRaisesRegex(ValueError, "stable volume path"):
            modal_app.run_volume_path("/tmp/initials-checkpoints/tail/checkpoint-1024")

    def test_klrescue_recipe_materialization_only_changes_the_output_suffix(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "rescue.yaml"
            target = Path(directory) / "materialized.yaml"
            source.write_text(
                "model_name_or_path: base\n"
                "output_dir: /tmp/initials-checkpoints/initials-v4-klrescue\n"
                "max_steps: 300\n",
                encoding="utf-8",
            )
            (Path(directory) / "rescue.data-sha256.json").write_text('{"replay-block.jsonl": "0"}\n')
            materialized = modal_app.materialize_klrescue_recipe(str(source), "20261211T193000Z", str(target))
            content = target.read_text(encoding="utf-8")
            pin_content = (Path(directory) / "materialized.data-sha256.json").read_text(encoding="utf-8")
        self.assertEqual(str(target), materialized)
        self.assertEqual(
            "model_name_or_path: base\n"
            "output_dir: /tmp/initials-checkpoints/initials-v4-klrescue-20261211T193000Z\n"
            "max_steps: 300\n",
            content,
        )
        self.assertEqual('{"replay-block.jsonl": "0"}\n', pin_content)

    def test_klrescue_recipe_materialization_refuses_an_unsafe_suffix(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "rescue.yaml"
            source.write_text("output_dir: /tmp/out\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsafe"):
                modal_app.materialize_klrescue_recipe(
                    str(source), "bad suffix", str(Path(directory) / "materialized.yaml")
                )

    def test_klrescue_requires_a_clean_worktree_before_remote_launch(self):
        with (
            patch("competition.initials.scripts.modal_app.subprocess.check_output", return_value=" M recipe.yaml\n"),
            self.assertRaisesRegex(ValueError, "clean committed checkout"),
        ):
            modal_app.require_clean_worktree()
        with patch("competition.initials.scripts.modal_app.subprocess.check_output", return_value=""):
            modal_app.require_clean_worktree()

    def test_training_billing_record_names_both_recipes(self):
        record = modal_app.training_billing_record(
            "competition/initials/recipes/initials-v3.yaml",
            "competition/initials/recipes/initials-v3-cooldown.yaml",
            "c" * 40,
            "sha256:test",
            120,
            0,
        )
        self.assertEqual("competition/initials/recipes/initials-v3.yaml", record["recipe"])
        self.assertEqual("competition/initials/recipes/initials-v3-cooldown.yaml", record["cooldown_recipe"])
        self.assertEqual(120, record["billed_seconds"])
        self.assertEqual(0, record["returncode"])

    def test_training_billing_record_keeps_single_stage_shape(self):
        record = modal_app.training_billing_record("recipe.yaml", None, "c" * 40, "digest", 60, 1)
        self.assertIsNone(record["cooldown_recipe"])
        self.assertEqual(1, record["returncode"])


if __name__ == "__main__":
    unittest.main()
