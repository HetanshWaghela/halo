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

    def test_beam_command_passes_exact_search_options(self):
        command = modal_app.beam_command("panel.jsonl", "out", "adapter", "16,32,64", 200, "tm1-plan", 0.25, "system")
        self.assertEqual(
            [
                "python",
                "competition/initials/scripts/beam_eval.py",
                "--panel",
                "panel.jsonl",
                "--output-dir",
                "out",
                "--beam-widths",
                "16,32,64",
                "--selection",
                "tm1-plan",
                "--base-prior",
                "0.25",
                "--adapter",
                "adapter",
                "--rows",
                "200",
                "--system",
                "system",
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

    def test_klrescue_command_can_pin_the_adapter_hash_and_mark_smoke(self):
        digest = "a" * 64
        command = modal_app.klrescue_command("rescue.yaml", "/mnt/halo/adapter", digest, smoke=True)
        self.assertEqual(
            [
                "python",
                "competition/initials/scripts/train_stage2_distill.py",
                "rescue.yaml",
                "--initial-adapter",
                "/mnt/halo/adapter",
                "--expected-adapter-hash",
                digest,
                "--smoke",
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
                "max_steps: 300\n"
                "save_steps: 100\n",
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
            "max_steps: 300\n"
            "save_steps: 100\n",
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

    def test_smoke_materialization_uses_five_steps_and_the_first_eighty_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "rescue.yaml"
            target = Path(directory) / "smoke.yaml"
            source.write_text(
                "output_dir: /tmp/initials-checkpoints/initials-v4-klrescue\n"
                "max_steps: 300\n"
                "save_steps: 100\n"
                "per_device_train_batch_size: 8\n"
                "gradient_accumulation_steps: 2\n",
                encoding="utf-8",
            )
            modal_app.materialize_klrescue_smoke_recipe(str(source), "20261211T193000Z", str(target))
            content = target.read_text(encoding="utf-8")
        self.assertIn("output_dir: /tmp/initials-checkpoints/initials-v4-klrescue-smoke-20261211T193000Z\n", content)
        self.assertIn("max_steps: 5\n", content)
        self.assertIn("save_steps: 5\n", content)
        self.assertEqual(80, modal_app.SMOKE_STEPS * 8 * 2)
        self.assertEqual(80, modal_app.SMOKE_ROWS)

    def test_materialization_adds_the_gradient_checkpointing_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "rescue.yaml"
            target = Path(directory) / "materialized.yaml"
            source.write_text("output_dir: /tmp/out\nmax_steps: 300\n", encoding="utf-8")
            modal_app.materialize_klrescue_recipe(
                str(source), "20261211T193000Z", str(target), gradient_checkpointing=True
            )
            content = target.read_text(encoding="utf-8")
        self.assertIn("gradient_checkpointing: true\n", content)

    def test_smoke_materialization_requires_the_full_recipe_step_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "rescue.yaml"
            source.write_text("output_dir: /tmp/out\nmax_steps: 300\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "save_steps"):
                modal_app.materialize_klrescue_smoke_recipe(
                    str(source), "20261211T193000Z", str(Path(directory) / "smoke.yaml")
                )

    def test_klrescue_requires_a_clean_worktree_before_remote_launch(self):
        with (
            patch("competition.initials.scripts.modal_app.subprocess.check_output", return_value=" M recipe.yaml\n"),
            self.assertRaisesRegex(ValueError, "clean committed checkout"),
        ):
            modal_app.require_clean_worktree()
        with patch("competition.initials.scripts.modal_app.subprocess.check_output", return_value=""):
            modal_app.require_clean_worktree()

    def test_klrescue_entry_passes_the_hash_and_checkpointing_flag_to_the_remote_function(self):
        digest = "b" * 64
        with (
            patch.object(modal_app, "repo_commit", return_value="c" * 40),
            patch.object(modal_app, "image_digest", return_value="sha256:image"),
            patch.object(modal_app, "require_clean_worktree"),
            patch.object(modal_app.klrescue, "remote", return_value=0) as remote,
            self.assertRaises(SystemExit) as raised,
        ):
            modal_app.main(
                recipe="rescue.yaml",
                mode="klrescue",
                initial_adapter="checkpoints/tail/checkpoint-1024",
                expected_adapter_hash=digest,
                gradient_checkpointing=True,
            )
        self.assertEqual(0, raised.exception.code)
        remote.assert_called_once_with(
            "rescue.yaml", "checkpoints/tail/checkpoint-1024", "c" * 40, "sha256:image", digest, True
        )

    def test_klrescue_smoke_entry_passes_the_hash_and_checkpointing_flag(self):
        digest = "b" * 64
        with (
            patch.object(modal_app, "repo_commit", return_value="c" * 40),
            patch.object(modal_app, "image_digest", return_value="sha256:image"),
            patch.object(modal_app, "require_clean_worktree"),
            patch.object(modal_app.klrescue_smoke, "remote", return_value=0) as remote,
            self.assertRaises(SystemExit) as raised,
        ):
            modal_app.main(
                recipe="rescue.yaml",
                mode="klrescue-smoke",
                initial_adapter="checkpoints/tail/checkpoint-1024",
                expected_adapter_hash=digest,
                gradient_checkpointing=True,
            )
        self.assertEqual(0, raised.exception.code)
        remote.assert_called_once_with(
            "rescue.yaml", "checkpoints/tail/checkpoint-1024", "c" * 40, "sha256:image", digest, True
        )

    def test_klrescue_entry_rejects_a_malformed_hash_before_remote_launch(self):
        with (
            patch.object(modal_app, "repo_commit", return_value="c" * 40),
            patch.object(modal_app, "image_digest", return_value="sha256:image"),
            patch.object(modal_app.klrescue, "remote") as remote,
            self.assertRaisesRegex(ValueError, "lowercase sha256"),
        ):
            modal_app.main(mode="klrescue", initial_adapter="checkpoints/tail", expected_adapter_hash="ABC")
        remote.assert_not_called()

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

    def test_train_chain_command_chain_with_cooldown(self):
        command = modal_app.train_chain_command(
            "chain",
            "/mnt/halo/chain/run",
            recipe="competition/initials/recipes/initials-v3.yaml",
            tail_recipe="competition/initials/recipes/initials-v3-instruction-tail.yaml",
            cooldown_recipe="competition/initials/recipes/initials-v3-cooldown.yaml",
            smoke_steps=50,
            commit="c" * 40,
        )
        self.assertEqual(
            [
                "bash",
                "competition/initials/scripts/train_chain.sh",
                "--mode",
                "chain",
                "--output-dir",
                "/mnt/halo/chain/run",
                "--parent-recipe",
                "competition/initials/recipes/initials-v3.yaml",
                "--tail-recipe",
                "competition/initials/recipes/initials-v3-instruction-tail.yaml",
                "--parent-had-cooldown",
                "--parent-cooldown-recipe",
                "competition/initials/recipes/initials-v3-cooldown.yaml",
                "--smoke-steps",
                "50",
                "--expected-commit",
                "c" * 40,
            ],
            command,
        )

    def test_train_chain_command_tail_only_verifies_parent_hash(self):
        command = modal_app.train_chain_command(
            "tail",
            "/mnt/halo/chain/tail-run",
            tail_recipe="tail.yaml",
            initial_adapter="/mnt/halo/parent",
            expected_parent_weight_sha256="a" * 64,
        )
        self.assertIn("--initial-adapter", command)
        self.assertIn("/mnt/halo/parent", command)
        self.assertIn("--expected-parent-weight-sha256", command)
        self.assertIn("a" * 64, command)
        self.assertNotIn("--parent-recipe", command)

    def test_chain_billing_record_names_mode_and_output(self):
        record = modal_app.chain_billing_record(
            "tail", "/mnt/halo/chain/run", "", "tail.yaml", "c" * 40, "digest", 30, 0
        )
        self.assertEqual("tail", record["mode"])
        self.assertEqual("/mnt/halo/chain/run", record["output_dir"])
        self.assertEqual("tail.yaml", record["tail_recipe"])

    def test_repo_dirty_detection_reads_porcelain_status(self):
        with patch("competition.initials.scripts.modal_app.subprocess.check_output", return_value=" M file\n"):
            self.assertTrue(modal_app.repo_is_dirty())
        with patch("competition.initials.scripts.modal_app.subprocess.check_output", return_value=""):
            self.assertFalse(modal_app.repo_is_dirty())


if __name__ == "__main__":
    unittest.main()
