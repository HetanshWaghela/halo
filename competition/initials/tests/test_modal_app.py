import unittest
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
            tail_recipe="competition/initials/recipes/tail-plan-v3.yaml",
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
                "competition/initials/recipes/tail-plan-v3.yaml",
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
