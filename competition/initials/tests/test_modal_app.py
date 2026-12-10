import unittest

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


if __name__ == "__main__":
    unittest.main()
