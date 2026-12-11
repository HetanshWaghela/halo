import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRAIN_SCRIPT = ROOT / "competition" / "initials" / "scripts" / "train.sh"


class TrainScriptTest(unittest.TestCase):
    def run_with_fake_python(
        self,
        dataset_dir: str,
        expected_hashes: dict | None = None,
        returncode: int = 0,
        cooldown: bool = False,
        incomplete_latest: bool = False,
        wrong_cooldown_path: bool = False,
        cooldown_rows_per_class: int | None = None,
        cooldown_typing_rows_per_replay: int | None = None,
        skip_builds: bool = False,
    ):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            recipe = directory / "recipe.yaml"
            recipe.write_text(
                "dataset:\n"
                f"- /tmp/initials-data/{dataset_dir}/train.jsonl\n"
                "# written by the data build\n"
                f"- /tmp/initials-data/{dataset_dir}/general-sd.jsonl\n"
                "conversation_field: messages\n"
                f"output_dir: {directory}/main-output\n",
                encoding="utf-8",
            )
            if expected_hashes is not None:
                (directory / "recipe.data-sha256.json").write_text(json.dumps(expected_hashes), encoding="utf-8")
            cooldown_recipe = directory / "cooldown.yaml"
            cooldown_dataset_dir = "elsewhere" if wrong_cooldown_path else dataset_dir
            cooldown_recipe.write_text(
                "dataset:\n"
                f"- /tmp/initials-data/{cooldown_dataset_dir}/cooldown-mix.jsonl\n"
                "conversation_field: messages\n"
                f"output_dir: {directory}/cooldown-output\n",
                encoding="utf-8",
            )
            bin_dir = directory / "bin"
            bin_dir.mkdir()
            log = directory / "python.log"
            fake_python = bin_dir / "python"
            fake_python.write_text(
                "#!/usr/bin/env bash\n"
                'printf \'%s\\n\' "$*" >> "$FAKE_PYTHON_LOG"\n'
                'if [ "${1:-}" = - ] && [ -n "${2:-}" ]; then\n'
                '  exec python3 "$@"\n'
                "fi\n"
                'if [ "${1:-}" = scripts/training/sft.py ]; then\n'
                "  out=$(sed -n 's/^output_dir:[[:space:]]*//p' \"${2:-}\" | head -1 | awk '{print $1}')\n"
                '  if [ -n "$out" ]; then\n'
                '    mkdir -p "$out/checkpoint-3"\n'
                '    : > "$out/checkpoint-3/adapter_model.safetensors"\n'
                '    : > "$out/checkpoint-3/trainer_state.json"\n'
                '    if [ -n "${FAKE_INCOMPLETE_LATEST:-}" ]; then\n'
                '      mkdir -p "$out/checkpoint-4"\n'
                "    fi\n"
                "  fi\n"
                "fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            fake_python.chmod(0o755)
            env = dict(os.environ)
            env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
            env["FAKE_PYTHON_LOG"] = str(log)
            if incomplete_latest:
                env["FAKE_INCOMPLETE_LATEST"] = "1"
            if cooldown_rows_per_class is not None:
                env["COOLDOWN_ROWS_PER_CLASS"] = str(cooldown_rows_per_class)
            if cooldown_typing_rows_per_replay is not None:
                env["COOLDOWN_TYPING_ROWS_PER_REPLAY"] = str(cooldown_typing_rows_per_replay)
            if skip_builds:
                env["INITIALS_SKIP_DATA_BUILD"] = "1"
                env["INITIALS_SKIP_COOLDOWN_BUILD"] = "1"
            command = ["bash", str(TRAIN_SCRIPT), str(recipe)]
            if cooldown:
                command.append(str(cooldown_recipe))
            completed = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, returncode, completed.stderr + completed.stdout)
            return completed.stdout, log.read_text(encoding="utf-8")

    def test_v1_recipe_uses_original_builder_and_output(self):
        stdout, python_log = self.run_with_fake_python("processed")
        self.assertIn("data_builder=competition.initials.data.build\n", stdout)
        self.assertIn("processed=/tmp/initials-data/processed\n", stdout)
        self.assertIn("-m competition.initials.data.build --cache", python_log)
        self.assertIn("--output /tmp/initials-data/processed\n", python_log)

    def test_v2_recipe_uses_v2_builder_and_output(self):
        stdout, python_log = self.run_with_fake_python("processed-v2")
        self.assertIn("data_builder=competition.initials.data.build_v2\n", stdout)
        self.assertIn("processed=/tmp/initials-data/processed-v2\n", stdout)
        self.assertIn("-m competition.initials.data.build_v2 --cache", python_log)
        self.assertIn("--output /tmp/initials-data/processed-v2\n", python_log)
        self.assertNotIn("--data-version", python_log)

    def test_v3_recipe_uses_v3_builder_mode_and_output(self):
        stdout, python_log = self.run_with_fake_python("processed-v3")
        self.assertIn("data_builder=competition.initials.data.build_v2\n", stdout)
        self.assertIn("processed=/tmp/initials-data/processed-v3\n", stdout)
        self.assertIn("-m competition.initials.data.build_v2 --cache", python_log)
        self.assertIn("--output /tmp/initials-data/processed-v3 --data-version 3\n", python_log)
        self.assertNotIn("-m competition.initials.data.build --cache", python_log)

    def test_pinned_hash_mismatch_stops_before_training(self):
        stdout, python_log = self.run_with_fake_python("processed-v2", {"train.jsonl": "0" * 64}, returncode=1)
        self.assertIn("data_sha256 train.jsonl expected=" + "0" * 64 + " actual=", stdout)
        self.assertNotIn("data_sha256=verified", stdout)
        self.assertNotIn("scripts/training/sft.py", python_log)

    def test_recipe_without_pinned_hashes_skips_the_check(self):
        stdout, python_log = self.run_with_fake_python("processed-v2")
        self.assertNotIn("data_sha256", stdout)
        self.assertIn("scripts/training/sft.py", python_log)

    def test_single_recipe_keeps_one_training_command(self):
        _stdout, python_log = self.run_with_fake_python("processed")
        self.assertNotIn("-m competition.initials.data.cooldown", python_log)
        self.assertNotIn("train_stage2.py", python_log)
        self.assertEqual(1, sum(line.startswith("scripts/training/sft.py ") for line in python_log.splitlines()))

    def test_cooldown_argument_builds_mix_then_runs_two_stages(self):
        stdout, python_log = self.run_with_fake_python("processed", cooldown=True)
        lines = python_log.splitlines()
        build_index = next(
            index for index, line in enumerate(lines) if "-m competition.initials.data.cooldown" in line
        )
        main_index = next(index for index, line in enumerate(lines) if line.startswith("scripts/training/sft.py "))
        stage2_index = next(index for index, line in enumerate(lines) if "train_stage2.py" in line)
        self.assertLess(build_index, main_index)
        self.assertLess(main_index, stage2_index)
        self.assertIn("--train /tmp/initials-data/processed/train.jsonl", lines[build_index])
        self.assertIn("--replay /tmp/initials-data/processed/general-sd.jsonl", lines[build_index])
        self.assertIn("--output /tmp/initials-data/processed/cooldown-mix.jsonl", lines[build_index])
        self.assertRegex(lines[stage2_index], r"--initial-adapter .*/main-output/checkpoint-3$")
        self.assertIn("initial_adapter=", stdout)

    def test_cooldown_ratio_environment_reaches_the_builder(self):
        _stdout, python_log = self.run_with_fake_python(
            "processed-v3", cooldown=True, cooldown_rows_per_class=368, cooldown_typing_rows_per_replay=12
        )
        build_line = next(line for line in python_log.splitlines() if "-m competition.initials.data.cooldown" in line)
        self.assertIn("--rows-per-class 368", build_line)
        self.assertIn("--typing-rows-per-replay 12", build_line)

    def test_v3_cooldown_pair_uses_v3_processed_layout(self):
        stdout, python_log = self.run_with_fake_python("processed-v3", cooldown=True)
        lines = python_log.splitlines()
        build_line = next(line for line in lines if "-m competition.initials.data.cooldown" in line)
        self.assertIn("--train /tmp/initials-data/processed-v3/train.jsonl", build_line)
        self.assertIn("--replay /tmp/initials-data/processed-v3/general-sd.jsonl", build_line)
        self.assertIn("--output /tmp/initials-data/processed-v3/cooldown-mix.jsonl", build_line)
        self.assertIn("processed=/tmp/initials-data/processed-v3\n", stdout)
        self.assertIn("train_stage2.py", python_log)

    def test_incomplete_newest_checkpoint_stops_before_stage2(self):
        _stdout, python_log = self.run_with_fake_python(
            "processed", cooldown=True, incomplete_latest=True, returncode=1
        )
        self.assertIn("scripts/training/sft.py", python_log)
        self.assertNotIn("train_stage2.py", python_log)

    def test_mismatched_cooldown_data_path_stops_before_training(self):
        _stdout, python_log = self.run_with_fake_python(
            "processed", cooldown=True, wrong_cooldown_path=True, returncode=2
        )
        self.assertNotIn("-m competition.initials.data.cooldown", python_log)
        self.assertNotIn("scripts/training/sft.py", python_log)

    def test_wrapper_flags_skip_rebuilds_but_keep_training_order(self):
        _stdout, python_log = self.run_with_fake_python("processed-v3", cooldown=True, skip_builds=True)
        self.assertNotIn("-m competition.initials.data.build_v2", python_log)
        self.assertNotIn("-m competition.initials.data.cooldown", python_log)
        lines = python_log.splitlines()
        main_index = next(index for index, line in enumerate(lines) if line.startswith("scripts/training/sft.py "))
        stage2_index = next(index for index, line in enumerate(lines) if "train_stage2.py" in line)
        self.assertLess(main_index, stage2_index)


if __name__ == "__main__":
    unittest.main()
