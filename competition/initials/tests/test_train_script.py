import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRAIN_SCRIPT = ROOT / "competition" / "initials" / "scripts" / "train.sh"


class TrainScriptTest(unittest.TestCase):
    def run_with_fake_python(self, dataset_dir: str):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            recipe = directory / "recipe.yaml"
            recipe.write_text(
                "dataset:\n"
                f"- /tmp/initials-data/{dataset_dir}/train.jsonl\n"
                "# written by the data build\n"
                f"- /tmp/initials-data/{dataset_dir}/general-sd.jsonl\n"
                "conversation_field: messages\n",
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
                "exit 0\n",
                encoding="utf-8",
            )
            fake_python.chmod(0o755)
            env = dict(os.environ)
            env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
            env["FAKE_PYTHON_LOG"] = str(log)
            completed = subprocess.run(
                ["bash", str(TRAIN_SCRIPT), str(recipe)],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr + completed.stdout)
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


if __name__ == "__main__":
    unittest.main()
