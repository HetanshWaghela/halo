import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def fake_modal_module():
    module = types.ModuleType("modal")
    module.__version__ = "0.0-test"

    class Image:
        @classmethod
        def from_registry(cls, *args, **kwargs):
            return cls()

        def entrypoint(self, *args, **kwargs):
            return self

        def env(self, *args, **kwargs):
            return self

        def add_local_dir(self, *args, **kwargs):
            return self

    class Volume:
        @classmethod
        def from_name(cls, *args, **kwargs):
            return cls()

        def commit(self):
            return None

    class App:
        def __init__(self, *args, **kwargs):
            pass

        def function(self, **kwargs):
            return lambda function: function

        def local_entrypoint(self, **kwargs):
            return lambda function: function

    module.Image = Image
    module.Volume = Volume
    module.App = App
    return module


class ModalReplayAnswersTest(unittest.TestCase):
    def import_script(self):
        with patch.dict(sys.modules, {"modal": fake_modal_module()}):
            return importlib.import_module("competition.initials.scripts.modal_replay_answers")

    def test_answer_command_uses_pinned_base_and_two_sample_writer(self):
        module = self.import_script()
        command = module.replay_answers_command(Path("prompts.jsonl"), Path("out"), "http://127.0.0.1:8000", "a" * 64)
        self.assertIn("competition.initials.scripts.replay_base_answers", command)
        self.assertIn(module.modal_serve.BASE_MODEL, command)
        self.assertIn(module.modal_serve.BASE_REVISION, command)
        self.assertIn("http://127.0.0.1:8000", command)
        self.assertEqual("256", command[command.index("--batch-size") + 1])
        self.assertEqual("64", command[command.index("--workers") + 1])
        self.assertEqual("a" * 64, command[command.index("--expected-input-sha256") + 1])

    def test_remote_function_is_gpu_bound_and_endpoint_is_inserted_before_use(self):
        source = Path("competition/initials/scripts/modal_replay_answers.py").read_text(encoding="utf-8")
        self.assertIn('gpu="H100"', source)
        self.assertIn("timeout=90 * 60", source)
        self.assertIn("with modal_serve.vllm_server", source)
        self.assertIn(
            "answer_command = replay_answers_command(input_path, output_dir, endpoint, prompt_sha256)", source
        )
        self.assertLess(
            source.index("rebuilt_sha256 = sha256_file(input_path)"), source.index("with modal_serve.vllm_server")
        )
        self.assertLess(source.index("with modal_serve.vllm_server"), source.index("run_logged(answer_command"))
        self.assertIn("refusing to start the server", source)
        self.assertIn(
            "chat_template_kwargs",
            Path("competition/initials/scripts/replay_base_answers.py").read_text(encoding="utf-8"),
        )


if __name__ == "__main__":
    unittest.main()
