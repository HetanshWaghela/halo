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


class ModalInstructionTailTest(unittest.TestCase):
    def test_modal_entry_exists_and_calls_integrated_runner(self):
        with patch.dict(sys.modules, {"modal": fake_modal_module()}):
            importlib.import_module("competition.initials.scripts.modal_instruction_tail")
        source = Path("competition/initials/scripts/modal_instruction_tail.py").read_text(encoding="utf-8")
        self.assertIn('gpu="H100"', source)
        self.assertIn("run_integrated_tail(", source)
        self.assertIn("ensure_tokenizer_files()", source)
        self.assertLess(source.index("run_integrated_tail("), source.index("tail-run-receipt.json"))
        self.assertIn("prompt_sha256", source)


if __name__ == "__main__":
    unittest.main()
