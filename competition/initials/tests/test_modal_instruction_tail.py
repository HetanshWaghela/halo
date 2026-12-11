import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from competition.initials.scripts.modal_checkpoints import link_checkpoints
from competition.initials.scripts.modal_instruction_tail import publish_tail_checkpoint
from competition.initials.tests.test_scale_adapter import pack_safetensors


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
        self.assertIn("timeout=90 * 60", source)
        self.assertIn("run_integrated_tail(", source)
        self.assertIn("ensure_tokenizer_files()", source)
        self.assertLess(source.index("run_integrated_tail("), source.index("tail-run-receipt.json"))
        self.assertIn("prompt_sha256", source)
        self.assertIn("link_checkpoints(commit)", source)
        self.assertIn('"checkpoint_root"', source)
        self.assertIn('"instruction-tail"', source)

    def test_checkpoint_link_targets_the_commit_volume_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = link_checkpoints("abcdef1234567890", root / "checkpoints", root / "link")
            self.assertEqual(root / "checkpoints" / "abcdef123456", target)
            self.assertEqual(target.resolve(), (root / "link").resolve())
            self.assertTrue(target.is_dir())

    def test_publish_tail_checkpoint_copies_and_reuses_identical_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            target = root / "target"
            source.mkdir()
            (source / "adapter_config.json").write_text(json.dumps({"r": 16}), encoding="utf-8")
            (source / "adapter_model.safetensors").write_bytes(pack_safetensors({"x": ("F32", [1, 1], [1.0])}))
            first = publish_tail_checkpoint(source, target)
            second = publish_tail_checkpoint(source, target)
            self.assertFalse(first["reused"])
            self.assertTrue(second["reused"])
            self.assertEqual(first["sha256"], second["sha256"])
            (source / "adapter_model.safetensors").write_bytes(pack_safetensors({"x": ("F32", [1, 1], [2.0])}))
            with self.assertRaisesRegex(ValueError, "differs"):
                publish_tail_checkpoint(source, target)


if __name__ == "__main__":
    unittest.main()
