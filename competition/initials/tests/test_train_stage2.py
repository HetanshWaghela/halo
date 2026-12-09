import contextlib
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from competition.initials.scripts.train_stage2 import install_adapter_restore, run_stage2, validate_adapter_dir


class TrainStage2Test(unittest.TestCase):
    def test_validate_adapter_dir_requires_config_and_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "does not exist"):
                validate_adapter_dir(root / "missing")
            with self.assertRaisesRegex(ValueError, "adapter_config"):
                validate_adapter_dir(root)
            (root / "adapter_config.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "adapter_model"):
                validate_adapter_dir(root)
            (root / "adapter_model.safetensors").write_bytes(b"weights")
            validate_adapter_dir(root)

    def test_install_adapter_restore_copies_before_training(self):
        events = []
        sft = types.SimpleNamespace()

        def original(trainer, context, *, method_name, extra_start_log=None):
            events.append(("train", method_name, extra_start_log))
            return "trained"

        def restore(path, model, is_cp_mode):
            events.append(("restore", path, model, is_cp_mode))
            return path

        sft.run_trainer = original
        install_adapter_restore(sft, restore, Path("adapter"))
        context = types.SimpleNamespace(parallelism_config=types.SimpleNamespace(is_cp_mode=False))
        with contextlib.redirect_stdout(io.StringIO()):
            result = sft.run_trainer(
                types.SimpleNamespace(model="model"), context, method_name="sft", extra_start_log="log"
            )
        self.assertEqual("trained", result)
        self.assertEqual(("restore", "adapter", "model", False), events[0])
        self.assertEqual(("train", "sft", "log"), events[1])

    def test_install_adapter_restore_refuses_missing_weights(self):
        sft = types.SimpleNamespace(run_trainer=lambda *args, **kwargs: None)
        install_adapter_restore(sft, lambda *args, **kwargs: None, Path("adapter"))
        context = types.SimpleNamespace(parallelism_config=types.SimpleNamespace(is_cp_mode=False))
        with self.assertRaisesRegex(RuntimeError, "no adapter weights"):
            sft.run_trainer(types.SimpleNamespace(model="model"), context, method_name="sft")

    def test_run_stage2_restores_argv_and_invokes_main(self):
        events = []
        adapter_module = types.ModuleType("halo.checkpoint.parallel.adapters")

        def restore_adapters(path, model, is_cp_mode):
            events.append(("restore", path, model, is_cp_mode))
            return path

        adapter_module.restore_adapters = restore_adapters
        sft = types.ModuleType("scripts.training.sft")

        def original_run_trainer(trainer, context, *, method_name, extra_start_log=None):
            events.append(("train", method_name))

        def main():
            events.append(("argv", sys.argv[0], sys.argv[1]))
            sft.run_trainer(
                types.SimpleNamespace(model="model"),
                types.SimpleNamespace(parallelism_config=types.SimpleNamespace(is_cp_mode=False)),
                method_name="sft",
            )

        def with_distributed_teardown(function):
            def wrapped():
                function()

            return wrapped

        sft.run_trainer = original_run_trainer
        sft.main = main
        sft.with_distributed_teardown = with_distributed_teardown

        modules = {
            "halo": types.ModuleType("halo"),
            "halo.checkpoint": types.ModuleType("halo.checkpoint"),
            "halo.checkpoint.parallel": types.ModuleType("halo.checkpoint.parallel"),
            "halo.checkpoint.parallel.adapters": adapter_module,
            "scripts": types.ModuleType("scripts"),
            "scripts.training": types.ModuleType("scripts.training"),
            "scripts.training.sft": sft,
        }
        old_argv = sys.argv[:]
        with patch.dict(sys.modules, modules), contextlib.redirect_stdout(io.StringIO()):
            run_stage2(Path("cooldown.yaml"), Path("adapter"))
        self.assertEqual(old_argv, sys.argv)
        self.assertIn(("restore", "adapter", "model", False), events)
        self.assertIn(("argv", "scripts/training/sft.py", "cooldown.yaml"), events)
        self.assertLess(events.index(("restore", "adapter", "model", False)), events.index(("train", "sft")))


if __name__ == "__main__":
    unittest.main()
