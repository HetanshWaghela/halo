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


def import_modal_instruction_tail():
    with patch.dict(sys.modules, {"modal": fake_modal_module()}):
        return importlib.import_module("competition.initials.scripts.modal_instruction_tail")


class ModalInstructionTailTest(unittest.TestCase):
    def test_modal_entry_exists_and_calls_integrated_runner(self):
        import_modal_instruction_tail()
        source = Path("competition/initials/scripts/modal_instruction_tail.py").read_text(encoding="utf-8")
        self.assertIn('gpu="H100"', source)
        self.assertIn("timeout=90 * 60", source)
        self.assertIn("run_integrated_tail(", source)
        self.assertIn("ensure_tokenizer_files()", source)
        self.assertIn("tail-run-receipt.json", source)
        self.assertIn("prompt_sha256", source)
        self.assertIn("answer_sha256", source)
        self.assertIn("typing_sha256", source)
        self.assertIn("existing_replay_sha256", source)
        self.assertIn("expected_tail_sha256", source)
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

    def test_checkpoint_link_precedes_training_and_copy_list_covers_tail_artifacts(self):
        source = Path("competition/initials/scripts/modal_instruction_tail.py").read_text(encoding="utf-8")
        body = source.split("def run_instruction_tail_modal", 1)[1].split("@app.local_entrypoint", 1)[0]
        self.assertLess(body.index("link_checkpoints("), body.index("run_integrated_tail("))
        self.assertLess(body.index("run_integrated_tail("), body.index("persist_tail_outputs("))
        for name in (
            "tail.jsonl",
            "tail-replay.jsonl",
            "tail-loop-review.jsonl",
            "tail-run-receipt.json",
            "tail.manifest.json",
            "instruction-tail-summary.json",
            "adapter_config.json",
            "adapter_model.safetensors",
            "adapter_model.bin",
        ):
            self.assertIn(f'"{name}"', source)
        self.assertIn("TAIL_PUBLISH_STEPS = (512, 1024)", source)

    def test_checkpoint_link_and_post_training_persistence_with_stub_tree(self):
        module = import_modal_instruction_tail()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            volume = root / "volume"
            temporary_link = root / "tmp" / "initials-checkpoints"
            temporary_link.parent.mkdir()
            checkpoint_root = module.link_checkpoints("abcdef1234567890", volume / "checkpoints", temporary_link)
            self.assertEqual(volume / "checkpoints" / "abcdef123456", checkpoint_root)
            self.assertTrue(temporary_link.is_symlink())
            self.assertEqual(checkpoint_root, Path(temporary_link.readlink()))

            output_dir = root / "output"
            output_dir.mkdir()
            for name in module.TAIL_ARTIFACT_NAMES:
                (output_dir / name).write_text(f"{name}\n", encoding="utf-8")
            checkpoint_output = checkpoint_root / module.TAIL_CHECKPOINT_SUBDIR
            for step in module.TAIL_PUBLISH_STEPS:
                checkpoint = checkpoint_output / f"checkpoint-{step}"
                checkpoint.mkdir(parents=True)
                (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
                (checkpoint / "adapter_model.safetensors").write_bytes(f"weights-{step}".encode())
                (checkpoint / "optimizer.pt").write_bytes(f"optimizer-{step}".encode())

            persist_dir = volume / "instruction-tail" / "run-name"
            result = module.persist_tail_outputs(output_dir, persist_dir, checkpoint_output)
            for name in module.TAIL_ARTIFACT_NAMES:
                self.assertEqual(f"{name}\n", (persist_dir / name).read_text(encoding="utf-8"))
            for step in module.TAIL_PUBLISH_STEPS:
                copied = persist_dir / "checkpoints" / f"checkpoint-{step}"
                self.assertEqual(f"weights-{step}".encode(), (copied / "adapter_model.safetensors").read_bytes())
                self.assertEqual(f"optimizer-{step}".encode(), (copied / "optimizer.pt").read_bytes())
                self.assertEqual(
                    ["adapter_config.json", "adapter_model.safetensors"],
                    result["checkpoints"][str(step)]["adapter_files"],
                )


if __name__ == "__main__":
    unittest.main()


class TailTrainingImageTest(unittest.TestCase):
    def test_tail_trains_on_the_halo_training_image_not_the_serving_image(self):
        source = (Path(__file__).resolve().parents[1] / "scripts" / "modal_instruction_tail.py").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            '@app.function(image=modal_app.image, gpu="H100", volumes={"/mnt/halo": modal_app.volume}', source
        )
        self.assertNotIn("image=modal_serve.image", source)
        self.assertIn("modal_app.image_digest()", source)


class TailWaitTest(unittest.TestCase):
    def wait(self):
        return import_modal_instruction_tail().wait_for_tail_result

    def test_a_local_connection_error_does_not_escape_and_later_result_is_returned(self):
        class Call:
            object_id = "fc-test"

            def __init__(self):
                self.calls = 0

            def get(self, timeout):
                self.calls += 1
                if self.calls == 1:
                    raise ConnectionError("Deadline exceeded")
                if self.calls == 2:
                    raise TimeoutError()
                return {"persist_dir": "/mnt/halo/instruction-tail/x"}

        with patch("time.sleep"):
            document = self.wait()(Call(), attempts=5, poll_seconds=0.01)
        self.assertEqual({"persist_dir": "/mnt/halo/instruction-tail/x"}, document)

    def test_persistent_local_errors_return_none_instead_of_raising(self):
        class Call:
            object_id = "fc-test"

            def get(self, timeout):
                raise ConnectionError("Deadline exceeded")

        with patch("time.sleep"):
            self.assertIsNone(self.wait()(Call(), attempts=3, poll_seconds=0.01))
