import json
import tempfile
import unittest
from pathlib import Path

from competition.initials.scripts import modal_scale_adapters
from competition.initials.scripts.scale_adapter import ADAPTER_CONFIG, ADAPTER_WEIGHTS, sha256_file
from competition.initials.tests.test_scale_adapter import pack_safetensors


class ModalScaleAdaptersTest(unittest.TestCase):
    def make_parent(self, root):
        root.mkdir(parents=True)
        (root / ADAPTER_CONFIG).write_text(
            json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 4, "target_modules": ["q_proj"]}),
            encoding="utf-8",
        )
        tensors = {
            "base_model.model.layers.15.mlp.gate_proj.lora_A.weight": ("F32", [1, 1], [1.0]),
            "base_model.model.layers.15.mlp.gate_proj.lora_B.weight": ("BF16", [1, 1], [2.0]),
        }
        (root / ADAPTER_WEIGHTS).write_bytes(pack_safetensors(tensors))

    def test_specs_match_the_committed_scale_grid_names(self):
        self.assertEqual(
            [
                "initials-v3-checkpoint-13252-uniform075",
                "initials-v3-checkpoint-13252-uniform080",
                "initials-v3-checkpoint-13252-uniform085",
                "initials-v3-checkpoint-13252-upper-mlp15-34-060",
                "initials-v3-checkpoint-13252-upper-mlp15-34-075",
            ],
            [spec["name"] for spec in modal_scale_adapters.SCALE_SPECS],
        )

    def test_materialize_writes_outputs_and_reuses_valid_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / "parent"
            output = root / "scaled"
            self.make_parent(parent)
            expected = sha256_file(parent / ADAPTER_WEIGHTS)
            first = modal_scale_adapters.materialize_scale_adapters_in_volume(parent, output, expected)
            self.assertEqual(len(modal_scale_adapters.SCALE_SPECS), len(first["outputs"]))
            self.assertTrue(all(not item["reused"] for item in first["outputs"]))
            second = modal_scale_adapters.materialize_scale_adapters_in_volume(parent, output, expected)
            self.assertTrue(all(item["reused"] for item in second["outputs"]))

    def test_materialize_refuses_a_wrong_parent_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / "parent"
            self.make_parent(parent)
            with self.assertRaisesRegex(ValueError, "parent adapter weight hash mismatch"):
                modal_scale_adapters.materialize_scale_adapters_in_volume(parent, root / "scaled", "0" * 64)


if __name__ == "__main__":
    unittest.main()
