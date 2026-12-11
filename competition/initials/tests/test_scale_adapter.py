import json
import struct
import tempfile
import unittest
from pathlib import Path

from competition.initials.scripts.scale_adapter import scale_adapter


def pack_safetensors(tensors):
    offset = 0
    header = {}
    payload = bytearray()
    for name, (dtype, shape, values) in tensors.items():
        if dtype == "F32":
            raw = struct.pack("<" + "f" * len(values), *values)
        elif dtype == "BF16":
            raw = bytearray()
            for value in values:
                bits = int.from_bytes(struct.pack(">f", value), "big")
                rounded = bits + 0x7FFF + ((bits >> 16) & 1)
                raw.extend((rounded >> 16).to_bytes(2, "little"))
            raw = bytes(raw)
        else:
            raise AssertionError(dtype)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        payload.extend(raw)
        offset += len(raw)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    return len(encoded).to_bytes(8, "little") + encoded + bytes(payload)


def unpack_safetensors(path):
    payload = path.read_bytes()
    size = int.from_bytes(payload[:8], "little")
    header = json.loads(payload[8 : 8 + size])
    data = payload[8 + size :]
    return header, data


def tensor_values(header, data, name):
    info = header[name]
    start, end = info["data_offsets"]
    raw = data[start:end]
    if info["dtype"] == "F32":
        return list(struct.unpack("<" + "f" * (len(raw) // 4), raw))
    if info["dtype"] == "BF16":
        return [
            struct.unpack(">f", (int.from_bytes(raw[index : index + 2], "little") << 16).to_bytes(4, "big"))[0]
            for index in range(0, len(raw), 2)
        ]
    raise AssertionError(info["dtype"])


class ScaleAdapterTest(unittest.TestCase):
    def make_adapter(self, root):
        root.mkdir()
        (root / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "r": 2,
                    "lora_alpha": 4,
                    "target_modules": ["q_proj"],
                    "use_rslora": False,
                    "use_dora": False,
                }
            ),
            encoding="utf-8",
        )
        tensors = {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": (
                "F32",
                [2, 2],
                [1.0, 2.0, 3.0, 4.0],
            ),
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": (
                "BF16",
                [2, 2],
                [1.0, -2.0, 0.5, 4.0],
            ),
        }
        (root / "adapter_model.safetensors").write_bytes(pack_safetensors(tensors))
        (root / "README.txt").write_text("adapter note\n", encoding="utf-8")

    def test_lambda_one_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "adapter"
            target = Path(directory) / "scaled"
            self.make_adapter(source)
            receipt = scale_adapter(source, target, 1.0)
            self.assertEqual(
                (source / "adapter_model.safetensors").read_bytes(),
                (target / "adapter_model.safetensors").read_bytes(),
            )
            self.assertEqual([], receipt["changed_tensors"])
            self.assertEqual("adapter note\n", (target / "README.txt").read_text())

    def test_lambda_half_scales_only_lora_b(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "adapter"
            target = Path(directory) / "scaled"
            self.make_adapter(source)
            receipt = scale_adapter(source, target, 0.5)
            header, data = unpack_safetensors(target / "adapter_model.safetensors")
            a_name = "base_model.model.layers.0.self_attn.q_proj.lora_A.weight"
            b_name = "base_model.model.layers.0.self_attn.q_proj.lora_B.weight"
            self.assertEqual([1.0, 2.0, 3.0, 4.0], tensor_values(header, data, a_name))
            self.assertEqual([0.5, -1.0, 0.25, 2.0], tensor_values(header, data, b_name))
            self.assertEqual(1, receipt["scaled_tensors"])
            self.assertEqual(1, len(receipt["changed_tensors"]))
            self.assertIn("adapter_model.safetensors", receipt["output_sha256"])

    def test_lambda_zero_makes_adapter_equivalent_to_base(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "adapter"
            target = Path(directory) / "scaled"
            self.make_adapter(source)
            scale_adapter(source, target, 0.0)
            header, data = unpack_safetensors(target / "adapter_model.safetensors")
            b_name = "base_model.model.layers.0.self_attn.q_proj.lora_B.weight"
            self.assertEqual([0.0, 0.0, 0.0, 0.0], tensor_values(header, data, b_name))

    def test_upper_mlp_selection_scales_only_gate_up_down_in_the_layer_range(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "adapter"
            target = Path(directory) / "scaled"
            source.mkdir()
            (source / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 4}), encoding="utf-8"
            )
            names = [
                "base_model.model.language_model.layers.15.mlp.gate_proj.lora_B.weight",
                "base_model.model.language_model.layers.34.mlp.down_proj.lora_B.weight",
                "base_model.model.language_model.layers.14.mlp.up_proj.lora_B.weight",
                "base_model.model.language_model.layers.20.self_attn.q_proj.lora_B.weight",
                "base_model.model.language_model.layers.15.mlp.gate_proj.lora_A.weight",
            ]
            tensors = {name: ("F32", [1, 1], [1.0]) for name in names}
            (source / "adapter_model.safetensors").write_bytes(pack_safetensors(tensors))

            receipt = scale_adapter(source, target, 0.5, upper_mlp_layers=(15, 34))

            header, data = unpack_safetensors(target / "adapter_model.safetensors")
            self.assertEqual([0.5], tensor_values(header, data, names[0]))
            self.assertEqual([0.5], tensor_values(header, data, names[1]))
            self.assertEqual([1.0], tensor_values(header, data, names[2]))
            self.assertEqual([1.0], tensor_values(header, data, names[3]))
            self.assertEqual([1.0], tensor_values(header, data, names[4]))
            self.assertEqual(2, receipt["scaled_tensors"])
            self.assertEqual(4, receipt["lora_b_tensors"])
            self.assertEqual({"kind": "upper-mlp", "first_layer": 15, "last_layer": 34}, receipt["selection"])

    def test_output_must_not_exist(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "adapter"
            target = Path(directory) / "scaled"
            self.make_adapter(source)
            target.mkdir()
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                scale_adapter(source, target, 0.5)


if __name__ == "__main__":
    unittest.main()
