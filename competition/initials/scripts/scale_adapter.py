"""Write a PEFT LoRA adapter whose effective update is scaled by a constant."""

import argparse
import hashlib
import json
import math
import shutil
import struct
from pathlib import Path
from typing import Any

ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
RECEIPT = "scale-receipt.json"
_SKIPPED_FILES = {
    "optimizer.pt",
    "optimizer.bin",
    "scheduler.pt",
    "scheduler.bin",
    "trainer_state.json",
    "training_args.bin",
}
_FLOAT_DTYPES = {"BF16", "F16", "F32", "F64"}
_DTYPE_WIDTH = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_safetensors(path: Path) -> tuple[dict[str, Any], bytes, bytes]:
    payload = path.read_bytes()
    if len(payload) < 8:
        raise ValueError(f"{path} is too short to be a safetensors file")
    header_length = int.from_bytes(payload[:8], "little")
    header_end = 8 + header_length
    if header_length <= 0 or header_end > len(payload):
        raise ValueError(f"{path} has an invalid safetensors header length")
    try:
        header = json.loads(payload[8:header_end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path} has an invalid safetensors header") from error
    if not isinstance(header, dict):
        raise ValueError(f"{path} has a non-object safetensors header")
    return header, payload[:header_end], payload[header_end:]


def _write_safetensors(path: Path, header: dict[str, Any], data: bytes) -> None:
    encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + data)


def _tensor_info(header: dict[str, Any], name: str) -> tuple[str, list[int], tuple[int, int]]:
    info = header.get(name)
    if not isinstance(info, dict):
        raise ValueError(f"safetensors entry {name!r} is not an object")
    dtype = str(info.get("dtype", ""))
    shape = info.get("shape")
    offsets = info.get("data_offsets")
    if dtype not in _FLOAT_DTYPES:
        raise ValueError(f"LoRA B tensor {name!r} has unsupported dtype {dtype!r}")
    if not isinstance(shape, list) or not all(isinstance(value, int) and value >= 0 for value in shape):
        raise ValueError(f"LoRA B tensor {name!r} has an invalid shape")
    if (
        not isinstance(offsets, list)
        or len(offsets) != 2
        or not all(isinstance(value, int) for value in offsets)
        or offsets[0] < 0
        or offsets[1] < offsets[0]
    ):
        raise ValueError(f"LoRA B tensor {name!r} has invalid data offsets")
    elements = math.prod(shape)
    width = _DTYPE_WIDTH[dtype]
    if offsets[1] - offsets[0] != elements * width:
        raise ValueError(f"LoRA B tensor {name!r} has inconsistent shape and byte range")
    return dtype, shape, (offsets[0], offsets[1])


def is_lora_b_key(name: str) -> bool:
    return name.endswith((".lora_B.weight", ".lora_B.bias", ".lora_embedding_B.weight")) or ".lora_B." in name


def is_lora_a_key(name: str) -> bool:
    return name.endswith((".lora_A.weight", ".lora_A.bias", ".lora_embedding_A.weight")) or ".lora_A." in name


def _float_from_bytes(dtype: str, raw: bytes, index: int) -> float:
    if dtype == "F64":
        return float(struct.unpack_from("<d", raw, index)[0])
    if dtype == "F32":
        return float(struct.unpack_from("<f", raw, index)[0])
    if dtype == "F16":
        return float(struct.unpack_from("<e", raw, index)[0])
    bits = int.from_bytes(raw[index : index + 2], "little")
    return struct.unpack(">f", (bits << 16).to_bytes(4, "big"))[0]


def _float_to_bytes(dtype: str, value: float) -> bytes:
    if dtype == "F64":
        return struct.pack("<d", value)
    if dtype == "F32":
        return struct.pack("<f", value)
    if dtype == "F16":
        return struct.pack("<e", value)
    f32 = bytearray(struct.pack(">f", value))
    bits = int.from_bytes(f32, "big")
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        return (0x7FC0 | ((bits >> 16) & 0x003F)).to_bytes(2, "little")
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)
    return (rounded >> 16).to_bytes(2, "little")


def _scale_tensor(dtype: str, raw: bytes, factor: float) -> bytes:
    width = _DTYPE_WIDTH[dtype]
    output = bytearray(len(raw))
    for start in range(0, len(raw), width):
        output[start : start + width] = _float_to_bytes(dtype, _float_from_bytes(dtype, raw, start) * factor)
    return bytes(output)


def _validate_config(config: dict[str, Any], path: Path) -> None:
    if config.get("peft_type") not in {None, "LORA"}:
        raise ValueError(f"{path} is not a LoRA adapter config")
    if config.get("use_dora"):
        raise ValueError("DoRA adapters cannot be scaled by rewriting lora_B")
    if config.get("modules_to_save"):
        raise ValueError("adapters with modules_to_save cannot be scaled by rewriting lora_B")
    if not isinstance(config.get("r"), int) or int(config["r"]) <= 0:
        raise ValueError(f"{path} needs a positive integer r")


def _copy_sidecars(source: Path, target: Path) -> list[str]:
    copied = []
    for path in sorted(source.iterdir()):
        excluded = {ADAPTER_WEIGHTS, "adapter_model.bin", "adapter_model.pt", RECEIPT}
        if not path.is_file() or path.name in excluded or path.name in _SKIPPED_FILES:
            continue
        if path.name.startswith(("optimizer", "scheduler", "rng_state")):
            continue
        shutil.copyfile(path, target / path.name)
        copied.append(path.name)
    return copied


def scale_adapter(source: Path, target: Path, factor: float) -> dict[str, Any]:
    source = source.resolve()
    target = target.resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"adapter directory not found: {source}")
    config_path = source / ADAPTER_CONFIG
    weights_path = source / ADAPTER_WEIGHTS
    if not config_path.is_file():
        raise FileNotFoundError(f"missing {ADAPTER_CONFIG} under {source}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"missing {ADAPTER_WEIGHTS} under {source}; adapter_model.bin is not supported")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid adapter config: {config_path}") from error
    _validate_config(config, config_path)
    if not math.isfinite(factor) or factor < 0:
        raise ValueError("lambda must be a finite non-negative number")
    if target.exists():
        raise FileExistsError(f"output directory already exists: {target}")
    if source == target or source in target.parents:
        raise ValueError("output must not be inside the input adapter directory")

    target.mkdir(parents=True)
    copied = _copy_sidecars(source, target)
    input_hashes = {
        ADAPTER_CONFIG: sha256_file(config_path),
        ADAPTER_WEIGHTS: sha256_file(weights_path),
    }
    header, _prefix, data = _read_safetensors(weights_path)
    tensor_names = [str(name) for name in header if name != "__metadata__"]
    b_names = [name for name in tensor_names if is_lora_b_key(name)]
    a_names = [name for name in tensor_names if is_lora_a_key(name)]
    if not b_names:
        raise ValueError(f"no lora_B tensors found in {weights_path}")

    if factor == 1.0:
        shutil.copyfile(weights_path, target / ADAPTER_WEIGHTS)
        changed = []
    else:
        output = bytearray(data)
        changed = []
        for name in b_names:
            dtype, shape, (start, end) = _tensor_info(header, name)
            if end > len(data):
                raise ValueError(f"tensor {name!r} extends beyond the safetensors payload")
            output[start:end] = _scale_tensor(dtype, data[start:end], factor)
            changed.append({"name": name, "dtype": dtype, "shape": shape, "elements": math.prod(shape)})
        _write_safetensors(target / ADAPTER_WEIGHTS, header, bytes(output))

    receipt = {
        "schema": 1,
        "operation": "peft_lora_b_scale",
        "lambda": factor,
        "source": str(source),
        "output": str(target),
        "input_sha256": input_hashes,
        "copied_files": copied,
        "scaled_tensors": len(b_names),
        "changed_tensors": changed,
        "lora_a_tensors": len(a_names),
        "semantics": "effective_delta = lambda * lora_B @ lora_A * peft_scaling; lora_A and adapter_config are unchanged",
        "output_sha256": {
            ADAPTER_CONFIG: sha256_file(target / ADAPTER_CONFIG),
            ADAPTER_WEIGHTS: sha256_file(target / ADAPTER_WEIGHTS),
        },
    }
    (target / RECEIPT).write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="saved PEFT LoRA adapter directory")
    parser.add_argument("--output", required=True, type=Path, help="new scaled adapter directory")
    parser.add_argument("--lambda", dest="factor", required=True, type=float, help="effective LoRA scale")
    args = parser.parse_args()
    receipt = scale_adapter(args.input, args.output, args.factor)
    print(f"scaled_tensors={receipt['scaled_tensors']} lambda={args.factor:g}")
    print(f"output={receipt['output']}")
    print(f"adapter_model_sha256={receipt['output_sha256'][ADAPTER_WEIGHTS]}")
    print(f"receipt={Path(receipt['output']) / RECEIPT}")


if __name__ == "__main__":
    main()
