"""Build LoRA adapters split at Gemma's KV-sharing boundary."""

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

from safetensors.torch import load_file, save_file

from competition.initials.evaluation.jsonl import sha256_file, write_json

ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
RECEIPT = "layer-swap-receipt.json"
SKIPPED_SIDECARS = {
    ADAPTER_WEIGHTS,
    "adapter_model.bin",
    "adapter_model.pt",
    RECEIPT,
    "optimizer.pt",
    "optimizer.bin",
    "scheduler.pt",
    "scheduler.bin",
    "trainer_state.json",
    "training_args.bin",
}
LAYER_PATTERN = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def adapter_hashes(path: Path) -> dict[str, str]:
    return {
        ADAPTER_CONFIG: sha256_file(path / ADAPTER_CONFIG),
        ADAPTER_WEIGHTS: sha256_file(path / ADAPTER_WEIGHTS),
    }


def verify_adapter_hashes(path: str | Path, expected: dict[str, str]) -> dict[str, str]:
    """Verify the two adapter files used by PEFT and return their measured hashes."""
    adapter = Path(path)
    missing = [name for name in (ADAPTER_CONFIG, ADAPTER_WEIGHTS) if not (adapter / name).is_file()]
    if missing:
        raise FileNotFoundError(f"adapter {adapter} is missing {', '.join(missing)}")
    actual = adapter_hashes(adapter)
    mismatches = {
        name: {"expected": expected.get(name, ""), "actual": actual[name]}
        for name in (ADAPTER_CONFIG, ADAPTER_WEIGHTS)
        if expected.get(name) != actual[name]
    }
    if mismatches:
        raise ValueError(f"adapter hash mismatch under {adapter}: {mismatches}")
    return actual


def lora_layer(key: str) -> int:
    if ".lora_" not in key:
        raise ValueError(f"adapter tensor is not a LoRA tensor: {key}")
    match = LAYER_PATTERN.search(key)
    if match is None:
        raise ValueError(f"LoRA tensor has no decoder layer index: {key}")
    return int(match.group(1))


def load_adapter_tensors(path: Path) -> dict[str, Any]:
    weights = path / ADAPTER_WEIGHTS
    if not weights.is_file():
        raise FileNotFoundError(f"missing adapter weights: {weights}")
    tensors = dict(load_file(str(weights), device="cpu"))
    if not tensors:
        raise ValueError(f"adapter weights are empty: {weights}")
    for key in tensors:
        lora_layer(key)
    return tensors


def read_adapter_config(path: Path) -> dict[str, Any]:
    config_path = path / ADAPTER_CONFIG
    if not config_path.is_file():
        raise FileNotFoundError(f"missing adapter config: {config_path}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid adapter config: {config_path}") from error
    if not isinstance(config, dict):
        raise ValueError(f"adapter config is not an object: {config_path}")
    if config.get("peft_type") not in {None, "LORA"}:
        raise ValueError(f"adapter is not a LoRA adapter: {config_path}")
    if config.get("use_dora"):
        raise ValueError("DoRA adapters cannot be sliced by tensor replacement")
    if config.get("modules_to_save"):
        raise ValueError("adapters with modules_to_save cannot be sliced by tensor replacement")
    return config


def validate_tensor_sets(lower: dict[str, Any], upper: dict[str, Any]) -> None:
    lower_keys = set(lower)
    upper_keys = set(upper)
    if lower_keys != upper_keys:
        only_lower = sorted(lower_keys - upper_keys)
        only_upper = sorted(upper_keys - lower_keys)
        raise ValueError(
            "adapter tensor key sets differ: "
            f"{len(only_lower)} only in lower, {len(only_upper)} only in upper; "
            f"first lower-only={only_lower[:3]}, first upper-only={only_upper[:3]}"
        )
    mismatches = []
    for key in sorted(lower_keys):
        left = lower[key]
        right = upper[key]
        if tuple(left.shape) != tuple(right.shape) or left.dtype != right.dtype:
            mismatches.append(
                {
                    "key": key,
                    "lower_shape": list(left.shape),
                    "upper_shape": list(right.shape),
                    "lower_dtype": str(left.dtype),
                    "upper_dtype": str(right.dtype),
                }
            )
    if mismatches:
        raise ValueError(f"adapter tensor shapes or dtypes differ: {mismatches[:3]}")


def copy_adapter_sidecars(source: Path, target: Path) -> list[str]:
    copied = []
    for path in sorted(source.iterdir()):
        if not path.is_file() or path.name in SKIPPED_SIDECARS or path.name.startswith(("optimizer", "scheduler", "rng_state")):
            continue
        shutil.copyfile(path, target / path.name)
        copied.append(path.name)
    return copied


def build_hybrid_adapter(
    lower_source: str | Path,
    upper_source: str | Path,
    output: str | Path,
    first_shared_layer: int,
) -> dict[str, Any]:
    """Write one adapter with lower KV-producing layers from one parent and upper shared layers from another."""
    if first_shared_layer <= 0:
        raise ValueError("first_shared_layer must be positive")
    lower_path = Path(lower_source)
    upper_path = Path(upper_source)
    target = Path(output)
    if target.exists():
        raise FileExistsError(f"output adapter already exists: {target}")
    if target in (lower_path, upper_path) or lower_path in target.parents or upper_path in target.parents:
        raise ValueError("output must not be inside either input adapter")

    lower_config = read_adapter_config(lower_path)
    upper_config = read_adapter_config(upper_path)
    if lower_config != upper_config:
        raise ValueError("adapter configs differ; a hybrid would not restore the same module set")
    lower_tensors = load_adapter_tensors(lower_path)
    upper_tensors = load_adapter_tensors(upper_path)
    validate_tensor_sets(lower_tensors, upper_tensors)

    merged = {}
    lower_count = 0
    upper_count = 0
    layers = set()
    for key in sorted(lower_tensors):
        layer = lora_layer(key)
        layers.add(layer)
        if layer < first_shared_layer:
            merged[key] = lower_tensors[key]
            lower_count += 1
        else:
            merged[key] = upper_tensors[key]
            upper_count += 1
    if not lower_count or not upper_count:
        raise ValueError(
            f"boundary {first_shared_layer} does not split the adapter: lower={lower_count}, upper={upper_count}"
        )

    target.mkdir(parents=True)
    copied = copy_adapter_sidecars(lower_path, target)
    save_file(merged, str(target / ADAPTER_WEIGHTS), metadata={"format": "pt"})
    receipt = {
        "schema": 1,
        "operation": "peft_lora_kv_boundary_slice",
        "first_shared_layer": first_shared_layer,
        "lower_layer_range": [0, first_shared_layer - 1],
        "upper_layer_range": [first_shared_layer, max(layers)],
        "lower_source": str(lower_path),
        "upper_source": str(upper_path),
        "output": str(target),
        "input_sha256": {"lower": adapter_hashes(lower_path), "upper": adapter_hashes(upper_path)},
        "output_sha256": adapter_hashes(target),
        "tensor_count": len(merged),
        "lower_tensor_count": lower_count,
        "upper_tensor_count": upper_count,
        "copied_files": copied,
    }
    write_json(target / RECEIPT, receipt)
    return receipt


def verify_hybrid_receipt(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    receipt_path = target / RECEIPT
    if not receipt_path.is_file():
        raise FileNotFoundError(f"hybrid adapter has no receipt: {receipt_path}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    actual = adapter_hashes(target)
    expected = receipt.get("output_sha256", {})
    if actual != expected:
        raise ValueError(f"hybrid adapter hash mismatch under {target}: expected {expected}, got {actual}")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lower-source", type=Path, required=True)
    parser.add_argument("--upper-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-shared-layer", type=int, required=True)
    args = parser.parse_args()
    receipt = build_hybrid_adapter(args.lower_source, args.upper_source, args.output, args.first_shared_layer)
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
