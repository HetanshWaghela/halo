"""Run parent and continuation-tail LoRA training as one verified chain."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from competition.initials.data.tail_assembler import row_class, validate_layout

MODEL_NAME = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
MODEL_REVISION = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"
ADAPTER_WEIGHT_NAMES = ("adapter_model.safetensors", "adapter_model.bin")
ADAPTER_COPY_NAMES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
    "trainer_state.json",
    "training_provenance.json",
)
SCALING_FIELDS = ("r", "lora_alpha", "use_rslora", "use_dora", "alpha_pattern")
SAFETENSORS_DTYPE_SIZES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
CHECKPOINT_RE = re.compile(r"checkpoint-(\d+)")


class ChainError(RuntimeError):
    """A verification or orchestration failure that must stop the chain."""


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class AdapterMetadata:
    directory: Path
    config: dict[str, Any]
    config_sha256: str
    weights_file: str
    weights_sha256: str
    tensors: dict[str, TensorSpec]
    scaling: dict[str, Any]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_json(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(payload)


def is_sha256(value: object) -> bool:
    return isinstance(value, str) and bool(SHA256_RE.fullmatch(value))


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def load_recipe(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ChainError(f"recipe is not valid YAML: {path}: {error}") from error
    if not isinstance(data, dict):
        raise ChainError(f"recipe does not parse to a mapping: {path}")
    return data


def require_model_pin(recipe: dict[str, Any], label: str) -> None:
    if recipe.get("model_name_or_path") != MODEL_NAME:
        raise ChainError(f"{label} model_name_or_path is {recipe.get('model_name_or_path')!r}, not {MODEL_NAME}")
    if recipe.get("model_revision") != MODEL_REVISION:
        raise ChainError(f"{label} model_revision is {recipe.get('model_revision')!r}, not {MODEL_REVISION}")


def recipe_output_dir(recipe: dict[str, Any], path: Path) -> str:
    output = recipe.get("output_dir")
    if not isinstance(output, str) or not output.strip():
        raise ChainError(f"recipe has no usable output_dir: {path}")
    return output


def sidecar_for_recipe(recipe_path: Path) -> Path:
    name = recipe_path.name
    base = name[:-5] if name.endswith(".yaml") else recipe_path.stem
    return recipe_path.with_name(base + ".data-sha256.json")


def manifest_pin_for_recipe(recipe_path: Path) -> Path:
    name = recipe_path.name
    base = name[:-5] if name.endswith(".yaml") else recipe_path.stem
    return recipe_path.with_name(base + ".data-manifest-sha256")


def ordered_manifest(entries: list[dict[str, str]]) -> dict[str, object]:
    return {"schema": 1, "files": [{"path": entry["path"], "sha256": entry["sha256"]} for entry in entries]}


def resolve_expected_hash(hashes: dict[str, str], dataset_path: str) -> tuple[str | None, str | None]:
    path = Path(dataset_path)
    keys = [key for key in (dataset_path, path.name) if key in hashes]
    if len(keys) > 1 and hashes[keys[0]] != hashes[keys[1]]:
        raise ChainError(f"conflicting pinned hashes for {dataset_path}")
    if not keys:
        return None, None
    return keys[0], hashes[keys[0]]


def ordered_data_pins(
    recipe: dict[str, object], recipe_path: Path, *, label: str, require_pin: bool
) -> dict[str, object]:
    datasets = recipe.get("dataset")
    if not isinstance(datasets, list) or not datasets or not all(isinstance(item, str) for item in datasets):
        raise ChainError(f"{label} recipe has no ordered dataset list: {recipe_path}")
    sidecar = sidecar_for_recipe(recipe_path)
    hashes: dict[str, str] = {}
    if sidecar.is_file():
        try:
            raw = json.loads(sidecar.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ChainError(f"{label} pinned data hashes are not valid JSON: {sidecar}") from error
        if not isinstance(raw, dict) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in raw.items()
        ):
            raise ChainError(f"{label} pinned data hashes must be a flat string mapping: {sidecar}")
        hashes = raw
    elif require_pin:
        raise ChainError(f"{label} recipe has no pinned data hash file: {sidecar}")

    entries = []
    used_keys: set[str] = set()
    for dataset in datasets:
        key, expected = resolve_expected_hash(hashes, dataset)
        path = Path(dataset)
        for candidate_key in (dataset, path.name):
            if candidate_key in hashes and hashes[candidate_key] == expected:
                used_keys.add(candidate_key)
        if require_pin and not is_sha256(expected):
            shown = "missing" if expected is None else "not 64 lowercase hex"
            raise ChainError(f"{label} data file {dataset} has no valid pinned sha256 in {sidecar} ({shown})")
        entries.append({"path": dataset, "pin_key": key, "expected_sha256": expected})

    unused_keys = sorted(hashes.keys() - used_keys)
    if unused_keys:
        raise ChainError(f"{label} pinned data hash file names data the recipe does not use: {unused_keys}")
    return {"sidecar": sidecar, "files": entries}


def ordered_data_result(
    pin_info: dict[str, object], entries: list[dict[str, object]], recipe_path: Path, *, label: str, require_pin: bool
) -> dict[str, object]:
    sidecar = pin_info["sidecar"]
    manifest = ordered_manifest(entries)  # type: ignore[arg-type]
    manifest_sha256 = sha256_json(manifest)
    pin_path = manifest_pin_for_recipe(recipe_path)
    pin_value = pin_path.read_text(encoding="utf-8").strip() if pin_path.is_file() else None
    if pin_value is not None and not is_sha256(pin_value):
        raise ChainError(f"{label} ordered manifest pin is not 64 lowercase hex: {pin_path}")
    if pin_value is not None and pin_value != manifest_sha256:
        raise ChainError(
            f"{label} ordered manifest hash mismatch for {recipe_path}: expected {pin_value}, got {manifest_sha256}"
        )
    if require_pin and pin_value is None:
        raise ChainError(f"{label} recipe has no ordered manifest pin: {pin_path}")
    return {
        "sidecar": str(sidecar) if isinstance(sidecar, Path) and sidecar.is_file() else None,
        "ordered_manifest": manifest,
        "ordered_manifest_sha256": manifest_sha256,
        "ordered_manifest_pin": str(pin_path) if pin_path.is_file() else None,
        "ordered_manifest_verified": pin_value == manifest_sha256,
        "files": entries,
    }


def verify_ordered_data(
    recipe: dict[str, object], recipe_path: Path, *, label: str, require_pin: bool
) -> dict[str, object]:
    pin_info = ordered_data_pins(recipe, recipe_path, label=label, require_pin=require_pin)
    entries = []
    for pinned in pin_info["files"]:  # type: ignore[union-attr]
        dataset = str(pinned["path"])
        expected = pinned["expected_sha256"]
        path = Path(dataset)
        if not path.is_file():
            raise ChainError(f"{label} data file is missing before training: {dataset}")
        actual = sha256_file(path)
        if expected is not None and actual != expected:
            raise ChainError(f"{label} data hash mismatch for {dataset}: expected {expected}, got {actual}")
        entries.append(
            {
                "path": dataset,
                "pin_key": pinned["pin_key"],
                "expected_sha256": expected,
                "actual_sha256": actual,
                "sha256": expected or actual,
                "bytes": path.stat().st_size,
            }
        )
    return ordered_data_result(pin_info, entries, recipe_path, label=label, require_pin=require_pin)


def planned_ordered_data(
    recipe: dict[str, object], recipe_path: Path, *, label: str, require_pin: bool
) -> dict[str, object]:
    pin_info = ordered_data_pins(recipe, recipe_path, label=label, require_pin=require_pin)
    entries = []
    for pinned in pin_info["files"]:  # type: ignore[union-attr]
        dataset = str(pinned["path"])
        expected = pinned["expected_sha256"]
        path = Path(dataset)
        exists = path.is_file()
        actual = sha256_file(path) if exists else None
        if exists and expected is not None and actual != expected:
            raise ChainError(f"{label} data hash mismatch for {dataset}: expected {expected}, got {actual}")
        entries.append(
            {
                "path": dataset,
                "pin_key": pinned["pin_key"],
                "expected_sha256": expected,
                "actual_sha256": actual,
                "sha256": expected or actual or "",
                "bytes": path.stat().st_size if exists else None,
                "exists": exists,
                "pin_matches": (actual == expected) if exists and expected is not None else None,
            }
        )
    result = ordered_data_result(pin_info, entries, recipe_path, label=label, require_pin=require_pin)
    result["complete"] = all(bool(entry["exists"]) and entry["pin_matches"] is not False for entry in entries)
    return result


def read_safetensors_tensors(path: Path) -> dict[str, TensorSpec]:
    with open(path, "rb") as handle:
        length_bytes = handle.read(8)
        if len(length_bytes) != 8:
            raise ChainError(f"safetensors file is too short: {path}")
        header_length = int.from_bytes(length_bytes, "little")
        header = handle.read(header_length)
    if len(header) != header_length:
        raise ChainError(f"safetensors header is truncated: {path}")
    try:
        raw = json.loads(header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ChainError(f"safetensors header is not valid JSON: {path}") from error
    if not isinstance(raw, dict):
        raise ChainError(f"safetensors header is not an object: {path}")
    payload_bytes = path.stat().st_size - 8 - header_length
    tensors = {}
    byte_ranges = []
    for key, value in raw.items():
        if key == "__metadata__":
            continue
        if not isinstance(value, dict):
            raise ChainError(f"safetensors tensor metadata is malformed for {key} in {path}")
        shape = value.get("shape")
        dtype = value.get("dtype")
        offsets = value.get("data_offsets")
        if not isinstance(shape, list) or not all(isinstance(dim, int) and dim >= 0 for dim in shape):
            raise ChainError(f"safetensors tensor shape is malformed for {key} in {path}")
        if not isinstance(dtype, str) or dtype not in SAFETENSORS_DTYPE_SIZES:
            raise ChainError(f"safetensors tensor dtype is unsupported for {key} in {path}: {dtype}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(offset, int) for offset in offsets)
        ):
            raise ChainError(f"safetensors tensor byte offsets are malformed for {key} in {path}")
        start, end = offsets
        elements = 1
        for dimension in shape:
            elements *= dimension
        expected_bytes = elements * SAFETENSORS_DTYPE_SIZES[dtype]
        if start < 0 or end < start or end > payload_bytes or end - start != expected_bytes:
            raise ChainError(
                f"safetensors tensor payload is truncated or mis-sized for {key} in {path}: "
                f"offsets {offsets}, expected {expected_bytes} bytes within {payload_bytes}"
            )
        byte_ranges.append((start, end, key))
        tensors[key] = TensorSpec(tuple(shape), dtype)
    ordered_ranges = sorted(byte_ranges)
    for (previous_start, previous_end, previous_key), (start, end, key) in zip(ordered_ranges, ordered_ranges[1:], strict=False):
        if start < previous_end:
            raise ChainError(
                f"safetensors tensor payloads overlap in {path}: {previous_key} "
                f"[{previous_start}, {previous_end}) and {key} [{start}, {end})"
            )
    return tensors


def read_bin_tensors(path: Path) -> dict[str, TensorSpec]:
    try:
        import torch  # noqa: PLC0415 - the training image provides torch; CPU metadata tests use safetensors
    except ModuleNotFoundError as error:
        raise ChainError(f"reading pickle adapter metadata requires torch: {path}") from error
    try:
        state = torch.load(path, map_location="meta", weights_only=True)
    except Exception as error:
        raise ChainError(f"adapter weights are unreadable: {path}: {error}") from error
    return {key: TensorSpec(tuple(tensor.shape), str(tensor.dtype)) for key, tensor in state.items()}


def adapter_weight_path(directory: Path) -> Path:
    for name in ADAPTER_WEIGHT_NAMES:
        path = directory / name
        if path.is_file():
            return path
    raise ChainError(f"adapter has none of {ADAPTER_WEIGHT_NAMES}: {directory}")


def scaling_snapshot(config: dict[str, Any]) -> dict[str, Any]:
    rank = config.get("r")
    alpha = config.get("lora_alpha")
    use_rslora = bool(config.get("use_rslora", False))
    scaling = None
    if isinstance(rank, int | float) and rank > 0 and isinstance(alpha, int | float):
        scaling = alpha / (rank**0.5 if use_rslora else rank)
    return {
        "r": rank,
        "lora_alpha": alpha,
        "scaling": scaling,
        "use_rslora": use_rslora,
        "use_dora": bool(config.get("use_dora", False)),
        "alpha_pattern": config.get("alpha_pattern") or {},
    }


def read_adapter_metadata(directory: Path) -> AdapterMetadata:
    if not directory.is_dir():
        raise ChainError(f"adapter directory does not exist: {directory}")
    config_path = directory / "adapter_config.json"
    if not config_path.is_file():
        raise ChainError(f"adapter has no adapter_config.json: {directory}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ChainError(f"adapter_config.json is not valid JSON: {config_path}") from error
    weights = adapter_weight_path(directory)
    tensors = read_safetensors_tensors(weights) if weights.name.endswith(".safetensors") else read_bin_tensors(weights)
    return AdapterMetadata(
        directory=directory,
        config=config,
        config_sha256=sha256_file(config_path),
        weights_file=weights.name,
        weights_sha256=sha256_file(weights),
        tensors=tensors,
        scaling=scaling_snapshot(config),
    )


def compare_adapter_metadata(reference: AdapterMetadata, candidate: AdapterMetadata) -> list[str]:
    problems = []
    if reference.scaling != candidate.scaling:
        problems.append(f"scaling differs: reference {reference.scaling}, candidate {candidate.scaling}")
    missing = sorted(reference.tensors.keys() - candidate.tensors.keys())
    unexpected = sorted(candidate.tensors.keys() - reference.tensors.keys())
    if missing:
        problems.append(f"{len(missing)} tensor(s) missing, first {missing[:5]}")
    if unexpected:
        problems.append(f"{len(unexpected)} unexpected tensor(s), first {unexpected[:5]}")
    reshaped = []
    retyped = []
    for key in sorted(reference.tensors.keys() & candidate.tensors.keys()):
        expected = reference.tensors[key]
        actual = candidate.tensors[key]
        if expected.shape != actual.shape:
            reshaped.append(f"{key}: {expected.shape} != {actual.shape}")
        if expected.dtype != actual.dtype:
            retyped.append(f"{key}: {expected.dtype} != {actual.dtype}")
    if reshaped:
        problems.append(f"tensor shapes differ: {reshaped[:5]}")
    if retyped:
        problems.append(f"tensor dtypes differ: {retyped[:5]}")
    return problems


def validate_tail_recipe(recipe: dict[str, Any], path: Path) -> None:
    required = {
        "conversation_field": "messages",
        "train_on_completions_only": True,
        "train_on_last_assistant_only": True,
        "use_peft": True,
        "packing": False,
        "padding_free": False,
        "lora_r": 16,
        "lora_alpha": 32,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 32,
        "max_steps": 1024,
        "learning_rate": 3.5e-5,
        "save_strategy": "steps",
        "save_steps": 512,
        "train_sampling_strategy": "sequential",
        "max_length": 1024,
    }
    wrong = {key: (recipe.get(key), value) for key, value in required.items() if recipe.get(key) != value}
    if wrong:
        raise ChainError(f"tail recipe does not match the round-10 tail contract at {path}: {wrong}")
    if "num_train_epochs" in recipe:
        raise ChainError("tail recipe must use max_steps for one pass, not num_train_epochs")
    if recipe.get("resume_from_checkpoint"):
        raise ChainError("tail recipe must not resume a checkpoint: the tail starts a fresh optimizer and schedule")
    if recipe.get("per_device_train_batch_size") != 8 or recipe.get("gradient_accumulation_steps") != 2:
        raise ChainError("tail recipe must use batch 8 with accumulation 2")
    datasets = recipe.get("dataset")
    if not isinstance(datasets, list) or len(datasets) != 1 or not all(isinstance(item, str) for item in datasets):
        raise ChainError("tail recipe must use exactly one assembled tail.jsonl dataset")


def validate_stage3_recipe(recipe: dict[str, Any], path: Path) -> None:
    required_true = ("use_peft", "train_on_completions_only", "train_on_last_assistant_only")
    problems = [f"{key} must be true" for key in required_true if recipe.get(key) is not True]
    for key in ("packing", "padding_free"):
        if recipe.get(key) is not False:
            problems.append(f"{key} must be false")
    if recipe.get("loss_mode", "ce") != "ce":
        problems.append(f"loss_mode {recipe.get('loss_mode')!r} is not ordinary ce")
    if recipe.get("train_sampling_strategy") != "sequential":
        problems.append("train_sampling_strategy must be sequential")
    if recipe.get("resume_from_checkpoint"):
        problems.append("resume_from_checkpoint must be unset: stage 3 starts a fresh optimizer")
    datasets = recipe.get("dataset")
    if not isinstance(datasets, list) or len(datasets) != 1 or not all(isinstance(item, str) for item in datasets):
        problems.append("stage-3 recipe must use exactly one dataset file")
    for key in ("per_device_train_batch_size", "gradient_accumulation_steps", "max_steps", "save_steps"):
        if not isinstance(recipe.get(key), int) or isinstance(recipe.get(key), bool) or int(recipe[key]) < 1:
            problems.append(f"{key} must be a positive integer")
    if problems:
        raise ChainError(f"stage-3 recipe is not an ordinary completion continuation at {path}: " + "; ".join(problems))


def validate_tail_data(recipe: dict[str, Any]) -> dict[str, Any]:
    datasets = recipe.get("dataset")
    if not isinstance(datasets, list) or len(datasets) != 1:
        raise ChainError("tail recipe must use exactly one assembled tail.jsonl dataset")
    path = Path(datasets[0])
    rows = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ChainError(f"tail data {path}:{line_number} is not valid JSONL: {error}") from error
                if not isinstance(row, dict):
                    raise ChainError(f"tail data {path}:{line_number} is not a JSON object")
                rows.append(row)
    except FileNotFoundError as error:
        raise ChainError(f"tail data file is missing before training: {path}") from error
    counts = {"typing": 0, "replay": 0}
    for row in rows:
        kind = row_class(row)
        counts[kind] = counts.get(kind, 0) + 1
    expected = {"rows": 16_384, "typing": 14_336, "replay": 2_048}
    actual = {"rows": len(rows), **counts}
    if actual != expected:
        raise ChainError(f"tail data does not match the round-10 row contract: expected {expected}, got {actual}")
    try:
        layout = validate_layout(rows, microbatch_size=8, accumulation_microbatches=2, replay_per_update=2)
    except ValueError as error:
        raise ChainError(f"tail data layout is invalid: {error}") from error
    if not layout["valid"]:
        raise ChainError(
            f"tail data is not in the 8 typing then 6 typing plus 2 replay layout: {layout['failures'][:3]}"
        )
    return {
        "rows": len(rows),
        "typing_rows": counts["typing"],
        "replay_rows": counts["replay"],
        "updates": layout["updates"],
        "layout_valid": True,
    }


def validate_recipe_adapter_compatibility(recipe: dict[str, Any], metadata: AdapterMetadata) -> None:
    problems = []
    if recipe.get("lora_r") != metadata.config.get("r"):
        problems.append(f"lora rank: recipe {recipe.get('lora_r')!r}, adapter {metadata.config.get('r')!r}")
    if recipe.get("lora_alpha") != metadata.config.get("lora_alpha"):
        problems.append(
            f"lora alpha: recipe {recipe.get('lora_alpha')!r}, adapter {metadata.config.get('lora_alpha')!r}"
        )
    for key, recipe_key in (("use_rslora", "use_rslora"), ("use_dora", "use_dora")):
        if bool(recipe.get(recipe_key, False)) != bool(metadata.config.get(key, False)):
            problems.append(f"{key}: recipe {recipe.get(recipe_key, False)!r}, adapter {metadata.config.get(key)!r}")
    target = metadata.config.get("target_modules")
    if isinstance(target, str) and target != recipe.get("lora_target_modules"):
        problems.append("target module pattern differs between recipe and adapter")
    if problems:
        raise ChainError("parent adapter is incompatible with the tail recipe: " + "; ".join(problems))


def validate_parent_tail_recipes(parent_recipe: dict[str, Any], tail_recipe: dict[str, Any]) -> None:
    for key in ("lora_r", "lora_alpha", "lora_dropout", "lora_target_modules", "max_length"):
        if parent_recipe.get(key) != tail_recipe.get(key):
            raise ChainError(
                f"parent and tail recipes differ at {key}: {parent_recipe.get(key)!r} != {tail_recipe.get(key)!r}"
            )


def data_layout(recipe: dict[str, Any]) -> str:
    paths = recipe.get("dataset")
    if not isinstance(paths, list) or not paths:
        raise ChainError("parent recipe has no dataset list")
    if all("/processed-v3/" in path or path.startswith("processed-v3/") for path in paths):
        return "v3"
    if all("/processed-v2/" in path or path.startswith("processed-v2/") for path in paths):
        return "v2"
    return "v1"


def data_build_command(layout: str, cache: Path, processed: Path) -> list[str]:
    if layout in {"v2", "v3"}:
        command = [
            "python",
            "-m",
            "competition.initials.data.build_v2",
            "--cache",
            str(cache),
            "--output",
            str(processed),
        ]
        if layout == "v3":
            command += ["--data-version", "3"]
        return command
    return ["python", "-m", "competition.initials.data.build", "--cache", str(cache), "--output", str(processed)]


def processed_dir_for_layout(layout: str) -> Path:
    return Path("/tmp/initials-data/processed" + {"v1": "", "v2": "-v2", "v3": "-v3"}[layout])


def materialize_recipe(source: Path, runtime_dir: Path, output_dir: Path, smoke_steps: int | None) -> Path:
    target = runtime_dir / source.name
    if smoke_steps is None:
        text = source.read_text(encoding="utf-8")
        replacement = f"output_dir: {output_dir}"
        lines, count = re.subn(r"^output_dir:\s*[^\s#]+", replacement, text, count=1, flags=re.MULTILINE)
        if count != 1:
            raise ChainError(f"could not replace the single output_dir line in {source}")
        target.write_text(lines, encoding="utf-8")
    else:
        data = load_recipe(source)
        data["output_dir"] = str(output_dir)
        data["max_steps"] = smoke_steps
        data.pop("num_train_epochs", None)
        if "save_steps" in data:
            data["save_steps"] = smoke_steps
        target.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    sidecar = sidecar_for_recipe(source)
    if sidecar.is_file():
        shutil.copy2(sidecar, sidecar_for_recipe(target))
    return target


def recipe_payload_hash(recipe: dict[str, Any]) -> str:
    payload = dict(recipe)
    payload.pop("output_dir", None)
    return sha256_json(payload)


def newest_complete_adapter(output_dir: Path) -> Path:
    checkpoints = []
    if output_dir.is_dir():
        for path in output_dir.iterdir():
            match = CHECKPOINT_RE.fullmatch(path.name)
            if match and path.is_dir():
                checkpoints.append((int(match.group(1)), path))
    if checkpoints:
        _step, newest = sorted(checkpoints)[-1]
        missing = []
        if not (newest / "trainer_state.json").is_file():
            missing.append("trainer_state.json")
        if not any((newest / name).is_file() for name in ADAPTER_WEIGHT_NAMES):
            missing.append("adapter weights")
        if not (newest / "adapter_config.json").is_file():
            missing.append("adapter_config.json")
        if missing:
            raise ChainError(f"newest checkpoint is incomplete: {newest} (missing {', '.join(missing)})")
        return newest
    if (output_dir / "adapter_config.json").is_file() and any(
        (output_dir / name).is_file() for name in ADAPTER_WEIGHT_NAMES
    ):
        return output_dir
    raise ChainError(f"no complete adapter checkpoint found under {output_dir}")


def read_step_count(checkpoint: Path) -> int | None:
    state_path = checkpoint / "trainer_state.json"
    if not state_path.is_file():
        return None
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    value = state.get("global_step")
    return value if isinstance(value, int) else None


def copy_adapter(source: Path, destination: Path) -> list[dict[str, object]]:
    if destination.exists():
        raise ChainError(f"adapter destination already exists: {destination}")
    destination.mkdir(parents=True)
    copied = []
    for name in ADAPTER_COPY_NAMES:
        path = source / name
        if not path.is_file():
            continue
        shutil.copy2(path, destination / name)
        copied.append({"name": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    if not any(item["name"] == "adapter_config.json" for item in copied):
        raise ChainError(f"adapter copy lacks adapter_config.json from {source}")
    if not any(item["name"] in ADAPTER_WEIGHT_NAMES for item in copied):
        raise ChainError(f"adapter copy lacks adapter weights from {source}")
    for item in copied:
        copied_path = destination / str(item["name"])
        copied_sha256 = sha256_file(copied_path)
        if copied_sha256 != item["sha256"]:
            raise ChainError(
                f"copied adapter file hash mismatch for {copied_path}: "
                f"source {item['sha256']}, copy {copied_sha256}"
            )
        item["destination_sha256"] = copied_sha256
    return sorted(copied, key=lambda item: str(item["name"]))


def verify_code_checkout(root: Path, expected_commit: str | None, allow_dirty: bool) -> dict[str, object]:
    expected_commit = expected_commit or os.environ.get("INITIALS_EXPECTED_COMMIT")
    if expected_commit is not None and not re.fullmatch(r"[0-9a-f]{40}", expected_commit):
        raise ChainError("expected code commit must be 40 lowercase hex characters")
    if not (root / ".git").exists():
        if expected_commit is None:
            raise ChainError(f"code checkout has no .git metadata and no --expected-commit was given: {root}")
        return {
            "commit": expected_commit,
            "expected_commit": expected_commit,
            "clean": None,
            "commit_verified": False,
            "commit_source": "launcher",
            "git_metadata": "absent; commit supplied by the launcher but not independently verified",
        }

    def git_text(arguments: list[str]) -> str:
        completed = subprocess.run(["git", *arguments], cwd=root, text=True, capture_output=True, check=False)
        if completed.returncode:
            raise ChainError(f"git {' '.join(arguments)} failed: {completed.stderr.strip()}")
        return completed.stdout.strip()

    commit = git_text(["rev-parse", "HEAD"])
    if expected_commit is not None and commit != expected_commit:
        raise ChainError(f"code commit mismatch: expected {expected_commit}, got {commit}")
    dirty = git_text(["status", "--porcelain"])
    if dirty and not allow_dirty:
        raise ChainError("code checkout is not clean; use a fresh checkout or pass --allow-dirty")
    return {"commit": commit, "expected_commit": expected_commit, "clean": not dirty, "commit_verified": True}


def default_runner(command: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess:
    print("command=" + " ".join(command), flush=True)
    return subprocess.run(command, cwd=cwd, env=env, check=False)


def run_checked(command: list[str], root: Path, env: dict[str, str], runner, label: str) -> float:
    start = time.monotonic()
    completed = runner(command, cwd=root, env=env)
    elapsed = time.monotonic() - start
    if completed.returncode:
        raise ChainError(f"{label} exited {completed.returncode}: {' '.join(command)}")
    return elapsed


def adapter_restore_command(args: argparse.Namespace, adapter: Path, recipe: Path, output_path: Path) -> list[str]:
    return [
        "python",
        "competition/initials/scripts/verify_adapter_restore.py",
        "--adapter",
        str(adapter),
        "--recipe",
        str(recipe),
        "--fixture",
        str(args.fixture),
        "--atol",
        str(args.logits_atol),
        "--rtol",
        str(args.logits_rtol),
        "--output",
        str(output_path),
    ]


def run_adapter_restore_check(
    args: argparse.Namespace,
    root: Path,
    env: dict[str, str],
    runner,
    adapter: Path,
    recipe: Path,
    output_path: Path,
    receipt: dict[str, object],
    stage_key: str,
    label: str,
) -> None:
    restore_command = adapter_restore_command(args, adapter, recipe, output_path)
    elapsed = run_checked(restore_command, root, env, runner, label)
    try:
        restore_result = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ChainError(f"{label} wrote no valid JSON result: {output_path}") from error
    if not restore_result.get("passed"):
        raise ChainError(f"{label} failed: {restore_result}")
    receipt["stages"][stage_key] = {
        "command": restore_command,
        "seconds": elapsed,
        "atol": args.logits_atol,
        "rtol": args.logits_rtol,
        "result": restore_result,
    }


def training_env(root: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["INITIALS_SKIP_DATA_BUILD"] = "1"
    env["INITIALS_SKIP_COOLDOWN_BUILD"] = "1"
    return env


def build_chain_plan(
    args: argparse.Namespace,
    output: Path,
    materialized: dict[str, Path],
    recipe_info: dict[str, object],
    parent_recipe: dict[str, Any] | None,
    cooldown_recipe: dict[str, Any] | None,
    tail_recipe: dict[str, Any] | None,
    stage3_recipe: dict[str, Any] | None,
) -> dict[str, object]:
    training_dir = output / "training"
    stages: list[dict[str, object]] = []
    data: dict[str, object] = {}
    if parent_recipe is not None and args.parent_recipe is not None:
        layout = data_layout(parent_recipe)
        processed = processed_dir_for_layout(layout)
        data["parent"] = planned_ordered_data(parent_recipe, args.parent_recipe, label="parent", require_pin=True)
        build_command = data_build_command(layout, args.data_cache, processed)
        stages.append(
            {
                "name": "parent_data_build",
                "skipped": bool(args.skip_parent_data_build),
                "layout": layout,
                "command": None if args.skip_parent_data_build else build_command,
                "output_dir": str(processed),
            }
        )
        if cooldown_recipe is not None and args.parent_cooldown_recipe is not None:
            cooldown_command = [
                "python",
                "-m",
                "competition.initials.data.cooldown",
                "--train",
                str(processed / "train.jsonl"),
                "--replay",
                str(processed / "general-sd.jsonl"),
                "--output",
                str(processed / "cooldown-mix.jsonl"),
                "--rows-per-class",
                "2400",
                "--seed",
                "42",
            ]
            data["parent_cooldown"] = planned_ordered_data(
                cooldown_recipe,
                args.parent_cooldown_recipe,
                label="parent cooldown",
                require_pin=False,
            )
            stages.append({"name": "parent_cooldown_data_build", "command": cooldown_command})
        train_command = ["bash", "competition/initials/scripts/train.sh", str(materialized["parent_main"])]
        if "parent_cooldown" in materialized:
            train_command.append(str(materialized["parent_cooldown"]))
        parent_output = training_dir / "parent-cooldown" if "parent_cooldown" in materialized else training_dir / "parent-main"
        stages.append({"name": "parent_training", "command": train_command, "output_dir": str(training_dir / "parent-main")})
        parent_source: object = {
            "rule": "newest complete checkpoint",
            "directory": str(parent_output),
        }
    else:
        parent_source = str(args.initial_adapter.resolve()) if args.initial_adapter is not None else None
    initial_adapter = None
    if args.initial_adapter is not None:
        metadata = read_adapter_metadata(args.initial_adapter)
        initial_adapter = {
            "path": str(args.initial_adapter.resolve()),
            "weights_file": metadata.weights_file,
            "weights_sha256": metadata.weights_sha256,
            "config_sha256": metadata.config_sha256,
            "tensor_count": len(metadata.tensors),
            "scaling": metadata.scaling,
        }
    stages.append(
        {
            "name": "parent_adapter_copy",
            "source": parent_source,
            "output": str(output / "parent-adapter"),
            "verification": ["file byte hashes", "PEFT keys, shapes, dtypes and scaling"],
        }
    )
    if tail_recipe is not None and args.tail_recipe is not None:
        data["tail"] = planned_ordered_data(tail_recipe, args.tail_recipe, label="tail", require_pin=True)
        if not args.skip_restore_check:
            restore_output = output / "adapter-restore-check.json"
            stages.append(
                {
                    "name": "parent_adapter_restore_check",
                    "command": adapter_restore_command(
                        args, output / "parent-adapter", materialized["tail"], restore_output
                    ),
                    "output": str(restore_output),
                }
            )
        tail_command = [
            "python",
            "competition/initials/scripts/train_stage2.py",
            str(materialized["tail"]),
            "--initial-adapter",
            str(output / "parent-adapter"),
        ]
        stages.append(
            {
                "name": "tail_training",
                "command": tail_command,
                "output_dir": str(training_dir / "tail"),
                "initial_adapter": str(output / "parent-adapter"),
            }
        )
        stages.append(
            {
                "name": "tail_adapter_copy",
                "source": {"rule": "newest complete checkpoint", "directory": str(training_dir / "tail")},
                "output": str(output / "final-adapter"),
                "verification": ["file byte hashes", "PEFT keys, shapes, dtypes and scaling"],
            }
        )
    if stage3_recipe is not None and args.stage3_recipe is not None:
        data["stage3"] = planned_ordered_data(stage3_recipe, args.stage3_recipe, label="stage 3", require_pin=True)
        stages.append({"name": "stage3_data_recheck", "ordered_manifest_sha256": data["stage3"]["ordered_manifest_sha256"]})
        if not args.skip_restore_check:
            tail_restore_output = output / "tail-adapter-restore-check.json"
            stages.append(
                {
                    "name": "tail_adapter_restore_check_before_stage3",
                    "command": adapter_restore_command(
                        args, output / "final-adapter", materialized["stage3"], tail_restore_output
                    ),
                    "output": str(tail_restore_output),
                }
            )
        stage3_command = [
            "python",
            "competition/initials/scripts/train_stage2.py",
            str(materialized["stage3"]),
            "--initial-adapter",
            str(output / "final-adapter"),
        ]
        stages.append(
            {
                "name": "stage3_training",
                "command": stage3_command,
                "output_dir": str(training_dir / "stage3"),
                "initial_adapter": str(output / "final-adapter"),
            }
        )
        stages.append(
            {
                "name": "stage3_adapter_copy",
                "source": {"rule": "newest complete checkpoint", "directory": str(training_dir / "stage3")},
                "output": str(output / "stage3-adapter"),
            }
        )
    return {
        "schema": 1,
        "kind": "initials-training-chain-plan",
        "mode": args.mode,
        "output_dir": str(output),
        "smoke_steps": args.smoke_steps,
        "initial_adapter": initial_adapter,
        "stages": stages,
        "data": data,
        "recipes": recipe_info,
    }


def ensure_fresh_output(path: Path) -> None:
    if path.exists() and not path.is_dir():
        raise ChainError(f"output path exists and is not a directory: {path}")
    if path.exists() and any(path.iterdir()):
        raise ChainError(f"output directory is not fresh (it already has files): {path}")
    path.mkdir(parents=True, exist_ok=True)


def write_receipt(path: Path, receipt: dict[str, object]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_args(args: argparse.Namespace) -> None:
    if args.mode in {"chain", "parent"} and args.parent_recipe is None:
        raise ChainError(f"--mode {args.mode} requires --parent-recipe")
    if args.mode in {"chain", "tail"} and args.tail_recipe is None:
        raise ChainError(f"--mode {args.mode} requires --tail-recipe")
    if args.mode == "tail" and args.initial_adapter is None:
        raise ChainError("--mode tail requires --initial-adapter")
    if args.mode != "tail" and args.initial_adapter is not None:
        raise ChainError("--initial-adapter is valid only with --mode tail")
    if args.mode == "parent" and args.tail_recipe is not None:
        raise ChainError("--mode parent does not take --tail-recipe")
    if args.parent_had_cooldown and args.parent_cooldown_recipe is None:
        raise ChainError("--parent-had-cooldown requires --parent-cooldown-recipe")
    if args.parent_cooldown_recipe is not None and not args.parent_had_cooldown:
        raise ChainError("--parent-cooldown-recipe requires --parent-had-cooldown")
    if args.mode == "tail" and args.parent_had_cooldown:
        raise ChainError("--mode tail starts from an existing parent and does not train a cooldown")
    if args.smoke_steps is not None and args.smoke_steps < 1:
        raise ChainError("--smoke-steps must be positive")
    if args.stage3_recipe is not None and args.mode == "parent":
        raise ChainError("--stage3-recipe requires a mode that trains the tail")
    if args.expected_parent_weight_sha256 is not None and not is_sha256(args.expected_parent_weight_sha256):
        raise ChainError("--expected-parent-weight-sha256 must be 64 lowercase hex characters")


def record_adapter(
    receipt: dict[str, object], key: str, source: Path, copied: list[dict[str, object]], metadata: AdapterMetadata
) -> None:
    receipt.setdefault("adapters", {})[key] = {
        "source": str(source),
        "files": copied,
        "weights_file": metadata.weights_file,
        "weights_sha256": metadata.weights_sha256,
        "config_sha256": metadata.config_sha256,
        "scaling": metadata.scaling,
        "tensor_count": len(metadata.tensors),
        "tensor_layout_sha256": sha256_json(
            {name: {"shape": list(spec.shape), "dtype": spec.dtype} for name, spec in sorted(metadata.tensors.items())}
        ),
    }


def run_chain(args: argparse.Namespace, runner=default_runner) -> dict[str, object]:
    validate_args(args)
    root = args.repo_root.resolve()
    output = args.output_dir.resolve()
    code_info = verify_code_checkout(root, args.expected_commit, args.allow_dirty)
    ensure_fresh_output(output)
    started = time.monotonic()
    receipt: dict[str, object] = {
        "schema": 1,
        "status": "running",
        "mode": args.mode,
        "started_at": utc_now(),
        "output_dir": str(output),
        "verification": {"data": {}, "checks": []},
        "stages": {},
        "recipes": {},
        "adapters": {},
    }
    try:
        receipt["code"] = code_info
        runtime_dir = output / "runtime-recipes"
        training_dir = output / "training"
        runtime_dir.mkdir()
        training_dir.mkdir()

        parent_recipe = load_recipe(args.parent_recipe) if args.parent_recipe else None
        cooldown_recipe = load_recipe(args.parent_cooldown_recipe) if args.parent_cooldown_recipe else None
        tail_recipe = load_recipe(args.tail_recipe) if args.tail_recipe else None
        stage3_recipe = load_recipe(args.stage3_recipe) if args.stage3_recipe else None
        if parent_recipe is not None:
            require_model_pin(parent_recipe, "parent")
        if cooldown_recipe is not None:
            require_model_pin(cooldown_recipe, "parent cooldown")
        if tail_recipe is not None:
            require_model_pin(tail_recipe, "tail")
            validate_tail_recipe(tail_recipe, args.tail_recipe)
        if stage3_recipe is not None:
            require_model_pin(stage3_recipe, "stage 3")
            validate_stage3_recipe(stage3_recipe, args.stage3_recipe)
        if parent_recipe is not None and tail_recipe is not None:
            validate_parent_tail_recipes(parent_recipe, tail_recipe)
        receipt["base_model"] = {"name": MODEL_NAME, "revision": MODEL_REVISION, "revision_verified": True}

        materialized: dict[str, Path] = {}
        original_recipes: dict[str, tuple[Path, dict[str, Any]]] = {}
        if args.parent_recipe:
            original_recipes["parent_main"] = (args.parent_recipe, parent_recipe or {})
            materialized["parent_main"] = materialize_recipe(
                args.parent_recipe, runtime_dir, training_dir / "parent-main", args.smoke_steps
            )
        if args.parent_cooldown_recipe:
            original_recipes["parent_cooldown"] = (args.parent_cooldown_recipe, cooldown_recipe or {})
            materialized["parent_cooldown"] = materialize_recipe(
                args.parent_cooldown_recipe, runtime_dir, training_dir / "parent-cooldown", args.smoke_steps
            )
        if args.tail_recipe:
            original_recipes["tail"] = (args.tail_recipe, tail_recipe or {})
            materialized["tail"] = materialize_recipe(
                args.tail_recipe, runtime_dir, training_dir / "tail", args.smoke_steps
            )
        if args.stage3_recipe:
            original_recipes["stage3"] = (args.stage3_recipe, stage3_recipe or {})
            materialized["stage3"] = materialize_recipe(
                args.stage3_recipe, runtime_dir, training_dir / "stage3", args.smoke_steps
            )
        for label, (source, data) in original_recipes.items():
            runtime_data = load_recipe(materialized[label])
            receipt["recipes"][label] = {
                "source": str(source),
                "source_sha256": sha256_file(source),
                "materialized": str(materialized[label]),
                "materialized_sha256": sha256_file(materialized[label]),
                "training_payload_sha256": recipe_payload_hash(data),
                "materialized_training_payload_sha256": recipe_payload_hash(runtime_data),
                "smoke_steps": args.smoke_steps,
            }

        if args.prepare_only:
            plan = build_chain_plan(
                args,
                output,
                materialized,
                receipt["recipes"],
                parent_recipe,
                cooldown_recipe,
                tail_recipe,
                stage3_recipe,
            )
            receipt["status"] = "prepared"
            receipt["completed_at"] = utc_now()
            receipt["elapsed_seconds"] = time.monotonic() - started
            receipt["verification"]["checks"].append("prepare_only_chain_plan_written")
            receipt["verification"]["data"] = plan["data"]
            receipt["chain_plan"] = plan
            write_receipt(output / "chain-plan.json", plan)
            write_receipt(output / "receipt.json", receipt)
            print(f"chain_plan_path={output / 'chain-plan.json'}", flush=True)
            print("chain_plan=" + json.dumps(plan, ensure_ascii=False, sort_keys=True, separators=(",", ":")), flush=True)
            return receipt

        env = training_env(root)
        tail_data_initial = None
        if tail_recipe is not None:
            tail_data_initial = verify_ordered_data(tail_recipe, args.tail_recipe, label="tail", require_pin=True)
            tail_data_initial["round10_shape"] = validate_tail_data(tail_recipe)
            receipt["verification"]["data"]["tail"] = tail_data_initial
            receipt["verification"]["checks"].append("tail_data_rows_and_sequential_layout")
        stage3_data_initial = None
        if stage3_recipe is not None:
            stage3_data_initial = verify_ordered_data(
                stage3_recipe, args.stage3_recipe, label="stage 3", require_pin=True
            )
            receipt["verification"]["data"]["stage3"] = stage3_data_initial
            receipt["verification"]["checks"].append("stage3_data_ordered_manifest")

        parent_source: Path
        if args.mode in {"chain", "parent"}:
            assert parent_recipe is not None
            layout = data_layout(parent_recipe)
            processed = processed_dir_for_layout(layout)
            if args.skip_parent_data_build:
                receipt["stages"]["parent_data_build"] = {
                    "skipped": True,
                    "reason": "using pinned processed training files supplied by the reproduce command",
                    "layout": layout,
                }
            else:
                build_command = data_build_command(layout, args.data_cache, processed)
                elapsed = run_checked(build_command, root, env, runner, "parent data build")
                receipt["stages"]["parent_data_build"] = {
                    "command": build_command,
                    "seconds": elapsed,
                    "layout": layout,
                }
            parent_data = verify_ordered_data(parent_recipe, args.parent_recipe, label="parent", require_pin=True)
            receipt["verification"]["data"]["parent"] = parent_data

            if cooldown_recipe is not None:
                cooldown_command = [
                    "python",
                    "-m",
                    "competition.initials.data.cooldown",
                    "--train",
                    str(processed / "train.jsonl"),
                    "--replay",
                    str(processed / "general-sd.jsonl"),
                    "--output",
                    str(processed / "cooldown-mix.jsonl"),
                    "--rows-per-class",
                    "2400",
                    "--seed",
                    "42",
                ]
                elapsed = run_checked(cooldown_command, root, env, runner, "parent cooldown data build")
                receipt["stages"]["parent_cooldown_data_build"] = {"command": cooldown_command, "seconds": elapsed}
                cooldown_data = verify_ordered_data(
                    cooldown_recipe,
                    args.parent_cooldown_recipe,
                    label="parent cooldown",
                    require_pin=False,
                )
                receipt["verification"]["data"]["parent_cooldown"] = cooldown_data

            train_command = ["bash", "competition/initials/scripts/train.sh", str(materialized["parent_main"])]
            if "parent_cooldown" in materialized:
                train_command.append(str(materialized["parent_cooldown"]))
            elapsed = run_checked(train_command, root, env, runner, "parent training")
            parent_stage: dict[str, object] = {"command": train_command, "seconds": elapsed}
            main_checkpoint = newest_complete_adapter(training_dir / "parent-main")
            parent_stage["main"] = {
                "checkpoint": str(main_checkpoint),
                "step_count": read_step_count(main_checkpoint),
                "output_dir": str(training_dir / "parent-main"),
            }
            parent_source = main_checkpoint
            if cooldown_recipe is not None:
                cooldown_checkpoint = newest_complete_adapter(training_dir / "parent-cooldown")
                parent_stage["cooldown"] = {
                    "checkpoint": str(cooldown_checkpoint),
                    "step_count": read_step_count(cooldown_checkpoint),
                    "output_dir": str(training_dir / "parent-cooldown"),
                }
                parent_source = cooldown_checkpoint
            receipt["stages"]["parent_training"] = parent_stage
        else:
            parent_source = args.initial_adapter.resolve()

        parent_copy = output / "parent-adapter"
        copied = copy_adapter(parent_source, parent_copy)
        parent_metadata = read_adapter_metadata(parent_copy)
        source_metadata = read_adapter_metadata(parent_source)
        copy_problems = compare_adapter_metadata(source_metadata, parent_metadata)
        if copy_problems:
            raise ChainError("copied parent adapter differs from its source: " + "; ".join(copy_problems))
        if args.expected_parent_weight_sha256 and parent_metadata.weights_sha256 != args.expected_parent_weight_sha256:
            raise ChainError(
                "parent adapter weight hash mismatch: "
                f"expected {args.expected_parent_weight_sha256}, got {parent_metadata.weights_sha256}"
            )
        record_adapter(receipt, "parent", parent_source, copied, parent_metadata)
        receipt["verification"]["checks"].append("parent_adapter_copy_keys_shapes_scaling")
        receipt["verification"]["checks"].append("parent_adapter_copy_file_hashes")

        if args.mode in {"chain", "tail"}:
            assert tail_recipe is not None
            tail_data_before_train = verify_ordered_data(tail_recipe, args.tail_recipe, label="tail", require_pin=True)
            assert tail_data_initial is not None
            if tail_data_before_train["ordered_manifest_sha256"] != tail_data_initial["ordered_manifest_sha256"]:
                raise ChainError("tail data changed between the initial verification and the tail stage")
            receipt["verification"]["data"]["tail"] = tail_data_before_train
            receipt["verification"]["checks"].append("tail_data_rechecked_before_training")
            validate_recipe_adapter_compatibility(tail_recipe, parent_metadata)
            receipt["verification"]["checks"].append("tail_recipe_lora_rank_scaling_targets")
            if not args.skip_restore_check:
                run_adapter_restore_check(
                    args,
                    root,
                    env,
                    runner,
                    parent_copy,
                    materialized["tail"],
                    output / "adapter-restore-check.json",
                    receipt,
                    "adapter_restore_check",
                    "adapter restore logits check",
                )
                receipt["verification"]["checks"].append("restored_first_logits_match_parent")
            tail_command = [
                "python",
                "competition/initials/scripts/train_stage2.py",
                str(materialized["tail"]),
                "--initial-adapter",
                str(parent_copy),
            ]
            elapsed = run_checked(tail_command, root, env, runner, "tail training")
            final_checkpoint = newest_complete_adapter(training_dir / "tail")
            receipt["stages"]["tail_training"] = {
                "command": tail_command,
                "seconds": elapsed,
                "checkpoint": str(final_checkpoint),
                "step_count": read_step_count(final_checkpoint),
                "output_dir": str(training_dir / "tail"),
            }
            final_copy = output / "final-adapter"
            final_files = copy_adapter(final_checkpoint, final_copy)
            final_metadata = read_adapter_metadata(final_copy)
            record_adapter(receipt, "final", final_checkpoint, final_files, final_metadata)
            layout_problems = compare_adapter_metadata(parent_metadata, final_metadata)
            if layout_problems:
                raise ChainError("final adapter layout differs from the parent: " + "; ".join(layout_problems))
            receipt["verification"]["checks"].append("final_adapter_keys_shapes_scaling_equal_parent")
            receipt["verification"]["checks"].append("final_adapter_copy_file_hashes")

            if stage3_recipe is not None:
                assert args.stage3_recipe is not None
                stage3_data_before_train = verify_ordered_data(
                    stage3_recipe, args.stage3_recipe, label="stage 3", require_pin=True
                )
                assert stage3_data_initial is not None
                if stage3_data_before_train["ordered_manifest_sha256"] != stage3_data_initial["ordered_manifest_sha256"]:
                    raise ChainError("stage-3 data changed between the initial verification and the stage-3 stage")
                receipt["verification"]["data"]["stage3"] = stage3_data_before_train
                receipt["verification"]["checks"].append("stage3_data_rechecked_before_training")
                validate_recipe_adapter_compatibility(stage3_recipe, final_metadata)
                receipt["verification"]["checks"].append("stage3_recipe_lora_rank_scaling_targets")
                if not args.skip_restore_check:
                    run_adapter_restore_check(
                        args,
                        root,
                        env,
                        runner,
                        final_copy,
                        materialized["stage3"],
                        output / "tail-adapter-restore-check.json",
                        receipt,
                        "tail_adapter_restore_check",
                        "tail adapter restore logits check before stage 3",
                    )
                    receipt["verification"]["checks"].append("restored_tail_logits_match_before_stage3")
                stage3_command = [
                    "python",
                    "competition/initials/scripts/train_stage2.py",
                    str(materialized["stage3"]),
                    "--initial-adapter",
                    str(final_copy),
                ]
                elapsed = run_checked(stage3_command, root, env, runner, "stage-3 training")
                stage3_checkpoint = newest_complete_adapter(training_dir / "stage3")
                receipt["stages"]["stage3_training"] = {
                    "command": stage3_command,
                    "seconds": elapsed,
                    "checkpoint": str(stage3_checkpoint),
                    "step_count": read_step_count(stage3_checkpoint),
                    "output_dir": str(training_dir / "stage3"),
                }
                stage3_copy = output / "stage3-adapter"
                stage3_files = copy_adapter(stage3_checkpoint, stage3_copy)
                stage3_metadata = read_adapter_metadata(stage3_copy)
                record_adapter(receipt, "stage3", stage3_checkpoint, stage3_files, stage3_metadata)
                stage3_layout_problems = compare_adapter_metadata(final_metadata, stage3_metadata)
                if stage3_layout_problems:
                    raise ChainError("stage-3 adapter layout differs from the tail: " + "; ".join(stage3_layout_problems))
                if stage3_metadata.config != final_metadata.config:
                    raise ChainError("stage-3 adapter config differs from the reproduced tail adapter config")
                receipt["verification"]["checks"].append("stage3_adapter_config_and_layout_equal_tail")

        receipt["status"] = "success"
        receipt["completed_at"] = utc_now()
        receipt["elapsed_seconds"] = time.monotonic() - started
        write_receipt(output / "receipt.json", receipt)
        print(f"receipt={output / 'receipt.json'}", flush=True)
        return receipt
    except Exception as error:
        receipt["status"] = "failed"
        receipt["completed_at"] = utc_now()
        receipt["elapsed_seconds"] = time.monotonic() - started
        receipt["error"] = str(error)
        write_receipt(output / "receipt.json", receipt)
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("chain", "parent", "tail"), default="chain")
    parser.add_argument("--parent-recipe", type=Path)
    parser.add_argument("--parent-cooldown-recipe", type=Path)
    parser.add_argument("--parent-had-cooldown", action="store_true")
    parser.add_argument("--tail-recipe", type=Path)
    parser.add_argument("--stage3-recipe", type=Path)
    parser.add_argument("--initial-adapter", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-commit")
    parser.add_argument("--expected-parent-weight-sha256")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--skip-restore-check", action="store_true")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="write and print the exact chain plan without running data builds, restore checks or training",
    )
    parser.add_argument(
        "--skip-parent-data-build",
        action="store_true",
        help="use the recipe's already staged parent data files instead of rebuilding them from source",
    )
    parser.add_argument("--smoke-steps", type=int)
    parser.add_argument(
        "--data-cache", type=Path, default=Path(os.environ.get("INITIALS_DATA_CACHE", "/tmp/initials-data-cache"))
    )
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument(
        "--fixture", type=Path, default=Path(__file__).resolve().parents[1] / "tests" / "golden" / "fixtures.jsonl"
    )
    parser.add_argument("--logits-atol", type=float, default=1e-3)
    parser.add_argument("--logits-rtol", type=float, default=1e-3)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_chain(args)
    except (ChainError, OSError, subprocess.SubprocessError) as error:
        print(f"train_chain_error={error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
