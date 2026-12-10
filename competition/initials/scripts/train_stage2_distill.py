"""Start a short base-teacher distillation run from an existing LoRA adapter."""

import argparse
import hashlib
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

from ruamel.yaml import YAML

from competition.initials.scripts.recipe_pins import data_hash_pin_path
from competition.initials.scripts.train_stage2 import (
    ADAPTER_WEIGHT_NAMES,
    install_adapter_restore,
    validate_adapter_dir,
)

RECEIPT_NAME = "klrescue-receipt.json"


def read_recipe(path: Path) -> dict:
    data = YAML(typ="safe").load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"distillation recipe is not a mapping: {path}")
    return data


def validate_distill_recipe(config: dict, recipe: Path) -> None:
    required = {
        "train_on_completions_only": True,
        "distill_alpha": 1.0,
        "use_chunked_distillation_loss": True,
        "distill_loss": "kl_divergence",
        "use_peft": True,
        "save_strategy": "steps",
    }
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ValueError(f"{recipe}: {key} must be {expected!r}, got {config.get(key)!r}")
    if config.get("teacher_model") != config.get("model_name_or_path"):
        raise ValueError(f"{recipe}: teacher_model must be the same base checkpoint as model_name_or_path")
    if config.get("teacher_model_revision") != config.get("model_revision"):
        raise ValueError(f"{recipe}: teacher_model_revision must pin the same base revision as model_revision")
    dataset = config.get("dataset")
    if not isinstance(dataset, list) or not dataset or not all(isinstance(path, str) for path in dataset):
        raise ValueError(f"{recipe}: dataset must be a non-empty list of file paths")
    max_steps = config.get("max_steps")
    save_steps = config.get("save_steps")
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps <= 0:
        raise ValueError(f"{recipe}: max_steps must be a positive integer")
    if not isinstance(save_steps, int) or isinstance(save_steps, bool) or save_steps <= 0:
        raise ValueError(f"{recipe}: save_steps must be a positive integer")
    if max_steps % save_steps:
        raise ValueError(f"{recipe}: max_steps must be divisible by save_steps so the final adapter is checkpointed")
    if not isinstance(config.get("output_dir"), str) or not config["output_dir"]:
        raise ValueError(f"{recipe}: output_dir must be set")


def verify_data_hashes(config: dict, recipe: Path) -> None:
    pin_path = data_hash_pin_path(recipe)
    if not pin_path.is_file():
        return
    expected = json.loads(pin_path.read_text(encoding="utf-8"))
    if not isinstance(expected, dict) or not expected or not all(isinstance(key, str) for key in expected):
        raise ValueError(f"{pin_path}: expected a non-empty object mapping dataset file names to sha256 hashes")
    datasets = {Path(path).name: Path(path) for path in config["dataset"]}
    unused = sorted(set(expected) - set(datasets))
    if unused:
        raise ValueError(f"{pin_path}: pinned file(s) not used by {recipe}: {unused}")
    failures = []
    for name, want in sorted(expected.items()):
        if not isinstance(want, str) or not re.fullmatch(r"[0-9a-f]{64}", want):
            failures.append(f"{name}: pin is not a lowercase sha256 hex digest")
            continue
        actual = sha256_file(datasets[name])
        if actual != want:
            failures.append(f"{name}: expected {want}, actual {actual}")
    if failures:
        raise ValueError(f"{pin_path}: replay data verification failed: " + "; ".join(failures))
    print(f"data_sha256=verified files={len(expected)}", flush=True)


def require_dataset_files(config: dict, recipe: Path) -> None:
    missing = [path for path in config["dataset"] if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"{recipe}: replay dataset file(s) missing inside the training container: {missing}")


def validate_dataset_rows(config: dict, recipe: Path) -> None:
    conversation_field = config.get("conversation_field", "messages")
    required_rows = config["max_steps"] * config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]
    total_rows = 0
    usable_rows = 0
    lengths_known = True
    assistant_rows = 0
    errors = []
    for dataset in config["dataset"]:
        with Path(dataset).open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    row = json.loads(line)
                    messages = row.get(conversation_field)
                    if not isinstance(messages, list) or not messages:
                        raise ValueError(f"{conversation_field} is missing or empty")
                    if not all(
                        isinstance(message, dict) and isinstance(message.get("content"), str) for message in messages
                    ):
                        raise ValueError(f"{conversation_field} holds a message without string content")
                except (json.JSONDecodeError, ValueError) as error:
                    errors.append(f"{dataset}:{line_number}: {error}")
                    continue
                total_rows += 1
                if any(message.get("role") == "assistant" and message.get("content") for message in messages):
                    assistant_rows += 1
                rendered = row.get("meta", {}).get("rendered_tokens") if isinstance(row.get("meta"), dict) else None
                if isinstance(rendered, int) and not isinstance(rendered, bool):
                    usable_rows += rendered <= config["max_length"]
                else:
                    lengths_known = False
    if errors:
        preview = "; ".join(errors[:5])
        raise ValueError(f"{recipe}: replay rows are malformed ({preview})")
    if total_rows < required_rows:
        raise ValueError(f"{recipe}: replay block has {total_rows} rows; the run consumes {required_rows} rows")
    if not lengths_known:
        raise ValueError(f"{recipe}: every replay row must carry meta.rendered_tokens for the max_length gate")
    if usable_rows < required_rows:
        raise ValueError(
            f"{recipe}: only {usable_rows} rows fit max_length={config['max_length']}; "
            f"the run consumes {required_rows} rows"
        )
    if assistant_rows == 0:
        raise ValueError(f"{recipe}: no replay row has a non-empty assistant message")
    length_note = f", {usable_rows} fit by rendered_tokens"
    print(f"dataset_rows={total_rows} required={required_rows}{length_note}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def missing_or_file_record(path: Path) -> dict:
    if not path.is_file():
        return {"path": str(path), "missing": True}
    return file_record(path)


def adapter_weight_path(directory: Path) -> Path:
    for name in ADAPTER_WEIGHT_NAMES:
        path = directory / name
        if path.is_file():
            return path
    raise ValueError(f"adapter has none of {ADAPTER_WEIGHT_NAMES}: {directory}")


def adapter_record(directory: Path) -> dict:
    return {
        "path": str(directory),
        "config": file_record(directory / "adapter_config.json"),
        "weights": file_record(adapter_weight_path(directory)),
    }


def final_adapter_checkpoint(output_dir: Path, max_steps: int) -> Path:
    checkpoint = output_dir / f"checkpoint-{max_steps}"
    validate_adapter_dir(checkpoint)
    if not (checkpoint / "trainer_state.json").is_file():
        raise ValueError(f"final checkpoint is incomplete: {checkpoint}")
    return checkpoint


def write_receipt(
    *,
    recipe: Path,
    config: dict,
    initial_adapter: Path,
    output_dir: Path,
    status: str,
    checkpoint: Path | None = None,
    failure: str | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    document = {
        "schema": 1,
        "status": status,
        "written_at": datetime.now(UTC).isoformat(),
        "recipe": file_record(recipe),
        "initial_adapter": adapter_record(initial_adapter),
        "datasets": [missing_or_file_record(Path(path)) for path in config["dataset"]],
        "settings": {
            key: config.get(key)
            for key in (
                "teacher_model",
                "teacher_model_revision",
                "distill_loss",
                "distill_alpha",
                "distill_temperature",
                "use_chunked_distillation_loss",
                "train_on_completions_only",
                "max_length",
                "per_device_train_batch_size",
                "gradient_accumulation_steps",
                "max_steps",
                "learning_rate",
                "warmup_steps",
                "lr_scheduler_type",
                "seed",
                "data_seed",
            )
        },
    }
    if checkpoint is not None:
        document["output_adapter"] = adapter_record(checkpoint)
        document["output_adapter"]["trainer_state"] = file_record(checkpoint / "trainer_state.json")
    if failure is not None:
        document["failure"] = failure
    receipt = output_dir / RECEIPT_NAME
    temporary = output_dir / f".{RECEIPT_NAME}.tmp"
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(receipt)
    return receipt


def run_stage2_distill(recipe: Path, adapter_dir: Path) -> None:
    from halo.checkpoint.parallel.adapters import restore_adapters  # noqa: PLC0415 - training image only
    from scripts.training.distillation import teacher_distill  # noqa: PLC0415 - checkout root is on sys.path

    install_adapter_restore(teacher_distill, restore_adapters, adapter_dir)
    old_argv = sys.argv
    sys.argv = ["scripts/training/distillation/teacher_distill.py", str(recipe)]
    try:
        teacher_distill.with_distributed_teardown(teacher_distill.main)()
    finally:
        sys.argv = old_argv


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--initial-adapter", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    validate_adapter_dir(args.initial_adapter)
    config = read_recipe(args.recipe)
    validate_distill_recipe(config, args.recipe)
    require_dataset_files(config, args.recipe)
    verify_data_hashes(config, args.recipe)
    validate_dataset_rows(config, args.recipe)
    output_dir = Path(config["output_dir"])
    try:
        run_stage2_distill(args.recipe, args.initial_adapter)
        checkpoint = final_adapter_checkpoint(output_dir, config["max_steps"])
    except BaseException as error:
        try:
            write_receipt(
                recipe=args.recipe,
                config=config,
                initial_adapter=args.initial_adapter,
                output_dir=output_dir,
                status="failed",
                failure=f"{type(error).__name__}: {error}",
            )
        except Exception as receipt_error:
            print(f"failed to write {RECEIPT_NAME}: {receipt_error}", file=sys.stderr)
        raise
    receipt = write_receipt(
        recipe=args.recipe,
        config=config,
        initial_adapter=args.initial_adapter,
        output_dir=output_dir,
        status="completed",
        checkpoint=checkpoint,
    )
    print(f"klrescue_receipt={receipt}", flush=True)


if __name__ == "__main__":
    main()
