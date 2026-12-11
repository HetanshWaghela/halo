"""Start a short base-teacher distillation run from an existing LoRA adapter."""

import argparse
import hashlib
import json
import re
import sys
import time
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
H100_COST_PER_HOUR_USD = 4.29
SMOKE_COST_LIMIT_USD = 4.0
SMOKE_MEMORY_LIMIT_GIB = 72.0
SMOKE_FULL_RUN_STEPS = 300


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
        "train_sampling_strategy": "sequential",
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 2,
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
        raise ValueError(f"{pin_path}: required data-hash sidecar is missing")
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


def validate_adapter_weight_hash(adapter_dir: Path, expected_sha256: str | None) -> None:
    if expected_sha256 is None:
        return
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("--expected-adapter-hash must be a lowercase sha256 hex digest")
    weights = adapter_weight_path(adapter_dir)
    actual = sha256_file(weights)
    if actual != expected_sha256:
        raise ValueError(
            f"initial adapter weights sha256 mismatch for {weights}: expected {expected_sha256}, actual {actual}"
        )
    print(f"initial_adapter_sha256=verified file={weights.name}", flush=True)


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
    smoke_report: dict | None = None,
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
    if smoke_report is not None:
        document["smoke"] = smoke_report
    if failure is not None:
        document["failure"] = failure
    receipt = output_dir / RECEIPT_NAME
    temporary = output_dir / f".{RECEIPT_NAME}.tmp"
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(receipt)
    return receipt


def final_train_metrics(trainer) -> dict:
    for entry in reversed(getattr(trainer.state, "log_history", [])):
        if isinstance(entry, dict) and "train_runtime" in entry:
            return dict(entry)
    raise ValueError("training finished without train_runtime metrics")


def install_train_metrics_observer(distill_module, metrics: dict) -> None:
    original_run_trainer = distill_module.run_trainer

    def run_and_observe(trainer, context, *, method_name, extra_start_log=None):
        result = original_run_trainer(trainer, context, method_name=method_name, extra_start_log=extra_start_log)
        metrics.update(final_train_metrics(trainer))
        return result

    distill_module.run_trainer = run_and_observe


def run_stage2_distill(recipe: Path, adapter_dir: Path, smoke_metrics: dict | None = None) -> None:
    from halo.checkpoint.parallel.adapters import restore_adapters  # noqa: PLC0415 - training image only
    from scripts.training.distillation import teacher_distill  # noqa: PLC0415 - checkout root is on sys.path

    install_adapter_restore(teacher_distill, restore_adapters, adapter_dir)
    if smoke_metrics is not None:
        install_train_metrics_observer(teacher_distill, smoke_metrics)
    old_argv = sys.argv
    sys.argv = ["scripts/training/distillation/teacher_distill.py", str(recipe)]
    try:
        teacher_distill.with_distributed_teardown(teacher_distill.main)()
    finally:
        sys.argv = old_argv


def reset_cuda_peak_memory() -> None:
    try:
        import torch  # noqa: PLC0415 - CUDA is present only in the training image
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def cuda_peak_memory_gib() -> float | None:
    """Peak allocator-reserved memory, the CUDA memory this process has to keep inside the 80 GiB device."""
    try:
        import torch  # noqa: PLC0415 - CUDA is present only in the training image
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_reserved() / (1024**3)


def build_smoke_report(
    *,
    elapsed_seconds: float,
    train_metrics: dict,
    smoke_steps: int,
    peak_memory_gib: float | None,
    full_run_steps: int = SMOKE_FULL_RUN_STEPS,
) -> dict:
    train_runtime = train_metrics.get("train_runtime")
    if not isinstance(train_runtime, int | float) or isinstance(train_runtime, bool) or train_runtime <= 0:
        raise ValueError(f"smoke training metrics do not carry a positive train_runtime: {train_metrics}")
    seconds_per_step = float(train_runtime) / smoke_steps
    fixed_overhead_seconds = max(0.0, elapsed_seconds - float(train_runtime))
    projected_training_seconds = seconds_per_step * full_run_steps
    projected_total_seconds = fixed_overhead_seconds + projected_training_seconds
    projected_training_cost = projected_training_seconds / 3600 * H100_COST_PER_HOUR_USD
    projected_total_cost = projected_total_seconds / 3600 * H100_COST_PER_HOUR_USD
    return {
        "smoke_steps": smoke_steps,
        "full_run_steps": full_run_steps,
        "elapsed_seconds": elapsed_seconds,
        "train_runtime_seconds": float(train_runtime),
        "fixed_overhead_seconds": fixed_overhead_seconds,
        "seconds_per_step": seconds_per_step,
        "projected_training_seconds": projected_training_seconds,
        "projected_total_seconds": projected_total_seconds,
        "projected_training_cost_usd": projected_training_cost,
        "projected_total_cost_usd": projected_total_cost,
        "cost_limit_usd": SMOKE_COST_LIMIT_USD,
        "peak_memory_gib": peak_memory_gib,
        "memory_limit_gib": SMOKE_MEMORY_LIMIT_GIB,
        "h100_cost_per_hour_usd": H100_COST_PER_HOUR_USD,
    }


def print_smoke_report(report: dict) -> None:
    peak = report["peak_memory_gib"]
    peak_text = "unavailable" if peak is None else f"{peak:.2f}"
    print(f"klrescue_smoke_seconds_per_step={report['seconds_per_step']:.3f}", flush=True)
    print(f"klrescue_smoke_peak_gpu_memory_gib={peak_text}", flush=True)
    print(f"klrescue_smoke_projected_training_cost_usd={report['projected_training_cost_usd']:.2f}", flush=True)
    print(f"klrescue_smoke_projected_total_cost_usd={report['projected_total_cost_usd']:.2f}", flush=True)
    print(f"klrescue_smoke_projected_total_seconds={report['projected_total_seconds']:.1f}", flush=True)


def enforce_smoke_limits(report: dict) -> None:
    failures = []
    if report["peak_memory_gib"] is None:
        failures.append("peak GPU memory was not measured")
    elif report["peak_memory_gib"] > report["memory_limit_gib"]:
        failures.append(
            f"peak GPU memory {report['peak_memory_gib']:.2f} GiB exceeds {report['memory_limit_gib']:.2f} GiB"
        )
    if report["projected_total_cost_usd"] > report["cost_limit_usd"]:
        failures.append(
            f"projected 300-step cost ${report['projected_total_cost_usd']:.2f} exceeds "
            f"${report['cost_limit_usd']:.2f}"
        )
    if failures:
        raise RuntimeError("klrescue smoke guardrails failed: " + "; ".join(failures))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--initial-adapter", type=Path, required=True)
    parser.add_argument("--expected-adapter-hash", "--expected-adapter-sha256", dest="expected_adapter_hash")
    parser.add_argument(
        "--smoke", action="store_true", help="enforce the five-step rescue smoke cost and memory gates"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    validate_adapter_dir(args.initial_adapter)
    validate_adapter_weight_hash(args.initial_adapter, args.expected_adapter_hash)
    config = read_recipe(args.recipe)
    validate_distill_recipe(config, args.recipe)
    require_dataset_files(config, args.recipe)
    verify_data_hashes(config, args.recipe)
    validate_dataset_rows(config, args.recipe)
    output_dir = Path(config["output_dir"])
    smoke_metrics = {} if args.smoke else None
    smoke_report = None
    reset_cuda_peak_memory()
    started = time.monotonic()
    try:
        run_stage2_distill(args.recipe, args.initial_adapter, smoke_metrics=smoke_metrics)
        checkpoint = final_adapter_checkpoint(output_dir, config["max_steps"])
        if args.smoke:
            smoke_report = build_smoke_report(
                elapsed_seconds=time.monotonic() - started,
                train_metrics=smoke_metrics,
                smoke_steps=config["max_steps"],
                peak_memory_gib=cuda_peak_memory_gib(),
            )
            print_smoke_report(smoke_report)
            enforce_smoke_limits(smoke_report)
    except BaseException as error:
        try:
            write_receipt(
                recipe=args.recipe,
                config=config,
                initial_adapter=args.initial_adapter,
                output_dir=output_dir,
                status="failed",
                failure=f"{type(error).__name__}: {error}",
                smoke_report=smoke_report,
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
        smoke_report=smoke_report,
    )
    print(f"klrescue_receipt={receipt}", flush=True)


if __name__ == "__main__":
    main()
