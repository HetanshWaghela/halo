"""Capped Modal launcher for one ordinary-completion stage-3 training run."""

import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal
import yaml

from competition.initials.evaluation.jsonl import canonical_training_hash, read_jsonl, sha256_file, write_json
from competition.initials.scripts import modal_app, modal_serve
from competition.initials.scripts.modal_checkpoints import link_checkpoints
from competition.initials.scripts.modal_instruction_tail import adapter_file_hashes, publish_tail_checkpoint
from competition.initials.scripts.train_stage2 import validate_adapter_dir

app = modal.App("initials-stage3-ce")
DEFAULT_RECIPE = "competition/initials/recipes/initials-v4-stage3-ce.yaml"
PUBLISH_STEPS = (512, 1024)
FULL_HARD_CAP_MINUTES = 24.0
SMOKE_HARD_CAP_MINUTES = 8.0
SMOKE_STEPS = 64
SMOKE_WARMUP_STEPS = 8
ARMS = {"ce": {"loss_mode": "ce"}}
METRIC_VALUE_PATTERN = r"(-?inf|nan|[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:e[+-]?[0-9]+)?)"


def metric_log_pattern(name: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?:'{name}'|\"{name}\"|\b{name})\s*[:=]\s*['\"]?{METRIC_VALUE_PATTERN}['\"]?",
        re.I,
    )


LOSS_PATTERN = metric_log_pattern("loss")
GRAD_NORM_PATTERN = metric_log_pattern("grad_norm")
PEAK_MEMORY_PATTERN = metric_log_pattern("training_peak_allocated_gb")
S_PER_STEP_PATTERN = re.compile(r"([0-9]+(?:\.[0-9]+)?)s/it")
IT_PER_SECOND_PATTERN = re.compile(r"([0-9]+(?:\.[0-9]+)?)it/s")


def arm_config(arm: str) -> dict[str, Any]:
    if arm not in ARMS:
        raise ValueError(f"this launcher supports only the ordinary completion arm {sorted(ARMS)}, got {arm!r}")
    return ARMS[arm]


def resolve_container_file(value: str, label: str) -> Path:
    if not value:
        raise ValueError(f"{label} is required")
    path = Path(value)
    return path if path.is_absolute() else Path("/workspace") / path


def load_recipe_document(path: Path) -> dict[str, Any]:
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"recipe does not parse as YAML: {path}: {error}") from error
    if not isinstance(document, dict):
        raise ValueError(f"recipe does not parse to a mapping: {path}")
    return document


def validate_stage3_recipe(document: dict[str, Any], *, smoke: bool) -> None:
    problems = []
    if document.get("loss_mode", "ce") != "ce":
        problems.append(f"loss_mode {document.get('loss_mode')!r} is not ce")
    required_true = ("use_peft", "train_on_completions_only", "train_on_last_assistant_only")
    for key in required_true:
        if document.get(key) is not True:
            problems.append(f"{key} must be true")
    for key in ("packing", "padding_free"):
        if document.get(key) is not False:
            problems.append(f"{key} must be false")
    if document.get("train_sampling_strategy") != "sequential":
        problems.append("train_sampling_strategy must be sequential")
    if document.get("resume_from_checkpoint"):
        problems.append("resume_from_checkpoint must be unset: stage 3 starts a fresh optimizer")
    if document.get("save_strategy") != "steps":
        problems.append("save_strategy must be steps")
    datasets = document.get("dataset")
    if not isinstance(datasets, list) or len(datasets) != 1 or not isinstance(datasets[0], str):
        problems.append("recipe must name exactly one dataset file")
    for key in ("per_device_train_batch_size", "gradient_accumulation_steps", "max_steps", "save_steps"):
        if not isinstance(document.get(key), int) or isinstance(document.get(key), bool) or int(document[key]) < 1:
            problems.append(f"{key} must be a positive integer")
    if not smoke:
        save_steps = int(document.get("save_steps", 0) or 0)
        max_steps = int(document.get("max_steps", 0) or 0)
        if save_steps and max_steps % save_steps:
            problems.append("max_steps must be a whole number of save_steps intervals")
    if problems:
        raise ValueError("stage-3 ordinary-completion recipe is unsafe: " + "; ".join(problems))


def stage3_recipe_document(
    template: dict[str, Any],
    *,
    dataset_path: str,
    output_dir: str,
    smoke: bool,
    smoke_steps: int = SMOKE_STEPS,
    smoke_warmup_steps: int = SMOKE_WARMUP_STEPS,
) -> dict[str, Any]:
    validate_stage3_recipe(template, smoke=smoke)
    if not Path(dataset_path).is_absolute():
        raise ValueError("dataset_path must be absolute inside the training container")
    if not output_dir.startswith("/tmp/initials-checkpoints/"):
        raise ValueError("output_dir must stay under the linked checkpoint root")
    if smoke and (smoke_steps < 1 or smoke_warmup_steps < 0 or smoke_warmup_steps >= smoke_steps):
        raise ValueError("smoke steps must be positive and smoke warmup must be smaller than the step count")
    document = dict(template)
    document["dataset"] = [dataset_path]
    document["output_dir"] = output_dir
    document["loss_mode"] = "ce"
    if smoke:
        document["max_steps"] = int(smoke_steps)
        document["save_steps"] = int(smoke_steps)
        document["warmup_steps"] = int(smoke_warmup_steps)
    return document


def materialize_stage3_recipe(
    template_path: Path,
    target_path: Path,
    *,
    dataset_path: str,
    output_dir: str,
    smoke: bool,
    smoke_steps: int = SMOKE_STEPS,
    smoke_warmup_steps: int = SMOKE_WARMUP_STEPS,
) -> dict[str, Any]:
    template = load_recipe_document(template_path)
    document = stage3_recipe_document(
        template,
        dataset_path=dataset_path,
        output_dir=output_dir,
        smoke=smoke,
        smoke_steps=smoke_steps,
        smoke_warmup_steps=smoke_warmup_steps,
    )
    target_path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return document


def scan_stage3_dataset(path: Path, expected_content_sha256: str = "") -> dict[str, Any]:
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"{path}: training data is empty")
    content_sha256 = canonical_training_hash(rows)
    if expected_content_sha256 and content_sha256 != expected_content_sha256.lower():
        raise ValueError(
            f"{path}: training content sha256 mismatch: expected {expected_content_sha256}, got {content_sha256}"
        )
    weighted = sum(1 for row in rows if "weight_spans" in row)
    if weighted:
        raise ValueError(f"{path}: ordinary completion data must not carry weight_spans")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "rows": len(rows),
        "training_content_without_weight_spans_sha256": content_sha256,
        "rows_with_weight_spans": weighted,
    }


def require_adapter_identity(adapter: Path, expected_config_sha256: str, expected_weight_sha256: str) -> dict[str, str]:
    hashes = adapter_file_hashes(adapter)
    if expected_config_sha256 and hashes["adapter_config.json"] != expected_config_sha256.lower():
        raise ValueError(
            f"adapter config sha256 mismatch for {adapter}: "
            f"expected {expected_config_sha256}, got {hashes['adapter_config.json']}"
        )
    weight_name = "adapter_model.safetensors" if "adapter_model.safetensors" in hashes else "adapter_model.bin"
    if expected_weight_sha256 and hashes[weight_name] != expected_weight_sha256.lower():
        raise ValueError(
            f"adapter weight sha256 mismatch for {adapter}: expected {expected_weight_sha256}, got {hashes[weight_name]}"
        )
    return hashes


def run_capped(command: list[str], log_path: Path, hard_cap_minutes: float) -> dict[str, Any]:
    seconds = modal_serve.required_hard_cap_seconds(hard_cap_minutes, "stage-3 training")
    deadline = time.monotonic() + seconds
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with log_path.open("wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        stopped = None
        while True:
            returncode = process.poll()
            if returncode is not None:
                break
            if time.monotonic() >= deadline:
                stopped = {"reason": "hard_time_cap", "hard_cap_minutes": hard_cap_minutes}
                modal_serve.terminate_process_group(process)
                returncode = process.poll()
                break
            time.sleep(2.0)
    return {
        "command": command,
        "returncode": returncode,
        "stopped": stopped,
        "wall_seconds": time.monotonic() - started,
        "log": str(log_path),
    }


def checkpoint_complete(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "adapter_config.json").is_file()
        and any((path / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin"))
    )


def metric_value(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def metric_series_from_text(text: str, pattern: re.Pattern[str]) -> tuple[list[float], list[str]]:
    values = []
    bad = []
    for match in pattern.finditer(text):
        token = match.group(1).lower()
        value = metric_value(token)
        if value is not None and math.isfinite(value):
            values.append(value)
        else:
            bad.append(token)
    return values, bad


def metric_series_from_history(history: list[dict[str, Any]], key: str) -> tuple[list[float], list[str]]:
    values = []
    bad = []
    for entry in history:
        if key not in entry:
            continue
        raw = entry[key]
        value = metric_value(raw)
        if value is not None and math.isfinite(value):
            values.append(value)
        else:
            bad.append(str(raw))
    return values, bad


def trainer_state_history(paths: list[Path] | None) -> tuple[list[dict[str, Any]], str | None]:
    if not paths:
        return [], None

    def checkpoint_step(path: Path) -> int:
        match = re.search(r"checkpoint-(\d+)", str(path))
        return int(match.group(1)) if match else -1

    path = sorted(paths, key=lambda item: (checkpoint_step(item), str(item)))[-1]
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [], None
    history = document.get("log_history")
    if not isinstance(history, list):
        return [], None
    entries = [entry for entry in history if isinstance(entry, dict)]
    return entries, str(path)


def scan_training_losses(log_path: Path, trainer_state_paths: list[Path] | None = None) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    history, history_path = trainer_state_history(trainer_state_paths)
    history_losses, history_bad_losses = metric_series_from_history(history, "loss")
    history_gradients, history_bad_gradients = metric_series_from_history(history, "grad_norm")
    history_peak_values, history_bad_peaks = metric_series_from_history(history, "training_peak_allocated_gb")
    log_losses, log_bad_losses = metric_series_from_text(text, LOSS_PATTERN)
    log_gradients, log_bad_gradients = metric_series_from_text(text, GRAD_NORM_PATTERN)
    log_peak_values, log_bad_peaks = metric_series_from_text(text, PEAK_MEMORY_PATTERN)
    use_history = bool(history_losses or history_bad_losses or history_gradients or history_bad_gradients)
    if use_history:
        losses = history_losses
        bad_losses = history_bad_losses + log_bad_losses
        grad_norms = history_gradients
        bad_gradients = history_bad_gradients + log_bad_gradients
        peak_values = history_peak_values or log_peak_values
        bad_peaks = history_bad_peaks + log_bad_peaks
        metric_source = "trainer_state"
    else:
        losses, bad_losses = log_losses, log_bad_losses
        grad_norms, bad_gradients = log_gradients, log_bad_gradients
        peak_values, bad_peaks = log_peak_values, log_bad_peaks
        metric_source = "training_log"
    seconds = [float(match.group(1)) for match in S_PER_STEP_PATTERN.finditer(text)]
    seconds.extend(
        1.0 / float(match.group(1)) for match in IT_PER_SECOND_PATTERN.finditer(text) if float(match.group(1)) > 0
    )
    steady = seconds[8:]
    peak = max(peak_values) if peak_values else None
    return {
        "losses_logged": len(losses) + len(bad_losses),
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "nonfinite_loss_tokens": bad_losses,
        "grad_norms_logged": len(grad_norms) + len(bad_gradients),
        "first_grad_norm": grad_norms[0] if grad_norms else None,
        "last_grad_norm": grad_norms[-1] if grad_norms else None,
        "nonfinite_grad_norm_tokens": bad_gradients,
        "finite": bool(losses) and bool(grad_norms) and not bad_losses and not bad_gradients,
        "metric_source": metric_source if use_history or text else "none",
        "trainer_state": history_path if use_history else None,
        "memory": {
            "training_peak_allocated_gb": round(peak, 4) if peak is not None else None,
            "samples": len(peak_values) + len(bad_peaks),
            "nonfinite_tokens": bad_peaks,
        },
        "progress_step_seconds": {
            "count": len(seconds),
            "mean": round(sum(seconds) / len(seconds), 4) if seconds else None,
            "max": max(seconds) if seconds else None,
            "steady_state_after_step_8": {
                "count": len(steady),
                "mean": round(sum(steady) / len(steady), 4) if steady else None,
                "max": max(steady) if steady else None,
            },
        },
    }


def volume_file(path: str, label: str) -> Path:
    if not Path(path).is_absolute():
        raise ValueError(f"{label} must be an absolute container path")
    resolved = modal_serve.volume_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return resolved


def fresh_volume_dir(path: Path) -> Path:
    if path.exists():
        raise ValueError(f"output directory already exists; choose a fresh run name: {path}")
    path.mkdir(parents=True)
    return path


def check_launch_checkout(allow_dirty: bool) -> bool:
    dirty = modal_app.repo_is_dirty()
    if dirty and not allow_dirty:
        raise ValueError(
            "stage-3 training requires a clean committed checkout; commit or stash the changes, "
            "or pass --allow-dirty explicitly"
        )
    if dirty:
        print(
            "warning: --allow-dirty accepted a dirty checkout; the recorded HEAD is not sufficient provenance",
            flush=True,
        )
    elif allow_dirty:
        print("note: --allow-dirty was supplied with a clean checkout", flush=True)
    return dirty


def run_stage3_arm(
    run_name: str,
    arm: str,
    recipe_path: str,
    data_path: str,
    data_sha256: str,
    expected_content_sha256: str,
    initial_adapter: str,
    hard_cap_minutes: float,
    commit: str,
    digest: str,
    *,
    smoke: bool = False,
    smoke_steps: int = SMOKE_STEPS,
    expected_adapter_config_sha256: str = "",
    expected_adapter_weight_sha256: str = "",
    allow_dirty: bool = False,
    dirty_checkout: bool = False,
) -> dict[str, Any]:
    start = time.time()
    os.chdir("/workspace")
    config = arm_config(arm)
    run_name = modal_serve.clean_name(run_name, "run name")
    data = volume_file(data_path, "stage-3 data")
    if sha256_file(data) != data_sha256.lower():
        raise ValueError(f"stage-3 data sha256 mismatch for {data}")
    dataset_info = scan_stage3_dataset(data, expected_content_sha256=expected_content_sha256)
    adapter = Path(initial_adapter)
    validate_adapter_dir(adapter)
    initial_adapter_info = {
        "path": str(adapter),
        "files": require_adapter_identity(adapter, expected_adapter_config_sha256, expected_adapter_weight_sha256),
    }
    modal_app.print_identity(commit, digest)
    if allow_dirty:
        print(f"allow_dirty=true dirty_checkout={str(dirty_checkout).lower()}", flush=True)
    checkpoint_root = link_checkpoints(commit)
    persist_root = fresh_volume_dir(modal_serve.VOLUME_ROOT / "stage3-ce" / run_name)
    output_name = modal_serve.clean_name(f"{run_name}-{arm}", "training output name")
    output_dir = f"/tmp/initials-checkpoints/{output_name}"
    recipe = materialize_stage3_recipe(
        resolve_container_file(recipe_path, "recipe path"),
        Path(f"/tmp/{output_name}.yaml"),
        dataset_path=str(data),
        output_dir=output_dir,
        smoke=smoke,
        smoke_steps=smoke_steps,
    )
    shutil.copy2(Path(f"/tmp/{output_name}.yaml"), persist_root / "materialized-recipe.yaml")
    command = [
        "python",
        "competition/initials/scripts/train_stage2.py",
        f"/tmp/{output_name}.yaml",
        "--initial-adapter",
        str(adapter),
    ]
    training = run_capped(command, persist_root / "training.log", hard_cap_minutes)
    training_root = checkpoint_root / output_name
    loss_check = scan_training_losses(
        Path(training["log"]),
        trainer_state_paths=list(training_root.glob("checkpoint-*/trainer_state.json")),
    )
    expected_steps = (smoke_steps,) if smoke else PUBLISH_STEPS
    published = []
    missing = []
    postprocess_error = None
    try:
        for step in expected_steps:
            source = training_root / f"checkpoint-{step}"
            if checkpoint_complete(source):
                published.append(publish_tail_checkpoint(source, persist_root / f"checkpoint-{step}"))
            else:
                missing.append(step)
        if training["returncode"] == 0 and missing:
            postprocess_error = f"training returned zero but checkpoints are missing or incomplete: {missing}"
    except Exception as error:  # noqa: BLE001 - write the audit summary before surfacing the failure
        postprocess_error = f"{type(error).__name__}: {error}"
    billed = math.ceil(time.time() - start)
    steps = smoke_steps if smoke else int(recipe["max_steps"])
    document = {
        "schema": 1,
        "kind": "stage3-ce-training-smoke" if smoke else "stage3-ce-training-arm",
        "run_name": run_name,
        "arm": arm,
        "loss_mode": config["loss_mode"],
        "steps": steps,
        "commit": commit,
        "image_digest": digest,
        "checkout": {"dirty": dirty_checkout, "allow_dirty": allow_dirty},
        "data": dataset_info,
        "initial_adapter": initial_adapter_info,
        "recipe": recipe,
        "training": training,
        "loss_check": loss_check,
        "peak_gpu_memory": loss_check["memory"],
        "step_time": {
            "kind": "progress bar when present; otherwise training subprocess wall seconds divided by steps",
            "progress": loss_check["progress_step_seconds"],
            "wall_per_step_upper_bound": round(float(training["wall_seconds"]) / steps, 4),
        },
        "checkpoints": {"published": published, "missing_or_incomplete": missing},
        "postprocess_error": postprocess_error,
        "persist_dir": str(persist_root),
        "checkpoint_root": str(checkpoint_root),
        "hard_cap_minutes": hard_cap_minutes,
        "billed_seconds": billed,
        "estimated_cost_usd_at_4_29_per_h100_hour": round(billed / 3600 * modal_serve.H100_HOURLY_COST_USD, 4),
    }
    write_json(persist_root / "stage3-arm-summary.json", document)
    modal_serve.billing_record(
        "stage3-ce-smoke" if smoke else "stage3-ce-arm",
        run_name,
        {
            "run_name": run_name,
            "arm": arm,
            "commit": commit,
            "image_digest": digest,
            "checkout": {"dirty": dirty_checkout, "allow_dirty": allow_dirty},
            "billed_seconds": billed,
            "returncode": 2 if training["stopped"] else int(training["returncode"] or 0),
        },
    )
    modal_app.volume.commit()
    if not loss_check["finite"]:
        raise RuntimeError(f"stage-3 training did not log only finite losses; see {training['log']}")
    if postprocess_error is not None:
        raise RuntimeError(f"stage-3 post-processing failed: {postprocess_error}")
    if training["stopped"] is not None:
        raise RuntimeError(f"stage-3 training hit its {hard_cap_minutes}-minute hard cap")
    if training["returncode"] != 0:
        raise RuntimeError(f"stage-3 training exited {training['returncode']}")
    return document


@app.function(
    image=modal_app.image,
    gpu="H100",
    volumes={"/mnt/halo": modal_app.volume},
    timeout=modal_serve.MODAL_TIMEOUT_MARGIN_SECONDS,
)
def stage3_train_arm(
    run_name: str,
    arm: str,
    recipe_path: str,
    data_path: str,
    data_sha256: str,
    expected_content_sha256: str,
    initial_adapter: str,
    hard_cap_minutes: float,
    commit: str,
    digest: str,
    smoke: bool,
    smoke_steps: int,
    expected_adapter_config_sha256: str = "",
    expected_adapter_weight_sha256: str = "",
    allow_dirty: bool = False,
    dirty_checkout: bool = False,
) -> dict[str, Any]:
    return run_stage3_arm(
        run_name,
        arm,
        recipe_path,
        data_path,
        data_sha256,
        expected_content_sha256,
        initial_adapter,
        hard_cap_minutes,
        commit,
        digest,
        smoke=smoke,
        smoke_steps=smoke_steps,
        expected_adapter_config_sha256=expected_adapter_config_sha256,
        expected_adapter_weight_sha256=expected_adapter_weight_sha256,
        allow_dirty=allow_dirty,
        dirty_checkout=dirty_checkout,
    )


@app.local_entrypoint()
def main(
    mode: str = "train",
    run_name: str = "stage3-ce",
    arm: str = "ce",
    recipe: str = DEFAULT_RECIPE,
    data_path: str = "",
    data_sha256: str = "",
    expected_content_sha256: str = "",
    initial_adapter: str = "/mnt/halo/adapters/round10/friday-instruction-tail/checkpoint-1024",
    hard_cap_minutes: float = FULL_HARD_CAP_MINUTES,
    smoke_steps: int = SMOKE_STEPS,
    expected_adapter_config_sha256: str = "",
    expected_adapter_weight_sha256: str = "",
    allow_dirty: bool = False,
) -> None:
    commit = modal_app.repo_commit()
    dirty_checkout = check_launch_checkout(allow_dirty)
    digest = modal_app.image_digest()
    if mode not in {"train", "smoke"}:
        raise ValueError("mode must be train or smoke")
    arm_config(arm)
    if not data_path or not data_sha256 or not expected_content_sha256:
        raise ValueError("--data-path, --data-sha256 and --expected-content-sha256 are required")
    if not expected_adapter_config_sha256 or not expected_adapter_weight_sha256:
        raise ValueError("--expected-adapter-config-sha256 and --expected-adapter-weight-sha256 are required")
    smoke = mode == "smoke"
    cap = SMOKE_HARD_CAP_MINUTES if smoke and hard_cap_minutes == FULL_HARD_CAP_MINUTES else hard_cap_minutes
    call = modal_serve.spawn_capped_function(
        stage3_train_arm,
        "stage-3 training",
        cap,
        run_name,
        arm,
        recipe,
        data_path,
        data_sha256,
        expected_content_sha256,
        initial_adapter,
        cap,
        commit,
        digest,
        smoke,
        smoke_steps,
        expected_adapter_config_sha256=expected_adapter_config_sha256,
        expected_adapter_weight_sha256=expected_adapter_weight_sha256,
        allow_dirty=allow_dirty,
        dirty_checkout=dirty_checkout,
    )
    document = modal_serve.require_detached_receipt(
        modal_serve.wait_for_detached_call(call, f"stage-3 arm {arm}"), call, f"stage-3 arm {arm}"
    )
    print(
        f"stage3 arm rows={document['data']['rows']} checkpoints={len(document['checkpoints']['published'])} "
        f"billed_seconds={document['billed_seconds']}",
        flush=True,
    )
