"""Modal launcher for the first-letter SFT jobs."""

import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

import modal

from competition.initials.evaluation.jsonl import sha256_file, write_json
from competition.initials.scripts.modal_checkpoints import link_checkpoints
from competition.initials.scripts.modal_detached import wait_for_detached_call
from competition.initials.scripts.recipe_pins import data_hash_pin_path

_HERE = Path(__file__).resolve()
# Locally this file sits in <repo>/competition/initials/scripts/; inside a Modal container it is /root/<name>.py.
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VOLUME_NAME = "initials-halo-runs"
SMOKE_STEPS = 5
SMOKE_ROWS = 80
REPRODUCE_COMMAND = ["bash", "submission/reproduce.sh"]
REPRODUCE_DEFAULT_CAP_MINUTES = 300.0
REPRODUCE_MAX_CAP_MINUTES = 300.0
REPRODUCE_TIMEOUT_MARGIN_MINUTES = 10.0
H100_HOURLY_COST_USD = 4.29
NON_TRAINING_LIMIT_SECONDS = 30 * 60


def require_clean_worktree() -> None:
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True)
    if status.strip():
        raise ValueError(
            "klrescue must run from a clean committed checkout; commit the frozen recipe and data hash first"
        )


def repo_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()


def repo_is_dirty() -> bool:
    return bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())


def image_digest(image_tag: str = IMAGE_TAG) -> str:
    try:
        repo = "whitecircle/halo"
        tag = image_tag.rsplit(":", 1)[1]
        with urllib.request.urlopen(f"https://public.ecr.aws/token?scope=repository:{repo}:pull") as response:
            token = json.load(response)["token"]
        request = urllib.request.Request(
            f"https://public.ecr.aws/v2/{repo}/manifests/{tag}",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.docker.distribution.manifest.v2+json",
            },
        )
        with urllib.request.urlopen(request) as response:
            return "sha256:" + hashlib.sha256(response.read()).hexdigest()
    except Exception as error:
        return f"unresolved:{type(error).__name__}"


app = modal.App("initials-training")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
ENV = {
    "PYTHONPATH": "/workspace",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "INITIALS_DATA_CACHE": "/mnt/halo/data-cache",
}
IGNORE = [
    ".git",
    ".venv",
    "__pycache__",
    "*.pyc",
    "checkpoints",
    "results",
    "*.log",
    "competition/initials/data/processed",
]


def halo_image(tag: str) -> modal.Image:
    return (
        modal.Image.from_registry(tag)
        .entrypoint([])
        .env(ENV)
        .add_local_dir(str(REPO_ROOT), "/workspace", ignore=IGNORE)
    )


image = halo_image(IMAGE_TAG)


def print_identity(commit: str, digest: str) -> None:
    import torch  # noqa: PLC0415 - runs inside the training image

    import halo  # noqa: PLC0415 - the checkout mounted in the training image

    print(f"commit={commit}", flush=True)
    print(f"halo_import={halo.__file__}", flush=True)
    print(f"image_digest={digest}", flush=True)
    print(f"cuda_available={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_name(0)}", flush=True)
    if not halo.__file__.startswith("/workspace/"):
        raise RuntimeError(f"Halo imported outside the mounted checkout: {halo.__file__}")


def run_checked(command: list[str], workdir: str = "/workspace") -> int:
    print("command=" + " ".join(command), flush=True)
    return subprocess.run(command, cwd=workdir).returncode


def train_command(recipe: str, cooldown_recipe: str | None = None) -> list[str]:
    command = ["bash", "competition/initials/scripts/train.sh", recipe]
    if cooldown_recipe:
        command.append(cooldown_recipe)
    return command


def beam_command(
    panel: str,
    output_dir: str,
    adapter: str,
    beam_widths: str,
    rows: int,
    selection: str,
    base_prior: float,
    system: str,
) -> list[str]:
    command = [
        "python",
        "competition/initials/scripts/beam_eval.py",
        "--panel",
        panel,
        "--output-dir",
        output_dir,
        "--beam-widths",
        beam_widths,
        "--selection",
        selection,
        "--base-prior",
        str(base_prior),
    ]
    if adapter:
        command += ["--adapter", adapter]
    if rows:
        command += ["--rows", str(rows)]
    if system:
        command += ["--system", system]
    return command


def run_volume_path(path: str) -> str:
    """Resolve a relative run-volume path inside the training container."""
    if path.startswith("/tmp/initials-checkpoints"):
        raise ValueError(
            "initial_adapter must be a stable volume path: use checkpoints/... or /mnt/halo/checkpoints/..."
        )
    if Path(path).is_absolute():
        return path
    return str(Path("/mnt/halo") / path)


def klrescue_command(
    recipe: str,
    initial_adapter: str,
    expected_adapter_hash: str | None = None,
    *,
    smoke: bool = False,
) -> list[str]:
    command = [
        "python",
        "competition/initials/scripts/train_stage2_distill.py",
        recipe,
        "--initial-adapter",
        initial_adapter,
    ]
    if expected_adapter_hash:
        command.extend(["--expected-adapter-hash", expected_adapter_hash])
    if smoke:
        command.append("--smoke")
    return command


def set_top_level_yaml_values(
    lines: list[str], values: dict[str, object], *, required: tuple[str, ...] = ()
) -> list[str]:
    lines = list(lines)
    for key, value in values.items():
        rendered = ("true" if value else "false") if isinstance(value, bool) else str(value)
        matches = [index for index, line in enumerate(lines) if re.match(rf"^{re.escape(key)}\s*:", line)]
        if len(matches) > 1:
            raise ValueError(f"recipe has more than one top-level {key} line")
        if matches:
            lines[matches[0]] = f"{key}: {rendered}"
        elif key in required:
            raise ValueError(f"recipe has no top-level {key} line")
        else:
            lines.append(f"{key}: {rendered}")
    return lines


def materialize_klrescue_recipe(recipe: str, suffix: str, target: str, *, gradient_checkpointing: bool = False) -> str:
    """Copy the rescue recipe with a unique output directory, so a failed attempt cannot block its retry."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", suffix):
        raise ValueError(f"unsafe klrescue output suffix: {suffix!r}")
    lines = Path(recipe).read_text(encoding="utf-8").splitlines()
    output_rows = [index for index, line in enumerate(lines) if line.startswith("output_dir:")]
    if len(output_rows) != 1:
        raise ValueError(f"{recipe} must contain exactly one top-level output_dir line")
    row = output_rows[0]
    output_dir = lines[row].split(":", 1)[1].strip()
    if not output_dir:
        raise ValueError(f"{recipe} has an empty output_dir")
    lines[row] = f"output_dir: {output_dir.rstrip('/')}-{suffix}"
    if gradient_checkpointing:
        lines = set_top_level_yaml_values(lines, {"gradient_checkpointing": True})
    path = Path(target)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    source_pin = data_hash_pin_path(Path(recipe))
    if source_pin.is_file():
        data_hash_pin_path(path).write_text(source_pin.read_text(encoding="utf-8"), encoding="utf-8")
    return str(path)


def materialize_klrescue_smoke_recipe(
    recipe: str, suffix: str, target: str, *, gradient_checkpointing: bool = False
) -> str:
    """Materialize the five-step rescue smoke; at batch 8 by accumulation 2 it consumes the block's first 80 rows."""
    materialized = materialize_klrescue_recipe(
        recipe, f"smoke-{suffix}", target, gradient_checkpointing=gradient_checkpointing
    )
    path = Path(materialized)
    lines = set_top_level_yaml_values(
        path.read_text(encoding="utf-8").splitlines(),
        {"max_steps": SMOKE_STEPS, "save_steps": SMOKE_STEPS},
        required=("max_steps", "save_steps"),
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return materialized


def training_billing_record(
    recipe: str, cooldown_recipe: str | None, commit: str, digest: str, billed: int, returncode: int
) -> dict[str, object]:
    return {
        "recipe": recipe,
        "cooldown_recipe": cooldown_recipe,
        "commit": commit,
        "image_digest": digest,
        "billed_seconds": billed,
        "returncode": returncode,
    }


def train_chain_command(
    mode: str,
    output_dir: str,
    recipe: str = "",
    tail_recipe: str = "",
    cooldown_recipe: str = "",
    initial_adapter: str = "",
    expected_parent_weight_sha256: str = "",
    smoke_steps: int = 0,
    skip_restore_check: bool = False,
    commit: str = "",
) -> list[str]:
    command = [
        "bash",
        "competition/initials/scripts/train_chain.sh",
        "--mode",
        mode,
        "--output-dir",
        output_dir,
    ]
    if recipe:
        command += ["--parent-recipe", recipe]
    if tail_recipe:
        command += ["--tail-recipe", tail_recipe]
    if cooldown_recipe:
        command += ["--parent-had-cooldown", "--parent-cooldown-recipe", cooldown_recipe]
    if initial_adapter:
        command += ["--initial-adapter", initial_adapter]
    if expected_parent_weight_sha256:
        command += ["--expected-parent-weight-sha256", expected_parent_weight_sha256]
    if smoke_steps:
        command += ["--smoke-steps", str(smoke_steps)]
    if skip_restore_check:
        command.append("--skip-restore-check")
    if commit:
        command += ["--expected-commit", commit]
    return command


def chain_billing_record(
    mode: str,
    output_dir: str,
    recipe: str,
    tail_recipe: str,
    commit: str,
    digest: str,
    billed: int,
    returncode: int,
) -> dict[str, object]:
    return {
        "mode": mode,
        "output_dir": output_dir,
        "recipe": recipe,
        "tail_recipe": tail_recipe,
        "commit": commit,
        "image_digest": digest,
        "billed_seconds": billed,
        "returncode": returncode,
    }


def validate_reproduce_data_revision(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("--data-revision must be a 40-character lowercase immutable public dataset commit")
    return value


def validate_reproduce_run_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value):
        raise ValueError("--run-name must start alphanumeric and contain only letters, numbers, dots, underscores or dashes")
    return value


def validate_reproduce_cap_minutes(value: float) -> float:
    cap = float(value)
    if not math.isfinite(cap) or cap <= 0 or cap > REPRODUCE_MAX_CAP_MINUTES:
        raise ValueError(
            f"--cap-minutes must be positive and at most {REPRODUCE_MAX_CAP_MINUTES:g} minutes"
        )
    return cap


def reproduce_volume_root(run_name: str) -> Path:
    return Path("/mnt/halo/reproduce") / validate_reproduce_run_name(run_name)


def create_reproduce_root(path: Path) -> Path:
    if path.exists():
        raise FileExistsError(f"reproduce root already exists; choose a new run name: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir()
    return path


def reproduce_command() -> list[str]:
    return list(REPRODUCE_COMMAND)


def reproduce_environment(data_revision: str, root: Path, commit: str = "") -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"} and not key.startswith("INITIALS_")
    }
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    env["HF_HOME"] = str(root / "hf")
    env["HF_DATASETS_CACHE"] = str(root / "hf" / "datasets")
    env["INITIALS_DATA_REVISION"] = validate_reproduce_data_revision(data_revision)
    env["INITIALS_REPRODUCE_ROOT"] = str(root)
    if commit:
        env["INITIALS_EXPECTED_COMMIT"] = commit
    return env


def create_reproduce_runtime_dirs(root: Path) -> None:
    (Path("/mnt/halo") / "tmp").mkdir(parents=True, exist_ok=True)
    (root / "hf" / "datasets").mkdir(parents=True, exist_ok=True)


def write_stdout_bytes(payload: bytes) -> None:
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is None:
        sys.stdout.write(payload.decode(errors="replace"))
        sys.stdout.flush()
    else:
        buffer.write(payload)
        buffer.flush()


def mirror_process_output(process: subprocess.Popen, log, lock: threading.Lock) -> None:
    if process.stdout is None:
        return
    for chunk in iter(lambda: process.stdout.read(4096), b""):
        with lock:
            log.write(chunk)
            log.flush()
            write_stdout_bytes(chunk)


def terminate_reproduce_process_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10.0)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    process.wait(timeout=5.0)


def write_tee_line(log, lock: threading.Lock, line: str) -> None:
    payload = (line + "\n").encode("utf-8")
    with lock:
        log.write(payload)
        log.flush()
        write_stdout_bytes(payload)


def run_reproduce_with_tee(
    command: list[str],
    log_path: Path,
    env: dict[str, str],
    cap_seconds: float,
    prologue: list[str],
    cwd: str = "/workspace",
) -> dict[str, object]:
    start = time.monotonic()
    lock = threading.Lock()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log:
        for line in prologue:
            write_tee_line(log, lock, line)
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        mirror = threading.Thread(target=mirror_process_output, args=(process, log, lock), daemon=True)
        mirror.start()
        cap_exceeded = False
        while True:
            try:
                returncode = process.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() - start < cap_seconds:
                    continue
                cap_exceeded = True
                write_tee_line(log, lock, f"reproduce_cap_exceeded_seconds={cap_seconds:.3f}")
                terminate_reproduce_process_group(process)
                returncode = process.wait()
                break
        mirror.join(timeout=10.0)
    seconds = time.monotonic() - start
    if cap_exceeded:
        returncode = 124
    return {"returncode": returncode, "seconds": seconds, "cap_exceeded": cap_exceeded, "log_path": str(log_path)}


def final_artifact_values(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator and re.fullmatch(r"[A-Z0-9_]+", key.strip()):
            values[key.strip()] = value.strip()
    return values


def read_json_object(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def reproduce_phase_seconds(chain_receipt: dict[str, object], script_seconds: float) -> dict[str, float | None]:
    stages = chain_receipt.get("stages") if isinstance(chain_receipt.get("stages"), dict) else {}

    def stage_seconds(name: str) -> float | None:
        stage = stages.get(name) if isinstance(stages, dict) else None
        value = stage.get("seconds") if isinstance(stage, dict) else None
        return float(value) if isinstance(value, int | float) else None

    parent = stage_seconds("parent_training")
    tail = stage_seconds("tail_training")
    preparation = None
    if parent is not None and tail is not None:
        preparation = max(0.0, script_seconds - parent - tail)
    return {"data_preparation": preparation, "parent_training": parent, "tail_training": tail}


def reproduce_phase_records(chain_receipt: dict[str, object], script_seconds: float) -> dict[str, dict[str, object]]:
    records = {}
    for name, seconds in reproduce_phase_seconds(chain_receipt, script_seconds).items():
        record: dict[str, object] = {"seconds": None, "billed_seconds": None}
        if seconds is not None:
            record["seconds"] = round(seconds, 3)
            record["billed_seconds"] = math.ceil(seconds)
            if name == "data_preparation":
                record["within_non_training_limit"] = seconds <= NON_TRAINING_LIMIT_SECONDS
        if name == "data_preparation":
            record["non_training_limit_seconds"] = NON_TRAINING_LIMIT_SECONDS
        records[name] = record
    return records


def reproduced_adapter_fields(final_dir: Path) -> dict[str, object]:
    config_path = final_dir / "adapter_config.json"
    weight_path = final_dir / "adapter_model.safetensors"
    state_path = final_dir / "trainer_state.json"
    state = read_json_object(state_path)
    state_summary: dict[str, object] = {
        "path": str(state_path),
        "sha256": sha256_file(state_path) if state_path.is_file() else None,
        "global_step": state.get("global_step"),
        "max_steps": state.get("max_steps"),
    }
    return {
        "path": str(final_dir),
        "weight_sha256": sha256_file(weight_path) if weight_path.is_file() else None,
        "config_sha256": sha256_file(config_path) if config_path.is_file() else None,
        "trainer_state": state_summary,
        "step": state.get("global_step"),
    }


def json_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def chain_checkpoint_step_summary(stage: object) -> dict[str, object]:
    summary: dict[str, object] = {"checkpoint": None, "global_step": None, "max_steps": None}
    if not isinstance(stage, dict):
        return summary
    checkpoint = stage.get("checkpoint")
    if isinstance(checkpoint, str):
        summary["checkpoint"] = checkpoint
    for key in ("global_step", "max_steps"):
        value = json_int(stage.get(key))
        if summary[key] is None:
            summary[key] = value
    step_count = json_int(stage.get("step_count"))
    if summary["global_step"] is None:
        summary["global_step"] = step_count
    if isinstance(checkpoint, str) and (summary["global_step"] is None or summary["max_steps"] is None):
        state = read_json_object(Path(checkpoint) / "trainer_state.json")
        for key in ("global_step", "max_steps"):
            if summary[key] is None:
                summary[key] = json_int(state.get(key))
    return summary


def chain_training_step_summaries(chain_receipt: dict[str, object]) -> dict[str, dict[str, object]]:
    stages = chain_receipt.get("stages") if isinstance(chain_receipt.get("stages"), dict) else {}
    parent_stage = stages.get("parent_training") if isinstance(stages, dict) else None
    parent_checkpoint_stage = None
    if isinstance(parent_stage, dict):
        if isinstance(parent_stage.get("cooldown"), dict):
            parent_checkpoint_stage = parent_stage["cooldown"]
        else:
            parent_checkpoint_stage = parent_stage.get("main")
    tail_stage = stages.get("tail_training") if isinstance(stages, dict) else None
    return {
        "parent": chain_checkpoint_step_summary(parent_checkpoint_stage),
        "tail": chain_checkpoint_step_summary(tail_stage),
    }


def reproduce_receipt_document(
    root: Path,
    run_name: str,
    commit: str,
    digest: str,
    data_revision: str,
    cap_minutes: float,
    script: dict[str, object],
    chain_receipt: dict[str, object],
    artifact_values: dict[str, str],
    modal_billed_seconds: int,
) -> dict[str, object]:
    reproduced = reproduced_adapter_fields(root / "shipped-checkpoint-1024")
    script_seconds = float(script.get("seconds") or 0.0)
    original = {
        "artifact_id": artifact_values.get("ARTIFACT_ID"),
        "checkpoint": artifact_values.get("ARTIFACT_CHECKPOINT"),
        "weight_sha256": artifact_values.get("ARTIFACT_WEIGHT_SHA256"),
        "config_sha256": artifact_values.get("ARTIFACT_CONFIG_SHA256"),
        "trainer_state_sha256": artifact_values.get("ARTIFACT_TRAINER_STATE_SHA256"),
    }
    cap_seconds = cap_minutes * 60.0
    trainer_state = reproduced["trainer_state"]
    return {
        "schema": 1,
        "kind": "initials-reproduce",
        "run_name": run_name,
        "commit": commit,
        "image_digest": digest,
        "data_revision": data_revision,
        "reproduce_root": str(root),
        "command": reproduce_command(),
        "environment": {
            "HF_DATASETS_CACHE": str(root / "hf" / "datasets"),
            "HF_HOME": str(root / "hf"),
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "INITIALS_DATA_REVISION": data_revision,
            "INITIALS_REPRODUCE_ROOT": str(root),
        },
        "script": script,
        "chain_receipt": str(root / "chain" / "receipt.json"),
        "phases": reproduce_phase_records(chain_receipt, script_seconds),
        "chain_training_steps": chain_training_step_summaries(chain_receipt),
        "reproduced": reproduced,
        "reproduced_weight_sha256": reproduced["weight_sha256"],
        "reproduced_config_sha256": reproduced["config_sha256"],
        "trainer_state": trainer_state,
        "step": reproduced["step"],
        "original": original,
        "verification": {
            "config_sha256_matches_original": reproduced["config_sha256"] == original["config_sha256"],
            "step_is_1024": reproduced["step"] == 1024 and trainer_state.get("max_steps") == 1024,
            "weight_sha256_matches_original": reproduced["weight_sha256"] == original["weight_sha256"],
            "weight_equality": "reported_only",
            "config_and_step_equality": "enforced_by_reproduce_script",
        },
        "cap_minutes": cap_minutes,
        "cap_seconds": cap_seconds,
        "h100_hourly_cost_usd": H100_HOURLY_COST_USD,
        "cap_cost_usd": round(H100_HOURLY_COST_USD * cap_seconds / 3600.0, 4),
        "modal_billed_seconds": modal_billed_seconds,
    }


def write_reproduce_billing(record: dict[str, object], run_name: str) -> Path:
    billing_dir = Path("/mnt/halo/billing")
    billing_dir.mkdir(parents=True, exist_ok=True)
    path = billing_dir / f"reproduce-{run_name}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    write_json(path, record)
    return path


def rebuild_data() -> None:
    rc = run_checked(
        [
            "python",
            "-m",
            "competition.initials.data.build",
            "--cache",
            "/mnt/halo/data-cache",
            "--output",
            "/tmp/initials-data/processed",
        ]
    )
    if rc:
        raise RuntimeError(f"data rebuild exited {rc}")


def ensure_beam_processed_data() -> Path:
    processed = Path("/mnt/halo/data-cache/processed")
    if (processed / "manifest.json").is_file():
        return processed
    rc = run_checked(
        [
            "python",
            "-m",
            "competition.initials.data.build",
            "--cache",
            "/mnt/halo/data-cache",
            "--output",
            str(processed),
        ]
    )
    if rc:
        raise RuntimeError(f"data build for beam panels exited {rc}")
    return processed


def beam_panel_path(panel: str) -> str:
    if Path(panel).is_file():
        return panel
    processed = ensure_beam_processed_data()
    aliases = {"dev": "dev.jsonl", "tm1": "taskmaster1-test.jsonl", "taskmaster1-test": "taskmaster1-test.jsonl"}
    if panel in aliases:
        path = processed / aliases[panel]
        if not path.is_file():
            raise FileNotFoundError(f"beam panel was not produced by the data build: {path}")
        return str(path)
    if panel in {"tm1-cai", "turk-corrected"}:
        from competition.initials.evaluation.jsonl import write_jsonl  # noqa: PLC0415
        from competition.initials.evaluation.panels import (  # noqa: PLC0415
            corrected_turk_test_text,
            tm1_cai_rows_from_files,
            training_texts_from_files,
            turk_corrected_rows,
        )

        training_files = [
            path for path in (processed / "train.jsonl", processed / "general-sd.jsonl") if path.is_file()
        ]
        training_texts = training_texts_from_files(training_files) if training_files else set()
        output = Path("/mnt/halo/data-cache/beam-panels") / f"{panel}.jsonl"
        if output.is_file():
            return str(output)
        if panel == "tm1-cai":
            rows = tm1_cai_rows_from_files(
                Path("/mnt/halo/data-cache/raw/taskmaster1/self-dialogs.json"),
                Path("/mnt/halo/data-cache/raw/taskmaster1/test.csv"),
                training_texts,
            )
        else:
            rows = turk_corrected_rows(
                corrected_turk_test_text(Path("/mnt/halo/data-cache/raw/vertanen-aac/turk.zip")),
                training_texts=training_texts,
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(output, rows)
        return str(output)
    raise ValueError("panel must be an existing file, dev, tm1, taskmaster1-test, tm1-cai or turk-corrected")


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=24 * 3600)
def train(recipe: str, commit: str, digest: str, cooldown_recipe: str | None = None) -> int:
    start = time.time()
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "billing"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    print_identity(commit, digest)
    checkpoints = link_checkpoints(commit)
    print(f"checkpoints={checkpoints}", flush=True)
    cooldown_recipe = cooldown_recipe or None
    rc = run_checked(train_command(recipe, cooldown_recipe))
    elapsed = time.time() - start
    billed = math.ceil(elapsed)
    print(f"modal_billed_seconds={billed}", flush=True)
    record = training_billing_record(recipe, cooldown_recipe, commit, digest, billed, rc)
    name = f"train-{Path(recipe).stem}-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + ".json"
    Path("/mnt/halo/billing", name).write_text(json.dumps(record, sort_keys=True) + "\n")
    volume.commit()
    return rc


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=24 * 3600)
def chain(
    mode: str,
    output_dir: str,
    recipe: str,
    tail_recipe: str,
    cooldown_recipe: str,
    initial_adapter: str,
    expected_parent_weight_sha256: str,
    smoke_steps: int,
    skip_restore_check: bool,
    commit: str,
    digest: str,
) -> int:
    start = time.time()
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "billing", "chain"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    print_identity(commit, digest)
    checkpoints = link_checkpoints(commit)
    print(f"checkpoints={checkpoints}", flush=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    output = output_dir or str(Path("/mnt/halo/chain") / f"{mode}-{stamp}-{commit[:8]}-{time.time_ns()}")
    command = train_chain_command(
        mode,
        output,
        recipe=recipe,
        tail_recipe=tail_recipe,
        cooldown_recipe=cooldown_recipe,
        initial_adapter=initial_adapter,
        expected_parent_weight_sha256=expected_parent_weight_sha256,
        smoke_steps=smoke_steps,
        skip_restore_check=skip_restore_check,
        commit=commit,
    )
    rc = run_checked(command)
    elapsed = time.time() - start
    billed = math.ceil(elapsed)
    print(f"modal_billed_seconds={billed}", flush=True)
    record = chain_billing_record(mode, output, recipe, tail_recipe, commit, digest, billed, rc)
    name = f"chain-{mode}-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + ".json"
    Path("/mnt/halo/billing", name).write_text(json.dumps(record, sort_keys=True) + "\n")
    volume.commit()
    return rc


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    timeout=int((REPRODUCE_MAX_CAP_MINUTES + REPRODUCE_TIMEOUT_MARGIN_MINUTES) * 60),
)
def reproduce(run_name: str, data_revision: str, commit: str, digest: str, cap_minutes: float) -> int:
    start = time.time()
    cap_minutes = validate_reproduce_cap_minutes(cap_minutes)
    data_revision = validate_reproduce_data_revision(data_revision)
    run_name = validate_reproduce_run_name(run_name)
    root = create_reproduce_root(reproduce_volume_root(run_name))
    create_reproduce_runtime_dirs(root)
    os.chdir("/workspace")
    print_identity(commit, digest)
    log_path = root / "reproduce.log"
    command = reproduce_command()
    env = reproduce_environment(data_revision, root, commit)
    prologue = [
        f"reproduce_checkout_commit={commit}",
        "reproduce_checkout_clean_at_launch=true",
        f"reproduce_data_revision={data_revision}",
        f"reproduce_root={root}",
        "command=" + " ".join(command),
        f"reproduce_cap_minutes={cap_minutes}",
    ]
    failure = None
    script: dict[str, object] = {"returncode": 1, "seconds": 0.0, "cap_exceeded": False, "log_path": str(log_path)}
    try:
        script = run_reproduce_with_tee(command, log_path, env, cap_minutes * 60.0, prologue)
    except Exception as error:  # noqa: BLE001 - the volume receipt must exist even when the wrapper itself fails
        failure = repr(error)
        traceback.print_exc()
    modal_billed = math.ceil(time.time() - start)
    chain_receipt = read_json_object(root / "chain" / "receipt.json")
    artifact = final_artifact_values(Path("submission/final-artifact.conf"))
    receipt = reproduce_receipt_document(
        root,
        run_name,
        commit,
        digest,
        data_revision,
        cap_minutes,
        script,
        chain_receipt,
        artifact,
        modal_billed,
    )
    if failure is not None:
        receipt["failure"] = failure
    receipt_path = root / "reproduce-receipt.json"
    write_json(receipt_path, receipt)
    billing = {
        "run_name": run_name,
        "commit": commit,
        "image_digest": digest,
        "data_revision": data_revision,
        "reproduce_root": str(root),
        "receipt": str(receipt_path),
        "log": str(log_path),
        "billed_seconds": modal_billed,
        "returncode": 1 if failure is not None else script["returncode"],
        "phases": receipt["phases"],
        "cap_minutes": cap_minutes,
        "cap_cost_usd": receipt["cap_cost_usd"],
    }
    billing_path = write_reproduce_billing(billing, run_name)
    print(f"reproduce_receipt={receipt_path}", flush=True)
    print(f"reproduce_log={log_path}", flush=True)
    print(f"modal_billed_seconds={modal_billed}", flush=True)
    print(f"reproduce_billing={billing_path}", flush=True)
    volume.commit()
    if failure is not None:
        raise RuntimeError(f"reproduce wrapper failed after writing {receipt_path}: {failure}")
    return int(script["returncode"])


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=55 * 60)
def klrescue(
    recipe: str,
    initial_adapter: str,
    commit: str,
    digest: str,
    expected_adapter_hash: str = "",
    gradient_checkpointing: bool = False,
) -> int:
    start = time.time()
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "billing"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    print_identity(commit, digest)
    checkpoints = link_checkpoints(commit)
    print(f"checkpoints={checkpoints}", flush=True)
    adapter = run_volume_path(initial_adapter)
    if not Path(adapter).is_dir():
        raise FileNotFoundError(f"initial adapter is not in the run volume: {adapter}")
    print(f"initial_adapter={adapter}", flush=True)
    suffix = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    materialized = materialize_klrescue_recipe(
        recipe, suffix, f"/tmp/initials-klrescue-{suffix}.yaml", gradient_checkpointing=gradient_checkpointing
    )
    print(f"materialized_recipe={materialized}", flush=True)
    rc = run_checked(klrescue_command(materialized, adapter, expected_adapter_hash or None))
    elapsed = time.time() - start
    billed = math.ceil(elapsed)
    print(f"modal_billed_seconds={billed}", flush=True)
    record = training_billing_record(recipe, None, commit, digest, billed, rc)
    record["materialized_recipe"] = materialized
    record["initial_adapter"] = adapter
    record["gradient_checkpointing"] = gradient_checkpointing
    name = f"klrescue-{Path(recipe).stem}-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + ".json"
    Path("/mnt/halo/billing", name).write_text(json.dumps(record, sort_keys=True) + "\n")
    volume.commit()
    return rc


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=30 * 60)
def klrescue_smoke(
    recipe: str,
    initial_adapter: str,
    commit: str,
    digest: str,
    expected_adapter_hash: str = "",
    gradient_checkpointing: bool = False,
) -> int:
    start = time.time()
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "billing"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    print_identity(commit, digest)
    checkpoints = link_checkpoints(commit)
    print(f"checkpoints={checkpoints}", flush=True)
    adapter = run_volume_path(initial_adapter)
    if not Path(adapter).is_dir():
        raise FileNotFoundError(f"initial adapter is not in the run volume: {adapter}")
    print(f"initial_adapter={adapter}", flush=True)
    suffix = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    materialized = materialize_klrescue_smoke_recipe(
        recipe, suffix, f"/tmp/initials-klrescue-smoke-{suffix}.yaml", gradient_checkpointing=gradient_checkpointing
    )
    print(f"materialized_recipe={materialized}", flush=True)
    print(f"klrescue_smoke_rows={SMOKE_ROWS}", flush=True)
    rc = run_checked(klrescue_command(materialized, adapter, expected_adapter_hash or None, smoke=True))
    elapsed = time.time() - start
    billed = math.ceil(elapsed)
    print(f"modal_billed_seconds={billed}", flush=True)
    record = training_billing_record(recipe, None, commit, digest, billed, rc)
    record["materialized_recipe"] = materialized
    record["initial_adapter"] = adapter
    record["mode"] = "klrescue-smoke"
    record["smoke_rows"] = SMOKE_ROWS
    record["gradient_checkpointing"] = gradient_checkpointing
    name = f"klrescue-smoke-{Path(recipe).stem}-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + ".json"
    Path("/mnt/halo/billing", name).write_text(json.dumps(record, sort_keys=True) + "\n")
    volume.commit()
    return rc


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=90 * 60)
def preflight(recipe: str, data: str, commit: str, digest: str) -> int:
    start = time.time()
    for subdir in ("hf", "hf/datasets", "tmp", "preflight", "billing"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    print_identity(commit, digest)
    rebuild_data()
    if not Path(data).is_file():
        raise FileNotFoundError(f"processed data file is missing after rebuild: {data}")
    rc = run_checked(
        [
            "python",
            "competition/initials/scripts/preflight_gpu.py",
            "--recipe",
            recipe,
            "--data",
            data,
            "--work-dir",
            "/mnt/halo/preflight",
            "--image-digest",
            digest,
            "--stage",
            "train",
        ]
    )
    elapsed = time.time() - start
    billed = math.ceil(elapsed)
    print(f"modal_billed_seconds={billed}", flush=True)
    record = {"recipe": recipe, "commit": commit, "image_digest": digest, "billed_seconds": billed, "returncode": rc}
    name = time.strftime("preflight-%Y%m%dT%H%M%SZ", time.gmtime()) + ".json"
    Path("/mnt/halo/billing", name).write_text(json.dumps(record, sort_keys=True) + "\n")
    volume.commit()
    return rc


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=12 * 3600)
def beam(
    panel: str,
    output_dir: str,
    adapter: str,
    commit: str,
    digest: str,
    beam_widths: str = "16,32,64",
    rows: int = 0,
    selection: str = "all",
    base_prior: float = 0.0,
    system: str = "",
) -> int:
    start = time.time()
    for subdir in ("hf", "hf/datasets", "tmp", "billing"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    print_identity(commit, digest)
    panel_path = beam_panel_path(panel)
    print(f"panel_path={panel_path}", flush=True)
    rc = run_checked(beam_command(panel_path, output_dir, adapter, beam_widths, rows, selection, base_prior, system))
    elapsed = time.time() - start
    billed = math.ceil(elapsed)
    print(f"modal_billed_seconds={billed}", flush=True)
    record = {
        "panel": panel,
        "output_dir": output_dir,
        "adapter": adapter,
        "beam_widths": beam_widths,
        "rows": rows,
        "selection": selection,
        "base_prior": base_prior,
        "commit": commit,
        "image_digest": digest,
        "billed_seconds": billed,
        "returncode": rc,
    }
    name = time.strftime("beam-%Y%m%dT%H%M%SZ", time.gmtime()) + ".json"
    Path("/mnt/halo/billing", name).write_text(json.dumps(record, sort_keys=True) + "\n")
    volume.commit()
    return rc


@app.local_entrypoint()
def main(
    recipe: str = "competition/initials/recipes/pilot.yaml",
    data: str = "/tmp/initials-data/processed/pilot-5k.jsonl",
    mode: str = "preflight",
    cooldown_recipe: str = "",
    panel: str = "",
    output_dir: str = "",
    adapter: str = "",
    beam_widths: str = "16,32,64",
    rows: int = 0,
    selection: str = "all",
    base_prior: float = 0.0,
    system: str = "",
    tail_recipe: str = "",
    initial_adapter: str = "",
    expected_parent_weight_sha256: str = "",
    smoke_steps: int = 0,
    skip_restore_check: bool = False,
    expected_adapter_hash: str = "",
    gradient_checkpointing: bool = False,
    run_name: str = "",
    data_revision: str = "",
    cap_minutes: float = REPRODUCE_DEFAULT_CAP_MINUTES,
) -> None:
    commit = repo_commit()
    if mode in {"chain", "parent", "tail"} and repo_is_dirty():
        raise ValueError("chain, parent and tail modes need a clean committed checkout")
    digest = image_digest()
    if mode == "preflight":
        rc = preflight.remote(recipe, data, commit, digest)
    elif mode == "train":
        rc = train.remote(recipe, commit, digest, cooldown_recipe or None)
    elif mode == "beam":
        if not panel:
            raise ValueError("beam mode requires --panel")
        rc = beam.remote(
            panel,
            output_dir or "/mnt/halo/beam-results",
            adapter,
            commit,
            digest,
            beam_widths,
            rows,
            selection,
            base_prior,
            system,
        )
    elif mode in {"chain", "parent", "tail"}:
        rc = chain.remote(
            mode,
            output_dir,
            recipe,
            tail_recipe,
            cooldown_recipe,
            initial_adapter,
            expected_parent_weight_sha256,
            smoke_steps,
            skip_restore_check,
            commit,
            digest,
        )
    elif mode == "reproduce":
        validate_reproduce_run_name(run_name)
        validate_reproduce_data_revision(data_revision)
        cap_minutes = validate_reproduce_cap_minutes(cap_minutes)
        require_clean_worktree()
        call = reproduce.spawn(run_name, data_revision, commit, digest, cap_minutes)
        result = wait_for_detached_call(call, "reproduce")
        if result is None:
            print(
                "reproduce result not collected locally; the detached job keeps running; check its status before any retry",
                file=sys.stderr,
                flush=True,
            )
            rc = 1
        else:
            rc = int(result)
    elif mode in {"klrescue", "klrescue-smoke"}:
        if not initial_adapter:
            raise ValueError(f"{mode} needs --initial-adapter, a path in the run volume")
        if expected_adapter_hash and not re.fullmatch(r"[0-9a-f]{64}", expected_adapter_hash):
            raise ValueError("--expected-adapter-hash must be a lowercase sha256 hex digest")
        require_clean_worktree()
        if mode == "klrescue":
            rc = klrescue.remote(
                recipe, initial_adapter, commit, digest, expected_adapter_hash, gradient_checkpointing
            )
        else:
            rc = klrescue_smoke.remote(
                recipe, initial_adapter, commit, digest, expected_adapter_hash, gradient_checkpointing
            )
    else:
        raise ValueError("mode must be preflight, train, beam, chain, parent, tail, reproduce, klrescue or klrescue-smoke")
    raise SystemExit(rc)
