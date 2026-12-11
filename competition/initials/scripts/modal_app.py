"""Modal launcher for the first-letter SFT jobs."""

import hashlib
import json
import math
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
# Locally this file sits in <repo>/competition/initials/scripts/; inside a Modal container it is /root/<name>.py.
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VOLUME_NAME = "initials-halo-runs"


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


def link_checkpoints(commit: str) -> Path:
    """Point the recipes' checkpoint folder at the run volume, so a crash keeps every saved step."""
    target = Path("/mnt/halo/checkpoints") / commit[:12]
    target.mkdir(parents=True, exist_ok=True)
    link = Path("/tmp/initials-checkpoints")
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(target, target_is_directory=True)
    return target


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
    else:
        raise ValueError("mode must be preflight, train, beam, chain, parent or tail")
    raise SystemExit(rc)
