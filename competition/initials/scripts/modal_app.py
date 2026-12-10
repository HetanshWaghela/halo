"""Modal launcher for the first-letter SFT jobs."""

import hashlib
import json
import math
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

from competition.initials.scripts.recipe_pins import data_hash_pin_path

_HERE = Path(__file__).resolve()
# Locally this file sits in <repo>/competition/initials/scripts/; inside a Modal container it is /root/<name>.py.
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VOLUME_NAME = "initials-halo-runs"


def require_clean_worktree() -> None:
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True)
    if status.strip():
        raise ValueError(
            "klrescue must run from a clean committed checkout; commit the frozen recipe and data hash first"
        )


def repo_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()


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


def run_volume_path(path: str) -> str:
    """Resolve a relative run-volume path inside the training container."""
    if path.startswith("/tmp/initials-checkpoints"):
        raise ValueError(
            "initial_adapter must be a stable volume path: use checkpoints/... or /mnt/halo/checkpoints/..."
        )
    if Path(path).is_absolute():
        return path
    return str(Path("/mnt/halo") / path)


def klrescue_command(recipe: str, initial_adapter: str) -> list[str]:
    return [
        "python",
        "competition/initials/scripts/train_stage2_distill.py",
        recipe,
        "--initial-adapter",
        initial_adapter,
    ]


def materialize_klrescue_recipe(recipe: str, suffix: str, target: str) -> str:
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
    path = Path(target)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    source_pin = data_hash_pin_path(Path(recipe))
    if source_pin.is_file():
        data_hash_pin_path(path).write_text(source_pin.read_text(encoding="utf-8"), encoding="utf-8")
    return str(path)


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


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def klrescue(recipe: str, initial_adapter: str, commit: str, digest: str) -> int:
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
    materialized = materialize_klrescue_recipe(recipe, suffix, f"/tmp/initials-klrescue-{suffix}.yaml")
    print(f"materialized_recipe={materialized}", flush=True)
    rc = run_checked(klrescue_command(materialized, adapter))
    elapsed = time.time() - start
    billed = math.ceil(elapsed)
    print(f"modal_billed_seconds={billed}", flush=True)
    record = training_billing_record(recipe, None, commit, digest, billed, rc)
    record["materialized_recipe"] = materialized
    record["initial_adapter"] = adapter
    name = f"klrescue-{Path(recipe).stem}-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + ".json"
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


@app.local_entrypoint()
def main(
    recipe: str = "competition/initials/recipes/pilot.yaml",
    data: str = "/tmp/initials-data/processed/pilot-5k.jsonl",
    mode: str = "preflight",
    cooldown_recipe: str = "",
    initial_adapter: str = "",
) -> None:
    commit = repo_commit()
    digest = image_digest()
    if mode == "preflight":
        rc = preflight.remote(recipe, data, commit, digest)
    elif mode == "train":
        rc = train.remote(recipe, commit, digest, cooldown_recipe or None)
    elif mode == "klrescue":
        if not initial_adapter:
            raise ValueError("klrescue needs --initial-adapter, a path in the run volume")
        require_clean_worktree()
        rc = klrescue.remote(recipe, initial_adapter, commit, digest)
    else:
        raise ValueError("mode must be preflight, train or klrescue")
    raise SystemExit(rc)
