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

REPO_ROOT = Path(__file__).resolve().parents[3]
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SERVE_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_NAME = "initials-halo-runs"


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
serve_image = halo_image(SERVE_IMAGE_TAG)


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


def rebuild_data() -> None:
    rc = run_checked(
        [
            "python",
            "-m",
            "competition.initials.data.build",
            "--cache",
            "/mnt/halo/data-cache",
            "--output",
            "/workspace/competition/initials/data/processed",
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
def train(recipe: str, commit: str, digest: str) -> int:
    start = time.time()
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "billing"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    print_identity(commit, digest)
    checkpoints = link_checkpoints(commit)
    print(f"checkpoints={checkpoints}", flush=True)
    rc = run_checked(["bash", "competition/initials/scripts/train.sh", recipe])
    elapsed = time.time() - start
    billed = math.ceil(elapsed)
    print(f"modal_billed_seconds={billed}", flush=True)
    record = {"recipe": recipe, "commit": commit, "image_digest": digest, "billed_seconds": billed, "returncode": rc}
    name = time.strftime("train-%Y%m%dT%H%M%SZ", time.gmtime()) + ".json"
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


@app.function(image=serve_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=60 * 60)
def preflight_serve(recipe: str, commit: str, digest: str) -> int:
    start = time.time()
    os.chdir("/workspace")
    print(f"commit={commit}", flush=True)
    print(f"serve_image_digest={digest}", flush=True)
    rc = run_checked(
        [
            "python",
            "competition/initials/scripts/preflight_gpu.py",
            "--recipe",
            recipe,
            "--work-dir",
            "/mnt/halo/preflight",
            "--stage",
            "serve",
        ]
    )
    billed = math.ceil(time.time() - start)
    print(f"modal_billed_seconds={billed}", flush=True)
    record = {"recipe": recipe, "commit": commit, "image_digest": digest, "billed_seconds": billed, "returncode": rc}
    name = time.strftime("preflight-serve-%Y%m%dT%H%M%SZ", time.gmtime()) + ".json"
    Path("/mnt/halo/billing", name).write_text(json.dumps(record, sort_keys=True) + "\n")
    volume.commit()
    return rc


@app.local_entrypoint()
def main(
    recipe: str = "competition/initials/recipes/pilot.yaml",
    data: str = "competition/initials/data/processed/pilot-5k.jsonl",
    mode: str = "preflight",
) -> None:
    commit = repo_commit()
    digest = image_digest()
    if mode == "preflight":
        rc = preflight.remote(recipe, data, commit, digest)
        if rc == 0:
            rc = preflight_serve.remote(recipe, commit, image_digest(SERVE_IMAGE_TAG))
    elif mode == "preflight-serve":
        rc = preflight_serve.remote(recipe, commit, image_digest(SERVE_IMAGE_TAG))
    elif mode == "train":
        rc = train.remote(recipe, commit, digest)
    else:
        raise ValueError("mode must be preflight, preflight-serve or train")
    raise SystemExit(rc)
