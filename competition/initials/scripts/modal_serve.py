"""Modal launcher for the serving half of the GPU preflight, in Halo's vLLM image.

Run it after `modal_app.py --mode preflight` passes: it serves the adapter and merged model that the
training stage saved to the run volume, and checks that vLLM gives the same answers for both.
"""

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
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_NAME = "initials-halo-runs"
# The image's own PYTHONPATH carries Halo's vLLM patches, so the checkout goes in front of it, not instead of it.
SERVE_PYTHONPATH = "/workspace:/opt/vllm_patches:/opt/nccl_compat"
# Halo's training image ships Modal's client libraries; this one does not, so they go in a separate folder that only
# Modal's own runtime sees. The vLLM subprocess gets SERVE_PYTHONPATH without it, so nothing shadows vLLM's packages.
MODAL_CLIENT_DIR = "/opt/modal-client"
ENV = {
    "PYTHONPATH": f"{SERVE_PYTHONPATH}:{MODAL_CLIENT_DIR}",
    "HF_HOME": "/mnt/halo/hf",
    "TMPDIR": "/mnt/halo/tmp",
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


def repo_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()


def image_digest() -> str:
    try:
        repo = "whitecircle/halo"
        tag = IMAGE_TAG.rsplit(":", 1)[1]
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


app = modal.App("initials-serve")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(
        IMAGE_TAG,
        # Modal needs `python` and `pip` on PATH; the upstream vLLM image installs with uv and may ship no pip.
        setup_dockerfile_commands=[
            'RUN command -v python || ln -s "$(command -v python3)" /usr/local/bin/python',
            "RUN python -m pip --version || python -m ensurepip --upgrade"
            " || (curl -fsSL https://bootstrap.pypa.io/get-pip.py | python - --break-system-packages)",
            f"RUN python -m pip install --no-cache-dir --target {MODAL_CLIENT_DIR} modal=={modal.__version__}",
        ],
    )
    .entrypoint([])
    .env(ENV)
    .add_local_dir(str(REPO_ROOT), "/workspace", ignore=IGNORE)
)


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=60 * 60)
def preflight_serve(recipe: str, commit: str, digest: str) -> int:
    start = time.time()
    os.chdir("/workspace")
    print(f"commit={commit}", flush=True)
    print(f"serve_image_digest={digest}", flush=True)
    command = [
        "python3",
        "competition/initials/scripts/preflight_gpu.py",
        "--recipe",
        recipe,
        "--work-dir",
        "/mnt/halo/preflight",
        "--stage",
        "serve",
    ]
    print("command=" + " ".join(command), flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = SERVE_PYTHONPATH
    rc = subprocess.run(command, cwd="/workspace", env=env).returncode
    billed = math.ceil(time.time() - start)
    print(f"modal_billed_seconds={billed}", flush=True)
    record = {"recipe": recipe, "commit": commit, "image_digest": digest, "billed_seconds": billed, "returncode": rc}
    name = time.strftime("preflight-serve-%Y%m%dT%H%M%SZ", time.gmtime()) + ".json"
    Path("/mnt/halo/billing").mkdir(parents=True, exist_ok=True)
    Path("/mnt/halo/billing", name).write_text(json.dumps(record, sort_keys=True) + "\n")
    volume.commit()
    return rc


@app.local_entrypoint()
def main(recipe: str = "competition/initials/recipes/pilot.yaml") -> None:
    raise SystemExit(preflight_serve.remote(recipe, repo_commit(), image_digest()))
