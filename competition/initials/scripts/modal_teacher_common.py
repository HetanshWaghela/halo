"""Shared Modal packaging and input helpers for teacher jobs."""

import gc
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import modal

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.initials.evaluation.jsonl import canonical_json, read_jsonl, sha256_file, sha256_text  # noqa: E402
from competition.initials.teacher.core import jsonl_objects_text, panel_row_target  # noqa: E402

IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_NAME = "initials-halo-runs"
SERVE_PYTHONPATH = "/workspace:/opt/vllm_patches:/opt/nccl_compat"
MODAL_CLIENT_DIR = "/opt/modal-client"
ENV = {
    "PYTHONPATH": f"{SERVE_PYTHONPATH}:{MODAL_CLIENT_DIR}",
    "HF_HOME": "/mnt/halo/hf",
    "TMPDIR": "/mnt/halo/tmp",
    "VLLM_CACHE_ROOT": "/mnt/halo/vllm-cache/teacher/vllm",
    "TORCHINDUCTOR_CACHE_DIR": "/mnt/halo/vllm-cache/teacher/torchinductor",
    "TRITON_CACHE_DIR": "/mnt/halo/vllm-cache/teacher/triton",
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
VOLUME_ROOT = Path("/mnt/halo")
DATA_CACHE = VOLUME_ROOT / "data-cache"


def deprioritize_modal_client_path() -> None:
    """Let image packages win over client-only dependencies while keeping the client importable."""
    rest = [part for part in sys.path if part != MODAL_CLIENT_DIR]
    if len(rest) != len(sys.path):
        sys.path[:] = [*rest, MODAL_CLIENT_DIR]


def teacher_volume() -> modal.Volume:
    return modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


def teacher_image() -> modal.Image:
    return (
        modal.Image.from_registry(
            IMAGE_TAG,
            setup_dockerfile_commands=[
                'RUN command -v python || ln -s "$(command -v python3)" /usr/local/bin/python',
                "RUN python -m pip --version || python -m ensurepip --upgrade"
                " || (curl -fsSL https://bootstrap.pypa.io/get-pip.py | python - --break-system-packages)",
                f"RUN python -m pip install --no-cache-dir --target {MODAL_CLIENT_DIR} modal=={modal.__version__}",
                "RUN python -m pip install --no-cache-dir --no-deps "
                "accelerate==1.11.0 pyarrow==24.0.0 jinja2==3.1.6 markupsafe==3.0.3",
            ],
        )
        .entrypoint([])
        .env(ENV)
        .add_local_dir(str(REPO_ROOT), "/workspace", ignore=IGNORE)
    )


def payload_hash(payload: dict[str, Any]) -> str:
    if payload.get("text"):
        return sha256_text(payload["text"])
    path = payload.get("remote_path")
    return sha256_file(path) if path and Path(path).is_file() else ""


def jsonl_payload(payload: dict[str, Any], name: str) -> list[dict[str, Any]]:
    if payload.get("text"):
        return jsonl_objects_text(payload["text"], name)
    path = Path(str(payload.get("remote_path", "")))
    if not path.is_file():
        raise FileNotFoundError(f"{name} is not available locally or on the run volume: {path}")
    return read_jsonl(path)


def compact_panel_payload(value: str, field: str = "eval-panels") -> dict[str, Any]:
    """Read a panel locally and send only the fields decontamination uses."""
    payload = read_payload(value, field)
    if payload.get("transport") != "argument":
        return payload
    compact = []
    for line in payload["text"].splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        compact.append(canonical_json({"target": panel_row_target(row)}))
    return {**payload, "text": "\n".join(compact) + ("\n" if compact else "")}


def compact_panel_payloads(value: str, field: str = "eval-panels") -> dict[str, Any]:
    paths = [part.strip() for part in value.split(",") if part.strip()]
    if not paths:
        raise ValueError(f"--{field} needs at least one path")
    return {"items": [compact_panel_payload(path, field) for path in paths]}


def copy_payload(payload: dict[str, Any], path: Path) -> dict[str, Any]:
    info = {
        "path": payload.get("path") or payload.get("remote_path") or "inline",
        "transport": payload.get("transport", "argument"),
        "sha256": payload_hash(payload),
    }
    if payload.get("text"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload["text"], encoding="utf-8")
        info["copied_to"] = path.name
    return info


def write_row(handle: Any, row: dict[str, Any]) -> None:
    handle.write(canonical_json(row) + "\n")
    handle.flush()


def read_payload(value: str, field: str) -> dict[str, Any]:
    if not value:
        raise ValueError(f"--{field} is required")
    path = Path(value).expanduser()
    if path.is_file():
        text = path.read_text(encoding="utf-8")
        return {"text": text, "path": str(path), "transport": "argument"}
    if value.startswith("/mnt/halo/"):
        return {"text": "", "remote_path": value, "transport": "volume"}
    raise FileNotFoundError(f"--{field} does not exist locally and is not a /mnt/halo volume path: {value}")


def multi_payloads(value: str, field: str) -> dict[str, Any]:
    paths = [part.strip() for part in value.split(",") if part.strip()]
    if not paths:
        raise ValueError(f"--{field} needs at least one path")
    return {"items": [read_payload(path, field) for path in paths]}


def payload_list_hash(payload: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for item in payload.get("items", []):
        digest.update(payload_hash(item).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def clear_cuda_memory() -> None:
    import torch  # noqa: PLC0415

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
