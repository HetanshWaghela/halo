"""CPU-only Modal helper that warms the teacher model in the shared Hugging Face cache."""

import json
import sys
import time
from pathlib import Path
from typing import Any

import modal

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.initials.scripts.modal_teacher_common import teacher_image, teacher_volume  # noqa: E402
from competition.initials.teacher.core import TEACHER_MODEL_ID, TEACHER_REVISION  # noqa: E402
from competition.initials.teacher.gate import validate_teacher_identity  # noqa: E402

app = modal.App("initials-teacher-prefetch")
volume = teacher_volume()
image = teacher_image()


@app.function(image=image, cpu=2.0, memory=8192, volumes={"/mnt/halo": volume}, timeout=2 * 60 * 60)
def prefetch_teacher_model(model_id: str, revision: str) -> dict[str, Any]:
    """Download a teacher snapshot into the volume-backed HF cache without attaching a GPU."""
    if not model_id.strip():
        raise ValueError("model_id is required")
    started = time.monotonic()
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    path = Path(
        snapshot_download(
            model_id,
            revision=revision or None,
        )
    )
    files = [item for item in path.rglob("*") if item.is_file()]
    result = {
        "model_id": model_id,
        "revision": revision,
        "path": str(path),
        "files": len(files),
        "bytes": sum(item.stat().st_size for item in files),
        "elapsed_seconds": time.monotonic() - started,
    }
    volume.commit()
    print(json.dumps(result, sort_keys=True), flush=True)
    return result


@app.local_entrypoint()
def main(model_id: str = TEACHER_MODEL_ID, revision: str = TEACHER_REVISION) -> None:
    validate_teacher_identity(model_id, revision)
    result = prefetch_teacher_model.remote(model_id, revision)
    print(json.dumps(result, indent=2))
