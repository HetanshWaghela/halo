"""Modal entry for the integrated validate-assemble-hash-train instruction tail."""

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import modal

from competition.initials.evaluation.jsonl import write_json
from competition.initials.scripts import modal_serve
from competition.initials.scripts.modal_replay_answers import TOKENIZER_DIR, ensure_tokenizer_files
from competition.initials.scripts.run_instruction_tail import run_integrated_tail

app = modal.App("initials-instruction-tail")


@app.function(image=modal_serve.image, gpu="H100", volumes={"/mnt/halo": modal_serve.volume}, timeout=4 * 60 * 60)
def run_instruction_tail_modal(
    run_name: str,
    commit: str,
    digest: str,
    answer_run_name: str,
    initial_adapter: str,
    prompt_sha256: str,
    typing_path: str,
    existing_replay_path: str,
) -> dict[str, Any]:
    start = time.time()
    os.chdir("/workspace")
    run_name = modal_serve.clean_name(run_name, "run name")
    output_dir = Path("/tmp/initials-data/instruction-tail")
    ensure_tokenizer_files()
    answer_dir = (
        modal_serve.VOLUME_ROOT / "instruction-replay" / modal_serve.clean_name(answer_run_name, "answer run name")
    )
    answers = answer_dir / "instruction-replay-answers.jsonl"
    answer_manifest = answer_dir / "instruction-replay-answers.manifest.json"
    receipt = run_integrated_tail(
        answer_manifest,
        answers,
        Path(typing_path),
        Path(existing_replay_path),
        Path("/workspace/competition/initials/data/general_prompts.jsonl"),
        TOKENIZER_DIR,
        output_dir,
        Path("/workspace/competition/initials/recipes/initials-v3-instruction-tail.yaml"),
        Path(initial_adapter),
        prompt_sha256,
    )
    persist_dir = modal_serve.VOLUME_ROOT / "instruction-tail" / run_name
    persist_dir.mkdir(parents=True, exist_ok=True)
    for name in ("tail-run-receipt.json", "tail.manifest.json"):
        shutil.copy2(output_dir / name, persist_dir / name)
    document = {
        "schema": 1,
        "kind": "instruction-tail-integrated-modal-run",
        "run_name": run_name,
        "commit": commit,
        "image_digest": digest,
        "receipt": receipt,
        "persist_dir": str(persist_dir),
        "billed_seconds": int(time.time() - start) + 1,
    }
    write_json(persist_dir / "instruction-tail-summary.json", document)
    modal_serve.volume.commit()
    return document


@app.local_entrypoint()
def main(
    run_name: str = "friday-instruction-tail",
    answer_run_name: str = "friday-replay-base",
    initial_adapter: str = "/mnt/halo/checkpoints/a31c3df9b3e1/initials-v3/checkpoint-13252",
    prompt_sha256: str = "",
    typing_path: str = "/mnt/halo/longdata/friday-typing-14336-u.jsonl",
    existing_replay_path: str = "/mnt/halo/distill/sd-v1/general-sd.jsonl",
) -> None:
    if not prompt_sha256:
        raise ValueError("pass --prompt-sha256 from the regenerated prompt artifact")
    document = run_instruction_tail_modal.remote(
        run_name,
        modal_serve.repo_commit(),
        modal_serve.image_digest(),
        answer_run_name,
        initial_adapter,
        prompt_sha256,
        typing_path,
        existing_replay_path,
    )
    print(
        json.dumps({"persist_dir": document["persist_dir"], "tail": document["receipt"]["outputs"]["tail"]}, indent=2)
    )
