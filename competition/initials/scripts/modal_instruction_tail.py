"""Modal entry for the integrated validate-assemble-hash-train instruction tail."""

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import modal

from competition.initials.data.tail_assembler import PINNED_EXISTING_REPLAY_SHA256, PINNED_TYPING_SHA256
from competition.initials.evaluation.jsonl import sha256_file, write_json
from competition.initials.scripts import modal_app, modal_serve
from competition.initials.scripts.modal_checkpoints import link_checkpoints
from competition.initials.scripts.modal_replay_answers import TOKENIZER_DIR, ensure_tokenizer_files
from competition.initials.scripts.run_instruction_tail import run_integrated_tail

TAIL_OUTPUT_NAME = "initials-v3-instruction-tail"
TAIL_PUBLISH_STEPS = (512, 1024)
TAIL_ARTIFACT_NAMES = (
    "tail.jsonl",
    "tail-replay.jsonl",
    "tail-loop-review.jsonl",
    "tail-run-receipt.json",
    "tail.manifest.json",
)
CHECKPOINT_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")
CHECKPOINT_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")
TAIL_CHECKPOINT_SUBDIR = TAIL_OUTPUT_NAME


def adapter_file_hashes(path: Path) -> dict[str, str]:
    hashes = {}
    for name in CHECKPOINT_ADAPTER_FILES:
        file_path = path / name
        if file_path.is_file():
            hashes[name] = sha256_file(file_path)
    if "adapter_config.json" not in hashes:
        raise FileNotFoundError(f"tail checkpoint is missing adapter_config.json: {path}")
    if not any(name in hashes for name in CHECKPOINT_WEIGHT_FILES):
        raise FileNotFoundError(f"tail checkpoint has none of {CHECKPOINT_WEIGHT_FILES}: {path}")
    return hashes


def publish_tail_checkpoint(source: Path, target: Path) -> dict[str, object]:
    source_hashes = adapter_file_hashes(source)
    if target.exists():
        try:
            target_hashes = adapter_file_hashes(target)
        except (FileNotFoundError, ValueError) as error:
            raise ValueError(
                f"published tail checkpoint is incomplete; remove it before retrying: {target}"
            ) from error
        if target_hashes != source_hashes:
            raise ValueError(
                f"published tail checkpoint differs from the new run; remove it before retrying: {target}"
            )
        reused = True
        copied = {"files": 0, "bytes": 0}
    else:
        copied = modal_serve.copy_tree_atomic(source, target)
        reused = False
    output_hashes = adapter_file_hashes(target)
    if output_hashes != source_hashes:
        raise ValueError(f"published tail checkpoint hash mismatch: {target}")
    return {
        "source": str(source),
        "path": str(target),
        "reused": reused,
        "copied": copied,
        "sha256": output_hashes,
    }


def copy_checkpoint_tree(source: Path, destination: Path) -> list[str]:
    source = Path(source)
    destination = Path(destination)
    if not source.is_dir():
        raise FileNotFoundError(f"training checkpoint does not exist: {source}")
    if not (source / "adapter_config.json").is_file():
        raise ValueError(f"training checkpoint has no adapter_config.json: {source}")
    if not any((source / name).is_file() for name in CHECKPOINT_WEIGHT_FILES):
        raise ValueError(f"training checkpoint has none of {CHECKPOINT_WEIGHT_FILES}: {source}")
    destination.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in CHECKPOINT_ADAPTER_FILES:
        adapter_file = source / name
        if adapter_file.is_file():
            shutil.copy2(adapter_file, destination / name)
            copied.append(name)
    shutil.copytree(
        source,
        destination,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(*CHECKPOINT_ADAPTER_FILES),
    )
    return copied


def persist_tail_outputs(output_dir: Path, persist_dir: Path, checkpoint_output: Path) -> dict[str, Any]:
    output_dir = Path(output_dir)
    persist_dir = Path(persist_dir)
    checkpoint_output = Path(checkpoint_output)
    persist_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name in TAIL_ARTIFACT_NAMES:
        source = output_dir / name
        if not source.is_file():
            raise FileNotFoundError(f"assembled tail artifact is missing: {source}")
        destination = persist_dir / name
        shutil.copy2(source, destination)
        artifacts[name] = str(destination)
    checkpoints = {}
    for step in TAIL_PUBLISH_STEPS:
        source = checkpoint_output / f"checkpoint-{step}"
        destination = persist_dir / "checkpoints" / f"checkpoint-{step}"
        adapter_files = copy_checkpoint_tree(source, destination)
        checkpoints[str(step)] = {"path": str(destination), "adapter_files": adapter_files}
    return {"artifacts": artifacts, "checkpoints": checkpoints}


app = modal.App("initials-instruction-tail")


# Training needs the Halo training image (as the v3 run used); the vLLM serving image lacks its model classes.
@app.function(image=modal_app.image, gpu="H100", volumes={"/mnt/halo": modal_app.volume}, timeout=90 * 60)
def run_instruction_tail_modal(
    run_name: str,
    commit: str,
    digest: str,
    answer_run_name: str,
    initial_adapter: str,
    prompt_sha256: str,
    typing_path: str,
    existing_replay_path: str,
    answer_sha256: str,
    typing_sha256: str,
    existing_replay_sha256: str,
    expected_tail_sha256: str,
) -> dict[str, Any]:
    start = time.time()
    os.chdir("/workspace")
    run_name = modal_serve.clean_name(run_name, "run name")
    output_dir = Path("/tmp/initials-data/instruction-tail")
    checkpoint_root = link_checkpoints(commit)
    print(f"checkpoints={checkpoint_root}", flush=True)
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
        expected_answer_sha256=answer_sha256 or None,
        expected_typing_sha256=typing_sha256 or None,
        expected_existing_replay_sha256=existing_replay_sha256 or None,
        expected_tail_sha256=expected_tail_sha256 or None,
    )
    training_root = checkpoint_root / TAIL_OUTPUT_NAME
    publish_root = modal_serve.VOLUME_ROOT / "adapters" / "round10" / run_name
    published = [
        publish_tail_checkpoint(training_root / f"checkpoint-{step}", publish_root / f"checkpoint-{step}")
        for step in TAIL_PUBLISH_STEPS
    ]
    publish_manifest = {
        "schema": 1,
        "kind": "instruction-tail-published-adapters",
        "run_name": run_name,
        "checkpoints": published,
    }
    persist_dir = modal_serve.VOLUME_ROOT / "instruction-tail" / run_name
    persistence = persist_tail_outputs(output_dir, persist_dir, training_root)
    write_json(persist_dir / "published-adapters.json", publish_manifest)
    document = {
        "schema": 1,
        "kind": "instruction-tail-integrated-modal-run",
        "run_name": run_name,
        "commit": commit,
        "image_digest": digest,
        "receipt": receipt,
        "persist_dir": str(persist_dir),
        "checkpoint_root": str(checkpoint_root),
        "published_adapters": published,
        "persistence": persistence,
        "billed_seconds": int(time.time() - start) + 1,
    }
    write_json(persist_dir / "instruction-tail-summary.json", document)
    modal_serve.billing_record(
        "instruction-tail",
        run_name,
        {
            "run_name": run_name,
            "commit": commit,
            "image_digest": digest,
            "billed_seconds": document["billed_seconds"],
            "returncode": 0,
        },
    )
    modal_app.volume.commit()
    return document


@app.local_entrypoint()
def main(
    run_name: str = "friday-instruction-tail",
    answer_run_name: str = "friday-replay-base",
    initial_adapter: str = "/mnt/halo/checkpoints/a31c3df9b3e1/initials-v3/checkpoint-13252",
    prompt_sha256: str = "",
    typing_path: str = "/mnt/halo/longdata/friday-typing-14336-u.jsonl",
    existing_replay_path: str = "/mnt/halo/distill/sd-v1/general-sd.jsonl",
    answer_sha256: str = "",
    typing_sha256: str = PINNED_TYPING_SHA256,
    existing_replay_sha256: str = PINNED_EXISTING_REPLAY_SHA256,
    expected_tail_sha256: str = "",
) -> None:
    if not prompt_sha256:
        raise ValueError("pass --prompt-sha256 from the regenerated prompt artifact")
    if not answer_sha256:
        raise ValueError("pass --answer-sha256 from the completed base-answer manifest")
    if not expected_tail_sha256:
        raise ValueError("pass --expected-tail-sha256 from the reviewed CPU dry run")
    call = run_instruction_tail_modal.spawn(
        run_name,
        modal_serve.repo_commit(),
        modal_app.image_digest(),
        answer_run_name,
        initial_adapter,
        prompt_sha256,
        typing_path,
        existing_replay_path,
        answer_sha256,
        typing_sha256,
        existing_replay_sha256,
        expected_tail_sha256,
    )
    document = wait_for_tail_result(call)
    if document is None:
        return
    print(
        json.dumps({"persist_dir": document["persist_dir"], "tail": document["receipt"]["outputs"]["tail"]}, indent=2)
    )


def wait_for_tail_result(call: Any, attempts: int = 60, poll_seconds: float = 600.0) -> dict[str, Any] | None:
    """Wait for the spawned job without letting a dropped client connection cancel it.

    `modal run --detach` keeps a spawned call running after the local entrypoint returns, but an
    exception raised locally stops the app and cancels the call (11 Dec: a client-side
    `ConnectionError: Deadline exceeded` cancelled arm A at step 953 of 1,024). So every local error
    is caught here and the entrypoint returns normally; the receipt on the volume is the result.
    """
    print(f"function_call_id={call.object_id}", flush=True)
    for attempt in range(1, attempts + 1):
        try:
            return call.get(timeout=poll_seconds)
        except TimeoutError:
            print(f"tail job still running after wait {attempt}", flush=True)
        except Exception as error:  # noqa: BLE001 - a local client error must never cancel the remote job
            print(f"local wait {attempt} failed ({type(error).__name__}: {error}); the job keeps running", flush=True)
            time.sleep(30)
    print("result not collected locally; the detached job keeps running; read the receipt on the volume", flush=True)
    return None
