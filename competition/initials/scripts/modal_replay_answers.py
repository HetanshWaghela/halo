"""Modal entry for verified base answers to the instruction-preserving replay prompts."""

import json
import math
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

from competition.initials.evaluation.jsonl import sha256_file, write_json
from competition.initials.scripts import modal_serve

app = modal.App("initials-replay-answers")
VOLUME_ROOT = modal_serve.VOLUME_ROOT
DATA_CACHE = modal_serve.DATA_CACHE
TOKENIZER_DIR = DATA_CACHE / "raw" / "nemotron-tokenizer"


def locked_tokenizer_files() -> list[dict[str, Any]]:
    lock_path = Path("/workspace/competition/initials/data/sources.lock")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    return list(lock["sources"]["nemotron-tokenizer"]["files"])


def download_file(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".download")
    try:
        with urllib.request.urlopen(url, timeout=120.0) as response, open(temporary, "wb") as handle:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                handle.write(block)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def ensure_tokenizer_files() -> dict[str, int]:
    checked = 0
    downloaded = 0
    for entry in locked_tokenizer_files():
        path = DATA_CACHE / "raw" / str(entry["path"])
        expected = str(entry["sha256"])
        if not path.is_file() or sha256_file(path) != expected:
            download_file(str(entry["url"]), path)
            downloaded += 1
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"tokenizer file hash mismatch for {path}: expected {expected}, got {actual}")
        if path.stat().st_size != int(entry["bytes"]):
            raise ValueError(f"tokenizer file size mismatch for {path}")
        checked += 1
    return {"checked": checked, "downloaded": downloaded}


def replay_prompts_command(output_dir: Path) -> list[str]:
    return [
        "python",
        "-m",
        "competition.initials.data.instruction_replay",
        "--general-check",
        "/workspace/competition/initials/data/general_prompts.jsonl",
        "--output-dir",
        str(output_dir),
    ]


def replay_answers_command(
    input_path: Path, output_dir: Path, endpoint: str, expected_prompt_sha256: str = ""
) -> list[str]:
    command = [
        "python",
        "-m",
        "competition.initials.scripts.replay_base_answers",
        "--input",
        str(input_path),
        "--output-dir",
        str(output_dir),
        "--endpoint",
        endpoint,
        "--model",
        modal_serve.BASE_MODEL,
        "--revision",
        modal_serve.BASE_REVISION,
        "--tokenizer-dir",
        str(TOKENIZER_DIR),
        "--workers",
        "64",
        "--batch-size",
        "256",
    ]
    if expected_prompt_sha256:
        command.extend(["--expected-input-sha256", expected_prompt_sha256])
    return command


@app.function(image=modal_serve.image, gpu="H100", volumes={"/mnt/halo": modal_serve.volume}, timeout=90 * 60)
def generate_replay_answers(
    run_name: str, commit: str, digest: str, max_items: int = 0, prompt_sha256: str = ""
) -> dict[str, Any]:
    start = time.time()
    for subdir in ("hf", "tmp", "billing"):
        (VOLUME_ROOT / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    run_name = modal_serve.clean_name(run_name, "run name")
    output_dir = VOLUME_ROOT / "instruction-replay" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"commit={commit}", flush=True)
    print(f"serve_image_digest={digest}", flush=True)
    print(f"results={output_dir}", flush=True)
    if not prompt_sha256:
        raise ValueError("prompt_sha256 is required; rebuild locally, pin the artifact hash, and pass it explicitly")
    try:
        modal_serve.ensure_data_python(output_dir / "setup")
        tokenizer_info = ensure_tokenizer_files()
        print(f"tokenizer_files={tokenizer_info}", flush=True)
        modal_serve.require_success(
            modal_serve.run_logged(replay_prompts_command(output_dir), output_dir / "prompt-build"),
            "instruction replay prompt build",
        )
        input_path = output_dir / "instruction-replay-prompts.jsonl"
        rebuilt_sha256 = sha256_file(input_path)
        if rebuilt_sha256 != prompt_sha256:
            raise ValueError(
                f"rebuilt prompt sha256 mismatch: expected {prompt_sha256}, got {rebuilt_sha256}; "
                "refusing to start the server"
            )
        print(f"prompt_sha256={rebuilt_sha256}", flush=True)
        with modal_serve.vllm_server([], output_dir / "vllm.server.log") as endpoint:
            answer_command = replay_answers_command(input_path, output_dir, endpoint, prompt_sha256)
            if max_items:
                answer_command.extend(["--max-items", str(max_items)])
            modal_serve.require_success(
                modal_serve.run_logged(answer_command, output_dir / "base-answers"),
                "instruction replay base answers",
            )
        manifest = json.loads((output_dir / "instruction-replay-answers.manifest.json").read_text(encoding="utf-8"))
        billed = math.ceil(time.time() - start)
        document = {
            "schema": 1,
            "kind": "instruction-replay-base-answers",
            "run_name": run_name,
            "commit": commit,
            "image_digest": digest,
            "seed": 42,
            "prompt_sha256": prompt_sha256,
            "output_dir": str(output_dir),
            "tokenizer_files": tokenizer_info,
            "manifest": manifest,
            "billed_seconds": billed,
        }
        write_json(output_dir / "replay-answers-summary.json", document)
        modal_serve.billing_record(
            "instruction-replay-answers",
            run_name,
            {
                "run_name": run_name,
                "commit": commit,
                "image_digest": digest,
                "billed_seconds": billed,
                "returncode": 0,
            },
        )
        print(f"modal_billed_seconds={billed}", flush=True)
        return document
    finally:
        modal_serve.volume.commit()


@app.local_entrypoint()
def main(run_name: str = "friday-replay-base", max_items: int = 0, prompt_sha256: str = "") -> None:
    document = generate_replay_answers.remote(
        run_name, modal_serve.repo_commit(), modal_serve.image_digest(), max_items, prompt_sha256
    )
    counts = document["manifest"]["counts"]
    print(f"rows={counts['rows']} dropped={counts['dropped']} yield={counts['row_yield']:.3f}")
    print(f"output_dir={document['output_dir']}")
    print(f"billed_seconds={document['billed_seconds']}")
