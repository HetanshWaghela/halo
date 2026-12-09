"""Modal launcher for the laptop export: merge a LoRA adapter, convert and quantize to GGUF,
then check exact@3 parity of the Q4_K_M file against the merged BF16 model served by vLLM.

llama.cpp is pinned to the commit the conversion was validated against; both the source archive
(conversion script) and the prebuilt CPU binaries (quantize, server) are hash-checked on download.
"""

import hashlib
import json
import math
import os
import shutil
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

_HERE = Path(__file__).resolve()
# Locally this file sits in <repo>/competition/initials/scripts/; inside a Modal container it is /root/<name>.py.
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")

from competition.initials.evaluation.jsonl import write_json  # noqa: E402
from competition.initials.evaluation.run import DRAW_COUNT  # noqa: E402
from competition.initials.evaluation.server import free_port  # noqa: E402
from competition.initials.scripts import modal_serve  # noqa: E402
from competition.initials.scripts.modal_app import IMAGE_TAG as TRAINING_IMAGE_TAG  # noqa: E402
from competition.initials.scripts.modal_app import halo_image  # noqa: E402
from competition.initials.scripts.modal_app import image_digest as training_image_digest  # noqa: E402
from competition.initials.scripts.modal_serve import billing_record, clean_name, volume_path  # noqa: E402

VOLUME_NAME = modal_serve.VOLUME_NAME
SEED = modal_serve.SEED
VOLUME_ROOT = modal_serve.VOLUME_ROOT
EXPORT_ROOT = VOLUME_ROOT / "export"

# llama.cpp b12900, the commit this export path is validated against. The source archive carries
# convert_hf_to_gguf.py; the release archive carries the prebuilt Ubuntu x64 binaries in a flat layout.
LLAMA_CPP_COMMIT = "441d0459869d534e94919e61c2193b4b7e8ef4a4"
LLAMA_CPP_RELEASE = "b12900"
LLAMA_CPP_SOURCE_URL = f"https://github.com/ggml-org/llama.cpp/archive/{LLAMA_CPP_COMMIT}.tar.gz"
LLAMA_CPP_SOURCE_SHA256 = "9d543271e42ad5581572b59a0925be20e15a5454c0d2141e76e463782e8eb6a6"
LLAMA_CPP_BIN_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_RELEASE}/llama-{LLAMA_CPP_RELEASE}-bin-ubuntu-x64.tar.gz"
LLAMA_CPP_BIN_SHA256 = "a2030e4080284c345ff31209ca4db1221ff31c3e9fa418a326f5740682d73ed2"
LLAMA_CACHE = VOLUME_ROOT / "llama-cpp" / LLAMA_CPP_COMMIT

PARITY_ITEMS = 300


def merge_command(adapter_dir: Path, merged_dir: Path) -> list[str]:
    return ["bash", "competition/initials/export/merge.sh", str(adapter_dir), str(merged_dir)]


def quantize_command(merged_dir: Path, output_dir: Path) -> list[str]:
    return ["bash", "competition/initials/export/quantize.sh", str(merged_dir), str(output_dir)]


def llama_server_command(gguf_path: Path, port: int, parallel: int = DRAW_COUNT) -> list[str]:
    # -np sets the parallel slot count, and llama.cpp caps a request's n at it; the evaluation draws 8.
    return [
        str(LLAMA_CACHE / "llama-server"),
        "-m",
        str(gguf_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        "8192",
        "-np",
        str(parallel),
    ]


def vllm_merged_command(merged_dir: Path, port: int) -> list[str]:
    return [
        "vllm",
        "serve",
        str(merged_dir),
        "--served-model-name",
        "merged",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
    ]


def parity_command(
    dev_path: Path, merged_url: str, gguf_url: str, output_dir: Path, items: int = PARITY_ITEMS
) -> list[str]:
    return [
        "python",
        "competition/initials/export/parity.py",
        "--dev",
        str(dev_path),
        "--items",
        str(items),
        "--merged-url",
        merged_url,
        "--gguf-url",
        gguf_url,
        "--merged-model",
        "merged",
        "--gguf-model",
        "gguf",
        "--seed",
        str(SEED),
        "--output",
        str(output_dir),
    ]


def download_verified(url: str, sha256: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"download {url}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as response, open(dest, "wb") as handle:
        shutil.copyfileobj(response, handle)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    if digest != sha256:
        dest.unlink()
        raise RuntimeError(f"sha256 mismatch for {url}: expected {sha256}, got {digest}")


def ensure_llama_cpp() -> Path:
    """Unpack the pinned llama.cpp conversion script and prebuilt binaries into one flat cached directory."""
    if (LLAMA_CACHE / "convert_hf_to_gguf.py").is_file() and (LLAMA_CACHE / "llama-quantize").is_file():
        print(f"llama.cpp cache present: {LLAMA_CACHE}", flush=True)
        return LLAMA_CACHE
    staging = LLAMA_CACHE.parent / f"staging-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        source_tar = staging / "source.tar.gz"
        bin_tar = staging / "bin.tar.gz"
        download_verified(LLAMA_CPP_SOURCE_URL, LLAMA_CPP_SOURCE_SHA256, source_tar)
        download_verified(LLAMA_CPP_BIN_URL, LLAMA_CPP_BIN_SHA256, bin_tar)
        llama_dir = staging / "llama"
        llama_dir.mkdir()
        with tarfile.open(source_tar) as tar:
            tar.extractall(llama_dir, filter="data")
        root = next(llama_dir.iterdir())
        flat = staging / "llama-flat"
        flat.mkdir()
        for name in ("convert_hf_to_gguf.py", "conversion", "gguf-py"):
            shutil.move(str(root / name), str(flat / name))
        with tarfile.open(bin_tar) as tar:
            tar.extractall(staging / "bin", filter="data")
        for item in next((staging / "bin").iterdir()).iterdir():
            shutil.move(str(item), str(flat / item.name))
        for binary in ("llama-quantize", "llama-server"):
            (flat / binary).chmod(0o755)
        flat.rename(LLAMA_CACHE)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(f"llama.cpp {LLAMA_CPP_COMMIT} ready at {LLAMA_CACHE}", flush=True)
    return LLAMA_CACHE


def artifact_table(output_dir: Path) -> list[dict[str, Any]]:
    hashes = {}
    for line in (output_dir / "sha256.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split()
        hashes[name] = digest
    rows = []
    for line in (output_dir / "sizes.txt").read_text(encoding="utf-8").splitlines():
        size, name = line.split()
        rows.append({"file": name, "bytes": int(size), "sha256": hashes.get(name, "")})
    return rows


app = modal.App("initials-export")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
training_image = halo_image(TRAINING_IMAGE_TAG)
serve_image = modal_serve.image


@app.function(image=training_image, cpu=8.0, memory=49152, volumes={"/mnt/halo": volume}, timeout=4 * 60 * 60)
def convert(adapter: str, run_name: str, commit: str, digest: str) -> dict[str, Any]:
    """Merge, convert and quantize on CPU; no GPU is needed for any of these steps."""
    start = time.time()
    for subdir in ("hf", "tmp", "billing"):
        (VOLUME_ROOT / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    run_name = clean_name(run_name, "run name")
    adapter_dir = volume_path(adapter)
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"adapter_config.json not found under {adapter_dir}")
    output_dir = EXPORT_ROOT / run_name
    merged_dir = output_dir / "merged"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"commit={commit}", flush=True)
    print(f"training_image_digest={digest}", flush=True)
    print(f"llama_cpp_commit={LLAMA_CPP_COMMIT}", flush=True)
    try:
        ensure_llama_cpp()
        os.environ["LLAMA_CPP_DIR"] = str(LLAMA_CACHE)
        os.environ["LD_LIBRARY_PATH"] = str(LLAMA_CACHE) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        result = modal_serve.run_logged(merge_command(adapter_dir, merged_dir), output_dir / "merge")
        modal_serve.require_success(result, "adapter merge")
        result = modal_serve.run_logged(quantize_command(merged_dir, output_dir), output_dir / "quantize")
        modal_serve.require_success(result, "gguf quantize")
        rows = artifact_table(output_dir)
        billed = math.ceil(time.time() - start)
        document: dict[str, Any] = {
            "schema": 1,
            "kind": "export-convert",
            "run_name": run_name,
            "commit": commit,
            "image_digest": digest,
            "llama_cpp_commit": LLAMA_CPP_COMMIT,
            "adapter": str(adapter_dir),
            "output_dir": str(output_dir),
            "artifacts": rows,
            "billed_seconds": billed,
        }
        write_json(output_dir / "convert-summary.json", document)
        billing_record(
            "export-convert",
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
        volume.commit()


DEFAULT_GGUF = "model-q4_k_m.gguf"
GGUF_FILES = {
    "model-f16.gguf",
    "model-q4_k_m.gguf",
    "model-q5_k_m.gguf",
    "model-q6_k.gguf",
    "model-q8_0.gguf",
}


def parity_dir_name(gguf_name: str) -> str:
    """Keep the Q4_K_M results where they have always been; other files get their own folder."""
    if gguf_name == DEFAULT_GGUF:
        return "parity"
    return "parity-" + gguf_name.removeprefix("model-").removesuffix(".gguf")


@app.function(image=serve_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=2 * 60 * 60)
def parity(run_name: str, commit: str, digest: str, gguf_name: str = DEFAULT_GGUF) -> dict[str, Any]:
    """Serve the merged BF16 model and one GGUF file, then compare exact@3 on the first dev turns."""
    start = time.time()
    for subdir in ("hf", "tmp", "billing"):
        (VOLUME_ROOT / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    run_name = clean_name(run_name, "run name")
    output_dir = EXPORT_ROOT / run_name
    merged_dir = output_dir / "merged"
    if gguf_name not in GGUF_FILES:
        raise ValueError(f"gguf must be one of {sorted(GGUF_FILES)}")
    gguf_path = output_dir / gguf_name
    if not merged_dir.is_dir():
        raise FileNotFoundError(f"merged model not found under {merged_dir}; run the convert step first")
    if not gguf_path.is_file():
        raise FileNotFoundError(f"quantized model not found at {gguf_path}; run the convert step first")
    if not (LLAMA_CACHE / "llama-server").is_file():
        ensure_llama_cpp()
    print(f"commit={commit}", flush=True)
    print(f"serve_image_digest={digest}", flush=True)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(LLAMA_CACHE) + ":" + env.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = env["LD_LIBRARY_PATH"]
    try:
        modal_serve.rebuild_data(output_dir / "setup")
        panel = modal_serve.panel_input("dev")
        parity_dir = output_dir / parity_dir_name(gguf_name)
        parity_dir.mkdir(parents=True, exist_ok=True)
        vllm_port = free_port()
        gguf_port = free_port()
        processes = []
        try:
            serve_env = os.environ.copy()
            serve_env["PYTHONPATH"] = modal_serve.SERVE_PYTHONPATH
            with (
                open(parity_dir / "vllm.server.log", "wb") as vllm_log,
                open(parity_dir / "llama.server.log", "wb") as gguf_log,
            ):
                vllm_command = vllm_merged_command(merged_dir, vllm_port)
                print("command=" + " ".join(vllm_command), flush=True)
                vllm_process = subprocess.Popen(
                    vllm_command, cwd="/workspace", stdout=vllm_log, stderr=subprocess.STDOUT, env=serve_env
                )
                processes.append(vllm_process)
                gguf_command = llama_server_command(gguf_path, gguf_port)
                print("command=" + " ".join(gguf_command), flush=True)
                gguf_process = subprocess.Popen(
                    gguf_command, cwd="/workspace", stdout=gguf_log, stderr=subprocess.STDOUT, env=env
                )
                processes.append(gguf_process)
                modal_serve.wait_for_health(f"http://127.0.0.1:{vllm_port}", vllm_process)
                modal_serve.wait_for_health(f"http://127.0.0.1:{gguf_port}", gguf_process)
                result = modal_serve.run_logged(
                    parity_command(
                        panel["path"],
                        f"http://127.0.0.1:{vllm_port}",
                        f"http://127.0.0.1:{gguf_port}",
                        parity_dir,
                    ),
                    parity_dir / "parity",
                )
                modal_serve.require_success(result, "parity check")
        finally:
            for process in processes:
                process.terminate()
                try:
                    process.wait(timeout=30.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10.0)
        parity_summary = json.loads((parity_dir / "parity.json").read_text(encoding="utf-8"))
        rows = artifact_table(output_dir)
        billed = math.ceil(time.time() - start)
        document = {
            "schema": 1,
            "kind": "export-parity",
            "run_name": run_name,
            "commit": commit,
            "image_digest": digest,
            "llama_cpp_commit": LLAMA_CPP_COMMIT,
            "gguf_file": gguf_name,
            "seed": SEED,
            "dev_input": {"path": str(panel["path"]), "sha256": panel["sha256"]},
            "parity": parity_summary,
            "artifacts": rows,
            "billed_seconds": billed,
        }
        summary_dir = output_dir if gguf_name == DEFAULT_GGUF else parity_dir
        write_json(summary_dir / "export-summary.json", document)
        (summary_dir / "parity-table.txt").write_text(parity_table(document), encoding="utf-8")
        billing_record(
            "export-parity",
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
        volume.commit()


def parity_table(document: dict[str, Any]) -> str:
    parity = document["parity"]
    lines = ["system  exact@3"]
    for label in ("merged", "gguf"):
        data = parity["systems"][label]
        lines.append(f"{label:<8} {data['exact@3_hits']}/{parity['items']} ({100.0 * data['exact@3_rate']:.2f}%)")
    lines.append(f"delta merged-gguf: {parity['delta_points']:.2f} points")
    lines.append("")
    lines.append("file               bytes        sha256")
    for row in document["artifacts"]:
        lines.append(f"{row['file']:<18} {row['bytes']:>11}  {row['sha256'][:16]}")
    return "\n".join(lines) + "\n"


def print_export_summary(document: dict[str, Any]) -> None:
    print(parity_table(document), end="")


@app.local_entrypoint()
def main(
    adapter: str = "/mnt/halo/checkpoints/2a2dabedd5bf/initials-main-lr1/checkpoint-13241",
    run_name: str = "export-test",
    mode: str = "all",
    gguf: str = DEFAULT_GGUF,
) -> None:
    commit = modal_serve.repo_commit()
    if mode in ("all", "convert"):
        document = convert.remote(adapter, run_name, commit, training_image_digest(TRAINING_IMAGE_TAG))
        for row in document["artifacts"]:
            print(f"{row['file']} bytes={row['bytes']} sha256={row['sha256']}")
    if mode in ("all", "parity"):
        document = parity.remote(run_name, commit, modal_serve.image_digest(), gguf)
        print_export_summary(document)
        return
    if mode not in ("all", "convert", "parity"):
        raise ValueError("mode must be all, convert or parity")
