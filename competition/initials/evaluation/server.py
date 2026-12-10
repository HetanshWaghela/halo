"""Launch and stop a local OpenAI-compatible model server."""

import json
import os
import shlex
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .client import models_url

MODEL_REVISION = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _adapter_base(model: str) -> str | None:
    config = Path(model) / "adapter_config.json"
    if not config.is_file():
        return None
    try:
        value = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    base = value.get("base_model_name_or_path")
    return str(base) if base else None


def vllm_command(model: str, base_model: str | None, port: int) -> tuple[list[str], str]:
    executable = shutil.which("vllm")
    if executable is None:
        raise RuntimeError("vllm is not on PATH; set VLLM_SERVER_URL or pass --server-command")
    adapter_base = base_model or _adapter_base(model)
    fixed_args = [
        "--revision",
        MODEL_REVISION,
        "--tokenizer-revision",
        MODEL_REVISION,
        "--logprobs-mode",
        "raw_logprobs",
    ]
    if adapter_base:
        command = [
            executable,
            "serve",
            adapter_base,
            *fixed_args,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--enable-lora",
            "--max-lora-rank",
            "64",
            "--lora-modules",
            f"initials={model}",
        ]
        return command, "initials"
    return [executable, "serve", model, *fixed_args, "--host", "127.0.0.1", "--port", str(port)], model


def expand_server_command(template: str, model: str, base_model: str | None, port: int) -> tuple[list[str], str]:
    values = {"model": model, "base_model": base_model or model, "port": str(port)}
    try:
        command = [part.format(**values) for part in shlex.split(template)]
    except KeyError as error:
        raise ValueError(f"unknown placeholder in --server-command: {error}") from error
    if not command:
        raise ValueError("--server-command is empty")
    return command, model


def wait_for_server(url: str, process: subprocess.Popen[Any], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    target = models_url(url)
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"model server exited with status {process.returncode}")
        try:
            with urllib.request.urlopen(target, timeout=2.0) as response:
                if 200 <= response.status < 300:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"model server did not become ready within {timeout:.0f} seconds")


@contextmanager
def managed_server(
    model: str,
    base_model: str | None,
    output_dir: Path,
    server_command: str | None = None,
    startup_timeout: float = 1800.0,
):
    """Start a server, yield ``(url, served_model_name)``, then stop it."""
    port = free_port()
    if server_command:
        command, served_model = expand_server_command(server_command, model, base_model, port)
    else:
        command, served_model = vllm_command(model, base_model, port)
    output_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = output_dir / "server.stdout.log"
    stderr_path = output_dir / "server.stderr.log"
    env = os.environ.copy()
    if os.environ.get("INITIALS_OFFLINE") == "1":
        # Only for runs whose model files are already cached; a clean image must be free to download them.
        env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"})
    with open(stdout_path, "wb") as stdout, open(stderr_path, "wb") as stderr:
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=env)
        url = f"http://127.0.0.1:{port}"
        try:
            wait_for_server(url, process, startup_timeout)
            yield url, served_model
        finally:
            process.terminate()
            try:
                process.wait(timeout=20.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10.0)
