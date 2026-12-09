"""Modal launcher for serving, evaluation and checkpoint selection."""

import hashlib
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import modal

_HERE = Path(__file__).resolve()
# Locally this file sits in <repo>/competition/initials/scripts/; inside a Modal container it is /root/<name>.py.
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.initials.evaluation.decoding import parse_decode_mode  # noqa: E402
from competition.initials.evaluation.jsonl import write_json  # noqa: E402
from competition.initials.evaluation.server import free_port  # noqa: E402
from competition.initials.scripts import pick_checkpoint  # noqa: E402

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
BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
BASE_REVISION = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"
SEED = 42
VOLUME_ROOT = Path("/mnt/halo")
DATA_CACHE = VOLUME_ROOT / "data-cache"
PROCESSED_DIR = Path("/tmp/initials-data/processed")
GENERAL_PROMPTS = Path("/workspace/competition/initials/data/general_prompts.jsonl")
DATA_PYTHON_DEPS = DATA_CACHE / "python-deps"
DATA_PYTHON_REQUIREMENTS = ("pyarrow==24.0.0", "jinja2==3.1.6", "markupsafe==3.0.3")
RESULTS_ROOT = VOLUME_ROOT / "results"
PANEL_KEYS = {
    "dev": "dev",
    "tm1": "taskmaster1-test",
    "tm3": "taskmaster3-test",
    "imagine-test": "imagine-test",
    "spanish": "spanish-original-test",
}
EXACT_METRICS = ("exact_words@1", "exact_words@3", "exact_words@5")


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


def clean_name(value: str, field: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip())
    cleaned = cleaned.strip(".-")
    if not cleaned:
        raise ValueError(f"{field} must contain at least one letter or digit")
    return cleaned


def parse_panels(value: str | list[str]) -> list[str]:
    panels = value if isinstance(value, list) else [part.strip() for part in value.split(",")]
    panels = [panel for panel in panels if panel]
    unknown = [panel for panel in panels if panel not in PANEL_KEYS]
    if unknown:
        raise ValueError(f"unknown panels {unknown}; choose from {sorted(PANEL_KEYS)}")
    if len(set(panels)) != len(panels):
        raise ValueError(f"duplicate panels in {panels}")
    if not panels:
        raise ValueError("at least one panel is required")
    return panels


def parse_pool(value: str) -> str:
    pool = value.strip()
    if pool not in {"general", "constraint", "gsm8k"}:
        raise ValueError("pool must be general, constraint or gsm8k")
    return pool


def volume_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = VOLUME_ROOT / path
    try:
        path.relative_to(VOLUME_ROOT)
    except ValueError as error:
        raise ValueError(f"volume path must be under {VOLUME_ROOT}: {value}") from error
    return path


def model_tag(path: Path) -> str:
    parts = path.parts
    if path.name.startswith("checkpoint-") and len(parts) >= 2:
        return clean_name(f"{parts[-2]}-{path.name}", "model tag")
    return clean_name(path.name, "model tag")


def resolve_model(value: str) -> dict[str, Any]:
    if value == "base":
        return {"kind": "base", "tag": "base", "served_model": BASE_MODEL, "adapter": None, "spec": value}
    adapter = volume_path(value)
    return {
        "kind": "adapter",
        "tag": model_tag(adapter),
        "served_model": "adapter",
        "adapter": adapter,
        "spec": value,
    }


def vllm_launch_command(port: int, adapters: list[tuple[str, Path]] | None = None) -> list[str]:
    command = [
        "vllm",
        "serve",
        BASE_MODEL,
        "--revision",
        BASE_REVISION,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if adapters:
        modules = [f"{name}={path}" for name, path in adapters]
        command += ["--enable-lora", "--lora-modules", *modules, "--max-lora-rank", "64"]
        command += ["--max-loras", str(len(adapters))]
    command += ["--enable-auto-tool-choice", "--tool-call-parser", "gemma4"]
    return command


def wait_for_health(url: str, process: subprocess.Popen[Any], timeout: float = 1800.0) -> None:
    deadline = time.monotonic() + timeout
    target = url.rstrip("/") + "/health"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM exited with status {process.returncode}; see its server log")
        try:
            with urllib.request.urlopen(target, timeout=2.0) as response:
                if 200 <= response.status < 300:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(2.0)
    raise RuntimeError(f"vLLM did not become healthy within {timeout:.0f} seconds")


@contextmanager
def vllm_server(adapters: list[tuple[str, Path]], log_path: Path):
    port = free_port()
    command = vllm_launch_command(port, adapters)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = SERVE_PYTHONPATH
    print("command=" + " ".join(command), flush=True)
    with open(log_path, "wb") as log:
        process = subprocess.Popen(command, cwd="/workspace", stdout=log, stderr=subprocess.STDOUT, env=env)
        url = f"http://127.0.0.1:{port}"
        try:
            wait_for_health(url, process)
            yield url
        finally:
            process.terminate()
            try:
                process.wait(timeout=30.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10.0)


def subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    pythonpath = SERVE_PYTHONPATH
    if DATA_PYTHON_DEPS.is_dir():
        pythonpath += f":{DATA_PYTHON_DEPS}"
    env["PYTHONPATH"] = pythonpath
    return env


def data_python_install_command(target: Path) -> list[str]:
    return [
        "python",
        "-m",
        "pip",
        "install",
        "--no-cache-dir",
        "--only-binary=:all:",
        "--no-deps",
        "--target",
        str(target),
        *DATA_PYTHON_REQUIREMENTS,
    ]


def data_python_probe_command() -> list[str]:
    return ["python", "-c", "import jinja2, pyarrow; print(jinja2.__version__, pyarrow.__version__)"]


def data_python_available() -> bool:
    return subprocess.run(data_python_probe_command(), env=subprocess_env(), capture_output=True).returncode == 0


def ensure_data_python(log_dir: Path) -> None:
    if data_python_available():
        return
    if DATA_PYTHON_DEPS.exists():
        raise RuntimeError(f"cached Python dependency directory is present but unusable: {DATA_PYTHON_DEPS}")
    temporary = DATA_CACHE / f"python-deps-install-{socket.gethostname()}-{os.getpid()}"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.parent.mkdir(parents=True, exist_ok=True)
    result = run_logged(data_python_install_command(temporary), log_dir / "data-python-install")
    require_success(result, "data Python dependency install")
    try:
        temporary.rename(DATA_PYTHON_DEPS)
    except OSError as error:
        if not DATA_PYTHON_DEPS.is_dir():
            raise
        shutil.rmtree(temporary)
        if not data_python_available():
            raise RuntimeError(f"concurrent dependency install left {DATA_PYTHON_DEPS} unusable") from error
    if not data_python_available():
        raise RuntimeError(f"data Python dependencies do not import after installation into {DATA_PYTHON_DEPS}")


def run_logged(command: list[str], log_stem: Path, cwd: str = "/workspace") -> subprocess.CompletedProcess:
    log_stem.parent.mkdir(parents=True, exist_ok=True)
    print("command=" + " ".join(command), flush=True)
    result = subprocess.run(command, cwd=cwd, env=subprocess_env(), text=True, capture_output=True)
    log_stem.with_suffix(".stdout.log").write_text(result.stdout, encoding="utf-8")
    log_stem.with_suffix(".stderr.log").write_text(result.stderr, encoding="utf-8")
    if result.returncode:
        tail = (result.stderr or result.stdout)[-2000:]
        print(f"command exited {result.returncode}; tail follows\n{tail}", flush=True)
    return result


def require_success(result: subprocess.CompletedProcess, label: str) -> None:
    if result.returncode:
        raise RuntimeError(f"{label} exited {result.returncode}")


def data_build_commands(spanish: bool = False) -> list[tuple[list[str], str]]:
    commands = [
        (
            [
                "python",
                "-m",
                "competition.initials.data.build",
                "--cache",
                str(DATA_CACHE),
                "--output",
                str(PROCESSED_DIR),
            ],
            "data-build",
        )
    ]
    if spanish:
        commands.append(
            (
                [
                    "python",
                    "competition/initials/data/spanish/build.py",
                    "--cache",
                    str(DATA_CACHE),
                ],
                "spanish-build",
            )
        )
    return commands


def rebuild_data(log_dir: Path, spanish: bool = False) -> None:
    ensure_data_python(log_dir)
    for command, name in data_build_commands(spanish):
        require_success(run_logged(command, log_dir / name), name)


def panel_input(panel: str, processed_dir: Path = PROCESSED_DIR, cache_dir: Path = DATA_CACHE) -> dict[str, Any]:
    if panel not in PANEL_KEYS:
        raise ValueError(f"unknown panel {panel!r}")
    if panel == "spanish":
        manifest_path = cache_dir / "spanish" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        info = manifest["outputs"]["test"]
        path = cache_dir / "spanish" / info["path"]
    else:
        manifest_path = processed_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        info = manifest["splits"][PANEL_KEYS[panel]]
        path = processed_dir / info["path"]
    return {"panel": panel, "path": path, "sha256": info["sha256"], "rows": info["rows"]}


def evaluation_command(
    panel: dict[str, Any],
    served_model: str,
    endpoint: str,
    output_dir: Path,
    workers: int = 8,
    decode: str = "free",
    row_limit: int | None = None,
    wording: str = "",
) -> list[str]:
    command = [
        "python",
        "-m",
        "competition.initials.evaluation.run",
        "--model",
        served_model,
        "--seed",
        str(SEED),
        "--split",
        str(panel["panel"]),
        "--input-file",
        str(panel["path"]),
        "--input-sha256",
        str(panel["sha256"]),
        "--output-dir",
        str(output_dir),
        "--endpoint",
        endpoint,
        "--batch-size",
        "32",
        "--workers",
        str(workers),
        "--decode",
        parse_decode_mode(decode),
    ]
    if row_limit is not None:
        command += ["--max-items", str(row_limit)]
    if wording:
        command += ["--wording", wording]
    return command


def metric_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    return {
        metric: {"hits": bundle[metric]["hits"], "rate": bundle[metric]["rate"]}
        for metric in EXACT_METRICS
        if metric in bundle
    }


def summarize_panel(panel: dict[str, Any], summary_path: Path) -> dict[str, Any]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    scores = summary["scores"]
    wording = scores.get("by_wording", {})
    display = "new" if wording.get("new", {}).get("items") else "all"
    input_rows = int(summary.get("input", {}).get("rows", panel["rows"]))
    return {
        "panel": panel["panel"],
        "input": {"path": str(panel["path"]), "sha256": panel["sha256"], "rows": input_rows},
        "summary_path": str(summary_path),
        "display_wording": display,
        "decode": summary.get("decode", {}),
        "selection": summary.get("selection", {}),
        "metrics": {"all": metric_bundle(scores["all"]), "new": metric_bundle(wording.get("new", {}))},
        "by_wording_items": {key: value.get("items", 0) for key, value in sorted(wording.items())},
    }


def general_command(endpoint: str, tuned_model: str, output_dir: Path) -> list[str]:
    return [
        "python",
        "-m",
        "competition.initials.evaluation.general",
        "--input",
        str(GENERAL_PROMPTS),
        "--base-model",
        BASE_MODEL,
        "--tuned-model",
        tuned_model,
        "--output-dir",
        str(output_dir),
        "--seed",
        str(SEED),
        "--endpoint",
        endpoint,
        "--fail-drop",
        "2.0",
    ]


def distill_prompts_command(output_dir: Path) -> list[str]:
    return [
        "python",
        "-m",
        "competition.initials.data.distill_prompts",
        "--cache",
        str(DATA_CACHE),
        "--output-dir",
        str(output_dir),
    ]


def constraint_prompts_command(output_dir: Path) -> list[str]:
    return [
        "python",
        "-m",
        "competition.initials.data.constraint_prompts",
        "--cache",
        str(DATA_CACHE),
        "--output-dir",
        str(output_dir),
    ]


def gsm8k_prompts_command(output_dir: Path) -> list[str]:
    return [
        "python",
        "-m",
        "competition.initials.data.gsm8k_prompts",
        "--cache",
        str(DATA_CACHE),
        "--output-dir",
        str(output_dir),
    ]


def self_distill_command(input_path: Path, output_dir: Path, endpoint: str, pool: str = "general") -> list[str]:
    command = [
        "python",
        "-m",
        "competition.initials.scripts.self_distill",
        "--input",
        str(input_path),
        "--output-dir",
        str(output_dir),
        "--endpoint",
        endpoint,
        "--model",
        BASE_MODEL,
        "--revision",
        BASE_REVISION,
        "--tokenizer-dir",
        str(DATA_CACHE / "raw" / "nemotron-tokenizer"),
        "--workers",
        "64",
        "--batch-size",
        "256",
    ]
    pool = parse_pool(pool)
    if pool in {"constraint", "gsm8k"}:
        command += ["--samples", "4", "--temperature", "0.7", "--verify", pool]
    return command


def run_general(endpoint: str, tuned_model: str, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    result = run_logged(general_command(endpoint, tuned_model, output_dir), output_dir / "general")
    summary_path = output_dir / "summary.json"
    if not summary_path.is_file():
        raise RuntimeError(f"general check exited {result.returncode} before writing {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["returncode"] = result.returncode
    summary["summary_path"] = str(summary_path)
    return summary


def percent(rate: float) -> str:
    return f"{100.0 * rate:.2f}%"


def panel_table(document: dict[str, Any]) -> str:
    lines = ["panel            wording  items  exact@1   exact@3   exact@5"]
    for panel, data in sorted(document.get("panels", {}).items()):
        wording = data["display_wording"]
        metrics = data["metrics"].get(wording) or data["metrics"]["all"]
        items = data["by_wording_items"].get(wording, data["input"]["rows"])
        values = []
        for metric in EXACT_METRICS:
            value = metrics.get(metric, {"hits": 0, "rate": 0.0})
            values.append(f"{value['hits']}/{items} {percent(value['rate'])}")
        lines.append(f"{panel:<15}  {wording:<7}  {items:>5}  {values[0]:>15}  {values[1]:>15}  {values[2]:>15}")
    return "\n".join(lines)


def general_table(document: dict[str, Any]) -> str:
    general = document.get("general", {})
    categories = general.get("categories", {})
    if not categories:
        return "general            no categories"
    lines = ["general          base      tuned     drop"]
    for category, data in sorted(categories.items()):
        base = f"{data['base_hits']}/{data['items']} {percent(data['base_rate'])}"
        tuned = f"{data['tuned_hits']}/{data['items']} {percent(data['tuned_rate'])}"
        lines.append(f"{category:<15}  {base:>15}  {tuned:>15}  {data['drop_points']:>5.2f} points")
    return "\n".join(lines)


def summary_text(document: dict[str, Any]) -> str:
    return panel_table(document) + "\n\n" + general_table(document) + "\n"


def billing_record(kind: str, run_name: str, payload: dict[str, Any], label: str = "") -> None:
    Path("/mnt/halo/billing").mkdir(parents=True, exist_ok=True)
    label_part = f"-{clean_name(label, 'billing label')}" if label else ""
    name = time.strftime(f"{kind}-{run_name}{label_part}-%Y%m%dT%H%M%SZ", time.gmtime()) + ".json"
    Path("/mnt/halo/billing", name).write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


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


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=2 * 60 * 60)
def evaluate(
    model: str,
    panels: list[str],
    run_name: str,
    commit: str,
    digest: str,
    decode: str = "free",
    row_limit: int | None = None,
    wording: str = "",
) -> dict[str, Any]:
    start = time.time()
    for subdir in ("hf", "tmp", "billing"):
        (VOLUME_ROOT / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    run_name = clean_name(run_name, "run name")
    panels = parse_panels(panels)
    decode = parse_decode_mode(decode)
    if row_limit is not None and row_limit < 1:
        raise ValueError("row_limit must be positive")
    spec = resolve_model(model)
    if spec["adapter"] is not None and not (spec["adapter"] / "adapter_config.json").is_file():
        raise FileNotFoundError(f"adapter_config.json not found under {spec['adapter']}")
    result_tag = spec["tag"] if decode == "free" else clean_name(f"{spec['tag']}-{decode}", "result tag")
    output_dir = RESULTS_ROOT / run_name / result_tag
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"commit={commit}", flush=True)
    print(f"serve_image_digest={digest}", flush=True)
    print(f"results={output_dir}", flush=True)
    try:
        rebuild_data(output_dir / "setup", spanish="spanish" in panels)
        adapters = [] if spec["adapter"] is None else [("adapter", spec["adapter"])]
        panel_results: dict[str, Any] = {}
        with vllm_server(adapters, output_dir / "vllm.server.log") as endpoint:
            for panel_name in panels:
                panel = panel_input(panel_name)
                panel_dir = output_dir / panel_name
                result = run_logged(
                    evaluation_command(
                        panel,
                        spec["served_model"],
                        endpoint,
                        panel_dir,
                        decode=decode,
                        row_limit=row_limit,
                        wording=wording,
                    ),
                    panel_dir / "run",
                )
                require_success(result, f"{panel_name} evaluation")
                panel_results[panel_name] = summarize_panel(panel, panel_dir / "summary.json")
            general = run_general(endpoint, spec["served_model"], output_dir / "general")
        document: dict[str, Any] = {
            "schema": 1,
            "kind": "evaluation",
            "run_name": run_name,
            "commit": commit,
            "image_digest": digest,
            "seed": SEED,
            "decode": decode,
            "row_limit": row_limit,
            "wording": wording or "all",
            "model": {
                "spec": spec["spec"],
                "kind": spec["kind"],
                "tag": spec["tag"],
                "served_model": spec["served_model"],
                "base_model": BASE_MODEL,
                "base_revision": BASE_REVISION,
            },
            "panels": panel_results,
            "general": general,
        }
        billed = math.ceil(time.time() - start)
        document["billed_seconds"] = billed
        write_json(output_dir / "evaluation-summary.json", document)
        (output_dir / "summary.txt").write_text(summary_text(document), encoding="utf-8")
        billing_record(
            "eval",
            run_name,
            {
                "run_name": run_name,
                "model": spec["spec"],
                "commit": commit,
                "image_digest": digest,
                "billed_seconds": billed,
                "returncode": 0,
            },
            result_tag,
        )
        print(f"modal_billed_seconds={billed}", flush=True)
        return document
    finally:
        volume.commit()


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=2 * 60 * 60)
def distill(run_name: str, commit: str, digest: str, pool: str = "general") -> dict[str, Any]:
    start = time.time()
    for subdir in ("hf", "tmp", "billing"):
        (VOLUME_ROOT / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    run_name = clean_name(run_name, "run name")
    pool = parse_pool(pool)
    output_dir = VOLUME_ROOT / "distill" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"commit={commit}", flush=True)
    print(f"serve_image_digest={digest}", flush=True)
    print(f"results={output_dir}", flush=True)
    try:
        rebuild_data(output_dir / "setup")
        require_success(
            run_logged(distill_prompts_command(output_dir), output_dir / "distill-prompts"), "distill prompts"
        )
        input_path = output_dir / "distill-prompts.jsonl"
        if pool == "constraint":
            require_success(
                run_logged(constraint_prompts_command(output_dir), output_dir / "constraint-prompts"),
                "constraint prompts",
            )
            input_path = output_dir / "constraint-prompts.jsonl"
        elif pool == "gsm8k":
            require_success(
                run_logged(gsm8k_prompts_command(output_dir), output_dir / "gsm8k-prompts"),
                "gsm8k prompts",
            )
            input_path = output_dir / "gsm8k-prompts.jsonl"
        with vllm_server([], output_dir / "vllm.server.log") as endpoint:
            require_success(
                run_logged(self_distill_command(input_path, output_dir, endpoint, pool), output_dir / "self-distill"),
                "self distill",
            )
        stem = {"constraint": "general-cf", "gsm8k": "general-math"}.get(pool, "general-sd")
        manifest = json.loads((output_dir / f"{stem}.manifest.json").read_text(encoding="utf-8"))
        billed = math.ceil(time.time() - start)
        document: dict[str, Any] = {
            "schema": 1,
            "kind": "self-distill",
            "run_name": run_name,
            "commit": commit,
            "image_digest": digest,
            "seed": SEED,
            "pool": pool,
            "output_dir": str(output_dir),
            "manifest": manifest,
            "billed_seconds": billed,
        }
        write_json(output_dir / "distill-summary.json", document)
        billing_record(
            "distill",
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


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=2 * 60 * 60)
def pick(checkpoints: str, run_name: str, commit: str, digest: str) -> dict[str, Any]:
    start = time.time()
    for subdir in ("hf", "tmp", "billing"):
        (VOLUME_ROOT / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    run_name = clean_name(run_name, "run name")
    root = volume_path(checkpoints)
    if not root.is_dir():
        raise FileNotFoundError(f"checkpoint folder not found: {root}")
    checkpoint_dirs = pick_checkpoint.find_checkpoints(root)
    if not checkpoint_dirs:
        raise ValueError(f"no checkpoint-* directories under {root}")
    for checkpoint in checkpoint_dirs:
        if not (checkpoint / "adapter_config.json").is_file():
            raise FileNotFoundError(f"adapter_config.json not found under {checkpoint}")
    output_dir = RESULTS_ROOT / run_name / "pick" / root.name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"commit={commit}", flush=True)
    print(f"serve_image_digest={digest}", flush=True)
    print(f"results={output_dir}", flush=True)
    try:
        rebuild_data(output_dir / "setup")
        adapters = [(checkpoint.name, checkpoint) for checkpoint in checkpoint_dirs]
        results = []
        with vllm_server(adapters, output_dir / "vllm.server.log") as endpoint:
            panel = panel_input("dev")
            for checkpoint in checkpoint_dirs:
                panel_dir = output_dir / checkpoint.name
                result = run_logged(evaluation_command(panel, checkpoint.name, endpoint, panel_dir), panel_dir / "run")
                require_success(result, f"{checkpoint.name} dev evaluation")
                summary_path = panel_dir / "summary.json"
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                metric = summary["scores"]["all"][pick_checkpoint.METRIC]
                first = summary["scores"]["all"]["exact_words@1"]
                results.append(
                    {
                        "checkpoint": str(checkpoint),
                        "step": pick_checkpoint.checkpoint_step(checkpoint),
                        "summary_path": str(summary_path),
                        "exact_words@1": {"hits": first["hits"], "rate": first["rate"]},
                        pick_checkpoint.METRIC: {"hits": metric["hits"], "rate": metric["rate"]},
                    }
                )
        ranked = pick_checkpoint.rank_results(results)
        document: dict[str, Any] = {
            "schema": 1,
            "kind": "checkpoint-pick",
            "run_name": run_name,
            "commit": commit,
            "image_digest": digest,
            "seed": SEED,
            "metric": pick_checkpoint.METRIC,
            "checkpoint_root": str(root),
            "dev_file": str(panel["path"]),
            "dev_sha256": panel["sha256"],
            "checkpoints": ranked,
            "best": ranked[0],
        }
        billed = math.ceil(time.time() - start)
        document["billed_seconds"] = billed
        write_json(output_dir / "pick.json", document)
        billing_record(
            "pick",
            run_name,
            {
                "run_name": run_name,
                "checkpoints": str(root),
                "commit": commit,
                "image_digest": digest,
                "billed_seconds": billed,
                "returncode": 0,
            },
            root.name,
        )
        print(f"modal_billed_seconds={billed}", flush=True)
        return document
    finally:
        volume.commit()


def print_evaluation_summary(document: dict[str, Any]) -> None:
    print(summary_text(document), end="")


def print_distill_summary(document: dict[str, Any]) -> None:
    manifest = document["manifest"]
    print(f"output_dir={document['output_dir']}")
    for source, count in sorted(manifest["counts"]["written_by_source"].items()):
        print(f"rows {source} {count}")
    for source, reasons in sorted(manifest["counts"]["dropped_by_source_reason"].items()):
        for reason, count in sorted(reasons.items()):
            print(f"dropped {source} {reason} {count}")
    stem = manifest.get("output_stem", "general-sd")
    output = manifest["outputs"][stem]
    print(f"file {stem} rows={output['rows']} sha256={output['sha256']}")
    for name, info in sorted(manifest["outputs"]["splits"].items()):
        print(f"file {stem}-{name} rows={info['rows']} sha256={info['sha256']}")


def print_pick_summary(document: dict[str, Any]) -> None:
    best = document["best"]
    metric = document["metric"]
    print("checkpoint         step  exact@1         exact@3")
    for row in document["checkpoints"]:
        first = row["exact_words@1"]
        third = row[metric]
        print(
            f"{Path(row['checkpoint']).name:<15}  {row['step']:>4}  "
            f"{first['hits']} {percent(first['rate']):>8}  {third['hits']} {percent(third['rate']):>8}"
        )
    print(f"best={best['checkpoint']} step={best['step']} {metric}={best[metric]['rate']:.4f}")


@app.local_entrypoint()
def main(
    recipe: str = "competition/initials/recipes/pilot.yaml",
    mode: str = "preflight",
    model: str = "base",
    panels: str = "dev",
    run_name: str = "pilot",
    checkpoints: str = "",
    pool: str = "general",
    decode: str = "free",
    row_limit: int = 0,
    wording: str = "",
) -> None:
    commit = repo_commit()
    digest = image_digest()
    if mode == "preflight":
        raise SystemExit(preflight_serve.remote(recipe, commit, digest))
    if mode == "eval":
        document = evaluate.remote(
            model,
            parse_panels(panels),
            run_name,
            commit,
            digest,
            decode=parse_decode_mode(decode),
            row_limit=row_limit or None,
            wording=wording,
        )
        print_evaluation_summary(document)
        return
    if mode == "pick":
        if not checkpoints:
            raise ValueError("--checkpoints is required in pick mode")
        document = pick.remote(checkpoints, run_name, commit, digest)
        print_pick_summary(document)
        return
    if mode == "distill":
        document = distill.remote(run_name, commit, digest, parse_pool(pool))
        print_distill_summary(document)
        return
    raise ValueError("mode must be preflight, eval, pick or distill")
