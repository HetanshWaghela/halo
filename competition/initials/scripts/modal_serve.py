"""Modal launcher for serving, evaluation and checkpoint selection."""

import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import modal

_HERE = Path(__file__).resolve()
# Locally this file sits in <repo>/competition/initials/scripts/; inside a Modal container it is /root/<name>.py.
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.initials.data.contamination import PINNED_ROUND10_TRAINING_STAGE_SHA256  # noqa: E402
from competition.initials.evaluation._compat import build_prompt, letters_for  # noqa: E402
from competition.initials.evaluation.beam_runtime import (  # noqa: E402
    BeamOptions,
    BeamSession,
    EvaluationDeadlineExceeded,
    evaluate_beam_panel,
    reject_evaluation_deadline_passed,
)
from competition.initials.evaluation.beam_search import BeamCandidate  # noqa: E402
from competition.initials.evaluation.decoding import (  # noqa: E402
    letters_match,
    letters_prefix_match,
    parse_decode_mode,
)
from competition.initials.evaluation.jsonl import read_jsonl, sha256_file, write_json, write_jsonl  # noqa: E402
from competition.initials.evaluation.memory import MEMORY_MODES, build_name_rows  # noqa: E402
from competition.initials.evaluation.panels import (  # noqa: E402
    build_turk_corrected_panel,
    tm1_cai_rows_from_files,
    training_texts_from_files,
)
from competition.initials.evaluation.paper_noise import apply_paper_noise  # noqa: E402
from competition.initials.evaluation.prospective import (  # noqa: E402
    AUTHORSHIP_PANEL,
    EXPECTED_FRESH_SEAL_SHA256,
    MAIN_PANEL,
    eval_panel_hashes,
    manifest_file,
    verify_canonical_prospective_inputs,
    verify_eval_manifest,
    verify_fresh_eval_content,
    verify_seal,
    verify_seal_pin,
)
from competition.initials.evaluation.rerank import (  # noqa: E402
    DEFAULT_MIX_WEIGHT,
    parse_rank_mode,
    validate_rank_decode,
)
from competition.initials.evaluation.run import load_rows  # noqa: E402
from competition.initials.evaluation.server import free_port  # noqa: E402
from competition.initials.scripts import pick_checkpoint  # noqa: E402
from competition.initials.scripts.beam_eval import base_scores  # noqa: E402
from competition.initials.scripts.score_authorship import score_file  # noqa: E402

IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_NAME = "initials-halo-runs"
# The image's own PYTHONPATH carries Halo's vLLM patches, so the checkout goes in front of it, not instead of it.
SERVE_PYTHONPATH = "/workspace:/opt/vllm_patches:/opt/nccl_compat"
# Halo's training image ships Modal's client libraries; this one does not, so they go in a separate folder that only
# Modal's own runtime sees. The vLLM subprocess gets SERVE_PYTHONPATH without it, so nothing shadows vLLM's packages.
MODAL_CLIENT_DIR = "/opt/modal-client"
BEAM_DEPS_DIR = "/opt/beam-deps"
BEAM_PYTHON_REQUIREMENTS = ("accelerate==1.11.0", "peft==0.22.0")
ENV = {
    "PYTHONPATH": f"{SERVE_PYTHONPATH}:{MODAL_CLIENT_DIR}:{BEAM_DEPS_DIR}",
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
PROCESSED_DATA_ROOTS = {
    "v1": Path("/tmp/initials-data/processed"),
    "v2": Path("/tmp/initials-data/processed-v2"),
    "v3": Path("/tmp/initials-data/processed-v3"),
}
GENERAL_PROMPTS = Path("/workspace/competition/initials/data/general_prompts.jsonl")
GENERAL_INSTRUCTION_PROMPTS = Path("/workspace/competition/initials/data/general_instruction_prompts.jsonl")
GENERAL_INPUTS = {"all": GENERAL_PROMPTS, "instruction": GENERAL_INSTRUCTION_PROMPTS}
DATA_PYTHON_DEPS = DATA_CACHE / "python-deps"
DATA_PYTHON_REQUIREMENTS = ("pyarrow==24.0.0", "jinja2==3.1.6", "markupsafe==3.0.3")
RESULTS_ROOT = VOLUME_ROOT / "results"
PREPARED_EVAL_CACHE = DATA_CACHE / "eval-prepared"
GENERATED_REPLAY = VOLUME_ROOT / "distill" / "sd-v1" / "general-sd.jsonl"
TURK_MANIFEST = Path("/workspace/competition/initials/evaluation/turk.manifest.json")
PANEL_KEYS = {
    "dev": "dev",
    "tm1": "taskmaster1-test",
    "tm1-paper": "tm1-paper",
    "tm1-user2": "tm1-user2",
    "tm1-cai": "tm1-cai",
    "turk-corrected": "turk-corrected",
    "turk-noise": "turk-noise",
    "tm1-cai-noise": "tm1-cai-noise",
    "name-rows": "name-rows",
    "tm3": "taskmaster3-test",
    "imagine-test": "imagine-test",
    "spanish": "spanish-original-test",
    "turk": "turk",
    "gate300": "gate300",
    "gate300u": "gate300u",
    "gate600u": "gate600u",
    "gate300-aac": "gate300-aac",
    "val-long-u": "val-long-u",
    "val-everyday-u": "val-everyday-u",
    "val-short-u": "val-short-u",
    "fresh-main": "fresh-main",
    "fresh-authorship": "fresh-authorship",
}
CUSTOM_PANEL_INPUTS = {
    "fresh-main": (
        Path("submission/fresh/eval/main/model-input.jsonl"),
        Path("submission/fresh/eval/main/hidden-answers.jsonl"),
    ),
    "fresh-authorship": (
        Path("submission/fresh/eval/authorship/model-input.jsonl"),
        Path("submission/fresh/eval/authorship/hidden-answers.jsonl"),
    ),
}
REPO_VALIDATION_PANELS = {
    "gate300",
    "gate300u",
    "gate600u",
    "gate300-aac",
    "val-long-u",
    "val-everyday-u",
    "val-short-u",
}
VALIDATION_PANEL_MANIFEST = Path("competition/initials/evaluation/validation/validation-panels.manifest.json")
EXACT_METRICS = ("exact_words@1", "exact_words@3", "exact_words@5")
PROCESSED_CACHE_ROOT = VOLUME_ROOT / "processed-cache"
VLLM_CACHE_VOLUME = VOLUME_ROOT / "vllm-cache"
REPEAT_SEEDS = (42, 17, 73)
CANDIDATE_GRID_MODEL = "candidate"
PINNED_FRESH_ADAPTER = Path("/mnt/halo/adapters/round10/friday-instruction-tail/checkpoint-1024")
PINNED_FRESH_ADAPTER_SHA256 = {
    "adapter_config.json": "d2c239523cb0ab5078e6471693dacc006b721c01f434493d7e1fa30c49557410",
    "adapter_model.safetensors": "7e8c17b0174984f89546de06d92321bf6c29f2ef606317065b1d6a0250cd8560",
}
ADAPTER_WEIGHT_NAMES = ("adapter_model.safetensors", "adapter_model.bin")
REQUIRED_FRESH_FIX_COMMIT = "e4206805d5dea7cfc62fdd308981f117919cc7e4"
FRESH_LAUNCH_CLEAN_PATHS = ("competition/initials", "submission/fresh")
PINNED_FRESH_TAIL_FILE = Path("/mnt/halo/instruction-tail/friday-instruction-tail/tail.jsonl")
PINNED_FRESH_TRAINING_EXPOSURE_SHA256 = {
    "train.jsonl": PINNED_ROUND10_TRAINING_STAGE_SHA256["parent"],
    "general-sd.jsonl": PINNED_ROUND10_TRAINING_STAGE_SHA256["replay"],
    "tail.jsonl": PINNED_ROUND10_TRAINING_STAGE_SHA256["tail"],
}
NO_NOMINEE_EXPOSURE_STAGES = ("parent", "replay", "tail")
STAGE3_NO_NOMINEE_EXCLUSION = "stage 3 is excluded because it is not in the shipped weights"
FRESH_SMOKE_MIN_VALID_DRAWS = 32
H100_HOURLY_COST_USD = 4.29
BEAM_SMOKE_BUDGET_USD = 4.0
BEAM_SMOKE_ENTRY_OVERHEAD_SECONDS = 5.0
BEAM_SMOKE_BASE_PRIOR_REFERENCE_ROWS = 400
BEAM_SMOKE_BASE_PRIOR_UPPER_SECONDS = 144.0
MODAL_TIMEOUT_MARGIN_MINUTES = 8.0
MODAL_TIMEOUT_MARGIN_SECONDS = int(MODAL_TIMEOUT_MARGIN_MINUTES * 60)
TEACHER_BEAM_PANELS = frozenset({"gate600u", "gate300"})
VLLM_LORA_RANKS = (64, 128, 256, 320, 512)
DATA_INPUT_FILES = (
    "competition/initials/common/letters.py",
    "competition/initials/common/prompt.py",
    "competition/initials/evaluation/jsonl.py",
    "competition/initials/data/build.py",
    "competition/initials/data/contamination.py",
    "competition/initials/data/dialogues.py",
    "competition/initials/data/distill_split.py",
    "competition/initials/data/general.py",
    "competition/initials/data/general_prompts.jsonl",
    "competition/initials/data/noise.py",
    "competition/initials/data/sentences.py",
    "competition/initials/data/sources.lock",
    "competition/initials/data/spanish/build.py",
    "competition/initials/data/spanish/sources.lock",
)
DATA_INPUT_FILES_V2_EXTRA = (
    "competition/initials/data/build_v2.py",
    "competition/initials/data/dev_panel_v1_ids.json",
    "competition/initials/data/v2_sources.py",
    "competition/initials/evaluation/_compat.py",
    "competition/initials/evaluation/panels.py",
    "competition/initials/evaluation/text_units.py",
)
DATA_INPUT_FILES_V3_EXTRA = DATA_INPUT_FILES_V2_EXTRA + ("competition/initials/data/v3_cleaning.py",)
DATA_VERSIONS = ("v1", "v2", "v3")
GRID_PASS_THROUGH = {
    "decode": "decode",
    "row-limit": "row_limit",
    "wording": "wording",
    "draws": "draws",
    "temperature": "temperature",
    "top-k": "top_k",
    "top-p": "top_p",
    "min-p": "min_p",
    "prompt-variant": "prompt_variant",
    "repair-words": "repair_words",
    "rank": "rank",
    "mix-weight": "mix_weight",
    "score-base": "score_base",
    "score-candidates": "score_candidates",
    "repair-sim": "repair_sim",
    "repair-max-steps": "repair_max_steps",
    "beam-width": "beam_width",
    "base-prior": "base_prior",
    "correction-sim": "correction_sim",
    "correction-max-steps": "correction_max_steps",
    "memory": "memory_mode",
    "memory-bonus": "memory_bonus",
    "memory-store": "memory_store",
    "slip": "slip",
    "slip-threshold": "slip_threshold",
    "slip-penalty": "slip_penalty",
    "slip-beam-width": "slip_beam_width",
}
GRID_ENTRY_KEYS = {"model", "panels", "general", "general-input", "repeats", "data-version", *GRID_PASS_THROUGH}


@dataclass(frozen=True)
class EvaluationOptions:
    decode: str = "free"
    row_limit: int | None = None
    wording: str = ""
    draws: int = 8
    temperature: float = 0.7
    top_k: int = 0
    top_p: float = 0.9
    min_p: float = 0.0
    prompt_variant: str = "plain"
    repair_words: int = 0
    rank: str = "freq"
    mix_weight: float = DEFAULT_MIX_WEIGHT
    score_base: bool = False
    score_candidates: bool = False
    repair_sim: str = "none"
    repair_max_steps: int = 0
    beam_width: int = 32
    base_prior: float = 0.0
    correction_sim: str = "none"
    correction_max_steps: int = 3
    memory_mode: str = "none"
    memory_bonus: float = 0.0
    memory_store: str = ""
    slip: str = "off"
    slip_threshold: float = -0.684
    slip_penalty: float = 3.05
    slip_beam_width: int = 16


def print_timing(stage: str, start: float) -> float:
    elapsed = time.monotonic() - start
    print(f"timing stage={stage} seconds={elapsed:.3f}", flush=True)
    return elapsed


def validate_evaluation_options(options: EvaluationOptions) -> EvaluationOptions:
    parse_decode_mode(options.decode)
    if options.row_limit is not None and (
        not isinstance(options.row_limit, int) or isinstance(options.row_limit, bool) or options.row_limit < 1
    ):
        raise ValueError("row_limit must be a positive integer")
    if not isinstance(options.wording, str):
        raise ValueError("wording must be a string")
    if not isinstance(options.draws, int) or isinstance(options.draws, bool) or options.draws < 1:
        raise ValueError("draws must be a positive integer")
    if not isinstance(options.temperature, int | float) or isinstance(options.temperature, bool):
        raise ValueError("temperature must be a number")
    if float(options.temperature) < 0.0:
        raise ValueError("temperature must not be negative")
    if not isinstance(options.top_k, int) or isinstance(options.top_k, bool) or options.top_k < 0:
        raise ValueError("top_k must be a non-negative integer")
    if not isinstance(options.top_p, int | float) or isinstance(options.top_p, bool):
        raise ValueError("top_p must be a number")
    if not 0.0 < float(options.top_p) <= 1.0:
        raise ValueError("top_p must be greater than 0 and at most 1")
    if not isinstance(options.min_p, int | float) or isinstance(options.min_p, bool):
        raise ValueError("min_p must be a number")
    if not math.isfinite(float(options.min_p)) or not 0.0 <= float(options.min_p) <= 1.0:
        raise ValueError("min_p must be between 0 and 1")
    if options.prompt_variant not in {"plain", "instructed"}:
        raise ValueError("prompt_variant must be plain or instructed")
    if options.repair_words not in {0, 1, 2}:
        raise ValueError("repair_words must be 0, 1 or 2")
    parse_rank_mode(options.rank)
    validate_rank_decode(options.rank, options.decode)
    if not isinstance(options.mix_weight, int | float) or isinstance(options.mix_weight, bool):
        raise ValueError("mix_weight must be a number")
    if not math.isfinite(float(options.mix_weight)) or float(options.mix_weight) < 0:
        raise ValueError("mix_weight must be a finite non-negative number")
    if not isinstance(options.score_base, bool):
        raise ValueError("score_base must be true or false")
    if not isinstance(options.score_candidates, bool):
        raise ValueError("score_candidates must be true or false")
    if options.repair_sim not in {"none", "strategy1"}:
        raise ValueError("repair_sim must be none or strategy1")
    if not isinstance(options.beam_width, int) or isinstance(options.beam_width, bool) or options.beam_width < 1:
        raise ValueError("beam_width must be a positive integer")
    if not isinstance(options.base_prior, int | float) or isinstance(options.base_prior, bool):
        raise ValueError("base_prior must be a number")
    if not math.isfinite(float(options.base_prior)) or not 0.0 <= float(options.base_prior) <= 1.0:
        raise ValueError("base_prior must be between 0 and 1")
    if options.slip not in {"off", "on"}:
        raise ValueError("slip must be off or on")
    if options.slip == "on" and options.decode != "beam":
        raise ValueError("slip=on requires decode=beam")
    if not isinstance(options.slip_threshold, int | float) or isinstance(options.slip_threshold, bool):
        raise ValueError("slip_threshold must be a number")
    if not math.isfinite(float(options.slip_threshold)):
        raise ValueError("slip_threshold must be finite")
    if not isinstance(options.slip_penalty, int | float) or isinstance(options.slip_penalty, bool):
        raise ValueError("slip_penalty must be a number")
    if not math.isfinite(float(options.slip_penalty)) or float(options.slip_penalty) < 0:
        raise ValueError("slip_penalty must be a finite non-negative number")
    if (
        not isinstance(options.slip_beam_width, int)
        or isinstance(options.slip_beam_width, bool)
        or options.slip_beam_width < 1
    ):
        raise ValueError("slip_beam_width must be a positive integer")
    if options.decode == "beam" and options.rank != "seqlogprob":
        raise ValueError("decode=beam requires rank=seqlogprob because beam candidates are exact sequence scores")
    if options.correction_sim not in {"none", "monotone"}:
        raise ValueError("correction_sim must be none or monotone")
    if (
        not isinstance(options.correction_max_steps, int)
        or isinstance(options.correction_max_steps, bool)
        or options.correction_max_steps < 0
    ):
        raise ValueError("correction_max_steps must be a non-negative integer")
    if options.correction_sim != "none" and options.decode != "beam":
        raise ValueError("correction_sim=monotone requires decode=beam")
    if options.memory_mode not in MEMORY_MODES:
        raise ValueError("memory must be none, prompt, bonus or both")
    if options.memory_mode != "none" and options.decode != "beam":
        raise ValueError("memory modes require decode=beam")
    if not isinstance(options.memory_bonus, int | float) or isinstance(options.memory_bonus, bool):
        raise ValueError("memory_bonus must be a number")
    if not math.isfinite(float(options.memory_bonus)) or float(options.memory_bonus) < 0:
        raise ValueError("memory_bonus must be a finite non-negative number")
    if not isinstance(options.memory_store, str):
        raise ValueError("memory_store must be a string")
    if (
        not isinstance(options.repair_max_steps, int)
        or isinstance(options.repair_max_steps, bool)
        or options.repair_max_steps < 0
    ):
        raise ValueError("repair_max_steps must be a non-negative integer")
    return options


def number_tag(value: float) -> str:
    return format(value, ".12g")


def result_tag(spec: dict[str, Any], options: EvaluationOptions, seed: int = SEED) -> str:
    parts = [spec["tag"]]
    if options.decode != "free":
        parts.append(options.decode)
    if options.row_limit is not None:
        parts.append(f"rows{options.row_limit}")
    if options.wording:
        parts.append(f"wording-{options.wording}")
    if options.draws != 8:
        parts.append(f"draws{options.draws}")
    if float(options.temperature) != 0.7:
        parts.append(f"temperature{number_tag(float(options.temperature))}")
    if options.top_k:
        parts.append(f"topk{options.top_k}")
    if float(options.top_p) != 0.9:
        parts.append(f"topp{number_tag(float(options.top_p))}")
    if float(options.min_p):
        parts.append(f"minp{number_tag(float(options.min_p))}")
    if options.prompt_variant != "plain":
        parts.append(f"prompt-{options.prompt_variant}")
    if options.repair_words:
        parts.append(f"repair{options.repair_words}")
    if options.rank != "freq":
        parts.append(f"rank-{options.rank}")
    if float(options.mix_weight) != DEFAULT_MIX_WEIGHT:
        parts.append(f"mixw{number_tag(float(options.mix_weight))}")
    if options.score_candidates and not options.score_base:
        parts.append("scorecandidates")
    if options.score_base:
        parts.append("scorebase")
    if options.repair_sim != "none":
        parts.append(f"{options.repair_sim}{options.repair_max_steps}")
    if options.beam_width != 32:
        parts.append(f"beam{options.beam_width}")
    if float(options.base_prior):
        parts.append(f"baseprior{number_tag(float(options.base_prior))}")
    if options.correction_sim != "none":
        parts.append(f"{options.correction_sim}{options.correction_max_steps}")
    if options.memory_mode != "none":
        parts.append(f"memory-{options.memory_mode}")
    if float(options.memory_bonus):
        parts.append(f"memorybonus{number_tag(float(options.memory_bonus))}")
    if options.slip != "off":
        parts.append(f"slip{number_tag(float(options.slip_threshold))}")
        parts.append(f"slippen{number_tag(float(options.slip_penalty))}")
        if options.slip_beam_width != 16:
            parts.append(f"slipbeam{options.slip_beam_width}")
    if seed != SEED:
        parts.append(f"seed{seed}")
    return clean_name("-".join(parts), "result tag")


def workspace_root() -> Path:
    mounted = Path("/workspace/competition/initials")
    return Path("/workspace") if mounted.is_dir() else REPO_ROOT


def validate_data_version(value: str) -> str:
    if value not in DATA_VERSIONS:
        raise ValueError(f"data version must be one of {', '.join(DATA_VERSIONS)}")
    return value


def data_input_files(data_version: str = "v1") -> tuple[str, ...]:
    validate_data_version(data_version)
    if data_version == "v2":
        return DATA_INPUT_FILES + DATA_INPUT_FILES_V2_EXTRA
    if data_version == "v3":
        return DATA_INPUT_FILES + DATA_INPUT_FILES_V3_EXTRA
    return DATA_INPUT_FILES


def data_input_fingerprint(root: Path, data_version: str = "v1") -> str:
    entries = {}
    for relative in data_input_files(data_version):
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"data input is missing: {path}")
        entries[relative] = sha256_file(path)
    entries["/mnt/halo/distill/sd-v1/general-sd.jsonl"] = (
        sha256_file(GENERATED_REPLAY) if GENERATED_REPLAY.is_file() else "absent"
    )
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def data_cache_key(
    commit: str, root: Path, data_version: str = "v1", fingerprint: str | None = None
) -> tuple[str, str]:
    validate_data_version(data_version)
    lock_path = root / "competition/initials/data/sources.lock"
    lock_hash = sha256_file(lock_path)
    if fingerprint is None:
        fingerprint = data_input_fingerprint(root, data_version)
    return f"content-{data_version}-{fingerprint}", lock_hash


def processed_output_error(processed_dir: Path) -> str | None:
    manifest_path = processed_dir / "manifest.json"
    if not manifest_path.is_file():
        return f"missing {manifest_path}"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return f"unreadable {manifest_path}: {error}"
    for section in ("splits", "artifacts"):
        values = manifest.get(section, {})
        if not isinstance(values, dict):
            return f"manifest section {section} is not an object"
        for name, info in sorted(values.items()):
            if not isinstance(info, dict) or not info.get("path") or not info.get("sha256"):
                return f"manifest entry {section}.{name} is incomplete"
            path = processed_dir / str(info["path"])
            if not path.is_file():
                return f"missing {path}"
            if "bytes" in info and path.stat().st_size != int(info["bytes"]):
                return f"size mismatch for {path}"
            actual = sha256_file(path)
            if actual != str(info["sha256"]):
                return f"hash mismatch for {path}: expected {info['sha256']}, got {actual}"
    return None


def read_cache_metadata(cache_dir: Path) -> dict[str, Any] | None:
    path = cache_dir / "cache-metadata.json"
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def processed_cache_status(
    cache_dir: Path, commit: str, fingerprint: str, data_version: str = "v1"
) -> tuple[bool, str]:
    validate_data_version(data_version)
    metadata = read_cache_metadata(cache_dir)
    if metadata is None:
        return False, "missing-metadata"
    if metadata.get("data_version", "v1") != data_version:
        return False, "data-version-mismatch"
    if metadata.get("input_fingerprint") != fingerprint:
        return False, "input-fingerprint-mismatch"
    manifest_path = cache_dir / "processed" / "manifest.json"
    if not manifest_path.is_file() or sha256_file(manifest_path) != metadata.get("manifest_sha256"):
        return False, "manifest-hash-mismatch"
    error = processed_output_error(cache_dir / "processed")
    if error:
        return False, error
    return True, "hit"


def unique_name() -> str:
    return clean_name(f"{socket.gethostname()}-{os.getpid()}-{time.time_ns()}", "unique name")


def publish_cache(staging: Path, cache_dir: Path) -> bool:
    try:
        staging.rename(cache_dir)
        return True
    except OSError:
        if not cache_dir.is_dir():
            raise
    if cache_dir.is_dir() and staging.exists():
        shutil.rmtree(staging)
    return False


def copy_tree_atomic(source: Path, target: Path) -> dict[str, int]:
    copied_files = 0
    copied_bytes = 0
    if not source.exists():
        return {"files": 0, "bytes": 0}
    for path in sorted(item for item in source.rglob("*") if item.is_file() and ".copy-" not in item.name):
        relative = path.relative_to(source)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if (
            destination.is_file()
            and destination.stat().st_size == path.stat().st_size
            and sha256_file(destination) == sha256_file(path)
        ):
            continue
        temporary = destination.with_name(destination.name + ".copy-" + unique_name())
        shutil.copyfile(path, temporary)
        os.replace(temporary, destination)
        copied_files += 1
        copied_bytes += path.stat().st_size
    return {"files": copied_files, "bytes": copied_bytes}


def compile_cache_env(session_root: Path) -> dict[str, str]:
    return {
        "VLLM_CACHE_ROOT": str(session_root / "vllm"),
        "TORCHINDUCTOR_CACHE_DIR": str(session_root / "torchinductor"),
        "TRITON_CACHE_DIR": str(session_root / "triton"),
    }


def adapter_rank(path: Path) -> int:
    config_path = path / "adapter_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"adapter_config.json not found under {path}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"adapter config is not valid JSON: {config_path}") from error
    rank = config.get("r")
    if not isinstance(rank, int) or rank < 1:
        raise ValueError(f"adapter config has no positive integer r field: {config_path}")
    return rank


def repeat_seed(index: int) -> int:
    if index < len(REPEAT_SEEDS):
        return REPEAT_SEEDS[index]
    digest = hashlib.sha256(f"initials-repeat-seed:{index}".encode()).hexdigest()
    return int(digest[:8], 16)


def parse_grid_entry(value: Any, index: int) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"grid entry {index} must be an object")
    unknown = sorted(set(value) - GRID_ENTRY_KEYS)
    if unknown:
        raise ValueError(f"grid entry {index} has unknown options {unknown}")
    model = value.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f"grid entry {index} needs a non-empty model")
    if "panels" not in value:
        raise ValueError(f"grid entry {index} needs panels")
    panels_value = value["panels"]
    if isinstance(panels_value, list) and not all(isinstance(panel, str) for panel in panels_value):
        raise ValueError(f"grid entry {index} panels must be strings")
    panels = parse_panels(panels_value)
    general = value.get("general", True)
    if not isinstance(general, bool):
        raise ValueError(f"grid entry {index} general must be true or false")
    general_input = value.get("general-input", "all")
    if general_input not in GENERAL_INPUTS:
        raise ValueError(f"grid entry {index} general-input must be one of {', '.join(sorted(GENERAL_INPUTS))}")
    if not panels and not general:
        raise ValueError(f"grid entry {index} needs panels unless general is true")
    repeats = value.get("repeats", 1)
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        raise ValueError(f"grid entry {index} repeats must be a positive integer")
    data_version = value.get("data-version")
    if data_version is not None:
        if not isinstance(data_version, str):
            raise ValueError(f"grid entry {index} data-version must be one of {', '.join(DATA_VERSIONS)}")
        try:
            data_version = validate_data_version(data_version)
        except ValueError as error:
            raise ValueError(f"grid entry {index} data-version must be one of {', '.join(DATA_VERSIONS)}") from error
    options = {}
    for json_key, field in GRID_PASS_THROUGH.items():
        if json_key in value:
            options[field] = value[json_key]
    normalized = validate_evaluation_options(EvaluationOptions(**options))
    return {
        "model": model.strip(),
        "panels": panels,
        "general": general,
        "general_input": general_input,
        "repeats": repeats,
        "data_version": data_version,
        "options": dict(vars(normalized)),
    }


def parse_grid_document(document: Any, candidate: dict[str, str] | None = None) -> list[dict[str, Any]]:
    if not isinstance(document, dict):
        raise ValueError("grid file must contain a JSON object")
    unknown = sorted(set(document) - {"schema", "runs"})
    if unknown:
        raise ValueError(f"grid file has unknown fields {unknown}")
    if document.get("schema", 1) != 1:
        raise ValueError("grid schema must be 1")
    runs = document.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("grid file needs a non-empty runs list")
    entries = [parse_grid_entry(value, index + 1) for index, value in enumerate(runs)]
    entries = bind_candidate_adapter(entries, candidate)
    expand_grid_entries(entries)
    return entries


def load_grid(path: Path, candidate: dict[str, str] | None = None) -> list[dict[str, Any]]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"grid file is not valid JSON: {path}: {error}") from error
    return parse_grid_document(document, candidate=candidate)


def expand_grid_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    expanded = []
    seen_tags = {}
    for entry_index, entry in enumerate(entries, 1):
        options = validate_evaluation_options(EvaluationOptions(**entry["options"]))
        spec = resolve_grid_model(entry)
        override = entry.get("data_version")
        data_version = data_version_for_spec(
            spec,
            override,
            require_beam_resolution=options.decode == "beam",
        )
        for repeat_index in range(entry["repeats"]):
            seed = repeat_seed(repeat_index)
            tag = result_tag(spec, options, seed)
            if entry.get("general_input", "all") != "all":
                tag = clean_name(f"{tag}-general-{entry['general_input']}", "result tag")
            if data_version != "v1" or override is not None:
                tag = clean_name(f"{tag}-data-{data_version}", "result tag")
            if tag in seen_tags:
                raise ValueError(f"duplicate result tag {tag!r} in grid entries {seen_tags[tag]} and {entry_index}")
            seen_tags[tag] = entry_index
            expanded.append(
                {
                    **entry,
                    "position": len(expanded) + 1,
                    "data_version": data_version,
                    "data_version_override": override,
                    "entry_index": entry_index,
                    "repeat_index": repeat_index,
                    "repeat_number": repeat_index + 1,
                    "seed": seed,
                    "output_tag": tag,
                }
            )
    return expanded


def grid_adapters(expanded: list[dict[str, Any]]) -> tuple[list[tuple[str, Path]], int]:
    adapters: list[tuple[str, Path]] = []
    paths_by_name: dict[str, Path] = {}
    seen_paths = set()
    max_rank = 64
    for entry in expanded:
        spec = resolve_grid_model(entry)
        if spec["adapter"] is None or spec["adapter"] in seen_paths:
            continue
        seen_paths.add(spec["adapter"])
        rank = adapter_rank(spec["adapter"])
        max_rank = max(max_rank, rank)
        name = spec["tag"]
        if name in paths_by_name and paths_by_name[name] != spec["adapter"]:
            raise ValueError(f"duplicate adapter tag {name!r} for {paths_by_name[name]} and {spec['adapter']}")
        paths_by_name[name] = spec["adapter"]
        adapters.append((name, spec["adapter"]))
    return adapters, max_rank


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


def create_fresh_result_root(run_name: str) -> Path:
    """Create a run root atomically and refuse every existing output root."""
    root = RESULTS_ROOT / clean_name(run_name, "run name")
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        root.mkdir()
    except FileExistsError as error:
        raise RuntimeError(
            f"result root already exists; choose a new run name instead of overwriting: {root}"
        ) from error
    return root


class FreshGenerationAttemptRefused(RuntimeError):
    pass


FRESH_ATTEMPT_CLAIMS_DICT_NAME = "initials-fresh-attempt-claims"


def fresh_generation_attempt_claim_key(seal_sha256: str) -> str:
    return f"fresh-real-generation:{seal_sha256}"


def fresh_generation_attempt_claim_store() -> Any:
    return modal.Dict.from_name(FRESH_ATTEMPT_CLAIMS_DICT_NAME, create_if_missing=True)


def claim_fresh_generation_attempt(
    run_name: str,
    commit: str,
    digest: str,
    seal_sha256: str,
    claim_store: Any = None,
) -> dict[str, Any]:
    """Conditionally claim the single real fresh-generation attempt server-side."""
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    claim = {
        "schema": 1,
        "kind": "fresh-real-generation-claim",
        "run_name": run_name,
        "commit": commit,
        "image_digest": digest,
        "fresh_seal_sha256": seal_sha256,
        "utc_time": now,
    }
    store = fresh_generation_attempt_claim_store() if claim_store is None else claim_store
    key = fresh_generation_attempt_claim_key(seal_sha256)
    if not store.put(key, claim, skip_if_exists=True):
        raise FreshGenerationAttemptRefused(
            "the server-side fresh real-generation claim already exists for this seal; refusing another real pass"
        )
    return claim


def fresh_generation_attempt_marker_path() -> Path:
    return RESULTS_ROOT / "fresh-real-generation-attempt.json"


def _write_attempt_marker(path: Path, document: dict[str, Any], *, exclusive: bool) -> None:
    data = (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | (os.O_EXCL if exclusive else os.O_TRUNC)
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def acquire_fresh_generation_attempt(run_name: str, commit: str, digest: str, seal_sha256: str) -> dict[str, Any]:
    """Atomically claim the single real fresh-generation attempt in the results volume."""
    path = fresh_generation_attempt_marker_path()
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    document = {
        "schema": 1,
        "kind": "fresh-real-generation-attempt",
        "run_name": run_name,
        "commit": commit,
        "image_digest": digest,
        "fresh_seal_sha256": seal_sha256,
        "utc_time": now,
        "acquired_utc_time": now,
        "state": "acquired_before_generation",
        "input_accessed": False,
        "generation_started": False,
        "attempt_spent": True,
    }
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        _write_attempt_marker(path, document, exclusive=True)
    except FileExistsError as error:
        raise FreshGenerationAttemptRefused(
            f"the durable fresh real-generation attempt marker already exists at {path}; refusing another real pass"
        ) from error
    return document


def read_fresh_generation_attempt() -> dict[str, Any]:
    return json.loads(fresh_generation_attempt_marker_path().read_text(encoding="utf-8"))


def update_fresh_generation_attempt(run_name: str, state: str, **fields: Any) -> dict[str, Any]:
    """Move this run's durable attempt marker forward without erasing prior evidence."""
    path = fresh_generation_attempt_marker_path()
    document = read_fresh_generation_attempt()
    if document.get("run_name") != run_name:
        raise FreshGenerationAttemptRefused("the durable fresh attempt marker belongs to a different run")
    if document.get("state") in {"completed", "failed"}:
        raise FreshGenerationAttemptRefused("the durable fresh attempt marker is already terminal")
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if document.get("input_accessed") is True and fields.get("input_accessed") is False:
        fields = dict(fields)
        fields["input_accessed"] = True
    document.update(fields)
    document["state"] = state
    document[f"{state}_utc_time"] = now
    document["utc_time"] = now
    if state == "input_accessed":
        document["input_accessed"] = True
    if state == "started":
        document["generation_started"] = True
    _write_attempt_marker(path, document, exclusive=False)
    return document


def parse_panels(value: str | list[str]) -> list[str]:
    panels = value if isinstance(value, list) else [part.strip() for part in value.split(",")]
    panels = [panel for panel in panels if panel]
    if "tm1-paper" in panels:
        print("warning: tm1-paper is deprecated; use tm1-user2", flush=True)
        panels = ["tm1-user2" if panel == "tm1-paper" else panel for panel in panels]
    unknown = [panel for panel in panels if panel not in PANEL_KEYS]
    if unknown:
        raise ValueError(f"unknown panels {unknown}; choose from {sorted(PANEL_KEYS)}")
    if len(set(panels)) != len(panels):
        raise ValueError(f"duplicate panels in {panels}")
    return panels


def parse_pool(value: str) -> str:
    pool = value.strip()
    if pool not in {"general", "constraint", "gsm8k", "instruction"}:
        raise ValueError("pool must be general, constraint, gsm8k or instruction")
    return pool


def volume_path(value: str) -> Path:
    supplied = Path(value)
    if ".." in supplied.parts:
        raise ValueError(f"volume path must not contain '..': {value}")
    lexical = supplied if supplied.is_absolute() else VOLUME_ROOT / supplied
    resolved = lexical.resolve()
    try:
        resolved.relative_to(VOLUME_ROOT.resolve())
    except ValueError as error:
        raise ValueError(f"volume path must be under {VOLUME_ROOT}: {value}") from error
    return resolved


def model_tag(path: Path) -> str:
    parts = path.parts
    if path.name.startswith("checkpoint-") and len(parts) >= 2:
        return clean_name(f"{parts[-2]}-{path.name}", "model tag")
    return clean_name(path.name, "model tag")


def adapter_file_identity(adapter: Path, tag: str = "") -> dict[str, Any]:
    config = adapter / "adapter_config.json"
    if not config.is_file():
        raise FileNotFoundError(f"adapter config file is missing: {config}")
    weights = next((adapter / name for name in ADAPTER_WEIGHT_NAMES if (adapter / name).is_file()), None)
    if weights is None:
        raise FileNotFoundError(f"adapter weight file is missing under {adapter}")
    return {
        "path": str(adapter),
        "tag": tag or model_tag(adapter),
        "config_sha256": sha256_file(config),
        "weight_file": weights.name,
        "weight_sha256": sha256_file(weights),
    }


def adapter_identity_for_spec(spec: dict[str, Any]) -> dict[str, Any] | None:
    adapter = spec.get("adapter")
    if adapter is None:
        return None
    identity = adapter_file_identity(Path(adapter), str(spec.get("tag") or ""))
    candidate = spec.get("candidate_identity")
    if candidate is not None:
        expected_weight = str(candidate.get("adapter_sha256") or "").lower()
        expected_config = str(candidate.get("adapter_config_sha256") or "").lower()
        identity["expected_weight_sha256"] = expected_weight
        identity["expected_config_sha256"] = expected_config
        if identity["weight_sha256"] != expected_weight:
            raise ValueError(f"candidate adapter hash mismatch before generation for {adapter}")
        if identity["config_sha256"] != expected_config:
            raise ValueError(f"candidate adapter config hash mismatch before generation for {adapter}")
        if isinstance(candidate.get("training_data"), dict):
            identity["training_data"] = dict(candidate["training_data"])
    return identity


def write_adapter_identity(summary_path: Path, identity: dict[str, Any] | None) -> None:
    if identity is None:
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["adapter"] = dict(identity)
    write_json(summary_path, summary)


def resolve_model(value: str) -> dict[str, Any]:
    if value == "base":
        return {"kind": "base", "tag": "base", "served_model": BASE_MODEL, "adapter": None, "spec": value}
    adapter = volume_path(value)
    return {
        "kind": "adapter",
        "tag": model_tag(adapter),
        "served_model": model_tag(adapter),
        "adapter": adapter,
        "spec": value,
    }


def resolve_grid_model(entry: dict[str, Any]) -> dict[str, Any]:
    spec = resolve_model(entry["model"])
    identity = entry.get("candidate_identity")
    if identity is None:
        return spec
    tag = clean_name(str(identity["run_name"]), "candidate run name")
    return {**spec, "tag": tag, "served_model": tag, "candidate_identity": dict(identity)}


def candidate_run_name_binding(adapter: Path, run_name: str, standin: bool) -> dict[str, Any]:
    checkpoint_parent = adapter.parent.name if adapter.name.startswith("checkpoint-") else ""
    if standin:
        mechanism = "candidate_standin_override"
    elif checkpoint_parent and checkpoint_parent == run_name:
        mechanism = "checkpoint_parent_run_directory"
    elif checkpoint_parent:
        raise ValueError(
            f"candidate checkpoint parent run directory {checkpoint_parent!r} does not match "
            f"--candidate-run-name {run_name!r}; pass --candidate-standin for a copied stand-in"
        )
    else:
        raise ValueError(
            "candidate adapter path must be a checkpoint directory whose parent records the training run; "
            "pass --candidate-standin for a copied stand-in"
        )
    return {
        "mechanism": mechanism,
        "checkpoint_parent_run_name": checkpoint_parent,
        "standin_override_supplied": bool(standin),
    }


def candidate_adapter_input(
    run_name: str,
    adapter_path: str,
    adapter_sha256: str,
    adapter_config_sha256: str,
    standin: bool = False,
    data_path: str = "",
    data_sha256: str = "",
) -> dict[str, Any] | None:
    supplied = [bool(run_name), bool(adapter_path), bool(adapter_sha256), bool(adapter_config_sha256)]
    data_supplied = [bool(data_path), bool(data_sha256)]
    if not any(supplied):
        if standin:
            raise ValueError("--candidate-standin requires the candidate adapter inputs")
        if any(data_supplied):
            raise ValueError("--candidate-data-path and --candidate-data-sha256 require the candidate adapter inputs")
        return None
    if not all(supplied):
        raise ValueError(
            "--candidate-run-name, --candidate-adapter-path, --candidate-adapter-sha256 and "
            "--candidate-adapter-config-sha256 must be supplied together"
        )
    if not re.fullmatch(r"[0-9a-fA-F]{64}", adapter_sha256):
        raise ValueError("--candidate-adapter-sha256 must be 64 hexadecimal characters")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", adapter_config_sha256):
        raise ValueError("--candidate-adapter-config-sha256 must be 64 hexadecimal characters")
    cleaned_run_name = clean_name(run_name, "candidate run name")
    training_data = None
    if any(data_supplied):
        if not all(data_supplied):
            raise ValueError("--candidate-data-path and --candidate-data-sha256 must be supplied together")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", data_sha256):
            raise ValueError("--candidate-data-sha256 must be 64 hexadecimal characters")
        resolved_data = volume_path(data_path)
        training_data = {
            "path": str(resolved_data),
            "supplied_path": data_path,
            "sha256": data_sha256.lower(),
        }
    resolved = volume_path(adapter_path)
    if adapter_sha256.lower() == PINNED_FRESH_ADAPTER_SHA256["adapter_model.safetensors"]:
        raise ValueError("candidate adapter must not be identical to the pinned tail adapter")
    if resolved == PINNED_FRESH_ADAPTER.resolve():
        raise ValueError("candidate adapter path must not resolve to the pinned tail adapter")
    binding = candidate_run_name_binding(resolved, cleaned_run_name, standin)
    identity = {
        "run_name": cleaned_run_name,
        "adapter_path": str(resolved),
        "supplied_adapter_path": adapter_path,
        "resolved_adapter_path": str(resolved),
        "adapter_sha256": adapter_sha256.lower(),
        "adapter_config_sha256": adapter_config_sha256.lower(),
        "candidate_standin": bool(standin),
        "run_name_binding": dict(binding),
    }
    if training_data is not None:
        identity["training_data"] = training_data
    return identity


def bind_candidate_adapter(
    entries: list[dict[str, Any]], candidate: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    uses_candidate = any(entry.get("model") == CANDIDATE_GRID_MODEL for entry in entries)
    if not uses_candidate:
        if candidate is not None:
            raise ValueError("candidate adapter inputs were supplied, but the grid has no candidate model")
        return entries
    if candidate is None:
        raise ValueError(
            "grid model 'candidate' requires --candidate-run-name, --candidate-adapter-path, "
            "--candidate-adapter-sha256 and --candidate-adapter-config-sha256"
        )
    bound = []
    for entry in entries:
        copied = dict(entry)
        if copied.get("model") == CANDIDATE_GRID_MODEL:
            copied["model"] = candidate["adapter_path"]
            copied["candidate_identity"] = dict(candidate)
        bound.append(copied)
    return bound


def candidate_identity(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    identities = [dict(entry["candidate_identity"]) for entry in entries if "candidate_identity" in entry]
    if not identities:
        return None
    first = identities[0]
    if any(identity != first for identity in identities[1:]):
        raise ValueError("grid entries carry inconsistent candidate adapter identities")
    return first


def verify_candidate_adapter_file(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    if any(entry.get("model") == CANDIDATE_GRID_MODEL for entry in entries):
        raise ValueError("candidate adapter inputs were not bound before launch")
    identity = candidate_identity(entries)
    if identity is None:
        return None
    adapter = volume_path(identity["adapter_path"])
    if adapter == PINNED_FRESH_ADAPTER.resolve():
        raise ValueError("candidate adapter path must not resolve to the pinned tail adapter")
    binding = candidate_run_name_binding(
        adapter, str(identity["run_name"]), bool(identity.get("candidate_standin", False))
    )
    expected_config = str(identity.get("adapter_config_sha256") or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_config):
        raise ValueError("candidate identity is missing a 64-character adapter config SHA-256")
    config = adapter / "adapter_config.json"
    weights = adapter / "adapter_model.safetensors"
    if not config.is_file():
        raise FileNotFoundError(f"candidate adapter config file is missing: {config}")
    if not weights.is_file():
        raise FileNotFoundError(f"candidate adapter weight file is missing: {weights}")
    config_sha256 = sha256_file(config)
    if config_sha256 != expected_config:
        raise ValueError(f"candidate adapter config hash mismatch for {config}")
    actual = sha256_file(weights)
    if actual == PINNED_FRESH_ADAPTER_SHA256["adapter_model.safetensors"]:
        raise ValueError("candidate adapter must not be identical to the pinned tail adapter")
    if actual != identity["adapter_sha256"]:
        raise ValueError(f"candidate adapter hash mismatch for {weights}")
    training_data = candidate_training_data_binding(identity, "candidate adapter verification", required=False)
    training_data_pin = None
    if training_data is not None:
        data_path = volume_path(training_data["path"])
        if not data_path.is_file():
            raise FileNotFoundError(f"candidate stage-3 training data file is missing: {data_path}")
        data_sha256 = sha256_file(data_path)
        if data_sha256 != training_data["sha256"]:
            raise ValueError(f"candidate stage-3 training data hash mismatch for {data_path}")
        training_data_pin = {
            "path": str(data_path),
            "supplied_path": training_data["supplied_path"],
            "sha256": data_sha256,
        }
    for entry in entries:
        if "candidate_identity" in entry:
            entry["model"] = str(adapter)
            entry["candidate_identity"]["adapter_path"] = str(adapter)
            entry["candidate_identity"]["resolved_adapter_path"] = str(adapter)
            if training_data_pin is not None:
                entry["candidate_identity"]["training_data"] = dict(training_data_pin)
    result = {
        "run_name": identity["run_name"],
        "path": str(adapter),
        "supplied_path": str(identity.get("supplied_adapter_path") or identity["adapter_path"]),
        "resolved_path": str(adapter),
        "rank": adapter_rank(adapter),
        "run_name_binding": binding,
        "files": {
            "adapter_config.json": {"path": str(config), "sha256": config_sha256},
            "adapter_model.safetensors": {"path": str(weights), "sha256": actual},
        },
    }
    if training_data_pin is not None:
        result["training_data"] = training_data_pin
    return result


def supported_lora_rank(rank: int) -> int:
    for supported in VLLM_LORA_RANKS:
        if rank <= supported:
            return supported
    raise ValueError(f"adapter rank {rank} exceeds vLLM's largest supported LoRA rank 512")


def vllm_launch_command(
    port: int, adapters: list[tuple[str, Path]] | None = None, max_lora_rank: int = 64
) -> list[str]:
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
        command += [
            "--enable-lora",
            "--lora-modules",
            *modules,
            "--max-lora-rank",
            str(supported_lora_rank(max_lora_rank)),
        ]
        command += ["--max-loras", str(len(adapters))]
    command += [
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--logprobs-mode",
        "raw_logprobs",
    ]
    return command


def wait_for_health(
    url: str, process: subprocess.Popen[Any], timeout: float = 1800.0, evaluation_deadline: float | None = None
) -> None:
    deadline = time.monotonic() + timeout
    target = url.rstrip("/") + "/health"
    while time.monotonic() < deadline:
        reject_evaluation_deadline_passed(evaluation_deadline, "vLLM server startup")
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
def vllm_server(
    adapters: list[tuple[str, Path]], log_path: Path, max_lora_rank: int = 64, deadline: float | None = None
):
    port = free_port()
    command = vllm_launch_command(port, adapters, max_lora_rank=max_lora_rank)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    shared_cache = VLLM_CACHE_VOLUME / "shared"
    session_cache = VLLM_CACHE_VOLUME / "sessions" / unique_name()
    seed_start = time.monotonic()
    seeded = copy_tree_atomic(shared_cache, session_cache)
    print(
        f"compile-cache-seed files={seeded['files']} bytes={seeded['bytes']} "
        f"seconds={time.monotonic() - seed_start:.3f}",
        flush=True,
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = SERVE_PYTHONPATH
    env.update(compile_cache_env(session_cache))
    print("command=" + " ".join(command), flush=True)
    try:
        with open(log_path, "wb") as log:
            process = subprocess.Popen(command, cwd="/workspace", stdout=log, stderr=subprocess.STDOUT, env=env)
            url = f"http://127.0.0.1:{port}"
            try:
                wait_for_health(url, process, evaluation_deadline=deadline)
                yield url
            finally:
                process.terminate()
                try:
                    process.wait(timeout=30.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10.0)
    finally:
        if deadline is not None and time.monotonic() >= deadline:
            print("compile-cache-merge skipped=evaluation hard time cap fired", flush=True)
        else:
            merge_start = time.monotonic()
            merged = copy_tree_atomic(session_cache, shared_cache)
            print(
                f"compile-cache-merge files={merged['files']} bytes={merged['bytes']} "
                f"seconds={time.monotonic() - merge_start:.3f}",
                flush=True,
            )
        if session_cache.exists():
            shutil.rmtree(session_cache)


def subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    pythonpath = SERVE_PYTHONPATH
    if DATA_PYTHON_DEPS.is_dir():
        pythonpath += f":{DATA_PYTHON_DEPS}"
    env["PYTHONPATH"] = pythonpath
    return env


def beam_python_install_command(target: Path) -> list[str]:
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
        *BEAM_PYTHON_REQUIREMENTS,
    ]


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


def ensure_data_python(log_dir: Path, deadline: float | None = None) -> None:
    if data_python_available():
        return
    reject_evaluation_deadline_passed(deadline, "data Python dependency install")
    if DATA_PYTHON_DEPS.exists():
        raise RuntimeError(f"cached Python dependency directory is present but unusable: {DATA_PYTHON_DEPS}")
    temporary = DATA_CACHE / f"python-deps-install-{socket.gethostname()}-{os.getpid()}"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.parent.mkdir(parents=True, exist_ok=True)
    result = run_logged(
        data_python_install_command(temporary), log_dir / "data-python-install", **deadline_timeout_kwargs(deadline)
    )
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


def seconds_until_deadline(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    return max(0.001, deadline - time.monotonic())


def deadline_kwargs(deadline: float | None) -> dict[str, float]:
    return {"deadline": deadline} if deadline is not None else {}


def deadline_timeout_kwargs(deadline: float | None) -> dict[str, float]:
    return {"timeout": seconds_until_deadline(deadline)} if deadline is not None else {}


def run_logged(
    command: list[str], log_stem: Path, cwd: str = "/workspace", timeout: float | None = None
) -> subprocess.CompletedProcess:
    log_stem.parent.mkdir(parents=True, exist_ok=True)
    print("command=" + " ".join(command), flush=True)
    try:
        result = subprocess.run(
            command, cwd=cwd, env=subprocess_env(), text=True, capture_output=True, timeout=timeout
        )
    except subprocess.TimeoutExpired as error:
        stdout = error.stdout.decode(errors="replace") if isinstance(error.stdout, bytes) else error.stdout or ""
        stderr = error.stderr.decode(errors="replace") if isinstance(error.stderr, bytes) else error.stderr or ""
        log_stem.with_suffix(".stdout.log").write_text(stdout, encoding="utf-8")
        log_stem.with_suffix(".stderr.log").write_text(stderr, encoding="utf-8")
        raise EvaluationDeadlineExceeded(f"evaluation hard time cap fired inside {log_stem.name}") from error
    log_stem.with_suffix(".stdout.log").write_text(result.stdout, encoding="utf-8")
    log_stem.with_suffix(".stderr.log").write_text(result.stderr, encoding="utf-8")
    if result.returncode:
        tail = (result.stderr or result.stdout)[-2000:]
        print(f"command exited {result.returncode}; tail follows\n{tail}", flush=True)
    return result


def require_success(result: subprocess.CompletedProcess, label: str) -> None:
    if result.returncode:
        raise RuntimeError(f"{label} exited {result.returncode}")


def process_group_exists(process: subprocess.Popen[Any]) -> bool:
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def terminate_process_group(process: subprocess.Popen[Any]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    term_deadline = time.monotonic() + 10.0
    while True:
        if not process_group_exists(process):
            return
        remaining = term_deadline - time.monotonic()
        if remaining <= 0.0:
            break
        if process.poll() is None:
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=min(0.1, remaining))
        else:
            time.sleep(min(0.05, remaining))
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    kill_deadline = time.monotonic() + 5.0
    while True:
        remaining = kill_deadline - time.monotonic()
        if remaining <= 0.0 or not process_group_exists(process):
            return
        if process.poll() is None:
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=min(0.1, remaining))
        else:
            time.sleep(min(0.05, remaining))


def run_process_group_logged(
    command: list[str], log_path: Path, env: dict[str, str], cwd: str = "/workspace", timeout: float | None = None
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("command=" + " ".join(command), flush=True)
    with log_path.open("ab") as log:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired as error:
            terminate_process_group(process)
            raise EvaluationDeadlineExceeded(f"evaluation hard time cap fired inside {log_path.name}") from error


def spanish_build_command() -> list[str]:
    return [
        "python",
        "competition/initials/data/spanish/build.py",
        "--cache",
        str(DATA_CACHE),
    ]


def data_build_commands(
    spanish: bool = False, output_dir: Path = PROCESSED_DIR, data_version: str = "v1"
) -> list[tuple[list[str], str]]:
    validate_data_version(data_version)
    module = (
        "competition.initials.data.build_v2" if data_version in ("v2", "v3") else "competition.initials.data.build"
    )
    build_command = [
        "python",
        "-m",
        module,
        "--cache",
        str(DATA_CACHE),
        "--output",
        str(output_dir),
    ]
    if data_version == "v3":
        build_command.extend(["--data-version", "3"])
    commands = [(build_command, "data-build")]
    if spanish:
        commands.append((spanish_build_command(), "spanish-build"))
    return commands


def rebuild_data(
    log_dir: Path,
    spanish: bool = False,
    output_dir: Path = PROCESSED_DIR,
    data_version: str = "v1",
    deadline: float | None = None,
) -> None:
    ensure_data_python(log_dir, **deadline_kwargs(deadline))
    for command, name in data_build_commands(spanish, output_dir, data_version):
        reject_evaluation_deadline_passed(deadline, f"{name} subprocess")
        require_success(run_logged(command, log_dir / name, **deadline_timeout_kwargs(deadline)), name)


def spanish_output_error(cache_dir: Path = DATA_CACHE) -> str | None:
    manifest_path = cache_dir / "spanish" / "manifest.json"
    if not manifest_path.is_file():
        return f"missing {manifest_path}"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return f"unreadable {manifest_path}: {error}"
    outputs = manifest.get("outputs", {})
    for name in ("test", "trigram_train"):
        info = outputs.get(name)
        if not isinstance(info, dict) or not info.get("path") or not info.get("sha256"):
            return f"Spanish manifest output {name} is incomplete"
        path = cache_dir / "spanish" / str(info["path"])
        if not path.is_file():
            return f"missing {path}"
        if "bytes" in info and path.stat().st_size != int(info["bytes"]):
            return f"size mismatch for {path}"
        actual = sha256_file(path)
        if actual != str(info["sha256"]):
            return f"hash mismatch for {path}: expected {info['sha256']}, got {actual}"
    return None


def ensure_spanish_data(log_dir: Path) -> None:
    error = spanish_output_error()
    if error is None:
        print("spanish_data_status=hit", flush=True)
        return
    print(f"spanish_data_status=miss reason={error}", flush=True)
    ensure_data_python(log_dir)
    require_success(run_logged(spanish_build_command(), log_dir / "spanish-build"), "spanish data build")
    error = spanish_output_error()
    if error is not None:
        raise RuntimeError(f"freshly built Spanish data failed verification: {error}")


def prepare_processed_data(
    commit: str, log_dir: Path, spanish: bool = False, data_version: str = "v1", deadline: float | None = None
) -> Path:
    validate_data_version(data_version)
    data_start = time.monotonic()
    root = workspace_root()
    fingerprint = data_input_fingerprint(root, data_version)
    key, lock_hash = data_cache_key(commit, root, data_version, fingerprint)
    cache_dir = PROCESSED_CACHE_ROOT / key
    check_start = time.monotonic()
    hit, reason = processed_cache_status(cache_dir, commit, fingerprint, data_version)
    print(f"data_version={data_version} data_cache_key={key}", flush=True)
    print(f"data_cache_status={'hit' if hit else 'miss'} reason={reason}", flush=True)
    print_timing("cache-check", check_start)
    if hit:
        if spanish:
            ensure_spanish_data(log_dir)
        print_timing("data", data_start)
        return cache_dir / "processed"

    ensure_data_python(log_dir, **deadline_kwargs(deadline))
    staging = PROCESSED_CACHE_ROOT / ("building-" + unique_name())
    if staging.exists():
        shutil.rmtree(staging)
    rebuild_data(
        log_dir,
        spanish=spanish,
        output_dir=staging / "processed",
        data_version=data_version,
        **deadline_kwargs(deadline),
    )
    error = processed_output_error(staging / "processed")
    if error:
        raise RuntimeError(f"freshly built processed data failed verification: {error}")
    manifest_path = staging / "processed" / "manifest.json"
    metadata = {
        "schema": 1,
        "commit": commit,
        "data_version": data_version,
        "sources_lock_sha256": lock_hash,
        "input_fingerprint": fingerprint,
        "manifest_sha256": sha256_file(manifest_path),
    }
    write_json(staging / "cache-metadata.json", metadata)
    if cache_dir.exists():
        stale = cache_dir.with_name(cache_dir.name + ".stale-" + unique_name())
        with suppress(OSError):
            cache_dir.rename(stale)
    if not publish_cache(staging, cache_dir):
        hit, reason = processed_cache_status(cache_dir, commit, fingerprint, data_version)
        if not hit:
            raise RuntimeError(f"concurrently published processed data cache is invalid: {reason}")
    print_timing("data", data_start)
    return cache_dir / "processed"


def prepare_panel_command(
    manifest_path: Path, cache_dir: Path, split: str, training_files: list[Path] | None = None
) -> list[str]:
    command = [
        "python",
        "-m",
        "competition.initials.evaluation.prepare",
        "--manifest",
        str(manifest_path),
        "--cache",
        str(cache_dir),
        "--split",
        split,
    ]
    for training_file in training_files or []:
        command += ["--training-file", str(training_file)]
    return command


def _write_runtime_rows(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(path, rows)
    return {"path": str(path), "sha256": sha256_file(path), "rows": len(rows)}


def default_training_files(processed_dir: Path) -> list[Path]:
    return [path for path in (processed_dir / "train.jsonl", processed_dir / "general-sd.jsonl") if path.is_file()]


def prepared_eval_cache(data_version: str = "v1") -> Path:
    validate_data_version(data_version)
    if data_version == "v1":
        return PREPARED_EVAL_CACHE
    return PREPARED_EVAL_CACHE.with_name(f"{PREPARED_EVAL_CACHE.name}-{data_version}")


def prepare_runtime_panels(panels: list[str], processed_dir: Path, data_version: str = "v1") -> None:
    prepared_cache = prepared_eval_cache(data_version)
    inputs = prepared_cache / "inputs"
    needed = set(panels) - set(CUSTOM_PANEL_INPUTS)
    training_files = default_training_files(processed_dir)
    training_texts = training_texts_from_files(training_files) if training_files else set()
    if "tm1-cai-noise" in needed:
        needed.add("tm1-cai")
    if "turk-noise" in needed:
        needed.add("turk")
    if "tm1-cai" in needed:
        rows = tm1_cai_rows_from_files(
            DATA_CACHE / "raw" / "taskmaster1" / "self-dialogs.json",
            DATA_CACHE / "raw" / "taskmaster1" / "test.csv",
            training_texts,
        )
        _write_runtime_rows(inputs / "tm1-cai.jsonl", rows)
    if "turk-corrected" in needed:
        build_turk_corrected_panel(prepared_cache, inputs / "turk-corrected.jsonl", training_texts)
    if "tm1-cai-noise" in needed:
        rows = read_jsonl(inputs / "tm1-cai.jsonl")
        noisy, stats = apply_paper_noise(rows, seed=42)
        info = _write_runtime_rows(inputs / "tm1-cai-noise.jsonl", noisy)
        write_json(inputs / "tm1-cai-noise.stats.json", {**info, **stats})
    if "turk-noise" in needed:
        rows = read_jsonl(
            Path(str(panel_input("turk", processed_dir=processed_dir, data_version=data_version)["path"]))
        )
        noisy, stats = apply_paper_noise(rows, seed=42)
        info = _write_runtime_rows(inputs / "turk-noise.jsonl", noisy)
        write_json(inputs / "turk-noise.stats.json", {**info, **stats})
    if "name-rows" in needed:
        dev_rows = read_jsonl(
            Path(str(panel_input("dev", processed_dir=processed_dir, data_version=data_version)["path"]))
        )
        tm1_rows = read_jsonl(
            Path(str(panel_input("tm1", processed_dir=processed_dir, data_version=data_version)["path"]))
        )
        rows = build_name_rows(dev_rows, tm1_rows)
        info = _write_runtime_rows(inputs / "name-rows.jsonl", rows)
        write_json(
            inputs / "name-rows.stats.json",
            {
                **info,
                "selection": "new-wording rows whose target has a capitalised detail absent from the conversation",
                "source_panels": ["dev", "tm1"],
            },
        )


def prepare_evaluation_panels(
    panels: list[str], processed_dir: Path, log_dir: Path, data_version: str = "v1", deadline: float | None = None
) -> None:
    prepared_cache = prepared_eval_cache(data_version)
    if "tm1-user2" in panels or "tm1-paper" in panels:
        reject_evaluation_deadline_passed(deadline, "tm1 panel preparation")
        require_success(
            run_logged(
                prepare_panel_command(processed_dir / "manifest.json", prepared_cache, "tm1-user2"),
                log_dir / "prepare-tm1-paper",
                **deadline_timeout_kwargs(deadline),
            ),
            "tm1-user2 preparation",
        )
    if "turk" in panels or "turk-noise" in panels:
        reject_evaluation_deadline_passed(deadline, "Turk panel preparation")
        require_success(
            run_logged(
                prepare_panel_command(TURK_MANIFEST, prepared_cache, "turk", default_training_files(processed_dir)),
                log_dir / "prepare-turk",
                **deadline_timeout_kwargs(deadline),
            ),
            "turk preparation",
        )
    prepare_runtime_panels(panels, processed_dir, data_version)


def validation_panel_file(panel: str) -> tuple[Path, dict[str, Any]]:
    manifest_path = workspace_root() / VALIDATION_PANEL_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    filename = f"{panel}.jsonl"
    files = manifest.get("files") or {}
    if filename not in files:
        raise ValueError(f"{manifest_path} has no pin for validation panel {panel!r}")
    info = dict(files[filename])
    path = manifest_path.parent / str(info["path"])
    return path, info


def grid_has_fresh_panels(entries: list[dict[str, Any]]) -> bool:
    return any(panel in CUSTOM_PANEL_INPUTS for entry in entries for panel in entry.get("panels", []))


def candidate_training_data_binding(
    identity: dict[str, Any], context: str, *, required: bool
) -> dict[str, str] | None:
    data = identity.get("training_data")
    if data is None:
        if required:
            raise ValueError(f"{context} requires candidate stage-3 training data path and SHA-256")
        return None
    if not isinstance(data, dict):
        raise ValueError(f"{context} candidate training data binding must be an object")
    data_path = str(data.get("path") or "")
    data_sha256 = str(data.get("sha256") or "").lower()
    if not data_path or not re.fullmatch(r"[0-9a-f]{64}", data_sha256):
        raise ValueError(f"{context} candidate training data binding needs a path and 64-character SHA-256")
    return {
        "path": data_path,
        "supplied_path": str(data.get("supplied_path") or data_path),
        "sha256": data_sha256,
    }


def validate_fresh_adapter_pin(entries: list[dict[str, Any]]) -> None:
    if not grid_has_fresh_panels(entries):
        return
    adapter_models = sorted(
        {
            str(entry.get("model", ""))
            for entry in entries
            if entry.get("model") != "base" and any(panel in CUSTOM_PANEL_INPUTS for panel in entry.get("panels", []))
        }
    )
    if str(PINNED_FRESH_ADAPTER) not in adapter_models:
        raise ValueError(f"fresh evaluation requires the pinned trained adapter {PINNED_FRESH_ADAPTER}")
    if len(adapter_models) > 2:
        raise ValueError(
            "fresh evaluation may carry at most the pinned tail and one candidate adapter; "
            f"got {', '.join(adapter_models)}"
        )
    for entry in entries:
        identity = entry.get("candidate_identity")
        if isinstance(identity, dict) and any(panel in CUSTOM_PANEL_INPUTS for panel in entry.get("panels", [])):
            candidate_training_data_binding(identity, "fresh candidate evaluation", required=True)


def fresh_no_nominee_reporting_metadata() -> dict[str, Any]:
    return {
        "nominee": None,
        "promotion_endpoint": "not_applicable",
        "reporting_mode": "no_nominee",
        "exposure_union": {
            "stages": list(NO_NOMINEE_EXPOSURE_STAGES),
            "excluded": [{"stage": "stage3", "reason": STAGE3_NO_NOMINEE_EXCLUSION}],
        },
    }


def _fresh_entry_role(entry: dict[str, Any]) -> str:
    options = EvaluationOptions(**entry["options"])
    return fresh_generation_system(resolve_grid_model(entry), options)


def validate_no_nominee_fresh_grid(entries: list[dict[str, Any]]) -> None:
    if not grid_has_fresh_panels(entries):
        raise ValueError("--no-nominee requires the pinned fresh grid panels")
    if len(entries) != 3:
        raise ValueError(f"--no-nominee requires exactly three grid entries, got {len(entries)}")
    if any(entry.get("model") == CANDIDATE_GRID_MODEL or "candidate_identity" in entry for entry in entries):
        raise ValueError("a candidate is not allowed in --no-nominee mode")
    expected = {
        "tail": {"decode": "filter", "rank": "seqlogprob", "prompt_variant": "plain", "adapter": True},
        "four-shot-base": {"decode": "filter", "rank": "seqlogprob", "prompt_variant": "instructed", "adapter": False},
        "constrained-base": {"decode": "regex", "rank": "freq", "prompt_variant": "instructed", "adapter": False},
    }
    seen = set()
    for index, entry in enumerate(entries, 1):
        role = _fresh_entry_role(entry)
        if role not in expected:
            raise ValueError(f"--no-nominee grid entry {index} is an extra or dummy system: {role}")
        if role in seen:
            raise ValueError(f"--no-nominee grid duplicates the {role} system")
        seen.add(role)
        options = EvaluationOptions(**entry["options"])
        spec = resolve_grid_model(entry)
        required = expected[role]
        if (
            options.decode != required["decode"]
            or options.rank != required["rank"]
            or options.prompt_variant != required["prompt_variant"]
            or (spec.get("adapter") is not None) != required["adapter"]
        ):
            raise ValueError(f"--no-nominee grid entry {index} does not match the pinned {role} system")
        if role == "tail" and Path(spec["adapter"]) != PINNED_FRESH_ADAPTER.resolve():
            raise ValueError("--no-nominee grid tail entry does not use the pinned adapter")
        if entry.get("panels") != ["fresh-main", "fresh-authorship"]:
            raise ValueError("--no-nominee grid entries must run fresh-main and fresh-authorship in that order")
        if entry.get("general") is not False or int(entry.get("repeats", 0)) != 3:
            raise ValueError("--no-nominee grid entries must disable general evaluation and use three repeats")
        if str(entry.get("data_version")) != "v3":
            raise ValueError("--no-nominee grid entries must pin data-version v3")
        pinned_values = {
            "draws": 128,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "row_limit": None,
            "wording": "",
            "repair_words": 0,
            "repair_sim": "none",
            "repair_max_steps": 0,
            "mix_weight": 1.0,
            "score_base": False,
            "score_candidates": False,
        }
        for field, wanted in pinned_values.items():
            if getattr(options, field) != wanted:
                raise ValueError(f"--no-nominee grid entry {index} changes pinned {field}")
    missing = sorted(set(expected) - seen)
    if missing:
        raise ValueError(f"--no-nominee grid is missing systems: {', '.join(missing)}")


def validate_fresh_seal_argument(value: str) -> str:
    pin = str(value or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", pin):
        raise ValueError("--fresh-seal-sha256 must be 64 hexadecimal characters")
    if pin != EXPECTED_FRESH_SEAL_SHA256:
        raise ValueError("--fresh-seal-sha256 does not match the pinned reporting seal")
    return pin


def verify_pinned_fresh_adapter_files() -> dict[str, Any]:
    verified = {}
    for name, expected in PINNED_FRESH_ADAPTER_SHA256.items():
        path = PINNED_FRESH_ADAPTER / name
        if not path.is_file():
            raise FileNotFoundError(f"pinned fresh adapter file is missing: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"pinned fresh adapter hash mismatch for {path}")
        verified[name] = {"path": str(path), "sha256": actual}
    return {"path": str(PINNED_FRESH_ADAPTER), "files": verified}


def _git_output(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def verify_launch_checkout_contains_required_fix(root: Path) -> None:
    try:
        _git_output(root, "merge-base", "--is-ancestor", REQUIRED_FRESH_FIX_COMMIT, "HEAD")
    except RuntimeError as error:
        raise RuntimeError(
            f"launch checkout must contain the fresh-launch fixes at {REQUIRED_FRESH_FIX_COMMIT}"
        ) from error


def verify_fresh_tree_tracked_clean(root: Path) -> None:
    missing = [str(root / relative) for relative in FRESH_LAUNCH_CLEAN_PATHS if not (root / relative).is_dir()]
    if missing:
        raise FileNotFoundError(f"fresh launch directories are missing: {', '.join(missing)}")
    status = _git_output(
        root,
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=normal",
        "--",
        *FRESH_LAUNCH_CLEAN_PATHS,
    )
    if status:
        raise RuntimeError(
            "competition/initials and submission/fresh must be clean and committed before a fresh evaluation launch"
        )


def verify_fresh_launch_preconditions(root: Path, fresh_seal_sha256: str = "") -> dict[str, Any]:
    verify_launch_checkout_contains_required_fix(root)
    seal_path = root / "submission" / "fresh" / "SEAL.json"
    if fresh_seal_sha256:
        verify_seal_pin(seal_path, validate_fresh_seal_argument(fresh_seal_sha256))
    else:
        verify_seal(seal_path)
    manifest = verify_eval_manifest(root)
    if fresh_seal_sha256 and str((manifest.get("seal") or {}).get("sha256") or "").lower() != EXPECTED_FRESH_SEAL_SHA256:
        raise ValueError("eval manifest seal hash does not match the pinned reporting seal")
    if fresh_seal_sha256:
        verify_canonical_prospective_inputs(root)
        eval_root = root / "submission" / "fresh" / "eval"
        verify_fresh_eval_content(
            eval_root / "main" / "model-input.jsonl",
            eval_root / "main" / "hidden-answers.jsonl",
            eval_root / "authorship" / "model-input.jsonl",
            eval_root / "authorship" / "hidden-answers.jsonl",
            eval_root / "authorship" / "scoring-input.jsonl",
            strict_sealed_shape=True,
        )
    verify_fresh_tree_tracked_clean(root)
    return manifest


def fresh_grid_has_candidate(entries: list[dict[str, Any]]) -> bool:
    for entry in entries:
        if not any(panel in CUSTOM_PANEL_INPUTS for panel in entry.get("panels", [])):
            continue
        if entry.get("model") == CANDIDATE_GRID_MODEL or "candidate_identity" in entry:
            return True
        spec = resolve_grid_model(entry)
        if spec.get("adapter") is not None and Path(spec["adapter"]) != PINNED_FRESH_ADAPTER.resolve():
            return True
    return False


def prepare_grid_launch(
    grid_path: Path,
    root: Path,
    candidate: dict[str, str] | None = None,
    *,
    no_nominee: bool = False,
    fresh_seal_sha256: str = "",
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    entries = load_grid(grid_path, candidate=candidate)
    validate_fresh_adapter_pin(entries)
    if no_nominee:
        validate_no_nominee_fresh_grid(entries)
    fresh_panels = grid_has_fresh_panels(entries)
    candidate_free_fresh = fresh_panels and not fresh_grid_has_candidate(entries)
    if candidate_free_fresh and not no_nominee:
        raise ValueError("a candidate-free fresh grid requires explicit --no-nominee reporting mode")
    if fresh_panels and no_nominee and not fresh_seal_sha256:
        raise ValueError("--fresh-seal-sha256 is required for the no-nominee fresh run")
    if fresh_panels and fresh_seal_sha256:
        fresh_manifest = verify_fresh_launch_preconditions(root, fresh_seal_sha256=fresh_seal_sha256)
    else:
        fresh_manifest = verify_fresh_launch_preconditions(root) if fresh_panels else None
    return entries, fresh_manifest


def panel_input(
    panel: str,
    processed_dir: Path = PROCESSED_DIR,
    cache_dir: Path = DATA_CACHE,
    data_version: str = "v1",
    fresh_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if panel not in PANEL_KEYS:
        raise ValueError(f"unknown panel {panel!r}")
    prepared_cache = prepared_eval_cache(data_version)
    if panel in CUSTOM_PANEL_INPUTS:
        input_relative, answers_relative = CUSTOM_PANEL_INPUTS[panel]
        path = workspace_root() / input_relative
        answers_path = workspace_root() / answers_relative
        missing = [str(candidate) for candidate in (path, answers_path) if not candidate.is_file()]
        if missing:
            raise FileNotFoundError(
                "fresh prospective inputs are missing: "
                + ", ".join(missing)
                + "; run python -m competition.initials.scripts.prepare_prospective_inputs after sealing and commit the outputs"
            )
        input_sha256 = sha256_file(path)
        answers_sha256 = sha256_file(answers_path)
        with open(path, encoding="utf-8") as handle:
            row_count = sum(1 for _ in handle)
        if fresh_manifest is not None:
            expected = eval_panel_hashes(fresh_manifest, panel)
            if input_sha256 != expected["input_sha256"]:
                raise ValueError(f"{panel} input hash does not match the sealed eval manifest")
            if answers_sha256 != expected["answers_sha256"]:
                raise ValueError(f"{panel} hidden-answer hash does not match the sealed eval manifest")
            if row_count != int(expected["rows"]):
                raise ValueError(f"{panel} row count does not match the sealed eval manifest")
        return {
            "panel": panel,
            "path": path,
            "sha256": input_sha256,
            "rows": row_count,
            "answers_path": answers_path,
            "answers_sha256": answers_sha256,
        }
    if panel in REPO_VALIDATION_PANELS:
        path, info = validation_panel_file(panel)
    elif panel in {"tm1-paper", "tm1-user2", "turk"}:
        prepared_path = prepared_cache / "prepared.json"
        prepared = json.loads(prepared_path.read_text(encoding="utf-8"))
        info = prepared["splits"][PANEL_KEYS[panel]]
        path = Path(str(info["path"]))
    elif panel in {"tm1-cai", "turk-corrected", "turk-noise", "tm1-cai-noise", "name-rows"}:
        path = prepared_cache / "inputs" / f"{panel}.jsonl"
        with open(path, encoding="utf-8") as handle:
            row_count = sum(1 for _ in handle)
        info = {"sha256": sha256_file(path), "rows": row_count}
    elif panel == "spanish":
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


def verify_fresh_runtime_inputs(
    fresh_manifest: dict[str, Any] | None, *, strict_sealed_shape: bool = False
) -> dict[str, Any]:
    if fresh_manifest is None:
        raise ValueError("fresh evaluation requires the sealed eval manifest inside the remote job")
    verified: dict[str, Any] = {"schema": 1, "kind": "fresh-input-preflight", "panels": {}}
    for panel_name in sorted(CUSTOM_PANEL_INPUTS):
        panel = panel_input(panel_name, fresh_manifest=fresh_manifest)
        expected = eval_panel_hashes(fresh_manifest, panel_name)
        with open(panel["answers_path"], encoding="utf-8") as handle:
            answer_rows = sum(1 for _ in handle)
        if answer_rows != int(expected["rows"]):
            raise ValueError(f"{panel_name} hidden-answer row count does not match the sealed eval manifest")
        verified["panels"][panel_name] = {
            "input_sha256": panel["sha256"],
            "answers_sha256": panel["answers_sha256"],
            "rows": panel["rows"],
            "answer_rows": answer_rows,
        }
    authorship = fresh_manifest.get("authorship")
    scoring_info = authorship.get("scoring_input") if isinstance(authorship, dict) else None
    if not isinstance(scoring_info, dict) or not scoring_info.get("sha256"):
        raise ValueError("eval manifest authorship scoring_input section is incomplete")
    scoring_path = manifest_file(workspace_root(), scoring_info, "authorship.scoring_input")
    if not scoring_path.is_file():
        raise FileNotFoundError(f"fresh authorship scoring input is missing: {scoring_path}")
    scoring_sha256 = sha256_file(scoring_path)
    if scoring_sha256 != scoring_info["sha256"]:
        raise ValueError("authorship scoring-input hash does not match the sealed eval manifest")
    with open(scoring_path, encoding="utf-8") as handle:
        scoring_rows = sum(1 for _ in handle)
    expected_scoring_rows = int(authorship["rows"])
    if scoring_rows != expected_scoring_rows:
        raise ValueError("authorship scoring-input row count does not match the sealed eval manifest")
    verified["authorship_scoring_input"] = {
        "path": str(scoring_path),
        "sha256": scoring_sha256,
        "rows": scoring_rows,
    }
    input_rows = verify_fresh_eval_content(
        workspace_root() / CUSTOM_PANEL_INPUTS[MAIN_PANEL][0],
        workspace_root() / CUSTOM_PANEL_INPUTS[MAIN_PANEL][1],
        workspace_root() / CUSTOM_PANEL_INPUTS[AUTHORSHIP_PANEL][0],
        workspace_root() / CUSTOM_PANEL_INPUTS[AUTHORSHIP_PANEL][1],
        scoring_path,
        strict_sealed_shape=strict_sealed_shape,
    )
    verified["row_groups"] = input_rows
    return verified


def verify_fresh_postsmoke_preflight(
    fresh_manifest: dict[str, Any] | None,
    processed_dir: Path,
    candidate_pin: dict[str, Any] | None = None,
    *,
    strict_sealed_shape: bool = False,
) -> dict[str, Any]:
    verified = verify_fresh_runtime_inputs(fresh_manifest, strict_sealed_shape=strict_sealed_shape)
    if strict_sealed_shape:
        seal_path = workspace_root() / "submission" / "fresh" / "SEAL.json"
        verify_seal_pin(seal_path, EXPECTED_FRESH_SEAL_SHA256)
        if str((fresh_manifest.get("seal") or {}).get("sha256") or "").lower() != EXPECTED_FRESH_SEAL_SHA256:
            raise ValueError("eval manifest seal hash does not match the pinned reporting seal")
        verified["canonical_rebinding"] = verify_canonical_prospective_inputs(workspace_root())
    exposure = pinned_fresh_training_file_selection(processed_dir)
    exposure_verified = list(exposure["verified"])
    if candidate_pin is not None and isinstance(candidate_pin.get("training_data"), dict):
        training_data = candidate_pin["training_data"]
        exposure_verified.append(
            {
                "stage": "stage3",
                "path": str(training_data["path"]),
                "sha256": str(training_data["sha256"]),
            }
        )
    verified["training_exposure"] = exposure_verified
    if candidate_pin is None:
        verified["training_exposure_excluded"] = [{"stage": "stage3", "reason": STAGE3_NO_NOMINEE_EXCLUSION}]
    return verified


def evaluation_command(
    panel: dict[str, Any],
    served_model: str,
    endpoint: str,
    output_dir: Path,
    workers: int = 8,
    decode: str = "free",
    row_limit: int | None = None,
    wording: str = "",
    draws: int = 8,
    temperature: float = 0.7,
    top_k: int = 0,
    top_p: float = 0.9,
    min_p: float = 0.0,
    prompt_variant: str = "plain",
    repair_words: int = 0,
    repair_sim: str = "none",
    repair_max_steps: int = 0,
    seed: int = SEED,
    rank: str = "freq",
    mix_weight: float = DEFAULT_MIX_WEIGHT,
    score_base: bool = False,
    score_candidates: bool = False,
    training_files: list[Path] | None = None,
    training_recipe: str | None = None,
    data_version: str = "v1",
    processed_manifest_sha256: str = "",
    record_row_times: bool = False,
    fresh_overlap_policy: str = "abort",
    strict_single_request: bool = False,
) -> list[str]:
    validate_data_version(data_version)
    command = [
        "python",
        "-m",
        "competition.initials.evaluation.run",
        "--model",
        served_model,
        "--seed",
        str(seed),
        "--split",
        str(panel["panel"]),
        "--input-file",
        str(panel["path"]),
        "--input-sha256",
        str(panel["sha256"]),
    ]
    if panel.get("answers_path"):
        command += ["--answers", str(panel["answers_path"]), "--answers-sha256", str(panel["answers_sha256"])]
    command += [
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
    options = validate_evaluation_options(
        EvaluationOptions(
            decode=decode,
            row_limit=row_limit,
            wording=wording,
            draws=draws,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            prompt_variant=prompt_variant,
            repair_words=repair_words,
            rank=rank,
            mix_weight=mix_weight,
            score_base=score_base,
            score_candidates=score_candidates,
            repair_sim=repair_sim,
            repair_max_steps=repair_max_steps,
        )
    )
    if row_limit is not None:
        command += ["--max-items", str(row_limit)]
    if wording:
        command += ["--wording", wording]
    command += [
        "--draws",
        str(options.draws),
        "--temperature",
        number_tag(float(options.temperature)),
        "--top-p",
        number_tag(float(options.top_p)),
        "--min-p",
        number_tag(float(options.min_p)),
        "--server-logprobs-mode",
        "raw_logprobs",
        "--prompt-variant",
        options.prompt_variant,
        "--repair-words",
        str(options.repair_words),
        "--rank",
        options.rank,
        "--mix-weight",
        number_tag(float(options.mix_weight)),
        "--repair-sim",
        options.repair_sim,
        "--repair-max-steps",
        str(options.repair_max_steps),
    ]
    for training_file in training_files or []:
        command += ["--training-file", str(training_file)]
    if fresh_overlap_policy != "abort":
        command += ["--fresh-overlap-policy", fresh_overlap_policy]
    if training_recipe:
        command += ["--training-recipe", training_recipe]
    command += ["--data-version", data_version]
    if processed_manifest_sha256:
        command += ["--processed-manifest-sha256", processed_manifest_sha256]
    if options.score_candidates or options.score_base:
        command += ["--score-candidates"]
    if options.score_base:
        command += ["--score-base"]
    if options.top_k:
        command += ["--top-k", str(options.top_k)]
    if record_row_times:
        command += ["--record-row-times"]
    if strict_single_request:
        command += ["--strict-single-request"]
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
    display = (
        "strict" if scores.get("strict", {}).get("items") else "new" if wording.get("new", {}).get("items") else "all"
    )
    input_rows = int(summary.get("input", {}).get("rows", panel["rows"]))
    strict = scores.get("strict", {"items": 0})
    return {
        "panel": panel["panel"],
        "input": {"path": str(panel["path"]), "sha256": panel["sha256"], "rows": input_rows},
        "summary_path": str(summary_path),
        "display_wording": display,
        "decode": summary.get("decode", {}),
        "failed_rows": summary.get("failed_rows", {"count": 0, "rows": []}),
        "selection": summary.get("selection", {}),
        "metrics": {
            "all": metric_bundle(scores["all"]),
            "new": metric_bundle(wording.get("new", {})),
            "strict": metric_bundle(strict),
        },
        "by_wording_items": {key: value.get("items", 0) for key, value in sorted(wording.items())},
        "strict_items": int(strict.get("items", 0)),
        "training_labels": summary.get("training_labels", {}),
        "data": summary.get("data", {}),
        "panel_manifest_sha256": (summary.get("artifacts") or {}).get("panel_manifest_sha256"),
    }


def general_command(
    endpoint: str, tuned_model: str, output_dir: Path, seed: int = SEED, input_path: Path = GENERAL_PROMPTS
) -> list[str]:
    return [
        "python",
        "-m",
        "competition.initials.evaluation.general",
        "--input",
        str(input_path),
        "--base-model",
        BASE_MODEL,
        "--tuned-model",
        tuned_model,
        "--output-dir",
        str(output_dir),
        "--seed",
        str(seed),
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


def instruction_prompts_command(output_dir: Path) -> list[str]:
    return [
        "python",
        "-m",
        "competition.initials.data.instruction_replay",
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
    elif pool == "instruction":
        command += ["--samples", "4", "--temperature", "0.7", "--verify", "mixed"]
    return command


def run_general(
    endpoint: str,
    tuned_model: str,
    output_dir: Path,
    seed: int = SEED,
    input_path: Path = GENERAL_PROMPTS,
    deadline: float | None = None,
) -> dict[str, Any]:
    reject_evaluation_deadline_passed(deadline, "general evaluation")
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    result = run_logged(
        general_command(endpoint, tuned_model, output_dir, seed=seed, input_path=input_path),
        output_dir / "general",
        **deadline_timeout_kwargs(deadline),
    )
    summary_path = output_dir / "summary.json"
    if not summary_path.is_file():
        raise RuntimeError(f"general check exited {result.returncode} before writing {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["returncode"] = result.returncode
    summary["summary_path"] = str(summary_path)
    return summary


def recipe_fields(path: Path) -> dict[str, Any]:
    dataset = []
    output_dir = ""
    labels_from = ""
    in_dataset = False
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        labels_match = re.fullmatch(r"#\s*labels-from:\s*([^\s#]+)", stripped)
        if labels_match:
            labels_from = labels_match.group(1)
        if line == "dataset:":
            in_dataset = True
            continue
        if in_dataset:
            if line.startswith("- "):
                dataset.append(stripped[2:].strip())
                continue
            if stripped and not stripped.startswith("#"):
                in_dataset = False
        if line.startswith("output_dir:"):
            output_dir = stripped.split(":", 1)[1].strip()
    return {"dataset": dataset, "output_dir": output_dir, "labels_from": labels_from}


def recipe_file_path(dataset_path: str, processed_dir: Path) -> Path:
    path = Path(dataset_path)
    for root in sorted(PROCESSED_DATA_ROOTS.values(), key=lambda item: len(item.parts), reverse=True):
        try:
            return processed_dir / path.relative_to(root)
        except ValueError:
            continue
    return path


def recipe_for_run_name(run_name: str) -> dict[str, Any]:
    recipes_dir = workspace_root() / "competition/initials/recipes"
    matches = []
    if recipes_dir.is_dir():
        for candidate in sorted(recipes_dir.glob("*.yaml")):
            fields = recipe_fields(candidate)
            if Path(str(fields["output_dir"])).name == run_name:
                matches.append((candidate, fields))
    if len(matches) != 1:
        return {
            "recipe": None,
            "fields": {"dataset": [], "output_dir": "", "labels_from": ""},
            "recipe_known": False,
        }
    recipe_path, fields = matches[0]
    return {"recipe": str(recipe_path), "fields": fields, "recipe_known": True}


def resolve_label_recipe(recipe: dict[str, Any]) -> dict[str, Any]:
    if not recipe["recipe_known"]:
        return recipe
    source = str(recipe["recipe"])
    fields = dict(recipe["fields"])
    seen = {Path(source).resolve()}
    while fields.get("labels_from"):
        labels_from = str(fields["labels_from"])
        if labels_from in {".", ".."} or Path(labels_from).name != labels_from:
            raise ValueError(f"labels-from must name a recipe in the same directory: {labels_from}")
        parent = Path(source).parent / labels_from
        if not parent.is_file():
            raise FileNotFoundError(f"labels-from recipe not found: {parent}")
        resolved = parent.resolve()
        if resolved in seen:
            raise ValueError(f"labels-from recipes form a cycle at {parent}")
        seen.add(resolved)
        source = str(parent)
        fields = recipe_fields(parent)
    return {"recipe": source, "fields": fields, "recipe_known": True}


def adapter_recipe(spec: dict[str, Any]) -> dict[str, Any]:
    if spec.get("adapter") is None:
        return {
            "recipe": None,
            "fields": {"dataset": [], "output_dir": "", "labels_from": ""},
            "recipe_known": False,
        }
    return resolve_label_recipe(recipe_for_run_name(Path(spec["adapter"]).parent.name))


def recipe_data_version(fields: dict[str, Any]) -> str:
    versions = set()
    datasets = [str(dataset) for dataset in fields.get("dataset", [])]
    for dataset in datasets:
        path = Path(dataset)
        for version, root in PROCESSED_DATA_ROOTS.items():
            try:
                path.relative_to(root)
            except ValueError:
                continue
            versions.add(version)
    if not versions:
        raise ValueError(f"recipe datasets match no known processed data root: {', '.join(datasets) or 'none given'}")
    if len(versions) > 1:
        raise ValueError("recipe datasets mix processed data versions")
    return versions.pop()


def data_version_for_spec(
    spec: dict[str, Any], override: str | None = None, require_beam_resolution: bool = False
) -> str:
    if override is not None:
        return validate_data_version(override)
    if spec.get("kind") == "base" or spec.get("adapter") is None:
        if require_beam_resolution:
            raise ValueError(
                "beam entry data version cannot be resolved from the model; "
                "set data-version explicitly in the grid entry"
            )
        return "v1"
    recipe = adapter_recipe(spec)
    if not recipe["recipe_known"]:
        if require_beam_resolution:
            raise ValueError(
                "beam entry data version cannot be resolved from the adapter recipe; "
                "set data-version explicitly in the grid entry"
            )
        return "v1"
    return recipe_data_version(recipe["fields"])


def training_file_selection(spec: dict[str, Any], processed_dir: Path) -> dict[str, Any]:
    recipe = adapter_recipe(spec)
    if recipe["recipe_known"]:
        files = [recipe_file_path(dataset, processed_dir) for dataset in recipe["fields"]["dataset"]]
        missing = [str(path) for path in files if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"recipe training files are missing: {', '.join(missing)}")
        return {"files": files, "recipe": recipe["recipe"], "recipe_known": True}
    files = [processed_dir / "train.jsonl", processed_dir / "general-sd.jsonl"]
    return {"files": [path for path in files if path.is_file()], "recipe": None, "recipe_known": False}


def pinned_fresh_training_file_selection(processed_dir: Path) -> dict[str, Any]:
    files = [processed_dir / "train.jsonl", processed_dir / "general-sd.jsonl", PINNED_FRESH_TAIL_FILE]
    verified = []
    for path in files:
        expected = PINNED_FRESH_TRAINING_EXPOSURE_SHA256[path.name]
        if not path.is_file():
            raise FileNotFoundError(f"pinned fresh training exposure file is missing: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"pinned fresh training exposure hash mismatch for {path}")
        verified.append({"path": str(path), "sha256": actual})
    recipe = workspace_root() / "competition/initials/recipes/initials-v3-instruction-tail.yaml"
    return {"files": files, "recipe": str(recipe), "recipe_known": True, "verified": verified}


def evaluation_training_selection(
    spec: dict[str, Any], processed_dir: Path, panels: list[str], data_version: str
) -> dict[str, Any]:
    if any(panel in CUSTOM_PANEL_INPUTS for panel in panels):
        if data_version != "v3":
            raise ValueError(f"fresh evaluation requires v3 training exposure, got data version {data_version}")
        selection = pinned_fresh_training_file_selection(processed_dir)
        identity = spec.get("candidate_identity")
        if isinstance(identity, dict):
            training_data = candidate_training_data_binding(identity, "candidate fresh exposure", required=True)
            assert training_data is not None
            data_path = volume_path(training_data["path"])
            if not data_path.is_file():
                raise FileNotFoundError(f"candidate stage-3 exposure file is missing: {data_path}")
            data_sha256 = sha256_file(data_path)
            if data_sha256 != training_data["sha256"]:
                raise ValueError(f"candidate stage-3 exposure hash mismatch for {data_path}")
            if data_path not in selection["files"]:
                selection["files"].append(data_path)
            selection["verified"].append({"stage": "stage3", "path": str(data_path), "sha256": data_sha256})
            selection["candidate_stage3_data"] = {"path": str(data_path), "sha256": data_sha256}
        return selection
    return training_file_selection(spec, processed_dir)


def fresh_grid_training_selection(entries: list[dict[str, Any]], processed_dir: Path, data_version: str) -> dict[str, Any] | None:
    if not grid_has_fresh_panels(entries):
        return None
    if data_version != "v3":
        raise ValueError(f"fresh evaluation requires v3 training exposure, got data version {data_version}")
    selection = pinned_fresh_training_file_selection(processed_dir)
    identities = [dict(entry["candidate_identity"]) for entry in entries if isinstance(entry.get("candidate_identity"), dict)]
    if identities:
        first = identities[0]
        if any(identity != first for identity in identities[1:]):
            raise ValueError("fresh grid entries carry inconsistent candidate training-data bindings")
        training_data = candidate_training_data_binding(first, "candidate fresh exposure", required=True)
        assert training_data is not None
        data_path = volume_path(training_data["path"])
        if not data_path.is_file():
            raise FileNotFoundError(f"candidate stage-3 exposure file is missing: {data_path}")
        data_sha256 = sha256_file(data_path)
        if data_sha256 != training_data["sha256"]:
            raise ValueError(f"candidate stage-3 exposure hash mismatch for {data_path}")
        if data_path not in selection["files"]:
            selection["files"].append(data_path)
        selection["verified"].append({"stage": "stage3", "path": str(data_path), "sha256": data_sha256})
        selection["candidate_stage3_data"] = {"path": str(data_path), "sha256": data_sha256}
    else:
        selection["excluded_stages"] = [{"stage": "stage3", "reason": STAGE3_NO_NOMINEE_EXCLUSION}]
    return selection


def processed_data_info(processed_dir: Path, data_version: str) -> dict[str, Any]:
    validate_data_version(data_version)
    manifest_path = processed_dir / "manifest.json"
    return {
        "version": data_version,
        "processed_dir": str(processed_dir),
        "manifest_sha256": sha256_file(manifest_path),
    }


def run_evaluation_panels(
    spec: dict[str, Any],
    panels: list[str],
    endpoint: str,
    output_dir: Path,
    options: EvaluationOptions,
    seed: int,
    processed_dir: Path,
    data_version: str = "v1",
    deadline: float | None = None,
    fresh_manifest: dict[str, Any] | None = None,
    training_selection: dict[str, Any] | None = None,
    fresh_overlap_policy: str = "abort",
    strict_single_request: bool = False,
) -> dict[str, Any]:
    panel_results: dict[str, Any] = {}
    if training_selection is None:
        training_selection = evaluation_training_selection(spec, processed_dir, panels, data_version)
    data_info = processed_data_info(processed_dir, data_version)
    for panel_name in panels:
        reject_evaluation_deadline_passed(deadline, f"{panel_name} panel evaluation")
        panel = panel_input(
            panel_name, processed_dir=processed_dir, data_version=data_version, fresh_manifest=fresh_manifest
        )
        panel_dir = output_dir / panel_name
        result = run_logged(
            evaluation_command(
                panel,
                spec["served_model"],
                endpoint,
                panel_dir,
                decode=options.decode,
                row_limit=options.row_limit,
                wording=options.wording,
                draws=options.draws,
                temperature=float(options.temperature),
                top_k=options.top_k,
                top_p=float(options.top_p),
                min_p=float(options.min_p),
                prompt_variant=options.prompt_variant,
                repair_words=options.repair_words,
                repair_sim=options.repair_sim,
                repair_max_steps=options.repair_max_steps,
                seed=seed,
                rank=options.rank,
                mix_weight=float(options.mix_weight),
                score_base=options.score_base,
                score_candidates=options.score_candidates,
                training_files=training_selection["files"],
                training_recipe=training_selection["recipe"],
                data_version=data_version,
                processed_manifest_sha256=data_info["manifest_sha256"],
                fresh_overlap_policy=fresh_overlap_policy,
                strict_single_request=strict_single_request,
            ),
            panel_dir / "run",
            **deadline_timeout_kwargs(deadline),
        )
        require_success(result, f"{panel_name} evaluation")
        summary_path = panel_dir / "summary.json"
        write_adapter_identity(summary_path, adapter_identity_for_spec(spec))
        panel_results[panel_name] = summarize_panel(panel, summary_path)
    return panel_results


def run_evaluation_entry(
    spec: dict[str, Any],
    panels: list[str],
    endpoint: str,
    output_dir: Path,
    options: EvaluationOptions,
    seed: int,
    processed_dir: Path,
    general: bool = True,
    data_version: str = "v1",
    general_input: str = "all",
    deadline: float | None = None,
    fresh_manifest: dict[str, Any] | None = None,
    training_selection: dict[str, Any] | None = None,
    fresh_overlap_policy: str = "abort",
    strict_single_request: bool = False,
) -> dict[str, Any]:
    data_info = processed_data_info(processed_dir, data_version)
    if training_selection is None:
        training_selection = evaluation_training_selection(spec, processed_dir, panels, data_version)
    panels_result = run_evaluation_panels(
        spec,
        panels,
        endpoint,
        output_dir,
        options,
        seed,
        processed_dir,
        data_version=data_version,
        fresh_manifest=fresh_manifest,
        training_selection=training_selection,
        fresh_overlap_policy=fresh_overlap_policy,
        strict_single_request=strict_single_request,
        **deadline_kwargs(deadline),
    )
    if general:
        general_kwargs = {"seed": seed}
        if general_input != "all":
            general_kwargs["input_path"] = GENERAL_INPUTS[general_input]
        general_result = run_general(
            endpoint, spec["served_model"], output_dir / "general", **general_kwargs, **deadline_kwargs(deadline)
        )
    else:
        general_result = {"enabled": False, "categories": {}}
    return {
        "panels": panels_result,
        "general": general_result,
        "data": data_info,
        "training_labels": {
            "recipe_known": training_selection["recipe_known"],
            "recipe": training_selection["recipe"],
            "files": [str(path) for path in training_selection["files"]],
        },
    }


def evaluation_document(
    run_name: str,
    commit: str,
    digest: str,
    seed: int,
    spec: dict[str, Any],
    options: EvaluationOptions,
    results: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema": 1,
        "kind": "evaluation",
        "run_name": run_name,
        "commit": commit,
        "image_digest": digest,
        "seed": seed,
        "decode": options.decode,
        "row_limit": options.row_limit,
        "wording": options.wording or "all",
        "draws": options.draws,
        "temperature": float(options.temperature),
        "top_k": options.top_k,
        "top_p": float(options.top_p),
        "min_p": float(options.min_p),
        "prompt_variant": options.prompt_variant,
        "repair_words": options.repair_words,
        "rank": options.rank,
        "mix_weight": float(options.mix_weight),
        "score_base": options.score_base,
        "score_candidates": options.score_candidates,
        "repair_sim": options.repair_sim,
        "repair_max_steps": options.repair_max_steps,
        "correction_sim": options.correction_sim,
        "correction_max_steps": options.correction_max_steps,
        "memory_mode": options.memory_mode,
        "memory_bonus": float(options.memory_bonus),
        "memory_store": options.memory_store,
        "model": {
            "spec": spec["spec"],
            "kind": spec["kind"],
            "tag": spec["tag"],
            "served_model": spec["served_model"],
            "base_model": BASE_MODEL,
            "base_revision": BASE_REVISION,
        },
        "panels": results["panels"],
        "general": results["general"],
        "data": results.get("data", {}),
        "training_labels": results.get("training_labels", {}),
    }


def write_evaluation_outputs(output_dir: Path, document: dict[str, Any]) -> None:
    write_json(output_dir / "evaluation-summary.json", document)
    (output_dir / "summary.txt").write_text(summary_text(document), encoding="utf-8")


def percent(rate: float) -> str:
    return f"{100.0 * rate:.2f}%"


def panel_table(document: dict[str, Any]) -> str:
    lines = ["panel            wording  items  exact@1   exact@3   exact@5"]
    for panel, data in sorted(document.get("panels", {}).items()):
        for wording in ("all", "new", "strict"):
            metrics = data["metrics"].get(wording, {})
            if wording == "all":
                items = data["input"]["rows"]
            elif wording == "strict":
                items = int(data.get("strict_items", 0))
            else:
                items = data["by_wording_items"].get("new", 0)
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


def prepare_grid_data(
    expanded: list[dict[str, Any]], grid_root: Path, commit: str, deadline: float | None = None
) -> dict[str, Path]:
    versions = sorted({str(entry.get("data_version", "v1")) for entry in expanded})
    processed_dirs = {}
    for version in versions:
        validate_data_version(version)
        entries = [entry for entry in expanded if str(entry.get("data_version", "v1")) == version]
        panels = sorted({panel for entry in entries for panel in entry["panels"]})
        setup_dir = grid_root / "setup" / version
        reject_evaluation_deadline_passed(deadline, f"data preparation for {version}")
        processed_dir = prepare_processed_data(
            commit, setup_dir, spanish="spanish" in panels, data_version=version, **deadline_kwargs(deadline)
        )
        prepare_evaluation_panels(panels, processed_dir, setup_dir, data_version=version, **deadline_kwargs(deadline))
        processed_dirs[version] = processed_dir
    return processed_dirs


FRESH_SMOKE_SYSTEMS = (
    "tail-filter-seqlogprob",
    "candidate-filter-seqlogprob",
    "base-filter-seqlogprob",
    "base-regex",
)
NO_NOMINEE_FRESH_SMOKE_SYSTEMS = (
    "tail-filter-seqlogprob",
    "base-filter-seqlogprob",
    "base-regex",
)
FRESH_SMOKE_REGEX_CANARY_ROW_ID = "smoke-regex-canary"
SEQLOGPROB_SMOKE_RANKS = ("seqlogprob", "seqlogprob-mix")


def fresh_smoke_systems(no_nominee: bool = False) -> tuple[str, ...]:
    return NO_NOMINEE_FRESH_SMOKE_SYSTEMS if no_nominee else FRESH_SMOKE_SYSTEMS


def select_fresh_smoke_entries(expanded: list[dict[str, Any]], no_nominee: bool = False) -> dict[str, dict[str, Any]]:
    if not grid_has_fresh_panels(expanded):
        return {}
    selected: dict[str, dict[str, Any]] = {}
    for entry in expanded:
        options = EvaluationOptions(**entry["options"])
        spec = resolve_grid_model(entry)
        key = ""
        if (
            options.decode == "filter"
            and options.rank in SEQLOGPROB_SMOKE_RANKS
            and options.prompt_variant == "plain"
            and spec.get("adapter") is not None
        ):
            key = (
                "tail-filter-seqlogprob"
                if fresh_adapter_system(spec) == "tail"
                else "candidate-filter-seqlogprob"
            )
        elif (
            options.decode == "filter"
            and options.rank in SEQLOGPROB_SMOKE_RANKS
            and options.prompt_variant == "instructed"
            and spec.get("adapter") is None
        ):
            key = "base-filter-seqlogprob"
        elif options.decode == "regex" and options.prompt_variant == "instructed" and spec.get("adapter") is None:
            key = "base-regex"
        if key and key not in selected:
            selected[key] = entry
    missing = [key for key in fresh_smoke_systems(no_nominee) if key not in selected]
    if missing:
        raise ValueError(f"fresh evaluation smoke gate cannot run; missing grid systems: {', '.join(missing)}")
    return selected


def fresh_adapter_system(spec: dict[str, Any]) -> str:
    adapter = spec.get("adapter")
    if adapter is None:
        return "base"
    if Path(adapter).resolve() == PINNED_FRESH_ADAPTER.resolve() or spec.get("tag") == "friday-instruction-tail-checkpoint-1024":
        return "tail"
    return "candidate"


def fresh_generation_system(spec: dict[str, Any], options: EvaluationOptions) -> str:
    if options.decode == "regex":
        return "constrained-base"
    if spec.get("adapter") is not None:
        return fresh_adapter_system(spec)
    return "four-shot-base" if options.prompt_variant == "instructed" else "plain-base"


def fresh_smoke_row_specs(decode: str) -> list[dict[str, str]]:
    if decode == "regex":
        target = "surely we can go"
        return [
            {"id": "smoke-regex", "target": target, "letters": letters_for(target)},
            {"id": "smoke-regex-override", "target": target, "letters": "su w c g"},
            {"id": FRESH_SMOKE_REGEX_CANARY_ROW_ID, "target": "zz we can go", "letters": "zz w c g"},
        ]
    target = "I need water"
    return [{"id": "smoke-filter", "target": target, "letters": letters_for(target)}]


def write_fresh_smoke_panel(smoke_dir: Path, label: str, row_specs: list[dict[str, str]]) -> dict[str, Any]:
    panel_dir = smoke_dir / label
    panel_dir.mkdir(parents=True, exist_ok=True)
    input_rows = []
    answers = []
    for spec in row_specs:
        meta = {
            "source": "fresh-smoke-synthetic",
            "license": "synthetic",
            "group": spec["id"],
            "split": f"smoke-{label}",
            "letters": spec["letters"],
            "noise": "clean",
            "wording": "new",
        }
        input_rows.append(
            {"id": spec["id"], "messages": [{"role": "user", "content": build_prompt([], spec["letters"])}], "meta": meta}
        )
        answers.append({"id": spec["id"], "answer": spec["target"]})
    input_path = panel_dir / "model-input.jsonl"
    answers_path = panel_dir / "hidden-answers.jsonl"
    write_jsonl(input_path, input_rows)
    write_jsonl(answers_path, answers)
    return {
        "panel": f"smoke-{label}",
        "path": input_path,
        "sha256": sha256_file(input_path),
        "rows": len(input_rows),
        "answers_path": answers_path,
        "answers_sha256": sha256_file(answers_path),
    }


def validate_fresh_smoke_items(
    output_dir: Path, expected_rows: int, options: EvaluationOptions, *, system: str = ""
) -> dict[str, Any]:
    items = read_jsonl(output_dir / "scored-items.jsonl")
    if len(items) != expected_rows:
        raise RuntimeError(f"fresh smoke produced {len(items)} scored rows, expected {expected_rows}")
    record_valid_count_only = system == "base-filter-seqlogprob" and options.decode == "filter"
    row_times = {}
    row_evidence = {}
    for item in items:
        row_id = str(item.get("id") or "")
        wall = float(item.get("wall_seconds", 0.0) or 0.0)
        if not math.isfinite(wall) or wall <= 0.0:
            raise RuntimeError(f"fresh smoke row {row_id} has no positive measured wall time")
        row_times[row_id] = wall
        draws = item.get("draws")
        if not isinstance(draws, list) or len(draws) != int(options.draws):
            raise RuntimeError(f"fresh smoke row {row_id} did not return {options.draws} server draws")
        request = item.get("draw_request") or {}
        finish_reasons = request.get("finish_reasons")
        if not isinstance(finish_reasons, list) or len(finish_reasons) != len(draws):
            raise RuntimeError(f"fresh smoke row {row_id} has no per-draw finish evidence")
        if int(request.get("requests", 0) or 0) != 1 or bool(request.get("batched", True)):
            raise RuntimeError(f"fresh smoke row {row_id} did not complete {options.draws} draws in one server request")
        usage = request.get("usage") or {}
        if int(usage.get("completion_tokens", 0) or 0) < 1 or int(usage.get("total_tokens", 0) or 0) < 1:
            raise RuntimeError(f"fresh smoke row {row_id} has no server usage evidence")
        letters = str(item.get("letters") or "")
        draw_texts = [str(draw) for draw in draws]
        finish_reason_texts = [str(reason) for reason in finish_reasons]
        valid_draws = [draw for draw in draw_texts if draw and letters_match(draw, letters)]
        finished = [draw for draw, reason in zip(draw_texts, finish_reason_texts, strict=True) if reason == "stop"]
        finished_valid = [draw for draw in finished if draw and letters_match(draw, letters)]
        invalid_finished = [draw for draw in finished if not draw or not letters_match(draw, letters)]
        length_draws = [draw for draw, reason in zip(draw_texts, finish_reason_texts, strict=True) if reason == "length" and draw]
        length_compatible = [draw for draw in length_draws if letters_prefix_match(draw, letters)]
        invalid_length = [draw for draw in length_draws if not letters_prefix_match(draw, letters)]
        minimum_valid = min(FRESH_SMOKE_MIN_VALID_DRAWS, len(draws))
        required_valid_minimum = None if record_valid_count_only else minimum_valid
        candidates = item.get("candidates", [])
        if not isinstance(candidates, list):
            raise RuntimeError(f"fresh smoke row {row_id} has no candidate list")
        seqlogprob_scores = [
            float(candidate.get("seqlogprob"))
            for candidate in candidates
            if isinstance(candidate, dict) and "seqlogprob" in candidate
        ]
        seqlogprob_row = options.rank in SEQLOGPROB_SMOKE_RANKS
        seqlogprob_count_exempt = seqlogprob_row and record_valid_count_only
        row_evidence[row_id] = {
            "draws": len(draws),
            "canary": row_id == FRESH_SMOKE_REGEX_CANARY_ROW_ID,
            "non_empty_letter_valid_draws": len(valid_draws),
            "minimum_non_empty_letter_valid_draws": required_valid_minimum,
            "valid_draw_minimum_enforced": required_valid_minimum is not None,
            "seqlogprob_candidate_count": len(seqlogprob_scores),
            "minimum_seqlogprob_candidate_count": 1 if seqlogprob_row and not seqlogprob_count_exempt else None,
            "seqlogprob_candidate_count_enforced": seqlogprob_row and not seqlogprob_count_exempt,
            "seqlogprob_positive_count_exempt": seqlogprob_count_exempt,
            "finish_reasons": {reason: finish_reason_texts.count(reason) for reason in sorted(set(finish_reason_texts))},
            "finish_reasons_by_draw": finish_reason_texts,
            "finished_draws": len(finished),
            "finished_letter_valid_draws": len(finished_valid),
            "finished_letter_invalid_draws": len(invalid_finished),
            "length_draws": len(length_draws),
            "length_completion_compatible_draws": len(length_compatible),
            "length_completion_incompatible_draws": len(invalid_length),
        }
        if options.decode == "regex" and invalid_finished:
            raise RuntimeError(f"fresh smoke row {row_id} produced a letter mismatch in a normally finished regex draw")
        if options.decode == "regex" and invalid_length:
            raise RuntimeError(f"fresh smoke row {row_id} produced a letter mismatch in a length-truncated regex draw")
        if required_valid_minimum is not None and len(valid_draws) < required_valid_minimum:
            raise RuntimeError(
                f"fresh smoke row {row_id} returned only {len(valid_draws)} non-empty letter-valid draws; "
                f"expected at least {required_valid_minimum}"
            )
        if options.decode == "regex" and len(finished_valid) < minimum_valid:
            raise RuntimeError(
                f"fresh smoke row {row_id} returned only {len(finished_valid)} normally finished letter-valid regex draws"
            )
        if options.rank in SEQLOGPROB_SMOKE_RANKS:
            if str((item.get("rank") or {}).get("mode")) not in SEQLOGPROB_SMOKE_RANKS:
                raise RuntimeError(f"fresh smoke row {row_id} did not exercise seqlogprob ranking")
            if not seqlogprob_count_exempt and not seqlogprob_scores:
                raise RuntimeError(f"fresh smoke row {row_id} has zero seqlogprob-scored candidates")
            if any(not math.isfinite(value) for value in seqlogprob_scores):
                raise RuntimeError(f"fresh smoke row {row_id} has a non-finite server sequence logprob")
    return {"row_times": row_times, "row_evidence": row_evidence}


def run_fresh_smoke_generation(
    key: str,
    entry: dict[str, Any],
    endpoint: str,
    smoke_dir: Path,
    deadline: float | None = None,
    *,
    strict_single_request: bool = False,
) -> dict[str, Any]:
    options = validate_evaluation_options(EvaluationOptions(**entry["options"]))
    spec = resolve_grid_model(entry)
    row_specs = fresh_smoke_row_specs(options.decode)
    panel = write_fresh_smoke_panel(smoke_dir, key, row_specs)
    output_dir = smoke_dir / key / "output"
    result = run_logged(
        evaluation_command(
            panel,
            spec["served_model"],
            endpoint,
            output_dir,
            decode=options.decode,
            draws=options.draws,
            temperature=float(options.temperature),
            top_k=options.top_k,
            top_p=float(options.top_p),
            min_p=float(options.min_p),
            prompt_variant=options.prompt_variant,
            seed=int(entry["seed"]),
            rank=options.rank,
            mix_weight=float(options.mix_weight),
            data_version=validate_data_version(str(entry.get("data_version", "v1"))),
            record_row_times=True,
            strict_single_request=strict_single_request,
        ),
        smoke_dir / key / "run",
        **deadline_timeout_kwargs(deadline),
    )
    require_success(result, f"fresh smoke {key}")
    validation = validate_fresh_smoke_items(output_dir, len(row_specs), options, system=key)
    document = {
        "system": key,
        "rows": len(row_specs),
        "draws_per_row": int(options.draws),
        "row_times": validation["row_times"],
        "row_evidence": validation["row_evidence"],
    }
    if options.decode == "regex":
        canary_spec = next(spec for spec in row_specs if spec["id"] == FRESH_SMOKE_REGEX_CANARY_ROW_ID)
        if FRESH_SMOKE_REGEX_CANARY_ROW_ID not in validation["row_evidence"]:
            raise RuntimeError("fresh smoke did not score the regex canary row")
        document["canary_row"] = {
            "id": FRESH_SMOKE_REGEX_CANARY_ROW_ID,
            "letters": canary_spec["letters"],
            "passed": True,
        }
    return document


def write_teacher_smoke_input(path: Path) -> None:
    write_jsonl(
        path,
        [
            {
                "id": "smoke-teacher-forced",
                "pair": "smoke-pair",
                "side": "left",
                "condition": "own",
                "letters": "s w c g",
                "typed_prefix": "su",
                "history": [],
                "target": "surely we can go",
                "counterpart_target": "speak with care going",
            }
        ],
    )


def validate_teacher_smoke(output_dir: Path) -> None:
    scores = read_jsonl(output_dir / "teacher-forced-scores.jsonl")
    if len(scores) != 1:
        raise RuntimeError(f"fresh smoke teacher-forced scoring produced {len(scores)} rows, expected 1")
    row = scores[0]
    for role in ("target", "counterpart"):
        value = float((row.get(role) or {}).get("seqlogprob", float("nan")))
        if not math.isfinite(value):
            raise RuntimeError(f"fresh smoke teacher-forced {role} seqlogprob is not finite")
    if int((row.get("cost") or {}).get("scoring", {}).get("requests", 0) or 0) < 1:
        raise RuntimeError("fresh smoke teacher-forced scoring made no server scoring request")


def run_fresh_smoke_gate(
    expanded: list[dict[str, Any]],
    endpoint: str,
    smoke_dir: Path,
    deadline: float | None = None,
    *,
    no_nominee: bool = False,
) -> dict[str, Any]:
    selected = select_fresh_smoke_entries(expanded, no_nominee=no_nominee)
    if not selected:
        return {"enabled": False}
    started = time.monotonic()
    smoke_dir.mkdir(parents=True, exist_ok=True)
    generation = []
    smoke_systems = fresh_smoke_systems(no_nominee)
    for key in smoke_systems:
        reject_evaluation_deadline_passed(deadline, f"fresh smoke generation {key}")
        generation.append(
            run_fresh_smoke_generation(
                key, selected[key], endpoint, smoke_dir, deadline, strict_single_request=no_nominee
            )
        )
    teacher_input = smoke_dir / "teacher-forced-input.jsonl"
    write_teacher_smoke_input(teacher_input)
    teacher_forced = []
    for key in tuple(key for key in smoke_systems if key.endswith("filter-seqlogprob")):
        reject_evaluation_deadline_passed(deadline, f"fresh smoke teacher-forced scoring {key}")
        entry = selected[key]
        spec = resolve_grid_model(entry)
        output_dir = smoke_dir / key / "teacher-forced"
        summary = score_file(
            teacher_input,
            output_dir,
            endpoint,
            spec["served_model"],
            str(EvaluationOptions(**entry["options"]).prompt_variant),
            int(entry["seed"]),
            1,
            300.0,
            deadline=deadline,
        )
        validate_teacher_smoke(output_dir)
        teacher_forced.append({"system": key, "rows": int(summary["rows"]), "wall_seconds": float(summary["wall_seconds"])})
    document = {
        "schema": 1,
        "kind": "fresh-smoke-gate",
        "enabled": True,
        "generation": generation,
        "teacher_forced": teacher_forced,
        "wall_seconds": time.monotonic() - started,
    }
    write_json(smoke_dir / "fresh-smoke-gate.json", document)
    print(f"fresh_smoke_gate=passed rows={sum(row['rows'] for row in generation)}", flush=True)
    return document


def run_grid_entries(
    expanded: list[dict[str, Any]],
    endpoint: str,
    grid_root: Path,
    processed_dirs: dict[str, Path],
    run_name: str,
    commit: str,
    digest: str,
    deadline: float | None = None,
    fresh_manifest: dict[str, Any] | None = None,
    fresh_training_selection: dict[str, Any] | None = None,
    fresh_overlap_policy: str = "abort",
    strict_single_request: bool = False,
    stop_on_entry_failure: bool = False,
    entry_times_out: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    entry_times: list[dict[str, Any]] = entry_times_out if entry_times_out is not None else []
    for entry in expanded:
        position = int(entry["position"])
        reject_evaluation_deadline_passed(deadline, f"grid entry {position}")
        entry_start = time.monotonic()
        spec = resolve_grid_model(entry)
        options = EvaluationOptions(**entry["options"])
        data_version = validate_data_version(str(entry.get("data_version", "v1")))
        output_dir = grid_root / entry["output_tag"]
        output_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"grid_entry={position}/{len(expanded)} tag={entry['output_tag']} "
            f"repeat={entry['repeat_number']}/{entry['repeats']} seed={entry['seed']} data_version={data_version}",
            flush=True,
        )
        try:
            results = run_evaluation_entry(
                spec,
                entry["panels"],
                endpoint,
                output_dir,
                options,
                entry["seed"],
                processed_dirs[data_version],
                general=entry["general"],
                data_version=data_version,
                general_input=entry.get("general_input", "all"),
                fresh_manifest=fresh_manifest,
                training_selection=fresh_training_selection,
                fresh_overlap_policy=fresh_overlap_policy,
                strict_single_request=strict_single_request,
                **deadline_kwargs(deadline),
            )
        except EvaluationDeadlineExceeded as error:
            elapsed = print_timing(f"entry-{position}-{entry['output_tag']}", entry_start)
            entry_times.append(
                {
                    "position": position,
                    "entry_index": entry["entry_index"],
                    "repeat_index": entry["repeat_index"],
                    "seed": entry["seed"],
                    "model": spec["spec"],
                    "tag": entry["output_tag"],
                    "panels": entry["panels"],
                    "general": entry["general"],
                    "data_version": data_version,
                    "wall_seconds": elapsed,
                    "output_dir": str(output_dir),
                    "error": repr(error),
                    "interrupted_in_flight": True,
                }
            )
            raise
        except Exception as error:  # noqa: BLE001 - one failed entry must not discard the rest of a paid grid
            elapsed = print_timing(f"entry-{position}-{entry['output_tag']}", entry_start)
            print(f"grid_entry_failed={position} tag={entry['output_tag']} error={error!r}", flush=True)
            traceback.print_exc()
            entry_times.append(
                {
                    "position": position,
                    "entry_index": entry["entry_index"],
                    "repeat_index": entry["repeat_index"],
                    "seed": entry["seed"],
                    "model": spec["spec"],
                    "tag": entry["output_tag"],
                    "panels": entry["panels"],
                    "general": entry["general"],
                    "data_version": data_version,
                    "wall_seconds": elapsed,
                    "output_dir": str(output_dir),
                    "error": repr(error),
                }
            )
            if stop_on_entry_failure:
                break
            continue
        elapsed = print_timing(f"entry-{position}-{entry['output_tag']}", entry_start)
        document = evaluation_document(run_name, commit, digest, entry["seed"], spec, options, results)
        document["billed_seconds"] = math.ceil(elapsed)
        write_evaluation_outputs(output_dir, document)
        entry_times.append(
            {
                "position": position,
                "entry_index": entry["entry_index"],
                "repeat_index": entry["repeat_index"],
                "seed": entry["seed"],
                "model": spec["spec"],
                "tag": entry["output_tag"],
                "panels": entry["panels"],
                "general": entry["general"],
                "data_version": data_version,
                "wall_seconds": elapsed,
                "output_dir": str(output_dir),
            }
        )
    return entry_times


def fresh_auxiliary_output_problems(output: dict[str, Any], grid_root: Path, no_nominee: bool = False) -> list[str]:
    if not output.get("enabled"):
        return []
    problems = [f"{error['kind']} for {error['system']}: {error['error']}" for error in output.get("errors", [])]
    expected = {"tail", "four-shot-base"} if no_nominee else {"tail", "candidate", "four-shot-base"}
    teacher_systems = {str(row.get("system")) for row in output.get("teacher_forced", [])}
    for system in sorted(expected - teacher_systems):
        problems.append(f"missing teacher-forced output for {system}")
    for system in sorted(teacher_systems - expected):
        problems.append(f"unexpected teacher-forced output for {system}")
    for system in sorted(expected & teacher_systems):
        target = grid_root / "auxiliary" / "teacher-forced" / system
        for name in ("teacher-forced-scores.jsonl", "teacher-forced-summary.json"):
            if not (target / name).is_file():
                problems.append(f"missing teacher-forced file for {system}: {name}")
    return problems


def finalize_fresh_auxiliary_output(
    output: dict[str, Any], grid_root: Path, no_nominee: bool = False
) -> dict[str, Any]:
    if not output.get("enabled"):
        return output
    problems = fresh_auxiliary_output_problems(output, grid_root, no_nominee=no_nominee)
    output["problems"] = problems
    output["ok"] = not problems
    write_json(grid_root / "auxiliary" / "fresh-auxiliary-status.json", output)
    return output


def run_fresh_auxiliary_outputs(
    server_entries: list[dict[str, Any]],
    endpoint: str,
    grid_root: Path,
    deadline: float | None = None,
    *,
    no_nominee: bool = False,
) -> dict[str, Any]:
    """Run the small teacher-forced diagnostic on the already warm fresh-grid server."""
    if not any("fresh-authorship" in entry["panels"] for entry in server_entries):
        return {"enabled": False, "reason": "fresh-authorship is not in the grid"}
    root = workspace_root()
    scoring_input = root / "submission" / "fresh" / "eval" / "authorship" / "scoring-input.jsonl"
    if not scoring_input.is_file():
        raise FileNotFoundError(f"fresh auxiliary input is missing: {scoring_input}")
    output = {"enabled": True, "teacher_forced": [], "errors": []}
    seen_scoring = set()
    for entry in server_entries:
        if "fresh-authorship" not in entry["panels"]:
            continue
        reject_evaluation_deadline_passed(deadline, "fresh auxiliary diagnostics")
        spec = resolve_grid_model(entry)
        options = EvaluationOptions(**entry["options"])
        system = fresh_generation_system(spec, options)
        scoring_key = (spec["served_model"], options.prompt_variant)
        if system != "constrained-base" and scoring_key not in seen_scoring:
            seen_scoring.add(scoring_key)
            target = grid_root / "auxiliary" / "teacher-forced" / system
            try:
                document = score_file(
                    scoring_input,
                    target,
                    endpoint,
                    spec["served_model"],
                    options.prompt_variant,
                    SEED,
                    8,
                    300.0,
                    deadline=deadline,
                )
                write_adapter_identity(target / "teacher-forced-summary.json", adapter_identity_for_spec(spec))
                output["teacher_forced"].append({"system": system, "model": spec["spec"], "summary": document})
            except Exception as error:  # noqa: BLE001 - preserve completed paid generation artifacts
                traceback.print_exc()
                output["errors"].append({"kind": "teacher_forced", "system": system, "error": repr(error)})
    return finalize_fresh_auxiliary_output(output, grid_root, no_nominee=no_nominee)


def beam_runtime_options(options: EvaluationOptions) -> BeamOptions:
    return BeamOptions(
        beam_width=options.beam_width,
        base_prior=float(options.base_prior),
        prompt_variant=options.prompt_variant,
        repair_words=options.repair_words,
        repair_sim=options.repair_sim,
        repair_max_steps=options.repair_max_steps,
        correction_sim=options.correction_sim,
        correction_max_steps=options.correction_max_steps,
        memory_mode=options.memory_mode,
        memory_bonus=float(options.memory_bonus),
        memory_store=options.memory_store,
        slip=options.slip,
        slip_threshold=float(options.slip_threshold),
        slip_penalty=float(options.slip_penalty),
        slip_beam_width=options.slip_beam_width,
    )


def run_beam_evaluation_entry(
    spec: dict[str, Any],
    panels: list[str],
    session: Any,
    output_dir: Path,
    options: EvaluationOptions,
    seed: int,
    processed_dir: Path,
    data_version: str = "v1",
    deadline: float | None = None,
    fresh_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    panel_results: dict[str, Any] = {}
    training_selection = evaluation_training_selection(spec, processed_dir, panels, data_version)
    data_info = processed_data_info(processed_dir, data_version)
    beam_options = beam_runtime_options(options)
    for panel_name in panels:
        panel = panel_input(
            panel_name, processed_dir=processed_dir, data_version=data_version, fresh_manifest=fresh_manifest
        )
        panel_dir = output_dir / panel_name
        evaluate_beam_panel(
            panel,
            panel_dir,
            session,
            seed,
            beam_options,
            options.row_limit,
            options.wording,
            training_selection["files"],
            training_selection["recipe"],
            data_version,
            data_info["manifest_sha256"],
            **deadline_kwargs(deadline),
        )
        panel_result = summarize_panel(panel, panel_dir / "summary.json")
        panel_results[panel_name] = panel_result
        failed_rows = int((panel_result.get("failed_rows") or {}).get("count", 0) or 0)
        if panel_name in TEACHER_BEAM_PANELS and failed_rows:
            raise RuntimeError(
                f"teacher beam panel {panel_name} has {failed_rows} failed rows; stopping before teacher use"
            )
    return {
        "panels": panel_results,
        "general": {"enabled": False, "categories": {}},
        "data": data_info,
        "training_labels": {
            "recipe_known": training_selection["recipe_known"],
            "recipe": training_selection["recipe"],
            "files": [str(path) for path in training_selection["files"]],
        },
    }


def beam_entry_time(
    entry: dict[str, Any],
    spec: dict[str, Any],
    data_version: str,
    output_dir: Path,
    elapsed: float,
    error: Exception | None = None,
) -> dict[str, Any]:
    row = {
        "position": entry["position"],
        "entry_index": entry["entry_index"],
        "repeat_index": entry["repeat_index"],
        "seed": entry["seed"],
        "model": spec["spec"],
        "tag": entry["output_tag"],
        "panels": entry["panels"],
        "general": entry["general"],
        "data_version": data_version,
        "wall_seconds": elapsed,
        "output_dir": str(output_dir),
    }
    if error is not None:
        row["error"] = repr(error)
    return row


def validate_beam_smoke_entry(expanded: list[dict[str, Any]]) -> dict[str, Any]:
    if len(expanded) != 1:
        raise ValueError("beam smoke grid must expand to exactly one entry")
    entry = expanded[0]
    options = EvaluationOptions(**entry["options"])
    spec = resolve_grid_model(entry)
    if spec.get("adapter") is None:
        raise ValueError("beam smoke requires a real adapter, not the base model")
    if entry["panels"] != ["dev"] or entry["general"]:
        raise ValueError("beam smoke requires exactly the dev panel with general=false")
    if options.row_limit != 5:
        raise ValueError("beam smoke requires row-limit 5")
    if options.beam_width != 32:
        raise ValueError("beam smoke requires beam-width 32")
    if options.decode != "beam" or options.rank != "seqlogprob":
        raise ValueError("beam smoke requires decode=beam and rank=seqlogprob")
    if not entry.get("data_version_override"):
        raise ValueError("beam smoke requires an explicit data-version")
    return entry


def beam_smoke_search_upper_bound(expanded: list[dict[str, Any]], processed_dirs: dict[str, Path]) -> dict[str, Any]:
    entries = []
    total = 0
    base_prior_rows = 0
    base_prior_candidates = 0
    for entry in expanded:
        options = EvaluationOptions(**entry["options"])
        if options.decode != "beam":
            raise ValueError("beam smoke cost extrapolation requires an all-beam grid")
        data_version = validate_data_version(str(entry.get("data_version", "v1")))
        rows = 0
        panel_rows = {}
        for panel_name in entry["panels"]:
            panel = panel_input(panel_name, processed_dir=processed_dirs[data_version], data_version=data_version)
            count = int(panel["rows"])
            if options.row_limit is not None:
                count = min(count, options.row_limit)
            panel_rows[panel_name] = count
            rows += count
        searches = rows * (1 + int(options.repair_words))
        if options.correction_sim == "monotone":
            searches += rows * int(options.correction_max_steps)
        if options.repair_sim == "strategy1":
            searches += rows * 2 * int(options.repair_max_steps)
        if options.slip == "on":
            searches += rows
        prior_rows = rows if float(options.base_prior) > 0.0 else 0
        prior_candidates = prior_rows * int(options.beam_width)
        entries.append(
            {
                "position": entry["position"],
                "tag": str(entry.get("output_tag", entry["position"])),
                "rows": rows,
                "panel_rows": panel_rows,
                "search_upper_bound": searches,
                "base_prior_rows": prior_rows,
                "base_prior_candidate_upper_bound": prior_candidates,
            }
        )
        total += searches
        base_prior_rows += prior_rows
        base_prior_candidates += prior_candidates
    return {
        "searches": total,
        "base_prior_rows": base_prior_rows,
        "base_prior_candidate_upper_bound": base_prior_candidates,
        "entries": entries,
    }


def measure_beam_smoke_base_prior(
    session: BeamSession, rows: list[dict[str, Any]], items: list[dict[str, Any]]
) -> dict[str, Any]:
    measurements = []
    for row, item in zip(rows, items, strict=True):
        candidates = [
            BeamCandidate(str(candidate["text"]), (), 0.0)
            for candidate in item.get("candidates", [])
            if isinstance(candidate, dict) and candidate.get("text")
        ]
        if not candidates:
            raise ValueError(f"beam smoke row {row['id']} has no candidates for base-prior measurement")
        _scores, info = base_scores(session.model, session.tokenizer, str(row["prompt"]), candidates, session.device)
        measurements.append(
            {
                "row_id": str(row["id"]),
                "candidates": int(info.get("candidates", len(candidates))),
                "wall_seconds": float(info.get("wall_seconds", 0.0)),
            }
        )
    candidate_count = sum(row["candidates"] for row in measurements)
    wall_seconds = sum(row["wall_seconds"] for row in measurements)
    if not measurements or candidate_count < 1 or wall_seconds <= 0.0:
        raise ValueError("beam smoke base-prior measurement did not produce positive candidate work")
    return {
        "rows": len(measurements),
        "candidates": candidate_count,
        "wall_seconds": wall_seconds,
        "per_candidate_seconds": wall_seconds / candidate_count,
        "row_measurements": measurements,
    }


def beam_smoke_cost_estimate(
    row_times: list[float],
    searches: int,
    data_seconds: float,
    load_seconds: float,
    model_loads: int,
    entry_count: int,
    base_prior_rows: int = 0,
    base_prior_candidate_upper_bound: int = 0,
    base_prior_per_candidate_seconds: float | None = None,
) -> dict[str, Any]:
    if len(row_times) != 5 or any(value <= 0 for value in row_times):
        raise ValueError("beam smoke needs five positive row wall times")
    if searches < 0 or model_loads < 1 or entry_count < 1:
        raise ValueError("beam smoke cost inputs are invalid")
    if base_prior_rows < 0 or base_prior_candidate_upper_bound < 0:
        raise ValueError("beam smoke base-prior work cannot be negative")
    mean_row = sum(row_times) / len(row_times)
    base_prior_seconds = 0.0
    base_prior_kind = "none"
    if base_prior_rows:
        if base_prior_per_candidate_seconds is not None:
            if base_prior_per_candidate_seconds <= 0.0 or not math.isfinite(base_prior_per_candidate_seconds):
                raise ValueError("beam smoke base-prior measurement must be positive and finite")
            base_prior_seconds = base_prior_per_candidate_seconds * base_prior_candidate_upper_bound
            base_prior_kind = "measured-per-candidate-upper-bound"
        else:
            scale = base_prior_rows / BEAM_SMOKE_BASE_PRIOR_REFERENCE_ROWS
            base_prior_seconds = BEAM_SMOKE_BASE_PRIOR_UPPER_SECONDS * scale
            base_prior_kind = "static-upper-bound"
    estimated_seconds = (
        data_seconds
        + load_seconds * model_loads
        + mean_row * searches
        + BEAM_SMOKE_ENTRY_OVERHEAD_SECONDS * entry_count
        + base_prior_seconds
    )
    estimated_gpu_minutes = estimated_seconds / 60.0
    estimated_cost = estimated_gpu_minutes * H100_HOURLY_COST_USD / 60.0
    return {
        "row_times": row_times,
        "mean_row_seconds": mean_row,
        "max_row_seconds": max(row_times),
        "search_upper_bound": searches,
        "data_seconds": data_seconds,
        "load_seconds_per_model": load_seconds,
        "model_loads": model_loads,
        "entry_overhead_seconds": BEAM_SMOKE_ENTRY_OVERHEAD_SECONDS * entry_count,
        "base_prior_rows": base_prior_rows,
        "base_prior_candidate_upper_bound": base_prior_candidate_upper_bound,
        "base_prior_per_candidate_seconds": base_prior_per_candidate_seconds,
        "base_prior_seconds": base_prior_seconds,
        "base_prior_estimate_kind": base_prior_kind,
        "estimated_seconds": estimated_seconds,
        "estimated_gpu_minutes": estimated_gpu_minutes,
        "estimated_cost_usd": estimated_cost,
        "budget_usd": BEAM_SMOKE_BUDGET_USD,
        "over_budget": estimated_cost > BEAM_SMOKE_BUDGET_USD,
    }


def run_beam_grid_entries(
    expanded: list[dict[str, Any]],
    grid_root: Path,
    processed_dirs: dict[str, Path],
    run_name: str,
    commit: str,
    digest: str,
    deadline: float | None = None,
    fresh_manifest: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    entry_times: list[dict[str, Any]] = []
    by_model: dict[str, list[dict[str, Any]]] = {}
    for entry in expanded:
        by_model.setdefault(entry["model"], []).append(entry)
    for model, entries in sorted(by_model.items()):
        reject_evaluation_deadline_passed(deadline, f"beam model load {model}")
        spec = resolve_model(model)
        load_start = time.monotonic()
        try:
            session = BeamSession.load(spec["adapter"], spec["tag"])
        except Exception as error:  # noqa: BLE001 - one bad adapter must not forfeit other models in a paid grid
            elapsed = print_timing(f"beam-model-load-{spec['tag']}", load_start)
            print(f"beam_model_load_failed model={model} error={error!r}", flush=True)
            traceback.print_exc()
            for entry in entries:
                data_version = validate_data_version(str(entry.get("data_version", "v1")))
                output_dir = grid_root / entry["output_tag"]
                output_dir.mkdir(parents=True, exist_ok=True)
                print(f"grid_entry_failed={entry['position']} tag={entry['output_tag']} error={error!r}", flush=True)
                entry_times.append(beam_entry_time(entry, spec, data_version, output_dir, elapsed, error))
            continue
        print_timing(f"beam-model-load-{spec['tag']}", load_start)
        try:
            for entry in entries:
                reject_evaluation_deadline_passed(deadline, f"beam grid entry {entry['position']}")
                entry_start = time.monotonic()
                options = EvaluationOptions(**entry["options"])
                data_version = validate_data_version(str(entry.get("data_version", "v1")))
                output_dir = grid_root / entry["output_tag"]
                output_dir.mkdir(parents=True, exist_ok=True)
                print(
                    f"grid_entry={entry['position']} tag={entry['output_tag']} beam=true "
                    f"repeat={entry['repeat_number']}/{entry['repeats']} seed={entry['seed']} data_version={data_version}",
                    flush=True,
                )
                try:
                    if entry["general"]:
                        raise ValueError("decode=beam does not run the general check inside the in-process evaluator")
                    results = run_beam_evaluation_entry(
                        spec,
                        entry["panels"],
                        session,
                        output_dir,
                        options,
                        entry["seed"],
                        processed_dirs[data_version],
                        data_version=data_version,
                        fresh_manifest=fresh_manifest,
                        **deadline_kwargs(deadline),
                    )
                except EvaluationDeadlineExceeded:
                    raise
                except Exception as error:  # noqa: BLE001 - match grid failure isolation for paid entries
                    elapsed = print_timing(f"entry-{entry['position']}-{entry['output_tag']}", entry_start)
                    print(
                        f"grid_entry_failed={entry['position']} tag={entry['output_tag']} error={error!r}", flush=True
                    )
                    traceback.print_exc()
                    entry_times.append(beam_entry_time(entry, spec, data_version, output_dir, elapsed, error))
                    continue
                elapsed = print_timing(f"entry-{entry['position']}-{entry['output_tag']}", entry_start)
                document = evaluation_document(run_name, commit, digest, entry["seed"], spec, options, results)
                document["billed_seconds"] = math.ceil(elapsed)
                write_evaluation_outputs(output_dir, document)
                entry_times.append(beam_entry_time(entry, spec, data_version, output_dir, elapsed))
        finally:
            session.close()
            del session
    return entry_times


def run_beam_smoke(
    smoke_entries: list[dict[str, Any]],
    cost_entries: list[dict[str, Any]],
    run_name: str,
    commit: str,
    digest: str,
) -> dict[str, Any]:
    start = time.time()
    for subdir in ("hf", "tmp", "billing"):
        (VOLUME_ROOT / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    run_name = clean_name(run_name, "run name")
    smoke_expanded = expand_grid_entries(smoke_entries)
    smoke_entry = validate_beam_smoke_entry(smoke_expanded)
    cost_expanded = expand_grid_entries(cost_entries)
    grid_root = RESULTS_ROOT / run_name
    grid_root.mkdir(parents=True, exist_ok=True)
    print(f"commit={commit}", flush=True)
    print(f"serve_image_digest={digest}", flush=True)
    print(
        f"beam_smoke entry_tag={smoke_entry['output_tag']} cost_entries={len(cost_expanded)}",
        flush=True,
    )
    data_start = time.monotonic()
    processed_dirs = prepare_grid_data([*cost_expanded, smoke_entry], grid_root, commit)
    data_seconds = time.monotonic() - data_start
    print_timing("beam-smoke-data", data_start)
    search_estimate = beam_smoke_search_upper_bound(cost_expanded, processed_dirs)

    spec = resolve_model(smoke_entry["model"])
    load_start = time.monotonic()
    session = BeamSession.load(spec["adapter"], spec["tag"])
    load_seconds = time.monotonic() - load_start
    print_timing("beam-smoke-model-load", load_start)
    options = EvaluationOptions(**smoke_entry["options"])
    data_version = validate_data_version(str(smoke_entry.get("data_version", "v1")))
    output_dir = grid_root / smoke_entry["output_tag"]
    output_dir.mkdir(parents=True, exist_ok=True)
    item_path = output_dir / "dev" / "per-item.jsonl"
    try:
        run_beam_evaluation_entry(
            spec,
            smoke_entry["panels"],
            session,
            output_dir,
            options,
            smoke_entry["seed"],
            processed_dirs[data_version],
            data_version=data_version,
        )
        items = read_jsonl(item_path)
        panel = panel_input("dev", processed_dir=processed_dirs[data_version], data_version=data_version)
        smoke_rows = load_rows(Path(panel["path"]))[: len(items)]
        if int(search_estimate["base_prior_rows"]):
            base_prior_measurement = measure_beam_smoke_base_prior(session, smoke_rows, items)
        else:
            base_prior_measurement = {"rows": 0, "candidates": 0, "wall_seconds": 0.0, "per_candidate_seconds": None}
    finally:
        session.close()
        del session

    failed = [item for item in items if item.get("failed")]
    if failed:
        raise RuntimeError(f"beam smoke had {len(failed)} failed rows: {', '.join(item['id'] for item in failed)}")
    row_times = [float((item.get("beam") or {}).get("wall_seconds", 0.0)) for item in items]
    for position, row_time in enumerate(row_times, 1):
        print(f"beam_smoke_row={position}/5 wall_seconds={row_time:.3f}", flush=True)
    cost = beam_smoke_cost_estimate(
        row_times=row_times,
        searches=int(search_estimate["searches"]),
        data_seconds=data_seconds,
        load_seconds=load_seconds,
        model_loads=len({str(entry["model"]) for entry in cost_expanded}),
        entry_count=len(cost_expanded),
        base_prior_rows=int(search_estimate["base_prior_rows"]),
        base_prior_candidate_upper_bound=int(search_estimate["base_prior_candidate_upper_bound"]),
        base_prior_per_candidate_seconds=float(base_prior_measurement["per_candidate_seconds"])
        if base_prior_measurement["per_candidate_seconds"] is not None
        else None,
    )
    billed = math.ceil(time.time() - start)
    document = {
        "schema": 1,
        "kind": "beam-smoke",
        "run_name": run_name,
        "commit": commit,
        "image_digest": digest,
        "smoke_entry": {
            "model": smoke_entry["model"],
            "tag": smoke_entry["output_tag"],
            "data_version": data_version,
            "rows": len(items),
            "beam_width": options.beam_width,
        },
        "search_estimate": search_estimate,
        "base_prior_measurement": base_prior_measurement,
        "cost": cost,
        "billed_seconds": billed,
        "artifacts": {"summary_path": str(grid_root / "smoke-summary.json")},
    }
    write_json(grid_root / "smoke-summary.json", document)
    billing_record(
        "beam-smoke",
        run_name,
        {
            "run_name": run_name,
            "commit": commit,
            "image_digest": digest,
            "billed_seconds": billed,
            "cost": cost,
            "returncode": 1 if cost["over_budget"] else 0,
        },
    )
    print(
        "beam_smoke_extrapolation "
        f"searches={search_estimate['searches']} mean_row_seconds={cost['mean_row_seconds']:.3f} "
        f"base_prior_seconds={cost['base_prior_seconds']:.2f} "
        f"estimated_gpu_minutes={cost['estimated_gpu_minutes']:.2f} "
        f"estimated_cost_usd={cost['estimated_cost_usd']:.2f} budget_usd={cost['budget_usd']:.2f}",
        flush=True,
    )
    if cost["over_budget"]:
        raise RuntimeError("beam smoke extrapolated grid cost is over the $4 budget; stopping before the full grid")
    return document


def validate_hard_cap_minutes(value: float | None) -> float | None:
    if value is None:
        return None
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ValueError("hard cap minutes must be a positive finite number")
    minutes = float(value)
    if minutes == 0.0:
        return None
    if not math.isfinite(minutes) or minutes < 0.0:
        raise ValueError("hard cap minutes must be a positive finite number")
    return minutes * 60.0


def required_hard_cap_seconds(value: float | None, label: str) -> float:
    seconds = validate_hard_cap_minutes(value)
    if seconds is None:
        raise ValueError(f"{label} requires a positive hard cap in minutes")
    return seconds


def modal_timeout_seconds(hard_cap_minutes: float, label: str) -> int:
    return math.ceil(required_hard_cap_seconds(hard_cap_minutes, label) + MODAL_TIMEOUT_MARGIN_SECONDS)


def spawn_capped_function(function: Any, label: str, cap_minutes: float, *args: Any, **kwargs: Any) -> Any:
    timeout = modal_timeout_seconds(cap_minutes, label)
    return function.with_options(timeout=timeout).spawn(*args, **kwargs)


def write_grid_run_outputs(
    grid_root: Path,
    run_name: str,
    commit: str,
    digest: str,
    entry_times: list[dict[str, Any]],
    stage_times: dict[str, float],
    start: float,
    hard_cap_minutes: float = 0.0,
    stopped: dict[str, Any] | None = None,
    auxiliary: dict[str, Any] | None = None,
    adapter_pin: dict[str, Any] | None = None,
    failure: dict[str, Any] | None = None,
    fresh_reporting: dict[str, Any] | None = None,
    attempt_spent: bool = False,
) -> dict[str, Any]:
    entry_times.sort(key=lambda entry: int(entry["position"]))
    billed = math.ceil(time.time() - start)
    failed = [entry["tag"] for entry in entry_times if "error" in entry]
    auxiliary_failed = bool(auxiliary and auxiliary.get("enabled") and not auxiliary.get("ok"))
    exit_code = 2 if stopped is not None else 1 if failed or auxiliary_failed or failure is not None else 0
    document: dict[str, Any] = {
        "schema": 1,
        "kind": "evaluation-grid",
        "run_name": run_name,
        "commit": commit,
        "image_digest": digest,
        "entries": entry_times,
        "failed_entries": failed,
        "stage_times": stage_times,
        "billed_seconds": billed,
        "exit_code": exit_code,
        "status": "stopped" if stopped is not None else "failed" if exit_code else "ok",
    }
    if attempt_spent:
        document["attempt_spent"] = True
    if auxiliary is not None and auxiliary.get("enabled"):
        document["auxiliary"] = {
            "ok": bool(auxiliary.get("ok")),
            "problems": list(auxiliary.get("problems", [])),
            "errors": list(auxiliary.get("errors", [])),
        }
    if adapter_pin is not None:
        document["adapter_pin"] = adapter_pin
    if fresh_reporting is not None:
        document.update(fresh_reporting)
    if hard_cap_minutes:
        document["hard_cap_minutes"] = hard_cap_minutes
    if stopped is not None:
        document["stopped"] = stopped
        write_json(grid_root / "grid-stopped.json", stopped)
    if failure is not None:
        document["failure"] = failure
        write_json(grid_root / str(failure.get("marker", "grid-failed.json")), failure)
    write_json(grid_root / "grid-summary.json", document)
    billing_record(
        "grid",
        run_name,
        {
            "run_name": run_name,
            "commit": commit,
            "image_digest": digest,
            "billed_seconds": billed,
            "entries": entry_times,
            "stage_times": stage_times,
            "failed_entries": failed,
            "hard_cap_minutes": hard_cap_minutes,
            "stopped": stopped,
            "failure": failure,
            "returncode": exit_code,
        },
    )
    return document


def write_fresh_smoke_only_outputs(
    grid_root: Path,
    run_name: str,
    commit: str,
    digest: str,
    stage_times: dict[str, float],
    start: float,
    hard_cap_minutes: float,
    smoke: dict[str, Any] | None = None,
    adapter_pin: dict[str, Any] | None = None,
    failure: dict[str, Any] | None = None,
    fresh_reporting: dict[str, Any] | None = None,
) -> dict[str, Any]:
    billed = math.ceil(time.time() - start)
    exit_code = 1 if failure is not None else 0
    document: dict[str, Any] = {
        "schema": 1,
        "kind": "fresh-smoke-only",
        "run_name": run_name,
        "commit": commit,
        "image_digest": digest,
        "status": "failed" if failure is not None else "ok",
        "exit_code": exit_code,
        "stage_times": stage_times,
        "billed_seconds": billed,
        "hard_cap_minutes": hard_cap_minutes,
        "fresh_inputs_required": False,
    }
    if smoke is not None:
        document["smoke"] = smoke
    if adapter_pin is not None:
        document["adapter_pin"] = adapter_pin
    if fresh_reporting is not None:
        document.update(fresh_reporting)
    if failure is not None:
        document["failure"] = failure
        write_json(grid_root / "smoke-only-failed.json", failure)
    write_json(grid_root / "smoke-only-summary.json", document)
    billing_record(
        "fresh-smoke-only",
        run_name,
        {
            "run_name": run_name,
            "commit": commit,
            "image_digest": digest,
            "billed_seconds": billed,
            "stage_times": stage_times,
            "hard_cap_minutes": hard_cap_minutes,
            "failure": failure,
            "returncode": exit_code,
        },
    )
    return document


FROZEN_PUBLIC_VARIANTS = ("plain", "instructed")


def frozen_public_invocations() -> list[tuple[str, int]]:
    return [(variant, seed) for variant in FROZEN_PUBLIC_VARIANTS for seed in REPEAT_SEEDS]


def eval_public_command(variant: str, seed: int) -> list[str]:
    if variant not in FROZEN_PUBLIC_VARIANTS:
        raise ValueError(f"unknown frozen public prompt variant {variant!r}")
    command = ["bash", "submission/eval_public.sh", BASE_MODEL, str(seed)]
    if variant != "plain":
        command.append(variant)
    return command


def frozen_public_work_dir(output_root: Path, variant: str, seed: int) -> Path:
    model_slug = BASE_MODEL.replace("/", "-")
    return output_root / "evaluations" / f"frozen-{variant}-{model_slug}-seed-{seed}"


def frozen_public_stopped(
    error: EvaluationDeadlineExceeded,
    run_name: str,
    commit: str,
    digest: str,
    hard_cap_minutes: float,
    monotonic_start: float,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "reason": "hard_time_cap",
        "message": str(error),
        "run_name": run_name,
        "commit": commit,
        "image_digest": digest,
        "hard_cap_minutes": float(hard_cap_minutes),
        "elapsed_seconds": time.monotonic() - monotonic_start,
        "completed_invocations": len(records),
        "completed_invocation_labels": [str(record["label"]) for record in records],
        "marker": "frozen-public-stopped.json",
    }


def write_frozen_public_outputs(
    output_root: Path,
    run_name: str,
    commit: str,
    digest: str,
    records: list[dict[str, Any]],
    stage_times: dict[str, float],
    start: float,
    hard_cap_minutes: float,
    stopped: dict[str, Any] | None = None,
    failure: str | None = None,
) -> dict[str, Any]:
    billed = math.ceil(time.time() - start)
    document: dict[str, Any] = {
        "schema": 1,
        "kind": "frozen-public-evaluation",
        "run_name": run_name,
        "commit": commit,
        "image_digest": digest,
        "model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "seeds": list(REPEAT_SEEDS),
        "prompt_variants": list(FROZEN_PUBLIC_VARIANTS),
        "invocations": records,
        "stage_times": stage_times,
        "hard_cap_minutes": float(hard_cap_minutes),
        "billed_seconds": billed,
    }
    if stopped is not None:
        document["stopped"] = stopped
        write_json(output_root / "frozen-public-stopped.json", stopped)
    if failure is not None:
        document["failure"] = failure
    write_json(output_root / "frozen-public-summary.json", document)
    billing_record(
        "frozen-public",
        run_name,
        {
            "run_name": run_name,
            "commit": commit,
            "image_digest": digest,
            "billed_seconds": billed,
            "invocations": records,
            "stage_times": stage_times,
            "hard_cap_minutes": hard_cap_minutes,
            "stopped": stopped,
            "failure": failure,
            "returncode": 2 if stopped is not None or failure is not None else 0,
        },
    )
    return document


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
            "RUN " + " ".join(beam_python_install_command(Path(BEAM_DEPS_DIR))),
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
    draws: int = 8,
    temperature: float = 0.7,
    top_k: int = 0,
    top_p: float = 0.9,
    min_p: float = 0.0,
    prompt_variant: str = "plain",
    repair_words: int = 0,
    repair_sim: str = "none",
    repair_max_steps: int = 0,
    general: bool = True,
) -> dict[str, Any]:
    start = time.time()
    for subdir in ("hf", "tmp", "billing"):
        (VOLUME_ROOT / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    run_name = clean_name(run_name, "run name")
    panels = parse_panels(panels)
    if not panels and not general:
        raise ValueError("evaluation needs panels unless general is true")
    options = validate_evaluation_options(
        EvaluationOptions(
            decode=decode,
            row_limit=row_limit,
            wording=wording,
            draws=draws,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            prompt_variant=prompt_variant,
            repair_words=repair_words,
            repair_sim=repair_sim,
            repair_max_steps=repair_max_steps,
        )
    )
    spec = resolve_model(model)
    data_version = data_version_for_spec(spec)
    rank = adapter_rank(spec["adapter"]) if spec["adapter"] is not None else 64
    tag = result_tag(spec, options, SEED)
    if data_version != "v1":
        tag = clean_name(f"{tag}-data-{data_version}", "result tag")
    output_dir = RESULTS_ROOT / run_name / tag
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"commit={commit}", flush=True)
    print(f"serve_image_digest={digest}", flush=True)
    print(f"results={output_dir}", flush=True)
    try:
        processed_dir = prepare_processed_data(
            commit, output_dir / "setup", spanish="spanish" in panels, data_version=data_version
        )
        prepare_evaluation_panels(panels, processed_dir, output_dir / "setup", data_version=data_version)
        adapters = [] if spec["adapter"] is None else [(spec["tag"], spec["adapter"])]
        entry_start = time.monotonic()
        server_start = time.monotonic()
        with vllm_server(adapters, output_dir / "vllm.server.log", max_lora_rank=rank) as endpoint:
            print_timing("vllm-ready", server_start)
            results = run_evaluation_entry(
                spec,
                panels,
                endpoint,
                output_dir,
                options,
                SEED,
                processed_dir,
                general=general,
                data_version=data_version,
            )
        print_timing("entry", entry_start)
        document = evaluation_document(run_name, commit, digest, SEED, spec, options, results)
        billed = math.ceil(time.time() - start)
        document["billed_seconds"] = billed
        write_evaluation_outputs(output_dir, document)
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
            tag,
        )
        print(f"modal_billed_seconds={billed}", flush=True)
        return document
    finally:
        volume.commit()


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=60 * 60)
def beam_smoke(
    smoke_entries: list[dict[str, Any]], cost_entries: list[dict[str, Any]], run_name: str, commit: str, digest: str
) -> dict[str, Any]:
    try:
        return run_beam_smoke(smoke_entries, cost_entries, run_name, commit, digest)
    finally:
        volume.commit()


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=MODAL_TIMEOUT_MARGIN_SECONDS)
def evaluate_grid(
    entries: list[dict[str, Any]],
    run_name: str,
    commit: str,
    digest: str,
    hard_cap_minutes: float = 0.0,
    fresh_manifest: dict[str, Any] | None = None,
    no_nominee: bool = False,
    fresh_seal_pin: bool = False,
    attempt_claims: Any = None,
) -> dict[str, Any]:
    start = time.time()
    monotonic_start = time.monotonic()
    hard_cap_seconds = required_hard_cap_seconds(hard_cap_minutes, "grid evaluation")
    deadline = monotonic_start + hard_cap_seconds
    for subdir in ("hf", "tmp", "billing"):
        (VOLUME_ROOT / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    run_name = clean_name(run_name, "run name")
    adapter_pin = None
    validate_fresh_adapter_pin(entries)
    if no_nominee:
        validate_no_nominee_fresh_grid(entries)
    fresh_reporting = fresh_no_nominee_reporting_metadata() if no_nominee and grid_has_fresh_panels(entries) else None
    if grid_has_fresh_panels(entries):
        adapter_pin = verify_pinned_fresh_adapter_files()
        print(f"fresh_adapter_pin=verified path={adapter_pin['path']}", flush=True)
    candidate_pin = verify_candidate_adapter_file(entries)
    if candidate_pin is not None:
        if adapter_pin is None:
            adapter_pin = {}
        adapter_pin["candidate"] = candidate_pin
        print(f"candidate_adapter_pin=verified run={candidate_pin['run_name']} path={candidate_pin['path']}", flush=True)
    expanded = expand_grid_entries(entries)
    beam_entries = [entry for entry in expanded if str(entry["options"].get("decode")) == "beam"]
    server_entries = [entry for entry in expanded if str(entry["options"].get("decode")) != "beam"]
    adapters, max_rank = grid_adapters(server_entries)
    grid_root = create_fresh_result_root(run_name)
    data_versions = sorted({entry["data_version"] for entry in expanded})
    print(f"commit={commit}", flush=True)
    print(f"serve_image_digest={digest}", flush=True)
    print(
        f"grid_entries={len(expanded)} adapters={len(adapters)} max_lora_rank={max_rank} "
        f"data_versions={','.join(data_versions)} hard_cap_minutes={hard_cap_minutes}",
        flush=True,
    )
    stage_times: dict[str, float] = {}
    entry_times: list[dict[str, Any]] = []
    auxiliary: dict[str, Any] = {"enabled": False}
    stopped = None
    fresh_training_selection = None
    strict_fresh = no_nominee and grid_has_fresh_panels(entries)
    attempt_acquired = False
    input_preflight_completed = False
    try:
        try:
            if strict_fresh:
                try:
                    claim_fresh_generation_attempt(
                        run_name,
                        commit,
                        digest,
                        EXPECTED_FRESH_SEAL_SHA256,
                        claim_store=attempt_claims,
                    )
                    acquire_fresh_generation_attempt(run_name, commit, digest, EXPECTED_FRESH_SEAL_SHA256)
                    attempt_acquired = True
                    volume.commit()
                except FreshGenerationAttemptRefused as error:
                    failure = {
                        "reason": "fresh_generation_attempt_refused",
                        "message": repr(error),
                        "run_name": run_name,
                        "commit": commit,
                        "image_digest": digest,
                        "elapsed_seconds": time.monotonic() - monotonic_start,
                        "fresh_input_opened": False,
                        "fresh_generation_started": False,
                        "attempt_spent": True,
                        "completed_entries": len(entry_times),
                        "completed_entry_tags": [str(entry["tag"]) for entry in entry_times],
                        "marker": "grid-attempt-refused.json",
                    }
                    document = write_grid_run_outputs(
                        grid_root,
                        run_name,
                        commit,
                        digest,
                        entry_times,
                        stage_times,
                        start,
                        hard_cap_minutes=hard_cap_minutes,
                        auxiliary=auxiliary,
                        adapter_pin=adapter_pin,
                        failure=failure,
                        fresh_reporting=fresh_reporting,
                        attempt_spent=True,
                    )
                    print(f"modal_billed_seconds={document['billed_seconds']}", flush=True)
                    return document
            data_start = time.monotonic()
            processed_dirs = prepare_grid_data(expanded, grid_root, commit, deadline)
            stage_times["data"] = time.monotonic() - data_start
            reject_evaluation_deadline_passed(deadline, "grid evaluation after data preparation")
            if beam_entries:
                beam_start = time.monotonic()
                entry_times.extend(
                    run_beam_grid_entries(
                            beam_entries, grid_root, processed_dirs, run_name, commit, digest, deadline, fresh_manifest
                        )
                )
                stage_times["beam_entries"] = time.monotonic() - beam_start
            if server_entries:
                server_start = time.monotonic()
                with vllm_server(
                    adapters, grid_root / "vllm.server.log", max_lora_rank=max_rank, deadline=deadline
                ) as endpoint:
                    stage_times["vllm_ready"] = print_timing("vllm-ready", server_start)
                    smoke_start = time.monotonic()
                    preflight_stage = "fresh_input_preflight"
                    try:
                        if grid_has_fresh_panels(server_entries):
                            if "v3" not in processed_dirs:
                                raise ValueError("fresh evaluation requires v3 processed data")
                            strict_sealed_shape = no_nominee or fresh_seal_pin
                            preflight = verify_fresh_postsmoke_preflight(
                                fresh_manifest,
                                processed_dirs["v3"],
                                candidate_pin,
                                strict_sealed_shape=strict_sealed_shape,
                            )
                            input_preflight_completed = True
                            fresh_training_selection = fresh_grid_training_selection(entries, processed_dirs["v3"], "v3")
                            write_json(grid_root / "fresh-input-preflight.json", preflight)
                            if strict_fresh and attempt_acquired:
                                update_fresh_generation_attempt(
                                    run_name,
                                    "input_accessed",
                                    input_access="verified_before_generation",
                                    input_accessed=True,
                                )
                                volume.commit()
                        preflight_stage = "fresh_smoke"
                        smoke = run_fresh_smoke_gate(
                            server_entries, endpoint, grid_root / "smoke", deadline, no_nominee=no_nominee
                        )
                        if smoke.get("enabled"):
                            stage_times["fresh_smoke"] = print_timing("fresh-smoke", smoke_start)
                    except EvaluationDeadlineExceeded:
                        raise
                    except Exception as error:  # noqa: BLE001 - write the terminal status before exiting the paid job
                        failure = {
                            "reason": f"{preflight_stage}_failed",
                            "message": repr(error),
                            "run_name": run_name,
                            "commit": commit,
                            "image_digest": digest,
                            "elapsed_seconds": time.monotonic() - monotonic_start,
                            "fresh_input_opened": input_preflight_completed,
                            "fresh_generation_started": False,
                            "attempt_spent": strict_fresh,
                            "completed_entries": len(entry_times),
                            "completed_entry_tags": [str(entry["tag"]) for entry in entry_times],
                            "marker": "grid-smoke-failed.json"
                            if preflight_stage == "fresh_smoke"
                            else "grid-input-preflight-failed.json",
                        }
                        if strict_fresh and attempt_acquired:
                            update_fresh_generation_attempt(
                                run_name,
                                "failed",
                                failure_reason=str(failure["reason"]),
                                input_accessed=input_preflight_completed,
                                generation_started=False,
                                attempt_spent=True,
                            )
                            volume.commit()
                        document = write_grid_run_outputs(
                            grid_root,
                            run_name,
                            commit,
                            digest,
                            entry_times,
                            stage_times,
                            start,
                            hard_cap_minutes=hard_cap_minutes,
                            auxiliary=auxiliary,
                            adapter_pin=adapter_pin,
                            failure=failure,
                            fresh_reporting=fresh_reporting,
                            attempt_spent=strict_fresh,
                        )
                        print(f"modal_billed_seconds={document['billed_seconds']}", flush=True)
                        return document
                    if strict_fresh and attempt_acquired:
                        update_fresh_generation_attempt(run_name, "started", generation_started=True)
                        volume.commit()
                    run_grid_entries(
                        server_entries,
                        endpoint,
                        grid_root,
                        processed_dirs,
                        run_name,
                        commit,
                        digest,
                        deadline,
                        fresh_manifest=fresh_manifest,
                        fresh_training_selection=fresh_training_selection,
                        fresh_overlap_policy="report" if no_nominee else "abort",
                        strict_single_request=strict_fresh,
                        stop_on_entry_failure=strict_fresh,
                        entry_times_out=entry_times,
                    )
                    if not any("error" in entry for entry in entry_times):
                        auxiliary_start = time.monotonic()
                        auxiliary = run_fresh_auxiliary_outputs(
                            server_entries, endpoint, grid_root, deadline, no_nominee=no_nominee
                        )
                        if auxiliary.get("enabled"):
                            stage_times["fresh_auxiliary"] = print_timing("fresh-auxiliary", auxiliary_start)
            else:
                print("vllm_skipped=all grid entries use in-process beam decoding", flush=True)
            reject_evaluation_deadline_passed(deadline, "grid completion")
        except EvaluationDeadlineExceeded as error:
            stopped = {
                "reason": "hard_time_cap",
                "message": str(error),
                "run_name": run_name,
                "commit": commit,
                "image_digest": digest,
                "hard_cap_minutes": float(hard_cap_minutes),
                "elapsed_seconds": time.monotonic() - monotonic_start,
                "attempt_spent": strict_fresh,
                "completed_entries": len(entry_times),
                "completed_entry_tags": [str(entry["tag"]) for entry in entry_times],
                "marker": "grid-stopped.json",
            }
        document = write_grid_run_outputs(
            grid_root,
            run_name,
            commit,
            digest,
            entry_times,
            stage_times,
            start,
            hard_cap_minutes=hard_cap_minutes,
            stopped=stopped,
            auxiliary=auxiliary,
            adapter_pin=adapter_pin,
            fresh_reporting=fresh_reporting,
            attempt_spent=strict_fresh,
        )
        if strict_fresh and attempt_acquired:
            terminal_state = "completed" if document.get("status") == "ok" and int(document.get("exit_code", 1)) == 0 else "failed"
            update_fresh_generation_attempt(
                run_name,
                terminal_state,
                terminal_status=str(document.get("status")),
                terminal_exit_code=int(document.get("exit_code", 1)),
                completed_entries=len(entry_times),
                failed_entries=list(document.get("failed_entries", [])),
                stopped_reason=str((stopped or {}).get("reason") or ""),
                attempt_spent=True,
            )
            volume.commit()
        print(f"modal_billed_seconds={document['billed_seconds']}", flush=True)
        return document
    finally:
        if strict_fresh and attempt_acquired:
            try:
                current = read_fresh_generation_attempt()
                if current.get("state") not in {"completed", "failed"}:
                    update_fresh_generation_attempt(
                        run_name,
                        "failed",
                        failure_reason="uncertain_process_exit",
                        uncertain_exit=True,
                        attempt_spent=True,
                    )
            except Exception as error:  # noqa: BLE001 - never mask the evaluation result while closing the volume
                print(f"fresh_attempt_state_close_failed={error!r}", flush=True)
        volume.commit()


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=MODAL_TIMEOUT_MARGIN_SECONDS)
def evaluate_fresh_smoke_only(
    entries: list[dict[str, Any]],
    run_name: str,
    commit: str,
    digest: str,
    hard_cap_minutes: float = 0.0,
    no_nominee: bool = False,
) -> dict[str, Any]:
    start = time.time()
    monotonic_start = time.monotonic()
    hard_cap_seconds = required_hard_cap_seconds(hard_cap_minutes, "fresh smoke-only evaluation")
    deadline = monotonic_start + hard_cap_seconds
    for subdir in ("hf", "tmp", "billing"):
        (VOLUME_ROOT / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    run_name = clean_name(run_name, "run name")
    grid_root = create_fresh_result_root(run_name)
    stage_times: dict[str, float] = {}
    smoke = None
    adapter_pin = None
    failure = None
    fresh_reporting = None
    try:
        validate_fresh_adapter_pin(entries)
        if no_nominee:
            validate_no_nominee_fresh_grid(entries)
            fresh_reporting = fresh_no_nominee_reporting_metadata()
        adapter_pin = verify_pinned_fresh_adapter_files()
        candidate_pin = verify_candidate_adapter_file(entries)
        if candidate_pin is not None:
            adapter_pin["candidate"] = candidate_pin
        expanded = expand_grid_entries(entries)
        server_entries = [entry for entry in expanded if str(entry["options"].get("decode")) != "beam"]
        if len(server_entries) != len(expanded) or not server_entries:
            raise ValueError("fresh smoke-only mode requires only server-decoded fresh grid entries")
        adapters, max_rank = grid_adapters(server_entries)
        print(f"commit={commit}", flush=True)
        print(f"serve_image_digest={digest}", flush=True)
        print(f"smoke_only_entries={len(server_entries)} hard_cap_minutes={hard_cap_minutes}", flush=True)
        server_start = time.monotonic()
        with vllm_server(adapters, grid_root / "vllm.server.log", max_lora_rank=max_rank, deadline=deadline) as endpoint:
            stage_times["vllm_ready"] = print_timing("vllm-ready", server_start)
            smoke_start = time.monotonic()
            smoke = run_fresh_smoke_gate(server_entries, endpoint, grid_root / "smoke", deadline, no_nominee=no_nominee)
            stage_times["fresh_smoke"] = print_timing("fresh-smoke", smoke_start)
        reject_evaluation_deadline_passed(deadline, "fresh smoke-only completion")
    except Exception as error:  # noqa: BLE001 - a rehearsal failure must still leave a terminal status document
        failure = {
            "reason": "fresh_smoke_only_failed",
            "message": repr(error),
            "run_name": run_name,
            "commit": commit,
            "image_digest": digest,
            "elapsed_seconds": time.monotonic() - monotonic_start,
            "fresh_inputs_required": False,
            "fresh_generation_started": False,
        }
    try:
        return write_fresh_smoke_only_outputs(
            grid_root,
            run_name,
            commit,
            digest,
            stage_times,
            start,
            hard_cap_minutes,
            smoke=smoke,
            adapter_pin=adapter_pin,
            failure=failure,
            fresh_reporting=fresh_reporting,
        )
    finally:
        volume.commit()


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=MODAL_TIMEOUT_MARGIN_SECONDS)
def evaluate_frozen_public(run_name: str, commit: str, digest: str, hard_cap_minutes: float = 0.0) -> dict[str, Any]:
    start = time.time()
    monotonic_start = time.monotonic()
    hard_cap_seconds = required_hard_cap_seconds(hard_cap_minutes, "frozen-public evaluation")
    deadline = monotonic_start + hard_cap_seconds
    for subdir in ("hf", "tmp", "billing"):
        (VOLUME_ROOT / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    run_name = clean_name(run_name, "run name")
    output_root = create_fresh_result_root(run_name)
    print(f"commit={commit}", flush=True)
    print(f"serve_image_digest={digest}", flush=True)
    print(f"results={output_root} hard_cap_minutes={hard_cap_minutes}", flush=True)
    records: list[dict[str, Any]] = []
    stage_times: dict[str, float] = {}
    stopped = None
    failure = None
    try:
        try:
            server_start = time.monotonic()
            with vllm_server([], output_root / "vllm.server.log", deadline=deadline) as endpoint:
                stage_times["vllm_ready"] = print_timing("vllm-ready", server_start)
                for variant, seed in frozen_public_invocations():
                    label = f"{variant}-seed-{seed}"
                    reject_evaluation_deadline_passed(deadline, f"frozen public evaluation {label}")
                    work_dir = frozen_public_work_dir(output_root, variant, seed)
                    log_path = output_root / f"{label}.log"
                    if work_dir.exists() or log_path.exists():
                        raise RuntimeError(f"frozen public output already exists for {label}: {work_dir}")
                    command = eval_public_command(variant, seed)
                    env = subprocess_env()
                    env.update(
                        {
                            "VLLM_SERVER_URL": endpoint,
                            "INITIALS_EVAL_ROOT": str(output_root / "evaluations"),
                        }
                    )
                    invocation_start = time.monotonic()
                    returncode = run_process_group_logged(
                        command,
                        log_path,
                        env,
                        timeout=seconds_until_deadline(deadline),
                    )
                    elapsed = time.monotonic() - invocation_start
                    if returncode:
                        raise RuntimeError(f"{label} public evaluation exited {returncode}; inspect {log_path}")
                    aggregate_path = work_dir / "aggregate-summary.json"
                    if not aggregate_path.is_file():
                        raise FileNotFoundError(f"{label} did not write {aggregate_path}")
                    aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
                    if int(aggregate.get("seed", -1)) != seed:
                        raise RuntimeError(f"{label} aggregate seed mismatch: {aggregate.get('seed')}")
                    if aggregate.get("prompt_variant") != variant:
                        raise RuntimeError(
                            f"{label} aggregate prompt variant mismatch: {aggregate.get('prompt_variant')}"
                        )
                    if aggregate.get("panel_suite") != "frozen":
                        raise RuntimeError(f"{label} aggregate panel suite mismatch: {aggregate.get('panel_suite')}")
                    if aggregate.get("model_arg") != BASE_MODEL or aggregate.get("served_model") != BASE_MODEL:
                        raise RuntimeError(f"{label} aggregate model mismatch")
                    totals = aggregate.get("totals", {}).get("all", {})
                    records.append(
                        {
                            "label": label,
                            "prompt_variant": variant,
                            "seed": seed,
                            "command": command,
                            "log_path": str(log_path),
                            "work_dir": str(work_dir),
                            "aggregate_summary": str(aggregate_path),
                            "wall_seconds": elapsed,
                            "exact_words@3": {
                                "micro_rate": totals.get("micro_rate"),
                                "equal_weight_rate": totals.get("equal_weight_rate"),
                                "hits": totals.get("hits"),
                                "items": totals.get("items"),
                            },
                        }
                    )
                    print(
                        f"frozen_public_entry={label} seconds={elapsed:.3f} "
                        f"equal_weight={100.0 * float(totals.get('equal_weight_rate') or 0.0):.4f}",
                        flush=True,
                    )
            reject_evaluation_deadline_passed(deadline, "frozen public completion")
        except EvaluationDeadlineExceeded as error:
            stopped = frozen_public_stopped(
                error, run_name, commit, digest, hard_cap_minutes, monotonic_start, records
            )
        except Exception as error:
            failure = repr(error)
            traceback.print_exc()
        document = write_frozen_public_outputs(
            output_root,
            run_name,
            commit,
            digest,
            records,
            stage_times,
            start,
            hard_cap_minutes,
            stopped=stopped,
            failure=failure,
        )
        print(f"modal_billed_seconds={document['billed_seconds']}", flush=True)
        if stopped is not None:
            raise RuntimeError(
                f"frozen public hard time cap fired after {stopped['elapsed_seconds']:.1f} seconds; "
                "completed invocations and frozen-public-stopped.json were written"
            )
        if failure is not None:
            raise RuntimeError(f"frozen public evaluation failed after writing partial artifacts: {failure}")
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
        if pool != "instruction":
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
        elif pool == "instruction":
            require_success(
                run_logged(instruction_prompts_command(output_dir), output_dir / "instruction-prompts"),
                "instruction prompts",
            )
            input_path = output_dir / "instruction-prompts.jsonl"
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
        stem = {"constraint": "general-cf", "gsm8k": "general-math", "instruction": "general-ip"}.get(
            pool, "general-sd"
        )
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
        recipe = resolve_label_recipe(recipe_for_run_name(checkpoint_dirs[0].parent.name))
        data_version = recipe_data_version(recipe["fields"]) if recipe["recipe_known"] else "v1"
        processed_dir = prepare_processed_data(commit, output_dir / "setup", data_version=data_version)
        adapters = [(checkpoint.name, checkpoint) for checkpoint in checkpoint_dirs]
        max_rank = max(64, *(adapter_rank(checkpoint) for checkpoint in checkpoint_dirs))
        training_selection = training_file_selection({"adapter": checkpoint_dirs[0]}, processed_dir)
        data_info = processed_data_info(processed_dir, data_version)
        results = []
        with vllm_server(adapters, output_dir / "vllm.server.log", max_lora_rank=max_rank) as endpoint:
            panel = panel_input("dev", processed_dir=processed_dir, data_version=data_version)
            for checkpoint in checkpoint_dirs:
                panel_dir = output_dir / checkpoint.name
                command = evaluation_command(
                    panel,
                    checkpoint.name,
                    endpoint,
                    panel_dir,
                    training_files=training_selection["files"],
                    training_recipe=training_selection["recipe"],
                    data_version=data_version,
                    processed_manifest_sha256=data_info["manifest_sha256"],
                )
                result = run_logged(command, panel_dir / "run")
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
            "data": data_info,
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


def print_beam_smoke_summary(document: dict[str, Any]) -> None:
    cost = document["cost"]
    print(f"beam smoke rows={document['smoke_entry']['rows']} billed_seconds={document['billed_seconds']}")
    for position, row_time in enumerate(cost["row_times"], 1):
        print(f"row {position}: {row_time:.3f}s")
    print(
        f"extrapolation searches={cost['search_upper_bound']} "
        f"gpu_minutes={cost['estimated_gpu_minutes']:.2f} cost_usd={cost['estimated_cost_usd']:.2f}"
    )


def print_grid_summary(document: dict[str, Any]) -> None:
    print(f"grid entries={len(document['entries'])} billed_seconds={document['billed_seconds']}")
    print("position  tag                                      seed   seconds")
    for entry in document["entries"]:
        print(f"{entry['position']:>8}  {entry['tag']:<40}  {entry['seed']:>5}  {entry['wall_seconds']:>8.1f}")


def print_fresh_smoke_only_summary(document: dict[str, Any]) -> None:
    print(f"fresh smoke-only status={document['status']} billed_seconds={document['billed_seconds']}")
    smoke = document.get("smoke") or {}
    for row in smoke.get("generation", []):
        times = ",".join(f"{key}={value:.3f}s" for key, value in sorted((row.get("row_times") or {}).items()))
        print(f"{row['system']}: rows={row['rows']} draws_per_row={row['draws_per_row']} {times}")
        canary = row.get("canary_row") or {}
        if canary:
            print(f"regex_canary: id={canary['id']} letters={canary['letters']!r} passed={canary['passed']}")
        for row_id, evidence in sorted((row.get("row_evidence") or {}).items()):
            print(
                f"{row_id}: finish_reasons={evidence['finish_reasons']} "
                f"letter_valid={evidence['non_empty_letter_valid_draws']}/{evidence['draws']} "
                f"finished_invalid={evidence['finished_letter_invalid_draws']} "
                f"length_invalid={evidence.get('length_completion_incompatible_draws', 0)}"
            )


def print_frozen_public_summary(document: dict[str, Any]) -> None:
    print(f"frozen public invocations={len(document['invocations'])} billed_seconds={document['billed_seconds']}")
    print("variant      seed   seconds  equal_weight_exact_words@3")
    for row in document["invocations"]:
        rate = row["exact_words@3"]["equal_weight_rate"]
        print(
            f"{row['prompt_variant']:<12}  {row['seed']:>4}  {row['wall_seconds']:>8.1f}  {100.0 * float(rate):.4f}%"
        )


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


def grid_document_exit_code(document: dict[str, Any] | None) -> int:
    if document is None:
        return 1
    if "exit_code" in document:
        return int(document["exit_code"])
    if document.get("stopped") is not None:
        return 2
    return 1 if document.get("failed_entries") else 0


def require_detached_receipt(document: Any, call: Any, label: str) -> Any:
    """Return a verified detached-call result or fail the local launcher without hiding the call id."""
    if document is not None:
        return document
    print(
        f"{label} no verified terminal receipt collected; function_call_id={call.object_id}; "
        "check the job's status before any retry",
        file=sys.stderr,
        flush=True,
    )
    raise SystemExit(1)


def wait_for_detached_call(call: Any, label: str, attempts: int = 60, poll_seconds: float = 3600.0) -> Any:
    """Wait for a spawned long job without letting a dropped client connection cancel it.

    `modal run --detach` keeps a spawned call running after the local entrypoint returns, but an
    exception raised locally stops the app and cancels the call (11 Dec: a client-side
    `ConnectionError: Deadline exceeded` cancelled a training job near its end). Only local timeout,
    transport and service errors are retried; a remote failure propagates instead of being mistaken
    for a dropped client connection.
    """
    print(f"{label} function_call_id={call.object_id}", flush=True)
    for attempt in range(1, attempts + 1):
        try:
            return call.get(timeout=poll_seconds)
        except (modal.exception.RemoteError, modal.exception.FunctionTimeoutError, modal.exception.ExecutionError):
            raise
        except TimeoutError:
            print(f"{label} job still running after wait {attempt}", flush=True)
        except (ConnectionError, OSError, modal.exception.ConnectionError, modal.exception.ServiceError) as error:
            print(
                f"{label} local wait {attempt} failed ({type(error).__name__}: {error}); the job keeps running",
                flush=True,
            )
            time.sleep(30)
    print(
        f"{label} result not collected locally; the detached job keeps running; read the summary on the volume",
        flush=True,
    )
    return None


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
    draws: int = 8,
    temperature: float = 0.7,
    top_k: int = 0,
    top_p: float = 0.9,
    min_p: float = 0.0,
    prompt_variant: str = "plain",
    repair_words: int = 0,
    grid: str = "",
    cost_grid: str = "",
    hard_cap_minutes: float = 0.0,
    candidate_run_name: str = "",
    candidate_adapter_path: str = "",
    candidate_adapter_sha256: str = "",
    candidate_adapter_config_sha256: str = "",
    candidate_standin: bool = False,
    candidate_data_path: str = "",
    candidate_data_sha256: str = "",
    no_nominee: bool = False,
    fresh_seal_sha256: str = "",
) -> None:
    commit = repo_commit()
    digest = image_digest()
    candidate_values = any(
        [
            candidate_run_name,
            candidate_adapter_path,
            candidate_adapter_sha256,
            candidate_adapter_config_sha256,
            candidate_standin,
            candidate_data_path,
            candidate_data_sha256,
        ]
    )
    if no_nominee and candidate_values:
        raise ValueError("--no-nominee is exclusive with every candidate argument")
    if no_nominee and mode not in {"grid", "smoke-only"}:
        raise ValueError("--no-nominee is only valid for fresh grid or smoke-only mode")
    if fresh_seal_sha256:
        fresh_seal_sha256 = validate_fresh_seal_argument(fresh_seal_sha256)
    candidate = candidate_adapter_input(
        candidate_run_name,
        candidate_adapter_path,
        candidate_adapter_sha256,
        candidate_adapter_config_sha256,
        standin=candidate_standin,
        data_path=candidate_data_path,
        data_sha256=candidate_data_sha256,
    )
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
            draws=draws,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            prompt_variant=prompt_variant,
            repair_words=repair_words,
        )
        print_evaluation_summary(document)
        return
    if mode == "grid":
        if not grid:
            raise ValueError("--grid is required in grid mode")
        entries, fresh_manifest = prepare_grid_launch(
            Path(grid),
            REPO_ROOT,
            candidate=candidate,
            no_nominee=no_nominee,
            fresh_seal_sha256=fresh_seal_sha256,
        )
        call = spawn_capped_function(
            evaluate_grid,
            "grid",
            hard_cap_minutes,
            entries,
            run_name,
            commit,
            digest,
            hard_cap_minutes=hard_cap_minutes,
            fresh_manifest=fresh_manifest,
            no_nominee=no_nominee,
            fresh_seal_pin=bool(fresh_seal_sha256),
        )
        document = require_detached_receipt(wait_for_detached_call(call, "grid"), call, "grid")
        print_grid_summary(document)
        exit_code = grid_document_exit_code(document)
        if exit_code:
            raise SystemExit(exit_code)
        return
    if mode == "smoke-only":
        if not grid:
            raise ValueError("--grid is required in smoke-only mode")
        verify_launch_checkout_contains_required_fix(REPO_ROOT)
        verify_fresh_tree_tracked_clean(REPO_ROOT)
        entries = load_grid(Path(grid), candidate=candidate)
        validate_fresh_adapter_pin(entries)
        if no_nominee:
            validate_no_nominee_fresh_grid(entries)
        call = spawn_capped_function(
            evaluate_fresh_smoke_only,
            "fresh-smoke-only",
            hard_cap_minutes,
            entries,
            run_name,
            commit,
            digest,
            hard_cap_minutes=hard_cap_minutes,
            no_nominee=no_nominee,
        )
        document = require_detached_receipt(wait_for_detached_call(call, "fresh-smoke-only"), call, "fresh-smoke-only")
        print_fresh_smoke_only_summary(document)
        exit_code = int(document.get("exit_code", 1))
        if exit_code:
            raise SystemExit(exit_code)
        return
    if mode == "frozen-public":
        call = spawn_capped_function(
            evaluate_frozen_public, "frozen-public", hard_cap_minutes, run_name, commit, digest, hard_cap_minutes=hard_cap_minutes
        )
        document = require_detached_receipt(wait_for_detached_call(call, "frozen-public"), call, "frozen-public")
        print_frozen_public_summary(document)
        return
    if mode == "beam-smoke":
        if not grid or not cost_grid:
            raise ValueError("--grid and --cost-grid are required in beam-smoke mode")
        smoke_entries = load_grid(Path(grid))
        cost_entries = load_grid(Path(cost_grid))
        document = beam_smoke.remote(smoke_entries, cost_entries, run_name, commit, digest)
        print_beam_smoke_summary(document)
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
    raise ValueError("mode must be preflight, eval, grid, smoke-only, frozen-public, beam-smoke, pick or distill")
