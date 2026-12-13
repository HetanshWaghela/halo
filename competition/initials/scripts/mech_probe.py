"""One-H100 causal one-letter mechanistic probe."""

# ruff: noqa: T201
import json
import math
import os
import time
import traceback
import uuid
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import modal
import torch
from safetensors.torch import load_file as load_safetensors

from competition.initials.evaluation.jsonl import read_jsonl, sha256_file, write_json
from competition.initials.scripts.adapter_verify import verify_adapter_hashes, verify_adapter_weights_hash
from competition.initials.scripts.analyze_mech_reader import (
    CORE_STAT_KEYS,
    INPUT_STAT_KEYS,
    RECEIPT_SCHEMA,
    validate_receipt_document,
)
from competition.initials.scripts.beam_eval import load_model_and_tokenizer
from competition.initials.scripts.mech_causal import (
    ALL_TRANSPLANT_LAYERS,
    BF16_PARITY_TOLERANCE,
    CORE_TRANSPLANT_LAYERS,
    DONOR_BRANCHES,
    EARLY_TRANSPLANT_LAYERS,
    CausalDeadlineExceeded,
    attach_source_letters,
    attention_setter,
    build_letter_masks,
    causal_forward,
    find_text_model,
    flip_strata,
    load_prepared_rows,
    model_text_config,
    prepare_experiment_rows,
    preregistered_rules,
    primary_routing_decision,
    readout_modules,
    run_attention_adapter,
    run_causal_adapter,
    run_lens_adapter,
    run_transplant_supplement,
    select_attention_rows,
    validate_causal_document,
    validate_complete_paired_records,
    validate_probe_summary,
)
from competition.initials.scripts.mech_r50_pins import BASE_MODEL, REVISION, TAIL_ADAPTER_SHA256
from competition.initials.scripts.mech_reader import (
    ALL_CONDITIONS,
    CORE_CONDITIONS,
    INTERVENTION_STATE_NAMES,
    PAIR49_INPUT_SHA256,
    READER_SPLIT_MEASUREMENT_PLAN,
    ReaderDeadlineExceeded,
    ReaderParityError,
    ReaderValidationError,
    measure_pair_readout_parity,
    pack_intervention_state,
    run_position_match,
    unpack_intervention_state,
    validate_pair_row,
)
from competition.initials.scripts.modal_app import (
    image,
    image_digest,
    print_identity,
    repo_commit,
    require_clean_worktree,
)

APP_NAME = "initials-mech-probe-v2"
VOLUME_NAME = "initials-halo-runs"
TAIL_ADAPTER = Path("/mnt/halo/adapters/round10/friday-instruction-tail/checkpoint-1024")
CE_ADAPTER = Path("/mnt/halo/weighted-ce/wce-r10-arm-ce-v1/checkpoint-1024")
CHAT_INPUT = Path("/workspace/competition/initials/data/mech_probe_strict.jsonl")
SERVICE_INPUT = Path("/workspace/competition/initials/data/mech_probe_optional_service.jsonl")
CHAT_INPUT_SHA256 = "0095f9530051de8344b6b3a7120c6da2314ac98c5e711f186c5c1d66375b1968"
SERVICE_INPUT_SHA256 = "36d98634151e232967ae31a12722e2d8b4d1b834602a84f56b7df46cc8386f4c"
CE_ADAPTER_SHA256 = {
    "adapter_config.json": "d2c239523cb0ab5078e6471693dacc006b721c01f434493d7e1fa30c49557410",
    "adapter_model.safetensors": "d78f75ed3253d1b8fdfbf60b618c0459a3cf2a4651288cdd79bfa65460cd828f",
}
H100_HOURLY_COST_USD = 4.29
HARD_CAP_SECONDS = 25 * 60
INTERNAL_TIME_BUDGET_SECONDS = 23 * 60 + 30
PRIORITY2_GATE_SECONDS = 14 * 60
EARLY_SUPPLEMENT_LIMIT_SECONDS = 11 * 60
EXPECTED_WALL_SECONDS = 19 * 60
DEFAULT_BATCH_SIZE = 32
LENS_BATCH_SIZE = 32
ATTENTION_BATCH_SIZE = 4
ATTENTION_ROWS = 64
BOOTSTRAP_RESAMPLES = 10000
R50_DATA_DIR = Path("/workspace/competition/initials/data/mech_r50")
R50_HARD_CAP_SECONDS = 24 * 60
R50_INTERNAL_STOP_SECONDS = 22 * 60 + 30
R50_PROJECTION_MARGIN = 1.25
R50_TEST_ROWS = 126
R50_HISTORICAL_ROWS = 253
R50_EXPECTED_LORA_TARGETS = 205
R50_CORE_FORWARDS_PER_ROW = len(CORE_CONDITIONS)
R50_FULL_FORWARDS_PER_ROW = len(ALL_CONDITIONS)
R50_HISTORICAL_FORWARDS_PER_ROW = 12
R50_READER_SPLIT_FORWARDS_PER_ROW = len(READER_SPLIT_MEASUREMENT_PLAN)
R50_CUT_ORDER = ("reader-split", "historical-replication", "input-factorial")
R50_PARITY_PROMPTS = ("clean", "jt")

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


class ProbeDeadlineExceeded(RuntimeError):
    pass


def reject_deadline_passed(started: float, budget_seconds: float = INTERNAL_TIME_BUDGET_SECONDS) -> None:
    if time.monotonic() - started > budget_seconds:
        raise ProbeDeadlineExceeded(f"mechanistic probe exceeded its {budget_seconds}-second internal cap")


def input_rows(smoke: bool = False, row_limit: int = 0) -> list[dict[str, Any]]:
    chat = load_prepared_rows(CHAT_INPUT, "chat", CHAT_INPUT_SHA256)
    service = load_prepared_rows(SERVICE_INPUT, "service", SERVICE_INPUT_SHA256)
    if smoke:
        chat = chat[:4]
        service = service[:4]
    elif row_limit:
        chat = chat[:row_limit]
        service = service[: max(0, min(len(service), row_limit // 4))]
    rows = prepare_experiment_rows(chat, service)
    return rows


def optional_adapter_state(path_text: str, weights_sha256: str) -> tuple[dict[str, Any], Path | None]:
    if not path_text:
        return {"status": "not_supplied"}, None
    if not weights_sha256:
        raise ValueError("an optional adapter path was supplied without its adapter_model.safetensors SHA-256")
    if len(weights_sha256) != 64 or any(character not in "0123456789abcdef" for character in weights_sha256):
        raise ValueError("optional adapter SHA-256 must be 64 lowercase hexadecimal characters")
    path = Path(path_text)
    if not path.exists():
        return {"status": "absent", "path": str(path), "expected_weights_sha256": weights_sha256}, None
    actual = verify_adapter_weights_hash(path, weights_sha256)
    expected_config = TAIL_ADAPTER_SHA256["adapter_config.json"]
    if actual["adapter_config.json"] != expected_config:
        raise ValueError(
            f"optional adapter config hash mismatch under {path}: "
            f"expected {expected_config}, got {actual['adapter_config.json']}"
        )
    return {"status": "verified", "path": str(path), "sha256": actual}, path


def attach_adapters(base: Any, optional_path: Path | None) -> Any:
    from peft import PeftModel  # noqa: PLC0415 - only present in the training image

    model = PeftModel.from_pretrained(base, str(TAIL_ADAPTER), adapter_name="tail")
    model.load_adapter(str(CE_ADAPTER), adapter_name="ce")
    if optional_path is not None:
        model.load_adapter(str(optional_path), adapter_name="stage3")
    model.set_adapter("tail")
    model.eval()
    return model


def slim_adapter_result(result: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if key not in {"donors", "batches"}}


def adapter_validity(result: dict[str, Any]) -> dict[str, Any]:
    localization_valid = bool(result["localization_valid"])
    readout_parity_passed = bool(result["readout_parity"]["passed"])
    return {
        "controls": result["controls"],
        "readout_parity": result["readout_parity"],
        "localization_valid": localization_valid,
        "readout_parity_passed": readout_parity_passed,
        "probe_checks_passed": bool(localization_valid and readout_parity_passed),
        "padding_audit": {
            key: value for key, value in result["padding_audit"].items() if key != "example_forwards"
        },
        "padding_fallback": bool(result["padding_fallback"]),
    }

class AdapterContextError(RuntimeError):
    pass


def _pinned_jsonl(path: Path, expected_sha256: str) -> list[dict[str, Any]]:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"locked input hash mismatch for {path}: expected {expected_sha256}, got {actual}")
    return read_jsonl(path)


def load_locked_pairs(data_dir: str | Path = R50_DATA_DIR) -> dict[str, Any]:
    root = Path(data_dir)
    files = {
        "preflight_rows": root / "pair49-preflight-rows.jsonl",
        "preflight_audit": root / "pair49-preflight-audit.jsonl",
        "test_rows": root / "pair49-test-rows.jsonl",
        "test_audit": root / "pair49-test-audit.jsonl",
    }
    loaded = {key: _pinned_jsonl(path, PAIR49_INPUT_SHA256[key]) for key, path in files.items()}
    if len(loaded["preflight_rows"]) != 16 or len(loaded["preflight_audit"]) != 16:
        raise ValueError("preflight cohort must contain exactly 16 rows")
    if len(loaded["test_rows"]) != R50_TEST_ROWS or len(loaded["test_audit"]) != R50_TEST_ROWS:
        raise ValueError("test cohort must contain exactly 126 rows")

    def pair(rows: list[dict[str, Any]], audits: list[dict[str, Any]], label: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        pairs = list(zip(rows, audits, strict=True))
        ids = [str(row["id"]) for row, _audit in pairs]
        groups = [str(row["group"]) for row, _audit in pairs]
        if len(ids) != len(set(ids)) or len(groups) != len(set(groups)):
            raise ValueError(f"{label}: row ids and dialogue groups must be unique")
        for row, audit in pairs:
            validate_pair_row(row, audit)
        return pairs

    mask_path = root / "testmask49.json"
    mask_actual = sha256_file(mask_path)
    if mask_actual != PAIR49_INPUT_SHA256["test_no_near_mask"]:
        raise ValueError(f"no-near sensitivity mask hash mismatch: expected {PAIR49_INPUT_SHA256['test_no_near_mask']}, got {mask_actual}")
    inputs = {
        key: {"path": str(path), "sha256": PAIR49_INPUT_SHA256[key]}
        for key, path in files.items()
    }
    inputs["test_no_near_mask"] = {"path": str(mask_path), "sha256": mask_actual}
    return {
        "preflight": pair(loaded["preflight_rows"], loaded["preflight_audit"], "preflight"),
        "test": pair(loaded["test_rows"], loaded["test_audit"], "test"),
        "inputs": inputs,
    }


def lora_target_modules(model: Any) -> list[Any]:
    return [
        module
        for module in model.modules()
        if hasattr(module, "lora_A") and isinstance(module.lora_A, torch.nn.ModuleDict)
    ]


def _active_adapter_names(module: Any) -> list[str]:
    active = getattr(module, "active_adapters", [])
    if isinstance(active, str):
        return [active]
    return list(active)


def _module_is_merged(module: Any) -> bool:
    merged = getattr(module, "merged", False)
    return bool(merged) if isinstance(merged, bool) else False


def checked_lora_modules(model: Any, expected_targets: int = R50_EXPECTED_LORA_TARGETS) -> list[Any]:
    modules = lora_target_modules(model)
    if len(modules) != int(expected_targets):
        raise AdapterContextError(f"expected {expected_targets} LoRA target modules, found {len(modules)}")
    merged = [index for index, module in enumerate(modules) if _module_is_merged(module)]
    if merged:
        raise AdapterContextError(f"merged LoRA modules are forbidden in the isolated study: {merged}")
    return modules


@contextmanager
def checked_adapter_context(model: Any, adapter: str, expected_targets: int = R50_EXPECTED_LORA_TARGETS):
    modules = checked_lora_modules(model, expected_targets=expected_targets)
    if adapter == "base":
        disable = getattr(model, "disable_adapter", None)
        if not callable(disable):
            raise AdapterContextError("base adapter context requires a working disable_adapter method")
        with disable():
            if not all(bool(getattr(module, "disable_adapters", False)) for module in modules):
                raise AdapterContextError("disable_adapter did not disable every LoRA module")
            yield
        if any(bool(getattr(module, "disable_adapters", True)) for module in modules):
            raise AdapterContextError("disable_adapter did not restore the active adapter")
        return
    if adapter != "tail":
        raise AdapterContextError(f"unregistered adapter {adapter!r}")
    set_adapter = getattr(model, "set_adapter", None)
    if not callable(set_adapter):
        raise AdapterContextError("tail adapter context requires set_adapter")
    set_adapter(adapter)
    if any(bool(getattr(module, "disable_adapters", True)) for module in modules) or not all(
        _active_adapter_names(module) == [adapter] for module in modules
    ):
        raise AdapterContextError("tail adapter is not active on every LoRA module")
    yield


def verify_r50_adapter_machine(model: Any, text_model: Any, expected_targets: int = R50_EXPECTED_LORA_TARGETS) -> dict[str, Any]:
    modules = checked_lora_modules(model, expected_targets=expected_targets)
    output_embeddings = model.get_output_embeddings() if callable(getattr(model, "get_output_embeddings", None)) else None
    if output_embeddings is None or not hasattr(output_embeddings, "weight"):
        raise AdapterContextError("model does not expose a tied output embedding")
    tied = output_embeddings.weight.data_ptr() == text_model.embed_tokens.weight.data_ptr()
    if not tied:
        raise AdapterContextError("output head is not tied to the input embedding")
    return {
        "lora_target_modules": len(modules),
        "merged_modules": 0,
        "tied_head": True,
        "active_adapters": sorted({name for module in modules for name in _active_adapter_names(module)}),
    }


def verify_r50_adapter_tensors(model: Any, adapter_path: Path = TAIL_ADAPTER) -> dict[str, Any]:
    """Compare every loaded tail LoRA factor with the pinned adapter artifact."""
    config_path = adapter_path / "adapter_config.json"
    tensor_path = adapter_path / "adapter_model.safetensors"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        saved = load_safetensors(str(tensor_path), device="cpu")
    except Exception as error:
        raise AdapterContextError(f"cannot load pinned tail adapter artifacts: {error}") from error
    if int(config.get("r", 0)) != 16 or int(config.get("lora_alpha", 0)) != 32 or config.get("bias") != "none":
        raise AdapterContextError("tail adapter rank, alpha or bias config does not match the pinned study adapter")
    expected_projection_counts = {
        "q_proj": 35,
        "o_proj": 35,
        "gate_proj": 35,
        "up_proj": 35,
        "down_proj": 35,
        "k_proj": 15,
        "v_proj": 15,
    }
    projection_counts = {name: 0 for name in expected_projection_counts}
    expected_keys = set()
    compared = 0
    modules = checked_lora_modules(model, expected_targets=R50_EXPECTED_LORA_TARGETS)
    module_names = {id(module): name for name, module in model.named_modules() if hasattr(module, "lora_A")}
    if len(module_names) != len(modules):
        raise AdapterContextError("cannot resolve every LoRA module path")
    for module in modules:
        module_name = module_names[id(module)]
        if set(module.lora_A.keys()) != {"tail"} or set(module.lora_B.keys()) != {"tail"}:
            raise AdapterContextError(f"{module_name}: missing or extra LoRA factor pair")
        active = _active_adapter_names(module)
        scaling = getattr(module, "scaling", {}).get("tail")
        if active != ["tail"] or float(scaling) != 2.0:
            raise AdapterContextError(f"{module_name}: active adapter or scaling mismatch")
        projection = module_name.rsplit(".", 1)[-1]
        if projection not in projection_counts:
            raise AdapterContextError(f"{module_name}: unregistered LoRA projection")
        projection_counts[projection] += 1
        parts = module_name.split(".")
        if len(parts) < 8 or parts[3] != "language_model" or parts[4] != "layers" or not parts[5].isdigit():
            raise AdapterContextError(f"{module_name}: LoRA module is outside the pinned text layer path")
        layer = int(parts[5])
        if layer < 0 or layer >= 35 or (projection in {"k_proj", "v_proj"} and layer >= 15):
            raise AdapterContextError(f"{module_name}: LoRA layer is outside the pinned target map")
        for factor in ("A", "B"):
            key = f"{module_name}.lora_{factor}.weight"
            expected_keys.add(key)
            if key not in saved:
                raise AdapterContextError(f"{key}: pinned tensor is missing")
            live = getattr(module, "lora_" + factor)["tail"].weight.detach().cpu()
            pinned = saved[key]
            if tuple(live.shape) != tuple(pinned.shape):
                raise AdapterContextError(f"{key}: shape mismatch")
            if pinned.shape[0 if factor == "A" else 1] != 16:
                raise AdapterContextError(f"{key}: rank mismatch")
            if not bool(torch.isfinite(pinned).all()) or not bool(torch.any(pinned != 0)):
                raise AdapterContextError(f"{key}: pinned tensor is nonfinite or empty")
            converted = live.to(dtype=pinned.dtype)
            if not torch.equal(converted, pinned):
                raise AdapterContextError(f"{key}: loaded tensor differs from the pinned artifact")
            compared += 1
    if projection_counts != expected_projection_counts:
        raise AdapterContextError(f"LoRA projection target map mismatch: {projection_counts}")
    if set(saved) != expected_keys:
        raise AdapterContextError("pinned adapter artifact contains missing or extra tensor keys")
    if compared != 2 * R50_EXPECTED_LORA_TARGETS or len(saved) != 2 * R50_EXPECTED_LORA_TARGETS:
        raise AdapterContextError("pinned adapter factor count mismatch")
    return {
        "compared_factors": compared,
        "projection_counts": projection_counts,
        "rank": 16,
        "scaling": 2.0,
        "all_finite_nonempty": True,
        "exact_after_intended_dtype_conversion": True,
    }


def attach_r50_adapter(base: Any) -> Any:
    from peft import PeftModel  # noqa: PLC0415 - only present in the training image

    model = PeftModel.from_pretrained(base, str(TAIL_ADAPTER), adapter_name="tail")
    model.set_adapter("tail")
    model.eval()
    return model


def _anchor_logits(model: Any, tokens: torch.Tensor) -> torch.Tensor:
    encoded = {"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}
    return causal_forward(model, encoded).logits.detach().clone()


def verify_r50_adapter_anchor(
    bare_logits: torch.Tensor,
    model: Any,
    tokens: torch.Tensor,
    expected_targets: int = R50_EXPECTED_LORA_TARGETS,
) -> dict[str, Any]:
    with checked_adapter_context(model, "base", expected_targets=expected_targets):
        disabled_before = _anchor_logits(model, tokens)
    with checked_adapter_context(model, "tail", expected_targets=expected_targets):
        enabled = _anchor_logits(model, tokens)
    with checked_adapter_context(model, "base", expected_targets=expected_targets):
        disabled_after = _anchor_logits(model, tokens)
    if not torch.equal(bare_logits, disabled_before) or not torch.equal(bare_logits, disabled_after):
        raise AdapterContextError("disabled adapter does not exactly reproduce the bare-base anchor")
    if torch.equal(bare_logits, enabled):
        raise AdapterContextError("positive adapter control is vacuous")
    return {
        "disabled_before_max_abs": float((bare_logits.float() - disabled_before.float()).abs().max().item()),
        "disabled_after_max_abs": float((bare_logits.float() - disabled_after.float()).abs().max().item()),
        "enabled_max_abs_difference": float((bare_logits.float() - enabled.float()).abs().max().item()),
        "passed": True,
    }


def fp32_readout_difference(hidden: torch.Tensor, norm: Any, lm_head: Any, softcap: float) -> float:
    if hidden.ndim != 3:
        raise ValueError("FP32 readout check requires a full hidden tensor")
    if not bool(torch.isfinite(hidden).all()):
        raise ReaderParityError("nonfinite hidden state in independent FP32 readout check")
    if not hasattr(norm, "weight") or not hasattr(norm, "eps") or getattr(norm, "bias", None) is not None:
        raise ValueError("FP32 readout check requires the Gemma RMS final norm")
    if getattr(lm_head, "bias", None) is not None:
        raise ValueError("FP32 readout check requires an unbiased tied head")
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        hidden32 = hidden.float()
        module_normed = norm(hidden32)
        weight32 = lm_head.weight.float()
        module_pre = torch.matmul(module_normed, weight32.T)
        mean_squared = hidden32.pow(2).mean(-1, keepdim=True) + float(norm.eps)
        manual_normed = hidden32 * torch.rsqrt(mean_squared) * norm.weight.float()
        manual_pre = torch.einsum("bsh,vh->bsv", manual_normed, weight32)
        module_logits = float(softcap) * torch.tanh(module_pre / float(softcap))
        manual_logits = float(softcap) * torch.tanh(manual_pre / float(softcap))
        if not bool(torch.isfinite(module_logits).all()) or not bool(torch.isfinite(manual_logits).all()):
            raise ReaderParityError("nonfinite independent FP32 readout logits")
        difference = float((module_logits - manual_logits).abs().max().detach().cpu().item())
        if not math.isfinite(difference) or difference < 0.0:
            raise ReaderParityError("nonfinite independent FP32 readout difference")
        return difference
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn


def run_preflight(
    model: Any,
    text_model: Any,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    adapter: str,
    norm: Any,
    lm_head: Any,
    softcap: float,
    deadline_exceeded: Any = None,
) -> dict[str, Any]:
    started = time.monotonic()
    rows = []
    fp32_diffs = []
    fp32_cases = []
    bf16_seconds = 0.0
    fp32_seconds = 0.0
    max_control = 0.0
    max_parity = 0.0
    max_shape_difference = 0.0
    for index, (row, audit) in enumerate(pairs):
        if callable(deadline_exceeded) and bool(deadline_exceeded()):
            raise ProbeDeadlineExceeded("internal stop reached before a preflight row")
        debug: dict[str, Any] | None = {} if index < 8 else None
        forward_started = time.monotonic()
        result = run_position_match(
            model,
            text_model,
            row,
            audit,
            include_input_factorial=True,
            debug=debug,
            deadline_exceeded=deadline_exceeded,
        )
        bf16_seconds += time.monotonic() - forward_started
        if debug is not None:
            hidden = debug["clean"]["last"]
            fp32_started = time.monotonic()
            fp32_error = fp32_readout_difference(hidden, norm, lm_head, softcap)
            fp32_diffs.append(fp32_error)
            fp32_cases.append({"row_id": str(row["id"]), "adapter": adapter, "error": fp32_error})
            fp32_seconds += time.monotonic() - fp32_started
            debug.clear()
        rows.append(result)
        max_control = max(max_control, *(value for key, value in result["controls"].items() if not key.endswith("-parity") and not key.endswith("-shape-diff")), 0.0)
        max_parity = max(max_parity, float(result["controls"]["clean-parity"]), float(result["controls"]["jt-parity"]))
        max_shape_difference = max(
            max_shape_difference,
            float(result["controls"]["clean-shape-diff"]),
            float(result["controls"]["jt-shape-diff"]),
        )
    if len(fp32_diffs) != 8:
        raise RuntimeError("preflight did not run eight FP32 readout checks")
    fp32_max = max(fp32_diffs)
    if fp32_max > 0.0001:
        raise RuntimeError(f"independent FP32 readout difference {fp32_max} exceeds 0.0001")
    return {
        "adapter": adapter,
        "rows": rows,
        "wall_seconds": time.monotonic() - started,
        "bf16_seconds": bf16_seconds,
        "fp32_seconds": fp32_seconds,
        "example_forwards": len(rows) * len(ALL_CONDITIONS),
        "max_control_abs_diff": max_control,
        "max_full_shape_parity_diff": max_parity,
        "max_sliced_vs_full_diff": max_shape_difference,
        "fp32_readout": {"cases": 8, "case_results": fp32_cases, "max_abs_diff": fp32_max, "tolerance": 0.0001, "passed": True},
    }


def pack_debug_states(debug: dict[str, Any]) -> dict[str, dict[Any, Any]]:
    return {
        name: pack_intervention_state(debug[name], include_vector=name != "clean")
        for name in INTERVENTION_STATE_NAMES
    }


def run_position_core(
    model: Any,
    text_model: Any,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    adapter: str,
    deadline_exceeded: Any = None,
) -> dict[str, Any]:
    started = time.monotonic()
    rows = []
    states = []
    for row, audit in pairs:
        if callable(deadline_exceeded) and bool(deadline_exceeded()):
            raise ProbeDeadlineExceeded("internal stop reached before a core position row")
        debug: dict[str, Any] = {}
        result = run_position_match(
            model,
            text_model,
            row,
            audit,
            include_input_factorial=False,
            debug=debug,
            deadline_exceeded=deadline_exceeded,
        )
        rows.append(result)
        states.append(pack_debug_states(debug))
        debug.clear()
    return {
        "adapter": adapter,
        "rows": rows,
        "states": states,
        "wall_seconds": time.monotonic() - started,
        "example_forwards": len(rows) * len(CORE_CONDITIONS),
    }


def run_input_factorial(
    model: Any,
    text_model: Any,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    adapter: str,
    core_rows: list[dict[str, Any]],
    packed_states: list[dict[str, dict[Any, Any]]],
    deadline_exceeded: Any = None,
) -> dict[str, Any]:
    started = time.monotonic()
    rows = []
    device = text_model.embed_tokens.weight.device
    for index, (row, audit) in enumerate(pairs):
        if callable(deadline_exceeded) and bool(deadline_exceeded()):
            raise ProbeDeadlineExceeded("internal stop reached before an input-factorial row")
        states = {name: unpack_intervention_state(packed_states[index][name], device) for name in packed_states[index]}
        rows.append(
            run_position_match(
                model,
                text_model,
                row,
                audit,
                include_input_factorial=True,
                prior_result=core_rows[index],
                captured_states=states,
                deadline_exceeded=deadline_exceeded,
            )
        )
    return {
        "adapter": adapter,
        "rows": rows,
        "wall_seconds": time.monotonic() - started,
        "example_forwards": len(rows) * (len(ALL_CONDITIONS) - len(CORE_CONDITIONS)),
    }


def run_test_row_readout_parity(
    model: Any,
    text_model: Any,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    adapter: str,
    norm: Any,
    lm_head: Any,
    softcap: float,
    deadline_exceeded: Any = None,
) -> dict[str, Any]:
    """Check clean and true-cue numerical parity on test rows without scoring outcomes."""
    started = time.monotonic()
    rows = []
    max_full = 0.0
    max_shape = 0.0
    for row, audit in pairs:
        if callable(deadline_exceeded) and bool(deadline_exceeded()):
            raise ProbeDeadlineExceeded("internal stop reached before a test-row parity prompt")
        measured = measure_pair_readout_parity(model, text_model, row, audit, norm, lm_head, softcap, deadline_exceeded)
        for prompt in R50_PARITY_PROMPTS:
            result = measured["prompts"][prompt]
            if not bool(result["passed"]):
                raise ReaderParityError(
                    f"{adapter} {row['id']} {prompt} full-shape readout error "
                    f"{result['full_vs_native_max_abs']} exceeds {result['tolerance']}"
                )
            max_full = max(max_full, float(result["full_vs_native_max_abs"]))
            max_shape = max(max_shape, float(result["sliced_vs_full_max_abs"]))
        rows.append(measured)
    return {
        "adapter": adapter,
        "rows": rows,
        "wall_seconds": time.monotonic() - started,
        "example_forwards": len(rows) * len(R50_PARITY_PROMPTS),
        "max_full_shape_parity_diff": max_full,
        "max_sliced_vs_full_diff": max_shape,
    }


def run_reader_split_probe(
    model: Any,
    text_model: Any,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    core_rows: list[dict[str, Any]],
    packed_states: list[dict[str, dict[Any, Any]]],
    deadline_exceeded: Any = None,
) -> dict[str, Any]:
    """Run the exploratory per-reader and key-versus-value split on the tail adapter."""
    started = time.monotonic()
    rows = []
    device = text_model.embed_tokens.weight.device
    for index, (row, audit) in enumerate(pairs):
        if callable(deadline_exceeded) and bool(deadline_exceeded()):
            raise ProbeDeadlineExceeded("internal stop reached before a reader-split row")
        states = {name: unpack_intervention_state(packed_states[index][name], device) for name in packed_states[index]}
        result = run_position_match(
            model,
            text_model,
            row,
            audit,
            include_input_factorial=False,
            captured_states=states,
            measurement_plan=READER_SPLIT_MEASUREMENT_PLAN,
            deadline_exceeded=deadline_exceeded,
        )
        baseline_j = float(core_rows[index]["conditions"]["jt"]["m"] - core_rows[index]["conditions"]["jr"]["m"])
        baseline_j10 = float(core_rows[index]["conditions"]["jt10"]["m"] - core_rows[index]["conditions"]["jr10"]["m"])
        stats = {
            "J_natural": baseline_j,
            "J_all_readers_clean": baseline_j10,
            "DJ_all_readers_clean": baseline_j - baseline_j10,
        }
        for layer in (19, 24, 29, 34):
            modified = float(result["conditions"][f"jt10r{layer}"]["m"] - result["conditions"][f"jr10r{layer}"]["m"])
            stats[f"J_reader{layer}"] = modified
            stats[f"reader{layer}_loss"] = baseline_j - modified
        for part in ("k", "v"):
            modified = float(result["conditions"][f"jt10{part}"]["m"] - result["conditions"][f"jr10{part}"]["m"])
            stats[f"J_{part}_only_clean"] = modified
            stats[f"{part}_only_loss"] = baseline_j - modified
        result["stats"] = stats
        rows.append(result)
    return {
        "adapter": "tail",
        "rows": rows,
        "wall_seconds": time.monotonic() - started,
        "example_forwards": len(rows) * R50_READER_SPLIT_FORWARDS_PER_ROW,
    }


def run_position_study(
    model: Any,
    text_model: Any,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    adapters: tuple[str, ...] = ("tail", "base"),
    deadline_exceeded: Any = None,
    expected_targets: int = R50_EXPECTED_LORA_TARGETS,
) -> dict[str, Any]:
    core = {}
    states = {}
    for adapter in adapters:
        with checked_adapter_context(model, adapter, expected_targets=expected_targets):
            result = run_position_core(model, text_model, pairs, adapter, deadline_exceeded=deadline_exceeded)
        core[adapter] = result["rows"]
        states[adapter] = result["states"]
    return {"core": core, "states": states}


def subset_position_row(row: dict[str, Any], input_factorial: bool) -> dict[str, Any]:
    if input_factorial:
        condition_names = ALL_CONDITIONS
        stat_names = tuple(CORE_STAT_KEYS) + tuple(INPUT_STAT_KEYS)
    else:
        condition_names = CORE_CONDITIONS
        stat_names = tuple(CORE_STAT_KEYS)
    result = dict(row)
    result["conditions"] = {name: dict(row["conditions"][name]) for name in condition_names}
    result["stats"] = {name: float(row["stats"][name]) for name in stat_names}
    return result


def validate_input_factorial_matches_core(
    core_rows: list[dict[str, Any]],
    input_rows: list[dict[str, Any]],
) -> None:
    """Require the input receipt's copied core records to reproduce the committed core receipt."""
    if len(core_rows) != len(input_rows):
        raise ReaderValidationError("input-factorial row count does not match the core receipt")
    for core, full in zip(core_rows, input_rows, strict=True):
        if core["id"] != full["id"] or core["group"] != full["group"] or core["row_sha256"] != full["row_sha256"]:
            raise ReaderValidationError("input-factorial core row identity mismatch")
        for name in CORE_CONDITIONS:
            if full["conditions"].get(name) != core["conditions"].get(name):
                raise ReaderValidationError(f"{core['id']}.{name}: input-factorial core metric mismatch")
        for name, value in core.get("controls", {}).items():
            if float(full.get("controls", {}).get(name, float("nan"))) != float(value):
                raise ReaderValidationError(f"{core['id']}.{name}: input-factorial core control mismatch")
        for name, value in core.get("stats", {}).items():
            if float(full.get("stats", {}).get(name, float("nan"))) != float(value):
                raise ReaderValidationError(f"{core['id']}.{name}: input-factorial core statistic mismatch")


def software_versions() -> dict[str, str]:
    names = ("torch", "transformers", "peft", "modal")
    versions = {}
    for name in names:
        try:
            versions[name] = package_version(name)
        except PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def make_position_receipt(
    item: str,
    rows_by_adapter: dict[str, list[dict[str, Any]]],
    locked: dict[str, Any],
    adapter_hashes: dict[str, Any],
    runtime: dict[str, Any],
    commit: str,
    digest: str,
) -> dict[str, Any]:
    input_factorial = item in {"input-factorial", "preflight"}
    return {
        "schema": RECEIPT_SCHEMA,
        "item": item,
        "status": "complete",
        "base_model": BASE_MODEL,
        "revision": REVISION,
        "commit": commit,
        "image_digest": digest,
        "software": software_versions(),
        "inputs": locked["inputs"],
        "adapters": adapter_hashes,
        "runtime": runtime,
        "results": {
            adapter: [subset_position_row(row, input_factorial) for row in rows]
            for adapter, rows in rows_by_adapter.items()
        },
    }


def verify_receipt(receipt: str | Path | dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    if isinstance(receipt, str | Path):
        receipt = json.loads(Path(receipt).read_text(encoding="utf-8"))
    return validate_receipt_document(receipt)


def write_position_receipt(path: Path, document: dict[str, Any]) -> None:
    validate_receipt_document(document, validate_pinned_inputs=True)
    write_json(path, document)


def r50_projection_plan(seconds_per_forward: float, elapsed_seconds: float) -> dict[str, Any]:
    remaining = R50_INTERNAL_STOP_SECONDS - elapsed_seconds
    core_examples = R50_TEST_ROWS * R50_CORE_FORWARDS_PER_ROW * 2
    full_examples = R50_TEST_ROWS * R50_FULL_FORWARDS_PER_ROW * 2
    input_extra_examples = full_examples - core_examples
    historical_examples = R50_HISTORICAL_ROWS * R50_HISTORICAL_FORWARDS_PER_ROW * 2
    reader_split_examples = R50_TEST_ROWS * R50_READER_SPLIT_FORWARDS_PER_ROW
    core_seconds = seconds_per_forward * core_examples * R50_PROJECTION_MARGIN
    full_core_seconds = seconds_per_forward * full_examples * R50_PROJECTION_MARGIN
    input_seconds = seconds_per_forward * input_extra_examples * R50_PROJECTION_MARGIN
    historical_seconds = seconds_per_forward * historical_examples * R50_PROJECTION_MARGIN
    reader_split_seconds = seconds_per_forward * reader_split_examples * R50_PROJECTION_MARGIN
    return {
        "seconds_per_forward": seconds_per_forward,
        "elapsed_seconds": elapsed_seconds,
        "remaining_seconds": remaining,
        "core_projected_seconds": core_seconds,
        "core_with_input_projected_seconds": full_core_seconds,
        "input_extra_projected_seconds": input_seconds,
        "historical_projected_seconds": historical_seconds,
        "reader_split_projected_seconds": reader_split_seconds,
        "core_feasible": core_seconds <= remaining,
        "input_feasible": input_seconds <= remaining,
        "historical_feasible": historical_seconds <= remaining,
        "reader_split_feasible": reader_split_seconds <= remaining,
        "margin": R50_PROJECTION_MARGIN,
        "cut_order_first_to_last": list(R50_CUT_ORDER),
    }


def run_historical_replication(
    model: Any,
    text_model: Any,
    pad_token_id: int,
    device: torch.device,
    norm: Any,
    lm_head: Any,
    softcap: float,
    deadline_exceeded: Any = None,
    expected_targets: int = R50_EXPECTED_LORA_TARGETS,
) -> dict[str, Any]:
    rows = load_prepared_rows(CHAT_INPUT, "chat", CHAT_INPUT_SHA256)
    if len(rows) != R50_HISTORICAL_ROWS:
        raise ValueError("historical replication cohort must contain exactly 253 rows")
    for index, row in enumerate(rows):
        row["row_index"] = index
    results = {}
    for adapter in ("tail", "base"):
        with checked_adapter_context(model, adapter, expected_targets=expected_targets):
            try:
                result = run_causal_adapter(
                    model,
                    text_model,
                    rows,
                    adapter,
                    pad_token_id,
                    device,
                    norm,
                    lm_head,
                    softcap,
                    1,
                    deadline_exceeded=deadline_exceeded,
                    forward_deadline_exceeded=deadline_exceeded,
                    store_donors=False,
                )
            except CausalDeadlineExceeded as exc:
                raise ProbeDeadlineExceeded(str(exc)) from exc
        if result["incomplete"]:
            raise ProbeDeadlineExceeded(result["incomplete_reason"])
        result = {key: value for key, value in result.items() if key not in {"donors", "batches"}}
        results[adapter] = result
    return results


def probe_r50_documents(
    output_dir: Path,
    commit: str = "",
    digest: str = "",
    expected_targets: int = R50_EXPECTED_LORA_TARGETS,
    on_receipt_written: Any = None,
) -> dict[str, Any]:
    started = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise RuntimeError(f"refusing to reuse nonfresh r50 output directory {output_dir}")
    run_id = time.strftime("r50-%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:12]

    def receipt_written() -> None:
        if callable(on_receipt_written):
            on_receipt_written()

    attempt_marker = {
        "schema": "mech-r50-attempt-v1",
        "run_id": run_id,
        "status": "started",
        "commit": commit,
        "image_digest": digest,
        "base_model": BASE_MODEL,
        "revision": REVISION,
        "created_unix": time.time(),
    }
    try:
        with (output_dir / "r50-attempt.json").open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(attempt_marker, sort_keys=True) + "\n")
    except FileExistsError as error:
        raise RuntimeError(f"refusing duplicate r50 attempt in {output_dir}") from error
    receipt_written()
    locked = load_locked_pairs()
    adapter_hashes = {"tail": verify_adapter_hashes(TAIL_ADAPTER, dict(TAIL_ADAPTER_SHA256))}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _tokenizer, bare = load_model_and_tokenizer(BASE_MODEL, REVISION, None, device)
    bare.eval()
    anchor_row = locked["preflight"][0][0]
    tokens = torch.tensor([anchor_row["x"]], device=device, dtype=torch.long)
    bare_logits = _anchor_logits(bare, tokens)
    model = attach_r50_adapter(bare)
    text_model = find_text_model(model)
    adapter_machine = verify_r50_adapter_machine(model, text_model, expected_targets=expected_targets)
    adapter_machine["tensor_comparison"] = verify_r50_adapter_tensors(model, TAIL_ADAPTER)
    adapter_anchor = verify_r50_adapter_anchor(bare_logits, model, tokens, expected_targets=expected_targets)
    del bare_logits
    text_config = model_text_config(model)
    softcap = float(text_config.final_logit_softcapping)
    pad_token_id = int(getattr(text_config, "pad_token_id", 0) or 0)
    norm, lm_head = readout_modules(model)

    def deadline_exceeded() -> bool:
        return time.monotonic() - started > R50_INTERNAL_STOP_SECONDS

    preflight_started = time.monotonic()
    preflight = {}
    for adapter in ("tail", "base"):
        with checked_adapter_context(model, adapter, expected_targets=expected_targets):
            preflight[adapter] = run_preflight(
                model,
                text_model,
                locked["preflight"],
                adapter,
                norm,
                lm_head,
                softcap,
                deadline_exceeded=deadline_exceeded,
            )
    if deadline_exceeded():
        raise ProbeDeadlineExceeded("internal stop reached after the final preflight forward")
    preflight_wall = time.monotonic() - preflight_started
    preflight_forwards = sum(int(result["example_forwards"]) for result in preflight.values())
    preflight_fp32_seconds = sum(float(result.get("fp32_seconds", 0.0)) for result in preflight.values())
    preflight_bf16_seconds = sum(float(result.get("bf16_seconds", 0.0)) for result in preflight.values())
    preflight_projected_seconds = max(0.0, preflight_wall - preflight_fp32_seconds)
    preflight_rate = preflight_projected_seconds / max(1, preflight_forwards)
    runtime = {
        "run_id": run_id,
        "wall_seconds": preflight_wall,
        "bf16_seconds": preflight_bf16_seconds,
        "fp32_seconds": preflight_fp32_seconds,
        "projection_seconds_without_fp32": preflight_projected_seconds,
        "example_forwards": preflight_forwards,
        "seconds_per_forward": preflight_rate,
        "adapter_machine": adapter_machine,
        "adapter_anchor": adapter_anchor,
    }
    preflight_document = make_position_receipt(
        "preflight",
        {adapter: result["rows"] for adapter, result in preflight.items()},
        locked,
        adapter_hashes,
        runtime,
        commit,
        digest,
    )
    preflight_document["fp32_readout"] = {adapter: result["fp32_readout"] for adapter, result in preflight.items()}
    write_position_receipt(output_dir / "r50-preflight.json", preflight_document)
    receipt_written()

    parity_started = time.monotonic()
    test_parity = {}
    for adapter in ("tail", "base"):
        with checked_adapter_context(model, adapter, expected_targets=expected_targets):
            test_parity[adapter] = run_test_row_readout_parity(
                model,
                text_model,
                locked["test"],
                adapter,
                norm,
                lm_head,
                softcap,
                deadline_exceeded=deadline_exceeded,
            )
    if deadline_exceeded():
        raise ProbeDeadlineExceeded("internal stop reached after the final test-row parity forward")
    parity_wall = time.monotonic() - parity_started
    parity_forwards = sum(int(result["example_forwards"]) for result in test_parity.values())
    parity_rate = parity_wall / max(1, parity_forwards)
    parity_document = {
        "schema": "mech-r50-test-readout-parity-v1",
        "item": "test-readout-parity",
        "status": "complete",
        "base_model": BASE_MODEL,
        "revision": REVISION,
        "commit": commit,
        "image_digest": digest,
        "software": software_versions(),
        "inputs": locked["inputs"],
        "adapters": adapter_hashes,
        "run_id": run_id,
        "prompts": list(R50_PARITY_PROMPTS),
        "outcome_scoring": False,
        "before_any_test_row_intervention": True,
        "runtime": {
            "wall_seconds": parity_wall,
            "example_forwards": parity_forwards,
            "seconds_per_forward": parity_rate,
        },
        "results": {
            adapter: {
                "rows": result["rows"],
                "max_full_shape_parity_diff": result["max_full_shape_parity_diff"],
                "max_sliced_vs_full_diff": result["max_sliced_vs_full_diff"],
            }
            for adapter, result in test_parity.items()
        },
    }
    write_json(output_dir / "r50-test-readout-parity.json", parity_document)
    receipt_written()

    elapsed = time.monotonic() - started
    pre_core_rate = max(preflight_rate, parity_rate)
    plan = r50_projection_plan(pre_core_rate, elapsed)
    if not plan["core_feasible"]:
        raise ProbeDeadlineExceeded("measured preflight and parity rate cannot complete the uncut core inside the internal stop")

    def study_deadline() -> bool:
        return deadline_exceeded()

    core_started = time.monotonic()
    core_results = {}
    packed_states = {}
    core_forwards = 0
    for adapter in ("tail", "base"):
        with checked_adapter_context(model, adapter, expected_targets=expected_targets):
            result = run_position_core(model, text_model, locked["test"], adapter, deadline_exceeded=study_deadline)
        core_results[adapter] = result["rows"]
        packed_states[adapter] = result["states"]
        core_forwards += int(result["example_forwards"])
    if deadline_exceeded():
        raise ProbeDeadlineExceeded("internal stop reached after the final core forward")
    core_wall = time.monotonic() - core_started
    core_rate = core_wall / max(1, core_forwards)
    core_runtime = {
        "run_id": run_id,
        "wall_seconds": core_wall,
        "example_forwards": core_forwards,
        "seconds_per_forward": core_rate,
        "projection_before_core": plan,
    }
    core_document = make_position_receipt("core", core_results, locked, adapter_hashes, core_runtime, commit, digest)
    write_position_receipt(output_dir / "r50-core.json", core_document)
    receipt_written()

    elapsed = time.monotonic() - started
    conservative_rate = max(pre_core_rate, core_rate)
    input_plan = r50_projection_plan(conservative_rate, elapsed)
    artifacts = {
        "preflight": str(output_dir / "r50-preflight.json"),
        "test_readout_parity": str(output_dir / "r50-test-readout-parity.json"),
        "core": str(output_dir / "r50-core.json"),
    }
    input_decision = {
        "ran": False,
        "reason": "cut as a unit by the measured-rate projection",
        "projection": input_plan,
    }
    input_wall = 0.0
    input_forwards = 0
    input_rate = 0.0
    if input_plan["input_feasible"]:
        input_started = time.monotonic()
        try:
            input_results = {}
            for adapter in ("tail", "base"):
                with checked_adapter_context(model, adapter, expected_targets=expected_targets):
                    result = run_input_factorial(
                        model,
                        text_model,
                        locked["test"],
                        adapter,
                        core_results[adapter],
                        packed_states[adapter],
                        deadline_exceeded=study_deadline,
                    )
                input_results[adapter] = result["rows"]
                input_forwards += int(result["example_forwards"])
            if deadline_exceeded():
                raise ProbeDeadlineExceeded("internal stop reached after the final input-factorial forward")
            input_wall = time.monotonic() - input_started
            input_rate = input_wall / max(1, input_forwards)
            input_runtime = {
                "run_id": run_id,
                "wall_seconds": input_wall,
                "example_forwards": input_forwards,
                "seconds_per_forward": input_rate,
                "projection_before_input": input_plan,
            }
            for adapter in ("tail", "base"):
                validate_input_factorial_matches_core(core_results[adapter], input_results[adapter])
            input_document = make_position_receipt(
                "input-factorial", input_results, locked, adapter_hashes, input_runtime, commit, digest
            )
            write_position_receipt(output_dir / "r50-input-factorial.json", input_document)
            receipt_written()
            artifacts["input_factorial"] = str(output_dir / "r50-input-factorial.json")
            input_decision = {"ran": True, "projection": input_plan, "receipt": artifacts["input_factorial"]}
        except (ProbeDeadlineExceeded, ReaderDeadlineExceeded) as exc:
            input_decision = {
                "ran": False,
                "cut_at_internal_stop": True,
                "reason": str(exc),
                "projection": input_plan,
            }

    historical_decision = {
        "ran": False,
        "reason": "cut because the higher-priority input factorial did not complete",
        "cut_order_first_to_last": list(R50_CUT_ORDER),
    }
    historical_rate = 0.0
    if input_decision["ran"]:
        elapsed = time.monotonic() - started
        measured_rate = max(conservative_rate, input_rate)
        historical_plan = r50_projection_plan(measured_rate, elapsed)
        historical_decision["projection"] = historical_plan
        if historical_plan["historical_feasible"]:
            historical_started = time.monotonic()
            try:
                historical = run_historical_replication(
                    model,
                    text_model,
                    pad_token_id,
                    device,
                    norm,
                    lm_head,
                    softcap,
                    deadline_exceeded=study_deadline,
                    expected_targets=expected_targets,
                )
                if deadline_exceeded():
                    raise ProbeDeadlineExceeded("internal stop reached after the final historical forward")
                historical_wall = time.monotonic() - historical_started
                historical_forwards = sum(int(result["example_forwards"]) for result in historical.values())
                historical_rate = historical_wall / max(1, historical_forwards)
                validity = {
                    adapter: {
                        "readout_parity_passed": bool(result["readout_parity"]["passed"]),
                        "localization_valid": bool(result["localization_valid"]),
                        "probe_checks_passed": bool(result["readout_parity"]["passed"] and result["localization_valid"]),
                    }
                    for adapter, result in historical.items()
                }
                historical_status = "complete" if all(value["probe_checks_passed"] for value in validity.values()) else "failed_controls"
                historical_document = {
                    "schema": "mech-r50-historical-v1",
                    "item": "historical-replication",
                    "status": historical_status,
                    "base_model": BASE_MODEL,
                    "revision": REVISION,
                    "commit": commit,
                    "image_digest": digest,
                    "software": software_versions(),
                    "run_id": run_id,
                    "inputs": {
                        "chat": {"path": str(CHAT_INPUT), "sha256": CHAT_INPUT_SHA256, "rows": R50_HISTORICAL_ROWS}
                    },
                    "adapters": adapter_hashes,
                    "runtime": {
                        "wall_seconds": historical_wall,
                        "example_forwards": historical_forwards,
                        "seconds_per_forward": historical_rate,
                    },
                    "validity": validity,
                    "results": historical,
                    "separate_receipt": True,
                    "cannot_revise_prior_receipt": True,
                    "cut_order_first_to_last": list(R50_CUT_ORDER),
                }
                write_json(output_dir / "r50-historical-replication.json", historical_document)
                receipt_written()
                artifacts["historical_replication"] = str(output_dir / "r50-historical-replication.json")
                historical_decision = {
                    "ran": True,
                    "receipt": artifacts["historical_replication"],
                    "status": historical_status,
                    "validity": validity,
                    "projection": historical_plan,
                    "cut_order_first_to_last": list(R50_CUT_ORDER),
                }
            except (ProbeDeadlineExceeded, ReaderDeadlineExceeded) as exc:
                historical_decision = {
                    "ran": False,
                    "cut_at_internal_stop": True,
                    "reason": str(exc),
                    "projection": historical_plan,
                    "cut_order_first_to_last": list(R50_CUT_ORDER),
                }
        else:
            historical_decision["reason"] = "cut by the measured-rate projection"

    reader_split_decision = {
        "ran": False,
        "reason": "cut first in the registered cut order because historical replication did not complete",
        "cut_order_first_to_last": list(R50_CUT_ORDER),
    }
    if historical_decision.get("ran"):
        elapsed = time.monotonic() - started
        measured_rate = max(conservative_rate, input_rate, historical_rate)
        reader_plan = r50_projection_plan(measured_rate, elapsed)
        reader_split_decision["projection"] = reader_plan
        if reader_plan["reader_split_feasible"]:
            reader_started = time.monotonic()
            try:
                with checked_adapter_context(model, "tail", expected_targets=expected_targets):
                    reader_result = run_reader_split_probe(
                        model,
                        text_model,
                        locked["test"],
                        core_results["tail"],
                        packed_states["tail"],
                        deadline_exceeded=study_deadline,
                    )
                if deadline_exceeded():
                    raise ProbeDeadlineExceeded("internal stop reached after the final reader-split forward")
                reader_wall = time.monotonic() - reader_started
                reader_forwards = int(reader_result["example_forwards"])
                reader_document = {
                    "schema": "mech-r50-reader-split-v1",
                    "item": "reader-split",
                    "status": "complete",
                    "exploratory": True,
                    "base_model": BASE_MODEL,
                    "revision": REVISION,
                    "commit": commit,
                    "image_digest": digest,
                    "software": software_versions(),
                    "inputs": locked["inputs"],
                    "adapters": adapter_hashes,
                    "run_id": run_id,
                    "design": {
                        "adapter": "tail",
                        "cues": ["jt", "jr"],
                        "single_readers": [19, 24, 29, 34],
                        "parts": ["k", "v"],
                        "conditions_per_row": R50_READER_SPLIT_FORWARDS_PER_ROW,
                    },
                    "cut_order_first_to_last": list(R50_CUT_ORDER),
                    "runtime": {
                        "wall_seconds": reader_wall,
                        "example_forwards": reader_forwards,
                        "seconds_per_forward": reader_wall / max(1, reader_forwards),
                        "projection_before_reader_split": reader_plan,
                    },
                    "results": {"tail": reader_result["rows"]},
                }
                write_json(output_dir / "r50-reader-split.json", reader_document)
                receipt_written()
                artifacts["reader_split"] = str(output_dir / "r50-reader-split.json")
                reader_split_decision = {
                    "ran": True,
                    "receipt": artifacts["reader_split"],
                    "projection": reader_plan,
                    "cut_order_first_to_last": list(R50_CUT_ORDER),
                }
            except (ProbeDeadlineExceeded, ReaderDeadlineExceeded) as exc:
                reader_split_decision = {
                    "ran": False,
                    "cut_at_internal_stop": True,
                    "reason": str(exc),
                    "projection": reader_plan,
                    "cut_order_first_to_last": list(R50_CUT_ORDER),
                }
        else:
            reader_split_decision["reason"] = "cut first by the measured-rate projection"

    wall = time.monotonic() - started
    summary = {
        "schema": "mech-r50-summary-v1",
        "status": "ok",
        "base_model": BASE_MODEL,
        "revision": REVISION,
        "commit": commit,
        "image_digest": digest,
        "artifacts": {
            name: {"path": path, "sha256": sha256_file(Path(path))}
            for name, path in artifacts.items()
        },
        "run_id": run_id,
        "attempt_marker": str(output_dir / "r50-attempt.json"),
        "adapter_sha256": adapter_hashes,
        "adapter_machine": adapter_machine,
        "adapter_anchor": adapter_anchor,
        "cut_order_first_to_last": list(R50_CUT_ORDER),
        "preflight": {
            "wall_seconds": preflight_wall,
            "bf16_seconds": preflight_bf16_seconds,
            "fp32_seconds": preflight_fp32_seconds,
            "projection_seconds_without_fp32": preflight_projected_seconds,
            "example_forwards": preflight_forwards,
            "seconds_per_forward": preflight_rate,
            "max_full_shape_parity_diff": max(result["max_full_shape_parity_diff"] for result in preflight.values()),
            "max_sliced_vs_full_diff": max(result["max_sliced_vs_full_diff"] for result in preflight.values()),
            "fp32_max_abs_diff": max(float(result["fp32_readout"]["max_abs_diff"]) for result in preflight.values()),
        },
        "test_readout_parity": {
            "wall_seconds": parity_wall,
            "example_forwards": parity_forwards,
            "seconds_per_forward": parity_rate,
            "prompts": list(R50_PARITY_PROMPTS),
            "max_full_shape_parity_diff": max(result["max_full_shape_parity_diff"] for result in test_parity.values()),
            "max_sliced_vs_full_diff": max(result["max_sliced_vs_full_diff"] for result in test_parity.values()),
            "before_any_test_row_intervention": True,
            "outcome_scoring": False,
        },
        "core": {"wall_seconds": core_wall, "example_forwards": core_forwards, "seconds_per_forward": core_rate},
        "input_factorial": input_decision,
        "historical_replication": historical_decision,
        "reader_split": reader_split_decision,
        "time": {
            "wall_seconds": wall,
            "internal_stop_seconds": R50_INTERNAL_STOP_SECONDS,
            "remote_timeout_seconds": R50_HARD_CAP_SECONDS,
        },
        "cost": {
            "h100_hourly_usd": H100_HOURLY_COST_USD,
            "actual_at_wall_time_usd": H100_HOURLY_COST_USD * wall / 3600.0,
            "hard_cap_usd": H100_HOURLY_COST_USD * R50_HARD_CAP_SECONDS / 3600.0,
        },
    }
    write_json(output_dir / "r50-summary.json", summary)
    receipt_written()
    return summary

def supplement_early_layers_if_cheap(
    model: Any,
    text_model: Any,
    rows: list[dict[str, Any]],
    causal_results: dict[str, dict[str, Any]],
    adapter_order: list[str],
    pad_token_id: int,
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    job_elapsed_seconds = time.monotonic() - started
    core_gpu_seconds = sum(float(result["wall_seconds"]) for result in causal_results.values())
    completed_examples = sum(int(result["example_forwards"]) for result in causal_results.values())
    if completed_examples <= 0 or core_gpu_seconds <= 0:
        return {"ran": False, "reason": "no completed core forwards for a runtime estimate"}
    seconds_per_example = core_gpu_seconds / completed_examples
    needed_examples = len(rows) * len(EARLY_TRANSPLANT_LAYERS) * len(DONOR_BRANCHES) * len(adapter_order)
    projected_seconds = seconds_per_example * needed_examples * 1.15
    projected_total = core_gpu_seconds + projected_seconds
    decision = {
        "core_elapsed_seconds": core_gpu_seconds,
        "job_elapsed_seconds_including_startup": job_elapsed_seconds,
        "measured_seconds_per_example_forward": seconds_per_example,
        "needed_example_forwards": needed_examples,
        "projected_supplement_seconds_with_margin": projected_seconds,
        "projected_total_seconds_with_margin": projected_total,
        "limit_seconds": EARLY_SUPPLEMENT_LIMIT_SECONDS,
        "layers": list(EARLY_TRANSPLANT_LAYERS),
    }
    if projected_total > EARLY_SUPPLEMENT_LIMIT_SECONDS:
        return {
            "ran": False,
            "reason": "projected cost is not cheap enough inside the priority-one budget",
            **decision,
        }
    supplement_started = time.monotonic()
    supplement_batch_forwards = 0
    supplement_example_forwards = 0
    incomplete = False
    for adapter in adapter_order:
        result = run_transplant_supplement(
            model,
            text_model,
            rows,
            causal_results[adapter],
            adapter,
            pad_token_id,
            device,
            layers=EARLY_TRANSPLANT_LAYERS,
            deadline_exceeded=lambda: time.monotonic() - started > INTERNAL_TIME_BUDGET_SECONDS,
        )
        causal_results[adapter]["example_forwards"] += int(result["example_forwards"])
        causal_results[adapter]["batch_forwards"] += int(result["batch_forwards"])
        causal_results[adapter]["wall_seconds"] += float(result["wall_seconds"])
        supplement_batch_forwards += int(result["batch_forwards"])
        supplement_example_forwards += int(result["example_forwards"])
        incomplete = incomplete or bool(result["incomplete"])
        if result["incomplete"]:
            break
    return {
        "ran": True,
        "reason": "projected cost fit inside the priority-one budget",
        **decision,
        "actual_supplement_seconds": time.monotonic() - supplement_started,
        "supplement_example_forwards": supplement_example_forwards,
        "supplement_batch_forwards": supplement_batch_forwards,
        "incomplete": incomplete,
    }


def causal_document(
    rows: list[dict[str, Any]],
    causal_results: dict[str, dict[str, Any]],
    adapter_order: list[str],
    optional_state: dict[str, Any],
    supplement: dict[str, Any],
    bootstrap_resamples: int,
    started: float,
) -> dict[str, Any]:
    all_records = {adapter: causal_results[adapter]["records"] for adapter in adapter_order}
    chat_records = {
        adapter: [row for row in all_records[adapter] if row["domain"] == "chat"] for adapter in adapter_order
    }
    validate_complete_paired_records(chat_records)
    rules = preregistered_rules(chat_records, resamples=bootstrap_resamples)
    validity = {adapter: adapter_validity(causal_results[adapter]) for adapter in adapter_order}
    for adapter in adapter_order:
        entry = rules["per_adapter"][adapter]
        entry["statistical_steering_classification"] = entry["steering_classification"]
        entry["statistical_strong_steering"] = entry["strong_steering"]
        entry["statistical_weak_steering"] = entry["weak_steering"]
        entry["statistical_inconclusive_steering"] = entry["inconclusive_steering"]
        if not validity[adapter]["probe_checks_passed"]:
            entry["steering_classification"] = "invalid"
            entry["strong_steering"] = False
            entry["weak_steering"] = False
            entry["inconclusive_steering"] = False
            entry["causal_one_letter_fires"] = False
            entry["block14_route_fires"] = False
            entry["voided_by_failed_validity"] = True
            entry["block14_true_minus_rival_transplant"]["voided_by_failed_validity"] = True
    if rules["tail_minus_base_treatment"] is not None and not all(
        validity[adapter]["probe_checks_passed"] for adapter in ("base", "tail")
    ):
        rules["tail_minus_base_treatment"]["fires"] = False
        rules["tail_minus_base_treatment"]["clears_zero"] = False
        rules["tail_minus_base_treatment"]["voided_by_failed_validity"] = True
    routing = primary_routing_decision(rules, validity)
    document = {
        "schema": 2,
        "experiment": "causal one-letter prompt intervention and residual transplant",
        "base_model": BASE_MODEL,
        "revision": REVISION,
        "inputs": {
            "chat": {
                "path": str(CHAT_INPUT),
                "sha256": CHAT_INPUT_SHA256,
                "rows": sum(1 for row in rows if row["domain"] == "chat"),
                "primary": True,
            },
            "service": {
                "path": str(SERVICE_INPUT),
                "sha256": SERVICE_INPUT_SHA256,
                "rows": sum(1 for row in rows if row["domain"] == "service"),
                "diagnostic_only": True,
                "withheld_until_selection_ends": True,
                "results_file": "causal-service-diagnostic-withheld.json",
            },
            "row_contract": "each intervention changes exactly one prompt token and never feeds the competing token",
        },
        "interventions": {
            "branches": ["clean", "true", "rival", "sham"],
            "core_transplant_layers": list(CORE_TRANSPLANT_LAYERS),
            "early_transplant_layers_if_cheap": list(EARLY_TRANSPLANT_LAYERS),
            "all_capture_layers": list(ALL_TRANSPLANT_LAYERS),
            "margin": "native capped z_gold - z_rival at the first competing token",
        },
        "runtime": {
            "wall_seconds": time.monotonic() - started,
            "example_forwards": sum(int(result["example_forwards"]) for result in causal_results.values()),
            "batch_forwards": sum(int(result["batch_forwards"]) for result in causal_results.values()),
            "per_adapter": {
                adapter: {
                    "example_forwards": int(causal_results[adapter]["example_forwards"]),
                    "batch_forwards": int(causal_results[adapter]["batch_forwards"]),
                    "batch_size_requested": int(causal_results[adapter]["batch_size_requested"]),
                    "batch_size_used": int(causal_results[adapter]["batch_size_used"]),
                    "causal_wall_seconds": float(causal_results[adapter]["wall_seconds"]),
                }
                for adapter in adapter_order
            },
        },
        "validity": validity,
        "readout": {
            "unnormalized_final_block": "captured directly after the final decoder block, before the real final norm",
            "final_norm": "applied exactly once in exact_softcap_readout",
            "head": "tied lm_head",
            "softcap": "read from the model config",
            "native_parity_tolerance_bf16": BF16_PARITY_TOLERANCE,
        },
        "optional_adapter": optional_state,
        "early_layer_supplement": supplement,
        "rules": rules,
        "routing": routing,
        "flips": flip_strata(chat_records),
        "adapters": adapter_order,
        "rows": {adapter: chat_records[adapter] for adapter in adapter_order},
    }
    validate_causal_document(document)
    return document


def service_diagnostic_document(
    causal_results: dict[str, dict[str, Any]],
    adapter_order: list[str],
    started: float,
) -> dict[str, Any]:
    service_records = {
        adapter: [row for row in causal_results[adapter]["records"] if row["domain"] == "service"]
        for adapter in adapter_order
    }
    row_count = len(service_records[adapter_order[0]]) if adapter_order else 0
    if row_count:
        validate_complete_paired_records(service_records)
    return {
        "schema": 2,
        "experiment": "withheld diagnostic service rows for the causal one-letter probe",
        "base_model": BASE_MODEL,
        "revision": REVISION,
        "diagnostic_only": True,
        "withheld_until_selection_ends": True,
        "selection_use": "forbidden",
        "runtime": {
            "wall_seconds": time.monotonic() - started,
        },
        "inputs": {
            "service": {
                "path": str(SERVICE_INPUT),
                "sha256": SERVICE_INPUT_SHA256,
                "rows": row_count,
            }
        },
        "adapters": adapter_order,
        "flips": flip_strata(service_records) if row_count else [],
        "rows": service_records,
    }


def write_causal_core_receipts(output_dir: Path, causal_results: dict[str, dict[str, Any]]) -> None:
    receipts = {}
    for adapter, result in causal_results.items():
        slim = slim_adapter_result(result)
        receipts[adapter] = {
            "adapter": adapter,
            "controls": slim["controls"],
            "readout_parity": slim["readout_parity"],
            "localization_valid": slim["localization_valid"],
            "example_forwards": slim["example_forwards"],
            "batch_forwards": slim["batch_forwards"],
            "padding_audit": {key: value for key, value in slim["padding_audit"].items() if key != "example_forwards"},
        }
    write_json(output_dir / "causal-core-receipts.json", {"schema": 2, "adapters": receipts})


def write_causal_partial(output_dir: Path, causal_results: dict[str, dict[str, Any]]) -> None:
    adapters = {}
    for adapter, result in causal_results.items():
        slim = slim_adapter_result(result)
        adapters[adapter] = {
            key: value
            for key, value in slim.items()
            if key not in {"padding_audit"}
        }
        adapters[adapter]["padding_audit"] = {
            key: value for key, value in slim["padding_audit"].items() if key != "example_forwards"
        }
    write_json(
        output_dir / "causal-partial.json",
        {
            "schema": 2,
            "status": "partial",
            "routing": "invalid_because_incomplete",
            "reason": "the internal time budget stopped the causal core before every adapter and row completed",
            "adapters": adapters,
        },
    )


def lens_document(
    lens_results: list[dict[str, Any]],
    rows: int,
    started: float,
    domain: str = "chat",
) -> dict[str, Any]:
    parity = {
        "max_abs_logit_diff": max(
            (float(result["readout_parity"]["max_abs_logit_diff"]) for result in lens_results), default=0.0
        ),
        "passed": all(bool(result["readout_parity"]["passed"]) for result in lens_results),
        "tolerance_bf16": BF16_PARITY_TOLERANCE,
    }
    measurements = [row for result in lens_results for row in result["measurements"] if row["domain"] == domain]
    return {
        "schema": 2,
        "experiment": "exploratory parity-checked per-layer lens",
        "base_model": BASE_MODEL,
        "revision": REVISION,
        "exploratory": True,
        "selection": {"rows": rows, "domain": domain, "branches": ["clean", "true"]},
        "readout_parity": parity,
        "runtime": {
            "wall_seconds": time.monotonic() - started,
            "example_forwards": sum(int(result["example_forwards"]) for result in lens_results),
            "batch_forwards": sum(int(result["batch_forwards"]) for result in lens_results),
        },
        "measurements": measurements,
    }


def attention_document(
    attention_results: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    started: float,
    domain: str = "chat",
) -> dict[str, Any]:
    measurements = [row for result in attention_results for row in result["measurements"] if row["domain"] == domain]
    layers = sorted({int(row["layer"]) for row in measurements})
    selected = [row for row in selected_rows if row["domain"] == domain]
    return {
        "schema": 2,
        "experiment": "exploratory fixed-prediction-position attention",
        "base_model": BASE_MODEL,
        "revision": REVISION,
        "exploratory": True,
        "selection": {
            "rows": len(selected),
            "domain": domain,
            "prediction_position_rule": "prompt_length + token_index - 1, equal to len(x) - 1 for prepared rows",
            "branches": ["clean", "true"],
        },
        "attention": {"implementation": "eager", "layers": layers},
        "runtime": {
            "wall_seconds": time.monotonic() - started,
            "example_forwards": sum(int(result["example_forwards"]) for result in attention_results),
            "batch_forwards": sum(int(result["batch_forwards"]) for result in attention_results),
        },
        "measurements": measurements,
    }


def probe_documents(
    output_dir: Path,
    smoke: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    row_limit: int = 0,
    optional_adapter_path: str = "",
    optional_adapter_sha256: str = "",
    run_priority2: bool = True,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    started = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = input_rows(smoke=smoke, row_limit=row_limit)
    optional_state, optional_path = optional_adapter_state(optional_adapter_path, optional_adapter_sha256)

    adapter_hashes = {
        "tail": verify_adapter_hashes(TAIL_ADAPTER, dict(TAIL_ADAPTER_SHA256)),
        "ce": verify_adapter_hashes(CE_ADAPTER, CE_ADAPTER_SHA256),
    }
    if optional_state["status"] == "verified":
        adapter_hashes["stage3"] = dict(optional_state["sha256"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, base = load_model_and_tokenizer(BASE_MODEL, REVISION, None, device)
    model = attach_adapters(base, optional_path)
    text_model = find_text_model(model)
    text_config = model_text_config(model)
    softcap = getattr(text_config, "final_logit_softcapping", None)
    if softcap is None or not math.isfinite(float(softcap)):
        raise ValueError("model text config has no finite final_logit_softcapping")
    pad_token_id = int(getattr(text_config, "pad_token_id", 0) or 0)
    norm, lm_head = readout_modules(model)
    attach_source_letters(tokenizer, rows)

    adapter_order = ["base", "tail", "ce"]
    if optional_path is not None:
        adapter_order.append("stage3")

    causal_results: dict[str, dict[str, Any]] = {}

    def causal_deadline_exceeded() -> bool:
        return time.monotonic() - started > INTERNAL_TIME_BUDGET_SECONDS

    for adapter in adapter_order:
        reject_deadline_passed(started)
        causal_results[adapter] = run_causal_adapter(
            model,
            text_model,
            rows,
            adapter,
            pad_token_id,
            device,
            norm,
            lm_head,
            float(softcap),
            batch_size,
            deadline_exceeded=causal_deadline_exceeded,
        )
        write_causal_core_receipts(output_dir, causal_results)
        if causal_results[adapter]["incomplete"]:
            write_causal_partial(output_dir, causal_results)
            raise ProbeDeadlineExceeded(causal_results[adapter]["incomplete_reason"])

    supplement = supplement_early_layers_if_cheap(
        model,
        text_model,
        rows,
        causal_results,
        adapter_order,
        pad_token_id,
        device,
        started,
    )
    causal = causal_document(
        rows,
        causal_results,
        adapter_order,
        optional_state,
        supplement,
        bootstrap_resamples,
        started,
    )
    write_json(output_dir / "causal-one-letter.json", causal)
    service_diagnostic = service_diagnostic_document(causal_results, adapter_order, started)
    write_json(output_dir / "causal-service-diagnostic-withheld.json", service_diagnostic)

    priority2_elapsed = time.monotonic() - started
    priority2 = {
        "requested": bool(run_priority2),
        "eligible": bool(run_priority2) and priority2_elapsed < PRIORITY2_GATE_SECONDS,
        "gate_seconds": PRIORITY2_GATE_SECONDS,
        "priority1_elapsed_seconds": priority2_elapsed,
        "ran": False,
    }
    artifacts = {
        "causal": str(output_dir / "causal-one-letter.json"),
        "service_diagnostic_withheld": str(output_dir / "causal-service-diagnostic-withheld.json"),
    }
    lens = None
    attention = None
    service_exploratory: dict[str, Any] = {}
    chat_row_count = sum(1 for row in rows if row["domain"] == "chat")
    service_row_count = sum(1 for row in rows if row["domain"] == "service")
    if priority2["eligible"]:
        reject_deadline_passed(started)
        priority2["ran"] = True
        padding_fallback = any(bool(causal_results[adapter]["padding_fallback"]) for adapter in adapter_order)
        priority2["padding_fallback"] = padding_fallback
        lens_results = []
        lens_error = None
        lens_started = time.monotonic()
        try:
            vocab_size = int(text_config.vocab_size)
            letter_matrix = build_letter_masks(tokenizer, vocab_size, device)
            for adapter in adapter_order:
                reject_deadline_passed(started)
                lens_results.append(
                    run_lens_adapter(
                        model,
                        text_model,
                        rows,
                        adapter,
                        pad_token_id,
                        device,
                        norm,
                        lm_head,
                        float(softcap),
                        letter_matrix,
                        1 if padding_fallback else min(batch_size, LENS_BATCH_SIZE),
                        deadline_check=lambda: reject_deadline_passed(started),
                    )
                )
            lens = lens_document(lens_results, chat_row_count, lens_started, domain="chat")
            service_exploratory["lens"] = lens_document(
                lens_results, service_row_count, lens_started, domain="service"
            )
            write_json(output_dir / "exploratory-logit-lens.json", lens)
            artifacts["exploratory_lens"] = str(output_dir / "exploratory-logit-lens.json")
        except ProbeDeadlineExceeded:
            raise
        except Exception as exc:  # noqa: BLE001 - exploratory output must not destroy the causal artifact
            traceback.print_exc()
            lens_error = {"type": type(exc).__name__, "message": str(exc)}
        priority2["lens_error"] = lens_error

        attention_error = None
        attention_started = time.monotonic()
        try:
            selected = select_attention_rows(rows, total=min(ATTENTION_ROWS, len(rows)), seed=42)
            if smoke:
                selected = selected[: min(8, len(selected))]
            set_attention = attention_setter(model)
            if not callable(set_attention):
                raise ValueError("model does not expose attention implementation switching")
            previous_attention = getattr(text_config, "_attn_implementation", None) or "sdpa"
            set_attention("eager")
            attention_results = []
            try:
                for adapter in adapter_order:
                    reject_deadline_passed(started)
                    attention_results.append(
                        run_attention_adapter(
                            model,
                            text_config,
                            selected,
                            adapter,
                            pad_token_id,
                            device,
                            batch_size=1 if padding_fallback else ATTENTION_BATCH_SIZE,
                            deadline_check=lambda: reject_deadline_passed(started),
                        )
                    )
            finally:
                set_attention(previous_attention)
            attention = attention_document(attention_results, selected, attention_started, domain="chat")
            service_exploratory["attention"] = attention_document(
                attention_results, selected, attention_started, domain="service"
            )
            write_json(output_dir / "exploratory-attention.json", attention)
            artifacts["exploratory_attention"] = str(output_dir / "exploratory-attention.json")
        except ProbeDeadlineExceeded:
            raise
        except Exception as exc:  # noqa: BLE001 - exploratory output must not destroy the causal artifact
            traceback.print_exc()
            attention_error = {"type": type(exc).__name__, "message": str(exc)}
        priority2["attention_error"] = attention_error
        if service_exploratory:
            service_exploratory_document = {
                "schema": 2,
                "experiment": "withheld diagnostic service rows for exploratory lens and attention",
                "diagnostic_only": True,
                "withheld_until_selection_ends": True,
                "selection_use": "forbidden",
                **service_exploratory,
            }
            write_json(output_dir / "exploratory-service-withheld.json", service_exploratory_document)
            artifacts["exploratory_service_withheld"] = str(output_dir / "exploratory-service-withheld.json")
    else:
        priority2["reason"] = "priority one did not finish inside the 14-minute gate" if run_priority2 else "disabled"

    wall = time.monotonic() - started
    routing = causal["routing"]
    rule_summary = {
        "primary_domain": "chat",
        "probe_result": routing["probe_result"],
        "strong_steering": routing["strong_steering"],
        "weak_steering": routing["weak_steering"],
        "inconclusive": routing["inconclusive"],
        "invalid": routing["invalid"],
        "block14_route": routing["block14_route"],
        "route_boolean": routing["route_boolean"],
        "enhanced_steering_post_training": routing["enhanced_steering_post_training"],
    }
    summary = {
        "schema": 2,
        "experiment": "causal one-letter mechanistic probe summary",
        "status": "ok",
        "base_model": BASE_MODEL,
        "revision": REVISION,
        "artifacts": artifacts,
        "adapter_sha256": adapter_hashes,
        "optional_adapter": optional_state,
        "decision_rules": rule_summary,
        "decision_rule_inputs": causal["rules"],
        "validity": causal["validity"],
        "priority2": priority2,
        "time": {
            "wall_seconds": wall,
            "hard_cap_seconds": HARD_CAP_SECONDS,
            "internal_budget_seconds": INTERNAL_TIME_BUDGET_SECONDS,
            "expected_wall_seconds_estimate": EXPECTED_WALL_SECONDS,
        },
        "cost": {
            "h100_hourly_usd": H100_HOURLY_COST_USD,
            "actual_at_wall_time_usd": H100_HOURLY_COST_USD * wall / 3600.0,
            "expected_usd_estimate": H100_HOURLY_COST_USD * EXPECTED_WALL_SECONDS / 3600.0,
            "hard_cap_usd": H100_HOURLY_COST_USD * HARD_CAP_SECONDS / 3600.0,
            "planning_cap_usd": 2.30,
        },
    }
    if lens is not None:
        summary["exploratory_lens_parity"] = lens["readout_parity"]
    if attention is not None:
        summary["exploratory_attention_rows"] = attention["selection"]
    validate_probe_summary(summary)
    write_json(output_dir / "summary.json", summary)
    return summary


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=HARD_CAP_SECONDS)
def probe(
    output_dir: str,
    commit: str,
    digest: str,
    smoke: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    row_limit: int = 0,
    optional_adapter_path: str = "",
    optional_adapter_sha256: str = "",
    run_priority2: bool = True,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
) -> int:
    started = time.time()
    for subdir in ("hf", "hf/datasets", "tmp", "billing", "mech-probe"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    print_identity(commit, digest)
    destination = Path(output_dir)
    try:
        summary = probe_documents(
            destination,
            smoke=smoke,
            batch_size=batch_size,
            row_limit=row_limit,
            optional_adapter_path=optional_adapter_path,
            optional_adapter_sha256=optional_adapter_sha256,
            run_priority2=run_priority2,
            bootstrap_resamples=bootstrap_resamples,
        )
        returncode = 0
        error = None
    except Exception as exc:  # noqa: BLE001 - the job must write a receipt before its nonzero exit
        traceback.print_exc()
        returncode = 2
        error = {"type": type(exc).__name__, "message": str(exc)}
        summary = {
            "schema": 2,
            "experiment": "causal one-letter mechanistic probe summary",
            "status": "failed",
            "error": error,
            "time": {"wall_seconds": time.time() - started, "hard_cap_seconds": HARD_CAP_SECONDS},
        }
        artifacts = {
            name: str(destination / filename)
            for name, filename in {
                "causal": "causal-one-letter.json",
                "causal_partial": "causal-partial.json",
                "service_diagnostic_withheld": "causal-service-diagnostic-withheld.json",
            }.items()
            if (destination / filename).is_file()
        }
        if artifacts:
            summary["artifacts"] = artifacts
        try:
            destination.mkdir(parents=True, exist_ok=True)
            write_json(destination / "summary.json", summary)
        except Exception:
            traceback.print_exc()
    elapsed = time.time() - started
    billed = math.ceil(elapsed)
    record = {
        "job": "mech-probe-v2",
        "output_dir": output_dir,
        "commit": commit,
        "image_digest": digest,
        "billed_seconds": billed,
        "returncode": returncode,
    }
    if error:
        record["error"] = error
    name = time.strftime("mech-probe-v2-%Y%m%dT%H%M%SZ", time.gmtime()) + ".json"
    Path("/mnt/halo/billing", name).write_text(json.dumps(record, sort_keys=True) + "\n")
    volume.commit()
    print(f"modal_billed_seconds={billed}", flush=True)
    print(f"mech_probe_status={summary.get('status')}", flush=True)
    return returncode


def execute_probe_r50_job(
    output_dir: str,
    commit: str,
    digest: str,
    billing_dir: Path,
    on_volume_commit: Any = None,
) -> int:
    started = time.time()
    destination = Path(output_dir)
    try:
        summary = probe_r50_documents(destination, commit=commit, digest=digest, on_receipt_written=on_volume_commit)
        returncode = 0
        error = None
    except Exception as exc:  # noqa: BLE001 - partial atomic receipts must survive a failed gate or stop
        traceback.print_exc()
        returncode = 2
        error = {"type": type(exc).__name__, "message": str(exc)}
        summary = {
            "schema": "mech-r50-summary-v1",
            "status": "failed",
            "error": error,
            "time": {"wall_seconds": time.time() - started, "remote_timeout_seconds": R50_HARD_CAP_SECONDS},
        }
        artifacts = {
            name: {
                "path": str(destination / filename),
                "sha256": sha256_file(destination / filename),
            }
            for name, filename in {
                "attempt": "r50-attempt.json",
                "preflight": "r50-preflight.json",
                "test_readout_parity": "r50-test-readout-parity.json",
                "core": "r50-core.json",
                "input_factorial": "r50-input-factorial.json",
                "historical_replication": "r50-historical-replication.json",
                "reader_split": "r50-reader-split.json",
            }.items()
            if (destination / filename).is_file()
        }
        if artifacts:
            summary["artifacts"] = artifacts
        try:
            destination.mkdir(parents=True, exist_ok=True)
            write_json(destination / "r50-summary.json", summary)
        except Exception:
            traceback.print_exc()
    elapsed = time.time() - started
    billed = math.ceil(elapsed)
    record = {
        "job": "mech-probe-r50",
        "output_dir": output_dir,
        "commit": commit,
        "image_digest": digest,
        "billed_seconds": billed,
        "returncode": returncode,
    }
    if error:
        record["error"] = error
    name = time.strftime("mech-probe-r50-%Y%m%dT%H%M%SZ", time.gmtime()) + ".json"
    billing_dir.mkdir(parents=True, exist_ok=True)
    (billing_dir / name).write_text(json.dumps(record, sort_keys=True) + "\n")
    if callable(on_volume_commit):
        on_volume_commit()
    print(f"modal_billed_seconds={billed}", flush=True)
    print(f"mech_r50_status={summary.get('status')}", flush=True)
    return returncode


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=R50_HARD_CAP_SECONDS)
def probe_r50(output_dir: str, commit: str, digest: str) -> int:
    for subdir in ("hf", "hf/datasets", "tmp", "billing", "mech-probe"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    print_identity(commit, digest)
    return execute_probe_r50_job(output_dir, commit, digest, Path("/mnt/halo/billing"), on_volume_commit=volume.commit)


@app.local_entrypoint()
def main(
    output_dir: str = "/mnt/halo/mech-probe/results/latest",
    smoke: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    row_limit: int = 0,
    optional_adapter_path: str = "",
    optional_adapter_sha256: str = "",
    run_priority2: bool = True,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    mode: str = "legacy",
) -> None:
    commit = repo_commit()
    digest = image_digest()
    if mode == "mech-r50":
        require_clean_worktree()
        if digest.startswith("unresolved:"):
            raise ValueError("mech-r50 launch requires a resolved pinned image digest")
        rc = probe_r50.remote(output_dir, commit, digest)
    elif mode == "legacy":
        rc = probe.remote(
            output_dir,
            commit,
            digest,
            smoke,
            batch_size,
            row_limit,
            optional_adapter_path,
            optional_adapter_sha256,
            run_priority2,
            bootstrap_resamples,
        )
    else:
        raise ValueError(f"unknown mechanistic probe mode {mode!r}")
    raise SystemExit(rc)
