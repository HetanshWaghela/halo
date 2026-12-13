"""One-H100 causal one-letter mechanistic probe."""

# ruff: noqa: T201
import json
import math
import os
import time
import traceback
from pathlib import Path
from typing import Any

import modal
import torch

from competition.initials.evaluation.jsonl import write_json
from competition.initials.scripts.adapter_verify import verify_adapter_hashes, verify_adapter_weights_hash
from competition.initials.scripts.beam_eval import BASE_MODEL, REVISION, load_model_and_tokenizer
from competition.initials.scripts.mech_causal import (
    ALL_TRANSPLANT_LAYERS,
    BF16_PARITY_TOLERANCE,
    CORE_TRANSPLANT_LAYERS,
    DONOR_BRANCHES,
    EARLY_TRANSPLANT_LAYERS,
    attach_source_letters,
    attention_setter,
    build_letter_masks,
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
from competition.initials.scripts.modal_app import image, image_digest, print_identity, repo_commit

APP_NAME = "initials-mech-probe-v2"
VOLUME_NAME = "initials-halo-runs"
TAIL_ADAPTER = Path("/mnt/halo/adapters/round10/friday-instruction-tail/checkpoint-1024")
CE_ADAPTER = Path("/mnt/halo/weighted-ce/wce-r10-arm-ce-v1/checkpoint-1024")
CHAT_INPUT = Path("/workspace/competition/initials/data/mech_probe_strict.jsonl")
SERVICE_INPUT = Path("/workspace/competition/initials/data/mech_probe_optional_service.jsonl")
CHAT_INPUT_SHA256 = "0095f9530051de8344b6b3a7120c6da2314ac98c5e711f186c5c1d66375b1968"
SERVICE_INPUT_SHA256 = "36d98634151e232967ae31a12722e2d8b4d1b834602a84f56b7df46cc8386f4c"
TAIL_ADAPTER_SHA256 = {
    "adapter_config.json": "d2c239523cb0ab5078e6471693dacc006b721c01f434493d7e1fa30c49557410",
    "adapter_model.safetensors": "7e8c17b0174984f89546de06d92321bf6c29f2ef606317065b1d6a0250cd8560",
}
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
) -> None:
    commit = repo_commit()
    digest = image_digest()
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
    raise SystemExit(rc)
