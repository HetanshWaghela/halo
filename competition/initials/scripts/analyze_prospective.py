"""Analyze downloaded artifacts from the sealed fresh-set prospective runs."""

# ruff: noqa: T201
import argparse
import json
import re
from pathlib import Path
from typing import Any

from competition.initials.data.contamination import (
    PINNED_ROUND10_TRAINING_STAGE_SHA256,
    training_texts_from_files,
    unique_token_sets,
    wording_label,
)
from competition.initials.evaluation.jsonl import iter_jsonl, read_jsonl, sha256_file, sha256_text, write_json
from competition.initials.evaluation.prospective import (
    AUTHORSHIP_PANEL,
    EXPECTED_FRESH_MAIN_ROWS,
    EXPECTED_FRESH_SEAL_SHA256,
    MAIN_PANEL,
    authorship_generation_metrics,
    eval_panel_hashes,
    load_answer_map,
    paired_bootstrap_difference,
    replication_metric_summary,
    replication_metrics,
    teacher_forced_metrics,
    verify_fresh_eval_content,
)

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
BASE_MODEL_REVISION = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"
TAIL_ADAPTER_PATH = "/mnt/halo/adapters/round10/friday-instruction-tail/checkpoint-1024"
SEEDS = [42, 17, 73]
REPLICATION_SYSTEMS = ("tail", "candidate", "four-shot-base", "constrained-base")
REQUIRED_REPLICATION_SYSTEMS = ("tail", "four-shot-base", "constrained-base")
TAIL_ADAPTER_CONFIG_SHA256 = "d2c239523cb0ab5078e6471693dacc006b721c01f434493d7e1fa30c49557410"
TAIL_ADAPTER_WEIGHT_SHA256 = "7e8c17b0174984f89546de06d92321bf6c29f2ef606317065b1d6a0250cd8560"
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
REPLICATION_METRICS = ("first_raw", "first3_raw", "top3_final", "pool_valid", "pool_any")
EXPOSURE_STAGE_ORDER = ("parent", "replay", "tail", "stage3")
BASE_EXPOSURE_STAGES = ("parent", "replay", "tail")
EXPOSURE_METHOD = (
    "normalized exact wording plus token-set near-duplicate labels against the named training-stage union; "
    "no fresh rows are dropped"
)
AUTHORSHIP_RATE_KEYS = (
    "own_context_recovery_top3",
    "own_context_recovery_top1",
    "no_context_recovery_top3",
    "swapped_prefers_counterpart",
    "context_change_flips_correctly",
    "override_restores_target_top1",
    "override_restores_target_top3",
)
FRESH_FIXED_SEQUENCE = (
    {
        "step": "S1",
        "contrast": "tail_displayed_exact3_minus_four_shot_displayed_exact3",
        "trained_metric": "top3_final",
        "base_system": "four-shot-base",
        "base_metric": "top3_final",
    },
    {
        "step": "S2",
        "contrast": "tail_first_raw_minus_four_shot_oracle128",
        "trained_metric": "first_raw",
        "base_system": "four-shot-base",
        "base_metric": "pool_valid",
    },
    {
        "step": "S3",
        "contrast": "tail_displayed_exact3_minus_regex_four_shot_displayed_exact3",
        "trained_metric": "top3_final",
        "base_system": "constrained-base",
        "base_metric": "top3_final",
    },
    {
        "step": "S4",
        "contrast": "tail_first_raw_minus_regex_four_shot_oracle128",
        "trained_metric": "first_raw",
        "base_system": "constrained-base",
        "base_metric": "pool_valid",
    },
)
ORACLE128_DEFINITION = (
    "the target occurs among the letter-valid subset of exactly 128 raw draws, "
    "with no replacement of invalid draws"
)
FIRST_RAW_DEFINITION = "raw draw zero; an invalid draw counts as a miss and is never replaced"


def sha256_hex(value: Any) -> str:
    text = str(value or "").lower()
    return text if SHA256_PATTERN.fullmatch(text) else ""


def nested_file_sha256(identity: dict[str, Any], filename: str) -> str:
    files = identity.get("files")
    if not isinstance(files, dict):
        return ""
    info = files.get(filename)
    if not isinstance(info, dict):
        return ""
    return sha256_hex(info.get("sha256"))


def normalize_adapter_identity(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{context} is missing an adapter fingerprint")
    weight = (
        sha256_hex(value.get("weight_sha256"))
        or sha256_hex(value.get("adapter_weight_sha256"))
        or sha256_hex(value.get("adapter_model_sha256"))
        or nested_file_sha256(value, "adapter_model.safetensors")
    )
    config = (
        sha256_hex(value.get("config_sha256"))
        or sha256_hex(value.get("adapter_config_sha256"))
        or nested_file_sha256(value, "adapter_config.json")
    )
    if not weight or not config:
        raise ValueError(f"{context} has an incomplete adapter fingerprint")
    normalized = {
        "path": str(value.get("path") or ""),
        "tag": str(value.get("tag") or value.get("run_name") or ""),
        "config_sha256": config,
        "weight_file": str(value.get("weight_file") or "adapter_model.safetensors"),
        "weight_sha256": weight,
    }
    expected_weight = sha256_hex(value.get("expected_weight_sha256"))
    if expected_weight:
        normalized["expected_weight_sha256"] = expected_weight
    training_data = value.get("training_data")
    if isinstance(training_data, dict):
        data_sha256 = sha256_hex(training_data.get("sha256"))
        if data_sha256:
            normalized["training_data"] = {"path": str(training_data.get("path") or ""), "sha256": data_sha256}
    return normalized


def summary_adapter_identity(summary: dict[str, Any], context: str) -> dict[str, Any] | None:
    if "adapter" in summary:
        return normalize_adapter_identity(summary["adapter"], context)
    if "adapter_identity" in summary:
        return normalize_adapter_identity(summary["adapter_identity"], context)
    return None


def discover_grid_summary(root: Path) -> tuple[Path | None, dict[str, Any]]:
    paths = discover_artifact_paths(root, "grid-summary.json")
    if not paths:
        return None, {}
    if len(paths) != 1:
        raise ValueError(f"expected one grid-summary.json run manifest, found {len(paths)}")
    return paths[0], json.loads(paths[0].read_text(encoding="utf-8"))


def discover_candidate_adapter_pins(root: Path) -> dict[str, dict[str, Any]]:
    path, document = discover_grid_summary(root)
    if path is None:
        return {}
    adapter_pin = document.get("adapter_pin")
    if not isinstance(adapter_pin, dict):
        raise ValueError(f"{path} is missing the adapter pin")
    tail = normalize_adapter_identity(adapter_pin, f"{path} tail adapter pin")
    if (
        tail["weight_sha256"] != TAIL_ADAPTER_WEIGHT_SHA256
        or tail["config_sha256"] != TAIL_ADAPTER_CONFIG_SHA256
    ):
        raise ValueError(f"{path} tail adapter pin does not match the pinned tail adapter")
    candidate_value = adapter_pin.get("candidate")
    if candidate_value is None:
        return {}
    candidate = normalize_adapter_identity(candidate_value, f"{path} candidate adapter pin")
    if candidate["weight_sha256"] == TAIL_ADAPTER_WEIGHT_SHA256:
        raise ValueError("candidate adapter is identical to the tail adapter")
    return {candidate["weight_sha256"]: candidate}


def grid_reporting_mode(document: dict[str, Any], candidate_pins: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if document.get("status") != "ok":
        raise ValueError(f"grid summary status is {document.get('status')!r}, expected 'ok'")
    if document.get("stopped") is not None or document.get("failure") is not None or document.get("failed_entries"):
        raise ValueError("grid summary is incomplete or failed; withhold confirmatory fresh analysis")
    auxiliary = document.get("auxiliary")
    if isinstance(auxiliary, dict) and not auxiliary.get("ok", True):
        raise ValueError("grid summary auxiliary teacher-forced checks failed")
    if "nominee" not in document or "promotion_endpoint" not in document:
        raise ValueError("grid summary is missing nominee and promotion_endpoint records")
    nominee = document.get("nominee")
    endpoint = document.get("promotion_endpoint")
    no_nominee = nominee is None
    if no_nominee:
        if endpoint != "not_applicable":
            raise ValueError("a no-nominee grid must record promotion_endpoint=not_applicable")
        if candidate_pins:
            raise ValueError("a candidate adapter pin is not allowed in a no-nominee fresh analysis")
    elif not isinstance(nominee, dict):
        raise ValueError("grid summary nominee must be an object or null")
    return {
        "nominee": nominee,
        "promotion_endpoint": endpoint,
        "no_nominee": no_nominee,
        "exposure_union": document.get("exposure_union") if isinstance(document.get("exposure_union"), dict) else {},
    }


def classify_system(
    model: str,
    prompt_variant: str,
    decode: str,
    adapter: dict[str, Any] | None,
    candidate_pins: dict[str, dict[str, Any]],
) -> str:
    if adapter is not None:
        weight = adapter["weight_sha256"]
        config = adapter["config_sha256"]
        if weight == TAIL_ADAPTER_WEIGHT_SHA256 and config == TAIL_ADAPTER_CONFIG_SHA256:
            return "tail"
        expected = candidate_pins.get(weight)
        if expected is not None and config == expected["config_sha256"]:
            return "candidate"
        raise ValueError(
            f"unknown trained adapter fingerprint for {model!r}: "
            f"weight_sha256={weight} config_sha256={config}"
        )
    if model != BASE_MODEL:
        raise ValueError(f"{model!r} is missing an adapter fingerprint")
    if decode == "regex":
        return "constrained-base"
    if prompt_variant == "instructed":
        return "four-shot-base"
    return "plain-base"


def analysis_systems(candidate_present: bool) -> tuple[str, ...]:
    return REPLICATION_SYSTEMS if candidate_present else REQUIRED_REPLICATION_SYSTEMS


def load_fresh_exposure_rows(path: Path) -> list[dict[str, str]]:
    rows = []
    seen = set()
    for index, row in enumerate(read_jsonl(path), 1):
        row_id = row.get("id")
        answer = row.get("answer", row.get("sentence", row.get("target")))
        if not isinstance(row_id, str) or not row_id or not isinstance(answer, str) or not answer:
            raise ValueError(f"{path}:{index} needs a nonempty id and answer for exposure recomputation")
        if row_id in seen:
            raise ValueError(f"{path}:{index} duplicates fresh row id {row_id!r}")
        seen.add(row_id)
        rows.append({"id": row_id, "target": answer})
    if not rows:
        raise ValueError(f"{path} has no fresh rows for exposure recomputation")
    return rows


def exposure_summary(details: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "rows": len(details),
        "exact_match_rows": sum(bool(row["exact_match"]) for row in details),
        "near_duplicate_rows": sum(bool(row["near_duplicate"]) for row in details),
        "near_nonexact_rows": sum(bool(row["near_duplicate"]) and not bool(row["exact_match"]) for row in details),
        "strict_rows": sum(row["wording"] == "new" and not row["near_duplicate"] for row in details),
    }


def exposure_summary_with_ids(details: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        **exposure_summary(details),
        "exact_match_row_ids": [row["id"] for row in details if row["exact_match"]],
        "near_duplicate_row_ids": [row["id"] for row in details if row["near_duplicate"]],
    }


def label_rows_against_texts(rows: list[dict[str, str]], training_texts: set[str]) -> list[dict[str, Any]]:
    variants, index = unique_token_sets(training_texts)
    details = []
    for row in rows:
        wording, near_duplicate = wording_label(row["target"], training_texts, variants, index)
        exact_match = wording == "repeated"
        details.append(
            {
                "id": row["id"],
                "target_sha256": sha256_text(row["target"]),
                "wording": wording,
                "exact_match": exact_match,
                "near_duplicate": near_duplicate,
                "near_nonexact": near_duplicate and not exact_match,
            }
        )
    return details


def load_exposure_stage_texts(stage_files: dict[str, Path]) -> tuple[list[dict[str, Any]], dict[str, set[str]]]:
    unknown = sorted(set(stage_files) - set(EXPOSURE_STAGE_ORDER))
    if unknown:
        raise ValueError(f"unknown exposure stage labels: {unknown}")
    files = []
    texts = {}
    for stage in EXPOSURE_STAGE_ORDER:
        if stage not in stage_files:
            continue
        path = Path(stage_files[stage])
        if not path.is_file():
            raise FileNotFoundError(f"{stage} training exposure file is missing: {path}")
        files.append({"stage": stage, "path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size})
        texts[stage] = training_texts_from_files([path])
    return files, texts


def panel_exposure_report(rows: list[dict[str, str]], stage_texts: dict[str, set[str]]) -> dict[str, Any]:
    stage_labels = {
        stage: label_rows_against_texts(rows, stage_texts[stage]) for stage in EXPOSURE_STAGE_ORDER if stage in stage_texts
    }
    union_rows = []
    for row_index, row in enumerate(rows):
        exact_match = any(stage_labels[stage][row_index]["exact_match"] for stage in stage_labels)
        near_duplicate = any(stage_labels[stage][row_index]["near_duplicate"] for stage in stage_labels)
        union_rows.append(
            {
                "id": row["id"],
                "target_sha256": sha256_text(row["target"]),
                "wording": "repeated" if exact_match else "new",
                "exact_match": exact_match,
                "near_duplicate": near_duplicate,
                "near_nonexact": near_duplicate and not exact_match,
            }
        )
    return {
        "stages": {stage: exposure_summary_with_ids(labels) for stage, labels in stage_labels.items()},
        "union": exposure_summary_with_ids(union_rows),
        "row_labels": union_rows,
    }


def build_exposure_report(
    main_rows: list[dict[str, str]], authorship_rows: list[dict[str, str]], stage_files: dict[str, Path]
) -> dict[str, Any]:
    files, stage_texts = load_exposure_stage_texts(stage_files)
    return {
        "method": EXPOSURE_METHOD,
        "files": files,
        "panels": {
            MAIN_PANEL: panel_exposure_report(main_rows, stage_texts),
            AUTHORSHIP_PANEL: panel_exposure_report(authorship_rows, stage_texts),
        },
    }


def parse_exposure_files(values: list[str] | None) -> dict[str, Path]:
    if not values:
        raise ValueError("fresh exposure recomputation requires --exposure-file parent=PATH, replay=PATH and tail=PATH")
    files = {}
    for value in values:
        label, separator, raw_path = value.partition("=")
        if not separator or not label or not raw_path:
            raise ValueError("--exposure-file values must have the form stage=path")
        if label not in EXPOSURE_STAGE_ORDER:
            raise ValueError(f"unknown exposure stage {label!r}; expected one of {', '.join(EXPOSURE_STAGE_ORDER)}")
        if label in files:
            raise ValueError(f"duplicate exposure stage {label!r}")
        files[label] = Path(raw_path)
    return files


def validate_exposure_files(files: dict[str, Path], candidate_present: bool) -> None:
    missing = [stage for stage in BASE_EXPOSURE_STAGES if stage not in files]
    if missing:
        raise ValueError(f"missing required training exposure stages: {missing}")
    if candidate_present and "stage3" not in files:
        raise ValueError("candidate fresh analysis requires the nominee stage3 exposure file")
    if not candidate_present and "stage3" in files:
        raise ValueError("a stage3 exposure file is invalid for a tail-only fresh analysis")


def verify_base_exposure_pins(files: dict[str, Path], expected_sha256: dict[str, str]) -> dict[str, str]:
    verified = {}
    for stage in BASE_EXPOSURE_STAGES:
        expected = sha256_hex(expected_sha256.get(stage))
        if not expected:
            raise ValueError(f"missing pinned {stage} training exposure SHA-256")
        actual = sha256_file(files[stage])
        if actual != expected:
            raise ValueError(f"{stage} training exposure hash mismatch: expected {expected}, got {actual}")
        verified[stage] = actual
    return verified


def candidate_stage3_data_sha256(candidate_pins: dict[str, dict[str, Any]]) -> str:
    found = set()
    for pin in candidate_pins.values():
        data = pin.get("training_data")
        if isinstance(data, dict):
            sha256 = sha256_hex(data.get("sha256"))
            if sha256:
                found.add(sha256)
    if len(found) > 1:
        raise ValueError("candidate adapter pins disagree about the nominee stage-3 data SHA-256")
    return next(iter(found), "")


def verify_stage3_exposure_pin(files: dict[str, Path], expected_sha256: str) -> str:
    actual = sha256_file(files["stage3"])
    if actual != expected_sha256:
        raise ValueError(f"nominee stage-3 exposure data hash mismatch: expected {expected_sha256}, got {actual}")
    return actual


def apply_exposure_labels(
    runs: dict[tuple[str, int, str], dict[str, Any]], exposure: dict[str, Any]
) -> None:
    for (_system, _seed, panel), run in runs.items():
        report = exposure["panels"].get(panel)
        if report is None:
            continue
        labels = {row["id"]: row for row in report["row_labels"]}
        for item in run["items"]:
            row_id = str(item.get("id") or "")
            if row_id not in labels:
                raise ValueError(f"scored row {row_id!r} is missing from the fresh exposure labels")
            label = labels[row_id]
            scored_wording = str(item.get("wording") or "missing")
            scored_near_duplicate = bool(item.get("near_duplicate", False))
            if scored_wording != str(label["wording"]) or scored_near_duplicate != bool(label["near_duplicate"]):
                raise ValueError(
                    f"scored exposure label disagreement for {row_id!r}: "
                    f"scored wording={scored_wording}, near_duplicate={scored_near_duplicate}; "
                    f"recomputed wording={label['wording']}, near_duplicate={label['near_duplicate']}"
                )
            item["wording"] = label["wording"]
            item["near_duplicate"] = label["near_duplicate"]


def require_complete_scored_rows(
    runs: dict[tuple[str, int, str], dict[str, Any]], panel: str, answers: dict[str, str]
) -> None:
    expected_ids = list(answers)
    for (system, seed, run_panel), run in sorted(runs.items()):
        if run_panel != panel:
            continue
        actual_ids = [str(item.get("id") or "") for item in run["items"]]
        if actual_ids != expected_ids:
            raise ValueError(
                f"{panel} scored run {system} seed {seed} does not contain every sealed row in order; "
                "the fresh analysis is invalid without drops"
            )


def is_smoke_artifact(root: Path, path: Path) -> bool:
    relative = path.relative_to(root)
    return bool(relative.parts) and relative.parts[0] == "smoke"


def discover_artifact_paths(root: Path, filename: str) -> list[Path]:
    return [path for path in sorted(root.rglob(filename)) if not is_smoke_artifact(root, path)]


def discover_scored_runs(
    root: Path, candidate_pins: dict[str, dict[str, Any]]
) -> dict[tuple[str, int, str], dict[str, Any]]:
    found = {}
    for path in discover_artifact_paths(root, "scored-items.jsonl"):
        summary_path = path.with_name("summary.json")
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        prompt_variant = str((summary.get("prompt") or {}).get("variant") or "plain")
        decode = str((summary.get("decode") or {}).get("mode") or "")
        model = str(summary.get("model", ""))
        adapter = summary_adapter_identity(summary, f"{summary_path} adapter identity")
        system = classify_system(model, prompt_variant, decode, adapter, candidate_pins)
        seed = int(summary.get("seed", 0))
        panel = str(summary.get("split") or path.parent.name)
        key = (system, seed, panel)
        if key in found:
            raise ValueError(f"duplicate scored run for {key}: {path} and {found[key]['path']}")
        found[key] = {
            "path": path,
            "summary_path": summary_path,
            "sha256": sha256_file(path),
            "system": system,
            "seed": seed,
            "panel": panel,
            "model": summary.get("model", ""),
            "adapter": adapter,
            "prompt_variant": prompt_variant,
            "decode": decode,
            "rank": str((summary.get("rank") or {}).get("mode") or ""),
            "sampler": dict(summary.get("sampler") or {}),
            "base_model": dict(summary.get("base_model") or {}),
            "items": list(iter_jsonl(path)),
            "input_sha256": str((summary.get("input") or {}).get("sha256") or ""),
            "answers_sha256": str((summary.get("answers") or {}).get("sha256") or ""),
            "expected_draws": int((summary.get("sampler") or {}).get("draws") or 128),
        }
    return found


def validate_declared_system_configuration(run: dict[str, Any], system: str, seed: int, panel: str) -> None:
    expected = {
        "tail": ("plain", "filter", "seqlogprob", True),
        "candidate": ("plain", "filter", "seqlogprob", True),
        "four-shot-base": ("instructed", "filter", "seqlogprob", False),
        "constrained-base": ("instructed", "regex", "freq", False),
    }.get(system)
    if expected is None:
        raise ValueError(f"{panel} {system} seed {seed} is not a declared fresh system")
    prompt_variant, decode, rank, uses_adapter = expected
    if (run["prompt_variant"], run["decode"], run["rank"]) != (prompt_variant, decode, rank):
        raise ValueError(f"{panel} {system} seed {seed} does not match the declared prompt, decode and rank configuration")
    if (run["adapter"] is not None) != uses_adapter:
        raise ValueError(f"{panel} {system} seed {seed} does not match the declared adapter configuration")
    if uses_adapter:
        adapter = run["adapter"]
        if system == "tail" and (
            adapter["weight_sha256"] != TAIL_ADAPTER_WEIGHT_SHA256
            or adapter["config_sha256"] != TAIL_ADAPTER_CONFIG_SHA256
            or adapter.get("path") != TAIL_ADAPTER_PATH
        ):
            raise ValueError(f"{panel} tail seed {seed} does not carry the pinned tail adapter fingerprint")
    elif run["model"] != BASE_MODEL:
        raise ValueError(f"{panel} {system} seed {seed} does not use the pinned base model")
    base_model = run.get("base_model") or {}
    if base_model.get("model") != BASE_MODEL or base_model.get("revision") != BASE_MODEL_REVISION:
        raise ValueError(f"{panel} {system} seed {seed} does not record the pinned base model revision")
    if seed not in SEEDS:
        raise ValueError(f"{panel} {system} seed {seed} is not one of the declared repeat seeds")
    sampler = run.get("sampler") or {}
    extra_body = sampler.get("extra_body") if isinstance(sampler.get("extra_body"), dict) else {}
    template_kwargs = extra_body.get("chat_template_kwargs") if isinstance(extra_body.get("chat_template_kwargs"), dict) else {}
    if (
        int(sampler.get("seed", 0) or 0) != seed
        or int(sampler.get("draws", 0) or 0) != 128
        or float(sampler.get("temperature", 0.0) or 0.0) != 1.0
        or float(sampler.get("top_p", 0.0) or 0.0) != 1.0
        or int(sampler.get("top_k", 0) or 0) != 0
        or template_kwargs.get("enable_thinking") is not False
    ):
        raise ValueError(f"{panel} {system} seed {seed} does not record the declared sampler configuration")


def _input_binding_rows(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path)


def _message_prompt(row: dict[str, Any]) -> str:
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages or not isinstance(messages[0], dict):
        return ""
    return str(messages[0].get("content") or "")


def validate_scored_evidence_binding(
    runs: dict[tuple[str, int, str], dict[str, Any]],
    main_input_rows: list[dict[str, Any]],
    authorship_input_rows: list[dict[str, Any]],
    main_answers: dict[str, str],
    authorship_answers: dict[str, str],
    *,
    strict_sealed_shape: bool = False,
) -> None:
    """Bind every scored row to the sealed input, target hash, sampler and one-request receipt."""
    for (system, seed, panel), run in sorted(runs.items()):
        if panel not in {MAIN_PANEL, AUTHORSHIP_PANEL}:
            continue
        validate_declared_system_configuration(run, system, seed, panel)
        input_rows = main_input_rows if panel == MAIN_PANEL else authorship_input_rows
        answers = main_answers if panel == MAIN_PANEL else authorship_answers
        if len(run["items"]) != len(input_rows):
            raise ValueError(f"{panel} {system} seed {seed} row count does not match the sealed input")
        group_counts: dict[str, int] = {}
        for item, input_row in zip(run["items"], input_rows, strict=True):
            row_id = str(input_row.get("id") or "")
            if str(item.get("id") or "") != row_id:
                raise ValueError(f"{panel} {system} seed {seed} scored row order does not match the sealed input")
            if row_id not in answers:
                raise ValueError(f"{panel} row {row_id!r} is missing from the hidden answers")
            if sha256_hex(item.get("target_sha256")) != sha256_text(answers[row_id]):
                raise ValueError(f"{panel} {system} seed {seed} row {row_id!r} target hash does not match the hidden answer")
            meta = input_row.get("meta") if isinstance(input_row.get("meta"), dict) else {}
            expected_group = str(meta.get("group") or row_id)
            expected_pair = str(meta.get("pair") or "")
            if str(item.get("group") or "") != expected_group or str(item.get("pair") or "") != expected_pair:
                raise ValueError(f"{panel} {system} seed {seed} row {row_id!r} group or pair does not match the sealed input")
            group_counts[expected_group] = group_counts.get(expected_group, 0) + 1
            expected_letters = str(meta.get("letters") or "")
            if expected_letters and str(item.get("letters") or "") != expected_letters:
                raise ValueError(f"{panel} {system} seed {seed} row {row_id!r} letters do not match the sealed input")
            if sha256_hex(item.get("prompt_sha256")) != sha256_text(_message_prompt(input_row)):
                raise ValueError(f"{panel} {system} seed {seed} row {row_id!r} prompt hash does not match the sealed input")
            item_sampler = item.get("sampler") if isinstance(item.get("sampler"), dict) else {}
            item_extra = item_sampler.get("extra_body") if isinstance(item_sampler.get("extra_body"), dict) else {}
            item_kwargs = item_extra.get("chat_template_kwargs") if isinstance(item_extra.get("chat_template_kwargs"), dict) else {}
            if (
                int(item_sampler.get("seed", 0) or 0) != seed
                or int(item_sampler.get("draws", 0) or 0) != 128
                or float(item_sampler.get("temperature", 0.0) or 0.0) != 1.0
                or float(item_sampler.get("top_p", 0.0) or 0.0) != 1.0
                or item_kwargs.get("enable_thinking") is not False
            ):
                raise ValueError(f"{panel} {system} seed {seed} row {row_id!r} item sampler does not match the declaration")
            receipt = item.get("draw_request") if isinstance(item.get("draw_request"), dict) else {}
            finish_reasons = receipt.get("finish_reasons")
            if (
                int(receipt.get("requests", 0) or 0) != 1
                or receipt.get("batched") is not False
                or int(receipt.get("seed", 0) or 0) != seed
                or int(receipt.get("requested_draws", 0) or 0) != 128
                or float(receipt.get("temperature", 0.0) or 0.0) != 1.0
                or float(receipt.get("top_p", 0.0) or 0.0) != 1.0
                or receipt.get("thinking_off") is not True
                or not isinstance(finish_reasons, list)
                or len(finish_reasons) != 128
                or any(not str(reason) for reason in finish_reasons)
            ):
                raise ValueError(f"{panel} {system} seed {seed} row {row_id!r} is not a one-request 128-draw receipt")
        if strict_sealed_shape and panel == MAIN_PANEL:
            clusters = len(group_counts)
            singletons = sum(1 for count in group_counts.values() if count == 1)
            if clusters != 136 or singletons != 100:
                raise ValueError(
                    f"{panel} {system} seed {seed} has {clusters} clusters and {singletons} singletons, expected 136 and 100"
                )


def validate_scored_run_integrity(runs: dict[tuple[str, int, str], dict[str, Any]]) -> None:
    for (system, seed, panel), run in sorted(runs.items()):
        if panel not in {MAIN_PANEL, AUTHORSHIP_PANEL}:
            continue
        expected_draws = int(run.get("expected_draws") or 128)
        if expected_draws != 128:
            raise ValueError(f"{panel} {system} seed {seed} does not use exactly 128 draws")
        for item in run["items"]:
            row_id = str(item.get("id") or "")
            draws = item.get("draws")
            if not isinstance(draws, list) or len(draws) != expected_draws or not all(isinstance(text, str) for text in draws):
                raise ValueError(f"{panel} {system} seed {seed} row {row_id!r} has truncated or malformed draws")
            scores = item.get("scores")
            if not isinstance(scores, dict):
                raise ValueError(f"{panel} {system} seed {seed} row {row_id!r} has no score object")
            for metric in ("exact_words@1", "exact_words@3", "exact_words@5"):
                if type(scores.get(metric)) is not bool:
                    raise ValueError(f"{panel} {system} seed {seed} row {row_id!r} has a malformed {metric} score")


def require_exact_scored_cells(
    runs: dict[tuple[str, int, str], dict[str, Any]], candidate_present: bool
) -> None:
    systems = analysis_systems(candidate_present)
    for panel in (MAIN_PANEL, AUTHORSHIP_PANEL):
        expected = {(system, seed, panel) for system in systems for seed in SEEDS}
        actual = {key for key in runs if key[2] == panel}
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        if missing or extra:
            parts = []
            if missing:
                parts.append(f"missing {missing}")
            if extra:
                parts.append(f"extra {extra}")
            raise ValueError(f"missing {panel} scored runs; scored systems and seeds are not exact: {'; '.join(parts)}")


def mean_rate(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def replication_subset_metrics(seed_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        metric: {
            "rate": mean_rate([seed_results[str(seed)]["metrics"][metric]["rate"] for seed in SEEDS]),
            "by_seed": {str(seed): seed_results[str(seed)]["metrics"][metric] for seed in SEEDS},
        }
        for metric in REPLICATION_METRICS
    }


def replication_comparison_results(
    cells: dict[tuple[str, int], list[dict[str, Any]]], candidate_present: bool
) -> dict[str, Any]:
    comparisons = {}
    trained_systems = ("tail", "candidate") if candidate_present else ("tail",)
    for trained_system in trained_systems:
        for base_system in ("four-shot-base", "constrained-base"):
            for trained_metric in ("first_raw", "first3_raw", "top3_final"):
                label = f"{trained_system}_{trained_metric}_minus_{base_system}_pool_valid"
                comparisons[label] = paired_bootstrap_difference(
                    cells, trained_system, trained_metric, base_system, "pool_valid", SEEDS
                )
    if candidate_present:
        for metric in ("first_raw", "first3_raw", "top3_final", "pool_valid"):
            comparisons[f"candidate_{metric}_minus_tail_{metric}"] = paired_bootstrap_difference(
                cells, "candidate", metric, "tail", metric, SEEDS
            )
    return comparisons


def fresh_fixed_sequence_results(cells: dict[tuple[str, int], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    results = []
    earlier_passed = True
    for index, step in enumerate(FRESH_FIXED_SEQUENCE):
        boot = paired_bootstrap_difference(
            cells,
            "tail",
            str(step["trained_metric"]),
            str(step["base_system"]),
            str(step["base_metric"]),
            SEEDS,
        )
        lower = float(boot.get("low", 0.0)) * 100.0 if boot.get("valid") else float("-inf")
        upper = float(boot.get("high", 0.0)) * 100.0 if boot.get("valid") else float("nan")
        effect = float(boot.get("point_difference", 0.0)) * 100.0 if boot.get("valid") else float("nan")
        lower_positive = bool(boot.get("valid")) and lower > 0.0
        decision_passed = lower_positive and earlier_passed
        results.append(
            {
                "step": step["step"],
                "panel": MAIN_PANEL,
                "subset": "all_rows",
                "contrast": step["contrast"],
                "ordered_seeds": list(SEEDS),
                "effect": effect,
                "endpoints_95": {"low": lower, "high": upper},
                "unit": "percentage points",
                "replicates": int(boot.get("replicates", 10_000)) if boot.get("valid") else 10_000,
                "bootstrap_seed": int(boot.get("seed", 42)) if boot.get("valid") else 42,
                "decision": "pass" if decision_passed else "fail",
                "prior_step_status": "not_applicable" if index == 0 else "passed" if earlier_passed else "failed",
                "lower_bound_positive": lower_positive,
                "bootstrap": boot,
            }
        )
        earlier_passed = earlier_passed and decision_passed
    return results


def analyze_replication(
    runs: dict[tuple[str, int, str], dict[str, Any]], answers: dict[str, str], candidate_present: bool
) -> dict[str, Any]:
    systems = analysis_systems(candidate_present)
    missing = [(system, seed) for system in systems for seed in SEEDS if (system, seed, MAIN_PANEL) not in runs]
    if missing:
        raise ValueError(f"missing fresh-main scored runs for {missing}")
    subset_labels = {
        "all_rows": "all rows, including natural generic replies that overlap training text",
        "singleton_rows": "the 100 singleton turns in the sealed main panel",
        "strict_unseen_wording": "unseen/non-near rows relabeled wording=new with near_duplicate=false",
    }
    subset_systems = {subset: {} for subset in subset_labels}
    cells = {}
    strict_cells = {}
    singleton_cells = {}
    artifacts = []
    for system in systems:
        seed_subsets = {subset: {} for subset in subset_labels}
        for seed in SEEDS:
            run = runs[(system, seed, MAIN_PANEL)]
            result = replication_metrics(run["items"], answers)
            rows = result["rows"]
            cells[(system, seed)] = rows
            strict_cells[(system, seed)] = [row for row in rows if row["strict"]]
            group_counts = {}
            for row in rows:
                group = str(row.get("pair") or row.get("group") or row["id"])
                group_counts[group] = group_counts.get(group, 0) + 1
            singleton_cells[(system, seed)] = [
                row
                for row in rows
                if group_counts[str(row.get("pair") or row.get("group") or row["id"])] == 1
            ]
            for subset in ("all_rows", "strict_unseen_wording"):
                seed_subsets[subset][str(seed)] = result["subsets"][subset]
            singleton_rows = singleton_cells[(system, seed)]
            singleton_metrics = replication_metric_summary(singleton_rows)
            seed_subsets["singleton_rows"][str(seed)] = {
                "label": subset_labels["singleton_rows"],
                "items": len(singleton_rows),
                "metrics": singleton_metrics,
            }
            artifacts.append(
                {
                    "system": system,
                    "seed": seed,
                    "path": str(run["path"]),
                    "sha256": run["sha256"],
                    "model": run["model"],
                    "adapter": run["adapter"],
                    "decode": run["decode"],
                    "prompt_variant": run["prompt_variant"],
                }
            )
        for subset in subset_labels:
            report = {
                "label": subset_labels[subset],
                "items_by_seed": {str(seed): seed_subsets[subset][str(seed)]["items"] for seed in SEEDS},
                "metrics": replication_subset_metrics(seed_subsets[subset]),
            }
            if subset == "strict_unseen_wording":
                report["excluded_items_by_seed"] = {
                    str(seed): seed_subsets[subset][str(seed)]["excluded_items"] for seed in SEEDS
                }
                report["valid"] = any(report["items_by_seed"].values())
                if not report["valid"]:
                    report["invalid_reason"] = "no strict fresh rows remain; exposure invalidates this evidence"
            subset_systems[subset][system] = report
            if subset == "all_rows":
                subset_systems[subset][system].update(report["metrics"])
    comparison_subsets = {
        "all_rows": {
            "label": subset_labels["all_rows"],
            "comparisons": replication_comparison_results(cells, candidate_present),
        },
        "singleton_rows": {
            "label": subset_labels["singleton_rows"],
            "comparisons": replication_comparison_results(singleton_cells, candidate_present),
        },
        "strict_unseen_wording": {
            "label": subset_labels["strict_unseen_wording"],
            "comparisons": replication_comparison_results(strict_cells, candidate_present),
        },
    }
    subsets = {
        subset: {
            "label": subset_labels[subset],
            "systems": subset_systems[subset],
            "comparisons": comparison_subsets[subset]["comparisons"],
        }
        for subset in subset_labels
    }
    return {
        "candidate_present": candidate_present,
        "systems": subsets["all_rows"]["systems"],
        "comparisons": subsets["all_rows"]["comparisons"],
        "fixed_sequence": {
            "method": {
                "turns": EXPECTED_FRESH_MAIN_ROWS,
                "clusters": "100 singletons plus 36 two-turn pairs, resampled jointly across systems and seeds",
                "seed_averaging": "the three seeds are averaged within each turn",
                "percentile": "linear 2.5/97.5 percentiles",
                "oracle128": ORACLE128_DEFINITION,
                "first_raw": FIRST_RAW_DEFINITION,
            },
            "steps": fresh_fixed_sequence_results(cells),
        },
        "comparison_subsets": comparison_subsets,
        "subsets": subsets,
        "artifacts": artifacts,
    }


def authorship_rate_summary(seed_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    output = {}
    for key in AUTHORSHIP_RATE_KEYS:
        output[key] = {
            "rate": mean_rate([seed_results[seed][key]["rate"] for seed in seed_results]),
            "by_seed": {seed: seed_results[seed][key] for seed in seed_results},
        }
    output["letter_violations"] = {
        "invalid_draws": sum(int(seed_results[seed]["letter_violations"]["invalid_draws"]) for seed in seed_results),
        "draws": sum(int(seed_results[seed]["letter_violations"]["draws"]) for seed in seed_results),
    }
    output["letter_violations"]["rate"] = (
        output["letter_violations"]["invalid_draws"] / output["letter_violations"]["draws"]
        if output["letter_violations"]["draws"]
        else 0.0
    )
    output["own_minus_absent_recovery_top3"] = {
        "difference": mean_rate(
            [float(seed_results[seed]["own_minus_absent_recovery_top3"]["difference"]) for seed in seed_results]
        ),
        "by_seed": {seed: seed_results[seed]["own_minus_absent_recovery_top3"] for seed in seed_results},
    }
    swapped_override = {}
    for key in ("rescued_by_override", "displaced_by_override", "both", "neither"):
        swapped_override[key] = sum(int(seed_results[seed]["swapped_versus_override_exact3"][key]) for seed in seed_results)
    swapped_override["sides"] = sum(int(seed_results[seed]["swapped_versus_override_exact3"]["sides"]) for seed in seed_results)
    swapped_override["by_seed"] = {seed: seed_results[seed]["swapped_versus_override_exact3"] for seed in seed_results}
    output["swapped_versus_override_exact3"] = swapped_override
    sequence_hits = sum(int(seed_results[seed]["within_side_sequence"]["hits"]) for seed in seed_results)
    sequence_items = sum(int(seed_results[seed]["within_side_sequence"]["items"]) for seed in seed_results)
    output["within_side_sequence"] = {
        "hits": sequence_hits,
        "items": sequence_items,
        "rate": sequence_hits / sequence_items if sequence_items else 0.0,
        "by_seed": {seed: seed_results[seed]["within_side_sequence"] for seed in seed_results},
        "sequence": ["own top-one target", "swapped top-one counterpart", "override top-one intended target"],
    }
    return output


def authorship_bootstrap_metric_rows(result: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    rows = result["rows"]
    return {
        "own_context_recovery_top1": [row for row in rows if row["condition"] == "own"],
        "swapped_prefers_counterpart": [row for row in rows if row["condition"] == "swapped"],
        "context_change_flips_correctly": [row for row in rows if row["condition"] == "swapped"],
        "override_restores_target_top3": [row for row in rows if row["condition"] == "override"],
    }


def analyze_authorship(
    runs: dict[tuple[str, int, str], dict[str, Any]],
    answers: dict[str, str],
    scoring_specs: dict[str, dict[str, Any]],
    candidate_present: bool,
) -> dict[str, Any]:
    systems = analysis_systems(candidate_present)
    missing = [(system, seed) for system in systems for seed in SEEDS if (system, seed, AUTHORSHIP_PANEL) not in runs]
    if missing:
        raise ValueError(f"missing fresh-authorship scored runs for {missing}")
    per_system = {}
    artifacts = []
    bootstrap_cells: dict[str, dict[tuple[str, int], list[dict[str, Any]]]] = {
        key: {} for key in authorship_bootstrap_metric_rows({"rows": []})
    }
    for system in systems:
        seed_results = {}
        metric_cells = {key: {} for key in bootstrap_cells}
        for seed in SEEDS:
            run = runs[(system, seed, AUTHORSHIP_PANEL)]
            result = authorship_generation_metrics(run["items"], answers, scoring_specs)
            seed_results[str(seed)] = result
            for metric, rows in authorship_bootstrap_metric_rows(result).items():
                ordered = []
                for row in rows:
                    copied = dict(row)
                    copied["id"] = f"{row['pair']}-{row['side']}"
                    copied["group"] = row["pair"]
                    metric_name = {
                        "own_context_recovery_top1": "top1_final",
                        "swapped_prefers_counterpart": "swapped_prefers_counterpart",
                        "context_change_flips_correctly": "flip_correct",
                        "override_restores_target_top3": "override_restored_top3",
                    }[metric]
                    copied[metric] = copied[metric_name]
                    ordered.append(copied)
                metric_cells[metric][(system, seed)] = ordered
            artifacts.append(
                {
                    "system": system,
                    "seed": seed,
                    "path": str(run["path"]),
                    "sha256": run["sha256"],
                    "model": run["model"],
                    "adapter": run["adapter"],
                    "decode": run["decode"],
                    "prompt_variant": run["prompt_variant"],
                }
            )
        per_system[system] = authorship_rate_summary(seed_results)
        for metric in bootstrap_cells:
            bootstrap_cells[metric].update(metric_cells[metric])
    comparisons = {}
    for metric in bootstrap_cells:
        metric_key = metric
        trained_systems = ("tail", "candidate") if candidate_present else ("tail",)
        for trained_system in trained_systems:
            for base_system in ("four-shot-base", "constrained-base"):
                comparisons[f"{trained_system}_{metric}_minus_{base_system}"] = paired_bootstrap_difference(
                    bootstrap_cells[metric], trained_system, metric_key, base_system, metric_key, SEEDS
                )
        if candidate_present:
            comparisons[f"candidate_{metric}_minus_tail_{metric}"] = paired_bootstrap_difference(
                bootstrap_cells[metric], "candidate", metric_key, "tail", metric_key, SEEDS
            )
    return {
        "candidate_present": candidate_present,
        "systems": per_system,
        "comparisons": comparisons,
        "artifacts": artifacts,
    }


def discover_teacher_scores(root: Path, candidate_pins: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    seen = {}
    for path in discover_artifact_paths(root, "teacher-forced-scores.jsonl"):
        summary_path = path.with_name("teacher-forced-summary.json")
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        rows = list(iter_jsonl(path))
        model = str(summary.get("model", ""))
        adapter = summary_adapter_identity(summary, f"{summary_path} adapter identity")
        prompt_variant = str(summary.get("prompt_variant", ""))
        seed = int(summary.get("seed", 0))
        system = classify_system(model, prompt_variant, "filter", adapter, candidate_pins)
        key = (system, seed, prompt_variant)
        if key in seen:
            raise ValueError(f"duplicate teacher-forced role for {key}: {path} and {seen[key]}")
        seen[key] = path
        output.append(
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "system": system,
                "model": summary.get("model", ""),
                "adapter": adapter,
                "prompt_variant": prompt_variant,
                "seed": seed,
                "rows": rows,
                "metrics": teacher_forced_metrics(rows),
            }
        )
    return output


def discover_memory_summaries(root: Path) -> list[dict[str, Any]]:
    output = []
    for path in sorted(root.rglob("memory-privacy-summary.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        document["path"] = str(path)
        document["sha256"] = sha256_file(path)
        document["system"] = str(document.get("system") or path.parent.name)
        output.append(document)
    return output


def auxiliary_completeness(document: dict[str, Any]) -> dict[str, Any]:
    teacher_systems = {str(row.get("system")) for row in document["authorship_teacher_forced"]}
    expected = {"tail", "four-shot-base"}
    if document.get("candidate_present"):
        expected.add("candidate")
    return {
        "expected_teacher_forced_systems": sorted(expected),
        "missing_teacher_forced_systems": sorted(expected - teacher_systems),
        "complete": not (expected - teacher_systems),
    }


def verify_eval_dir_manifest_files(fresh_eval_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    verified = {}
    for section, panel in (("main", MAIN_PANEL), ("authorship", AUTHORSHIP_PANEL)):
        expected = eval_panel_hashes(manifest, panel)
        input_path = fresh_eval_dir / section / "model-input.jsonl"
        answers_path = fresh_eval_dir / section / "hidden-answers.jsonl"
        if sha256_file(input_path) != expected["input_sha256"]:
            raise ValueError(f"{panel} input file hash does not match the eval manifest")
        if sha256_file(answers_path) != expected["answers_sha256"]:
            raise ValueError(f"{panel} hidden-answer file hash does not match the eval manifest")
        rows = len(read_jsonl(input_path))
        answers = len(read_jsonl(answers_path))
        if rows != int(expected["rows"]) or answers != int(expected["rows"]):
            raise ValueError(f"{panel} row count does not match the eval manifest")
        verified[panel] = {"rows": rows, "input_sha256": expected["input_sha256"], "answers_sha256": expected["answers_sha256"]}
    scoring_path = fresh_eval_dir / "authorship" / "scoring-input.jsonl"
    scoring_info = manifest.get("authorship", {}).get("scoring_input", {})
    if scoring_info.get("sha256") and sha256_file(scoring_path) != scoring_info["sha256"]:
        raise ValueError("authorship scoring-input file hash does not match the eval manifest")
    return verified


def verify_analysis_seal_pin(fresh_eval_dir: Path, manifest: dict[str, Any], fresh_seal_sha256: str) -> dict[str, Any]:
    pin = str(fresh_seal_sha256 or "").lower()
    if pin != EXPECTED_FRESH_SEAL_SHA256:
        raise ValueError("--fresh-seal-sha256 does not match the pinned reporting seal")
    seal_path = fresh_eval_dir.parent / "SEAL.json"
    if not seal_path.is_file():
        raise FileNotFoundError(f"fresh analysis requires the sealed input identity file: {seal_path}")
    actual = sha256_file(seal_path)
    if actual != pin:
        raise ValueError("SEAL.json hash does not match the pinned reporting seal")
    manifest_pin = str((manifest.get("seal") or {}).get("sha256") or "").lower()
    if manifest_pin != pin:
        raise ValueError("eval manifest seal hash does not match the pinned reporting seal")
    rows = verify_fresh_eval_content(
        fresh_eval_dir / "main" / "model-input.jsonl",
        fresh_eval_dir / "main" / "hidden-answers.jsonl",
        fresh_eval_dir / "authorship" / "model-input.jsonl",
        fresh_eval_dir / "authorship" / "hidden-answers.jsonl",
        fresh_eval_dir / "authorship" / "scoring-input.jsonl",
        strict_sealed_shape=True,
    )
    return {"sha256": actual, "row_groups": rows}


def require_exact_teacher_outputs(
    teacher_rows: list[dict[str, Any]], candidate_present: bool, expected_rows: int
) -> None:
    expected = {"tail", "four-shot-base"}
    if candidate_present:
        expected.add("candidate")
    actual = {str(row.get("system")) for row in teacher_rows}
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing {missing}")
        if extra:
            parts.append(f"extra {extra}")
        raise ValueError(f"teacher-forced systems are not exact: {'; '.join(parts)}")
    for row in teacher_rows:
        if len(row["rows"]) != expected_rows:
            raise ValueError(
                f"teacher-forced output for {row['system']} has {len(row['rows'])} rows, expected {expected_rows}"
            )


def check_manifest_hashes(
    runs: dict[tuple[str, int, str], dict[str, Any]], manifest: dict[str, Any]
) -> list[str]:
    problems = []
    for key, run in sorted(runs.items()):
        expected = eval_panel_hashes(manifest, run["panel"])
        for field in ("input_sha256", "answers_sha256"):
            if run.get(field) != expected[field]:
                problems.append(f"{key}: {field} does not match the eval manifest")
    return problems


def analyze(
    root: Path,
    fresh_eval_dir: Path,
    output_path: Path,
    exposure_files: dict[str, Path] | None = None,
    candidate_data_sha256: str = "",
    base_exposure_sha256: dict[str, str] | None = None,
    fresh_seal_sha256: str = "",
) -> dict[str, Any]:
    _grid_path, grid_document = discover_grid_summary(root)
    candidate_pins = discover_candidate_adapter_pins(root)
    reporting = grid_reporting_mode(grid_document, candidate_pins)
    runs = discover_scored_runs(root, candidate_pins)
    candidate_present = (not reporting["no_nominee"]) and (
        bool(candidate_pins) or any(system == "candidate" for system, _seed, _panel in runs)
    )
    if reporting["no_nominee"] and any(system == "candidate" for system, _seed, _panel in runs):
        raise ValueError("a candidate scored run is not allowed in a no-nominee fresh analysis")
    if exposure_files is None:
        raise ValueError("fresh analysis requires explicit training exposure files")
    validate_exposure_files(exposure_files, candidate_present)
    verified_base_exposure = verify_base_exposure_pins(
        exposure_files, base_exposure_sha256 or PINNED_ROUND10_TRAINING_STAGE_SHA256
    )
    explicit_stage3_sha256 = sha256_hex(candidate_data_sha256)
    if candidate_data_sha256 and not explicit_stage3_sha256:
        raise ValueError("--candidate-data-sha256 must be 64 lowercase or uppercase hexadecimal characters")
    pin_stage3_sha256 = candidate_stage3_data_sha256(candidate_pins)
    if explicit_stage3_sha256 and pin_stage3_sha256 and explicit_stage3_sha256 != pin_stage3_sha256:
        raise ValueError(
            "nominee stage-3 data SHA-256 differs between the candidate binding and --candidate-data-sha256"
        )
    expected_stage3_sha256 = pin_stage3_sha256 or explicit_stage3_sha256
    if candidate_present and not expected_stage3_sha256:
        raise ValueError("candidate fresh analysis requires the nominee stage-3 data SHA-256")
    require_exact_scored_cells(runs, candidate_present)
    validate_scored_run_integrity(runs)
    manifest = json.loads((fresh_eval_dir / "manifest.json").read_text(encoding="utf-8"))
    eval_file_hashes = verify_eval_dir_manifest_files(fresh_eval_dir, manifest)
    seal_verification = (
        verify_analysis_seal_pin(fresh_eval_dir, manifest, fresh_seal_sha256)
        if reporting["no_nominee"] or fresh_seal_sha256
        else None
    )
    manifest_problems = check_manifest_hashes(runs, manifest)
    main_answer_path = fresh_eval_dir / "main" / "hidden-answers.jsonl"
    authorship_answer_path = fresh_eval_dir / "authorship" / "hidden-answers.jsonl"
    main_answers = load_answer_map(main_answer_path)
    authorship_answers = load_answer_map(authorship_answer_path)
    exposure = build_exposure_report(
        load_fresh_exposure_rows(main_answer_path),
        load_fresh_exposure_rows(authorship_answer_path),
        exposure_files,
    )
    exposure["base_stage_sha256_verified"] = verified_base_exposure
    if candidate_present:
        exposure["candidate_stage3_data_sha256_verified"] = verify_stage3_exposure_pin(
            exposure_files, expected_stage3_sha256
        )
    else:
        exposure["excluded_stages"] = [
            {"stage": "stage3", "reason": "stage 3 is excluded because it is not in the shipped weights"}
        ]
    apply_exposure_labels(runs, exposure)
    require_complete_scored_rows(runs, MAIN_PANEL, main_answers)
    require_complete_scored_rows(runs, AUTHORSHIP_PANEL, authorship_answers)
    validate_scored_evidence_binding(
        runs,
        _input_binding_rows(fresh_eval_dir / "main" / "model-input.jsonl"),
        _input_binding_rows(fresh_eval_dir / "authorship" / "model-input.jsonl"),
        main_answers,
        authorship_answers,
        strict_sealed_shape=seal_verification is not None,
    )
    if manifest_problems:
        raise ValueError("run input or answer hashes do not match the eval manifest")
    scoring_specs = {
        str(row["id"]): row for row in read_jsonl(fresh_eval_dir / "authorship" / "scoring-input.jsonl")
    }
    replication = analyze_replication(runs, main_answers, candidate_present)
    authorship_generation = analyze_authorship(runs, authorship_answers, scoring_specs, candidate_present)
    teacher_scores = discover_teacher_scores(root, candidate_pins)
    require_exact_teacher_outputs(teacher_scores, candidate_present, len(scoring_specs))
    document = {
        "schema": 1,
        "kind": "sealed-fresh-prospective-analysis",
        "artifact_root": {"path": str(root), "note": "local copy of immutable post-seal run artifacts"},
        "fresh_eval_dir": str(fresh_eval_dir),
        "candidate_present": candidate_present,
        "nominee": reporting["nominee"],
        "promotion_endpoint": reporting["promotion_endpoint"],
        "exposure_union": reporting["exposure_union"],
        "eval_file_hashes": eval_file_hashes,
        "seal_verification": seal_verification,
        "manifest_hash_problems": manifest_problems,
        "manifest_hashes_match": not manifest_problems,
        "training_exposure": exposure,
        "replication": replication,
        "authorship_generation": authorship_generation,
        "authorship_teacher_forced": teacher_scores,
        "memory_privacy": discover_memory_summaries(root),
    }
    document["auxiliary_completeness"] = auxiliary_completeness(document)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, document)
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--fresh-eval-dir", type=Path, default=Path("submission/fresh/eval"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--exposure-file",
        action="append",
        required=True,
        metavar="STAGE=PATH",
        help="training exposure JSONL; repeat for parent, replay, tail and, with a candidate, stage3",
    )
    parser.add_argument("--candidate-data-sha256", default="")
    parser.add_argument("--fresh-seal-sha256", required=True)
    args = parser.parse_args()
    exposure_files = parse_exposure_files(args.exposure_file)
    document = analyze(
        args.run_root,
        args.fresh_eval_dir,
        args.output,
        exposure_files=exposure_files,
        candidate_data_sha256=args.candidate_data_sha256,
        fresh_seal_sha256=args.fresh_seal_sha256,
    )
    replication = document["replication"]
    all_rows = replication["subsets"]["all_rows"]["systems"]
    strict_rows = replication["subsets"]["strict_unseen_wording"]["systems"]
    print(
        "fresh replication first_raw all-rows: "
        + ", ".join(f"{system}={100.0 * data['metrics']['first_raw']['rate']:.2f}%" for system, data in all_rows.items())
    )
    print(
        "fresh replication first_raw strict-unseen-wording: "
        + ", ".join(
            f"{system}={100.0 * data['metrics']['first_raw']['rate']:.2f}%" for system, data in strict_rows.items()
        )
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
