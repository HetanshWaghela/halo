"""Frozen statistics for the same-initial position-exchange receipts."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from competition.initials.evaluation.jsonl import read_jsonl, sha256_file, write_json
from competition.initials.scripts.mech_causal import BF16_PARITY_TOLERANCE, CONTROL_TOLERANCE
from competition.initials.scripts.mech_r50_pins import BASE_MODEL, REVISION, TAIL_ADAPTER_SHA256
from competition.initials.scripts.mech_reader import (
    ALL_CONDITIONS,
    CORE_CONDITIONS,
    PAIR49_INPUT_SHA256,
    calculate_position_stats,
    token_sequence_sha256,
    validate_pair_row,
)

CORE_STAT_KEYS = ("J", "DJ", "K", "DK", "S", "D", "exchange", "immediate", "late_only", "total", "interaction")
INPUT_STAT_KEYS = ("R", "P", "interaction_RP", "DR", "DP", "PLE_conditional", "interaction_read")
METRIC_FIELDS = ("m", "gold", "rival", "logZ", "lp_gold", "lp_rival")
RANK_FIELDS = ("rank_g", "ties_g", "rank_r", "ties_r")
RECEIPT_SCHEMA = "mech-r50-position-v1"
BOOTSTRAP_SEED = 5001
BOOTSTRAP_RESAMPLES = 20000
MIN_POSITIVE = 75
EXPECTED_TEST_ROWS = 126
EXPECTED_PREFLIGHT_ROWS = 16
PINNED_VOCABULARY_SIZE = 262144
CONFIRMATORY_ORDER = ("tail S11", "tail reader D", "paired tail-base D", "exchange X")
CLAIM_CAPTION = (
    "Swapping two cues changed the gold-versus-rival margin. "
    "In separate single-cue tests, replacing the stored key and value at four later reads reduced position sensitivity."
)
CLOSURE_CONTROL_KEYS = ("repeat", "identity", "p15t", "p15r")
INPUT_CLOSURE_CONTROL_KEYS = ("jtRP", "jrRP", "ktRP", "krRP")
READOUT_CONTROL_KEYS = ("clean-parity", "clean-shape-diff", "jt-parity", "jt-shape-diff")
NORMALIZED_GOLD_COMPARISONS = {
    "jt_minus_clean": ("jt", "clean"),
    "jt_minus_sham": ("jt", "sham"),
    "jt_minus_jt10": ("jt", "jt10"),
}
PREFERENCE_CUES = ("jt", "jr", "kt", "kr")


class ReceiptValidationError(ValueError):
    """A position-study receipt is incomplete, inconsistent or outside the registered design."""


def strict(condition: bool, message: str) -> None:
    if not condition:
        raise ReceiptValidationError(message)


def finite_float(value: Any, label: str) -> float:
    strict(isinstance(value, int | float) and math.isfinite(float(value)), f"{label} is not finite")
    return float(value)


def sign_probability(count: int, positive: int) -> float:
    return math.fsum(math.comb(count, index) for index in range(positive, count + 1)) * 2 ** (-count)


def validate_condition_metrics(name: str, metrics: dict[str, Any]) -> None:
    strict(isinstance(metrics, dict), f"{name}: condition metrics must be an object")
    for field in METRIC_FIELDS:
        finite_float(metrics.get(field), f"{name}.{field}")
    strict(
        math.isclose(float(metrics["m"]), float(metrics["gold"]) - float(metrics["rival"]), rel_tol=0.0, abs_tol=1e-5),
        f"{name}: margin does not equal gold minus rival",
    )
    strict(
        math.isclose(float(metrics["lp_gold"]), float(metrics["gold"]) - float(metrics["logZ"]), rel_tol=0.0, abs_tol=1e-5)
        and math.isclose(float(metrics["lp_rival"]), float(metrics["rival"]) - float(metrics["logZ"]), rel_tol=0.0, abs_tol=1e-5),
        f"{name}: normalized log probabilities are inconsistent",
    )
    strict(float(metrics["lp_gold"]) <= 2e-6 and float(metrics["lp_rival"]) <= 2e-6, f"{name}: positive log probability")
    for field in RANK_FIELDS:
        strict(type(metrics.get(field)) is int and int(metrics[field]) >= 0, f"{name}.{field} must be a nonnegative integer")
    for rank_field, ties_field in (("rank_g", "ties_g"), ("rank_r", "ties_r")):
        strict(int(metrics[rank_field]) >= 1, f"{name}.{rank_field} must be at least one")
        strict(int(metrics[ties_field]) >= 1, f"{name}.{ties_field} must include the observed token")
        strict(
            int(metrics[rank_field]) + int(metrics[ties_field]) - 1 <= PINNED_VOCABULARY_SIZE,
            f"{name}.{rank_field} plus ties exceeds the pinned vocabulary",
        )
    digest = metrics.get("sequence_sha256")
    strict(
        type(digest) is str and len(digest) == 64 and all(character in "0123456789abcdef" for character in digest),
        f"{name}.sequence_sha256 must be 64 lowercase hexadecimal characters",
    )


def validate_result_controls(row: dict[str, Any], include_input: bool) -> None:
    controls = row.get("controls")
    strict(isinstance(controls, dict), f"{row.get('id')}: controls must be an object")
    closure_keys = tuple(CLOSURE_CONTROL_KEYS) + (tuple(INPUT_CLOSURE_CONTROL_KEYS) if include_input else ())
    expected_keys = set(closure_keys) | set(READOUT_CONTROL_KEYS)
    strict(set(controls) == expected_keys, f"{row.get('id')}: unregistered or missing control keys")
    for key in closure_keys:
        value = finite_float(controls.get(key), f"{row.get('id')}.controls.{key}")
        strict(value <= CONTROL_TOLERANCE, f"{row.get('id')}.controls.{key} exceeds the control tolerance")
    for key in ("clean-parity", "jt-parity"):
        value = finite_float(controls.get(key), f"{row.get('id')}.controls.{key}")
        strict(value <= BF16_PARITY_TOLERANCE, f"{row.get('id')}.controls.{key} exceeds the BF16 parity tolerance")
    for key in ("clean-shape-diff", "jt-shape-diff"):
        finite_float(controls.get(key), f"{row.get('id')}.controls.{key}")


def validate_result_row(row: dict[str, Any], expected_conditions: tuple[str, ...], include_input: bool) -> dict[str, float]:
    strict(isinstance(row, dict), "result row must be an object")
    for field in ("id", "group", "row_sha256"):
        strict(type(row.get(field)) is str and bool(row[field]), f"result row missing {field}")
    strict(type(row.get("earlier")) is bool, "result row missing Boolean earlier")
    for field in ("true_position", "decoy_position", "sham_position"):
        strict(type(row.get(field)) is int, f"result row missing integer {field}")
    strict(type(row.get("sham_decoy_collision")) is bool, "result row missing Boolean sham_decoy_collision")
    strict(
        bool(row["sham_decoy_collision"]) == (int(row["sham_position"]) == int(row["decoy_position"])),
        f"{row.get('id')}: sham-decoy collision flag is inconsistent",
    )
    validate_result_controls(row, include_input)
    conditions = row.get("conditions")
    strict(isinstance(conditions, dict), "result row conditions must be an object")
    strict(set(conditions) == set(expected_conditions), f"{row.get('id')}: unregistered or missing condition keys")
    for name, metrics in conditions.items():
        validate_condition_metrics(name, metrics)
    clean_digest = row["row_sha256"]
    clean_prompt_conditions = {"clean", "repeat", "identity", "p14t", "p14r", "p15t", "p15r"}
    if include_input:
        clean_prompt_conditions.update(
            cue + suffix for cue in ("jt", "jr", "kt", "kr") for suffix in ("R", "R10", "P", "P10", "RP")
        )
    for name in sorted(clean_prompt_conditions & set(conditions)):
        strict(
            conditions[name]["sequence_sha256"] == clean_digest,
            f"{row.get('id')}.{name}: clean-prompt branch hash mismatch",
        )
    for cue in ("jt", "jr", "kt", "kr"):
        branch = {conditions[cue + suffix]["sequence_sha256"] for suffix in ("", "10", "00", "01") if cue + suffix in conditions}
        strict(len(branch) == 1, f"{row.get('id')}.{cue}: edited branch hash mismatch")
    strict(
        len({conditions[cue]["sequence_sha256"] for cue in ("jt", "jr", "kt", "kr")}) == 4,
        f"{row.get('id')}: distinct single-cue prompts share a sequence hash",
    )
    strict(
        conditions["tr"]["sequence_sha256"] != conditions["rt"]["sequence_sha256"],
        f"{row.get('id')}: swapped exchange prompts share a sequence hash",
    )
    recalculated = calculate_position_stats(conditions, include_input_factorial=include_input)
    expected_stats = set(CORE_STAT_KEYS) | (set(INPUT_STAT_KEYS) if include_input else set())
    strict(set(row.get("stats", {})) == expected_stats, f"{row.get('id')}: unregistered or missing statistic keys")
    for key, value in recalculated.items():
        stored = finite_float(row["stats"].get(key), f"{row['id']}.stats.{key}")
        strict(abs(stored - float(value)) <= 1e-9, f"{row['id']}.{key} does not match the native condition margins")
    return {key: float(value) for key, value in recalculated.items()}


def receipt_expectations(document: dict[str, Any]) -> tuple[tuple[str, ...], bool, int]:
    item = document.get("item")
    if item == "preflight":
        return ALL_CONDITIONS, True, EXPECTED_PREFLIGHT_ROWS
    if item == "core":
        return CORE_CONDITIONS, False, EXPECTED_TEST_ROWS
    if item == "input-factorial":
        return ALL_CONDITIONS, True, EXPECTED_TEST_ROWS
    raise ReceiptValidationError(f"unregistered receipt item {item!r}")


def load_pinned_input_rows(item: str, root: Path | None = None) -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    """Load the hash-pinned rows and audits used to derive every receipt field independently."""
    base = root or Path(__file__).resolve().parents[1] / "data/mech_r50"
    prefix = "pair49-preflight" if item == "preflight" else "pair49-test"
    row_path = base / f"{prefix}-rows.jsonl"
    audit_path = base / f"{prefix}-audit.jsonl"
    key_prefix = "preflight" if item == "preflight" else "test"
    strict(sha256_file(row_path) == PAIR49_INPUT_SHA256[key_prefix + "_rows"], "pinned row input file hash mismatch")
    strict(sha256_file(audit_path) == PAIR49_INPUT_SHA256[key_prefix + "_audit"], "pinned audit input file hash mismatch")
    rows = read_jsonl(row_path)
    audits = read_jsonl(audit_path)
    strict(len(rows) == len(audits), "pinned row and audit lengths differ")
    reference = {}
    for row, audit in zip(rows, audits, strict=True):
        strict(str(row["id"]) == str(audit["id"]), "pinned row and audit ids differ")
        validate_pair_row(row, audit)
        reference[str(row["id"])] = (row, audit)
    return reference


def validate_rows_against_pinned_inputs(rows: list[dict[str, Any]], item: str) -> None:
    """Re-derive row identity, direction, positions and every branch hash from the pinned inputs."""
    reference = load_pinned_input_rows(item)
    strict(len(rows) == len(reference), "receipt row count does not match the pinned input rows")
    for receipt_row in rows:
        row_id = str(receipt_row["id"])
        strict(row_id in reference, f"{row_id}: not present in the pinned inputs")
        source, audit = reference[row_id]
        j, decoy, true_token, rival_token, _gold_id, _rival_id = validate_pair_row(source, audit)
        strict(receipt_row["group"] == str(source["group"]), f"{row_id}: pinned group mismatch")
        strict(receipt_row["earlier"] == bool(audit["earlier"]), f"{row_id}: pinned direction mismatch")
        strict(
            bool(receipt_row.get("second_revealed", False)) == bool(audit.get("second_revealed", False)),
            f"{row_id}: pinned compatibility mismatch",
        )
        strict(receipt_row["true_position"] == j and receipt_row["decoy_position"] == decoy, f"{row_id}: pinned position mismatch")
        strict(receipt_row["sham_position"] == int(source["sham"][0]), f"{row_id}: pinned sham position mismatch")
        strict(receipt_row["row_sha256"] == token_sequence_sha256(source["x"]), f"{row_id}: pinned clean hash mismatch")

        def edited_digest(edits: tuple[tuple[int, int], ...], source: dict[str, Any] = source) -> str:
            tokens = list(source["x"])
            for position, token in edits:
                tokens[position] = token
            return token_sequence_sha256(tokens)

        expected_hashes = {
            "jt": edited_digest(((j, true_token),)),
            "jr": edited_digest(((j, rival_token),)),
            "kt": edited_digest(((decoy, true_token),)),
            "kr": edited_digest(((decoy, rival_token),)),
            "sham": edited_digest(((int(source["sham"][0]), int(source["sham"][1])),)),
            "tr": edited_digest(((j, true_token), (decoy, rival_token))),
            "rt": edited_digest(((j, rival_token), (decoy, true_token))),
        }
        conditions = receipt_row["conditions"]
        for name, digest in expected_hashes.items():
            strict(conditions[name]["sequence_sha256"] == digest, f"{row_id}.{name}: pinned branch hash mismatch")
        for cue in ("jt", "jr", "kt", "kr"):
            for suffix in ("10", "00", "01"):
                strict(
                    conditions[cue + suffix]["sequence_sha256"] == expected_hashes[cue],
                    f"{row_id}.{cue}{suffix}: pinned edited branch hash mismatch",
                )


def validate_receipt_document(document: dict[str, Any], validate_pinned_inputs: bool = False) -> dict[str, list[dict[str, Any]]]:
    strict(isinstance(document, dict), "receipt must be one JSON object")
    strict(document.get("schema") == RECEIPT_SCHEMA, "receipt schema mismatch")
    strict(document.get("status") == "complete", "receipt is not complete")
    strict(document.get("base_model") == BASE_MODEL, "base model pin mismatch")
    strict(document.get("revision") == REVISION, "base revision pin mismatch")
    strict(document.get("adapters", {}).get("tail") == TAIL_ADAPTER_SHA256, "tail adapter hash pin mismatch")
    commit = document.get("commit")
    digest = document.get("image_digest")
    strict(
        type(commit) is str and len(commit) == 40 and all(character in "0123456789abcdef" for character in commit),
        "receipt commit is not a full lowercase SHA",
    )
    strict(type(digest) is str and digest.startswith("sha256:") and len(digest) == 71, "receipt image digest is not resolved")
    strict(type(document.get("runtime", {}).get("run_id")) is str and bool(document["runtime"]["run_id"]), "receipt is missing its invocation run id")
    expected_conditions, include_input, expected_rows = receipt_expectations(document)
    inputs = document.get("inputs", {})
    for key, digest in PAIR49_INPUT_SHA256.items():
        strict(inputs.get(key, {}).get("sha256") == digest, f"input hash mismatch for {key}")
    results = document.get("results")
    strict(isinstance(results, dict) and set(results) == {"base", "tail"}, "receipt must contain base and tail results")
    validated: dict[str, list[dict[str, Any]]] = {}
    if validate_pinned_inputs:
        strict(isinstance(results, dict) and "tail" in results, "receipt must contain tail results")
        validate_rows_against_pinned_inputs(results["tail"], str(document.get("item")))
    for adapter in ("base", "tail"):
        rows = results[adapter]
        strict(isinstance(rows, list) and len(rows) == expected_rows, f"{adapter}: wrong result row count")
        strict(len({row.get("id") for row in rows}) == len(rows), f"{adapter}: duplicate row identifiers")
        validated_rows = []
        for row in rows:
            stats = validate_result_row(row, expected_conditions, include_input)
            validated_rows.append({**row, "stats": stats})
        validated[adapter] = validated_rows
    tail_by_id = {row["id"]: row for row in validated["tail"]}
    base_by_id = {row["id"]: row for row in validated["base"]}
    strict(set(tail_by_id) == set(base_by_id), "base and tail row identifiers do not pair")
    for row_id, tail_row in tail_by_id.items():
        base_row = base_by_id[row_id]
        strict(tail_row["group"] == base_row["group"], f"{row_id}: group mismatch between adapters")
        strict(tail_row["row_sha256"] == base_row["row_sha256"], f"{row_id}: clean row hash mismatch between adapters")
        strict(tail_row["earlier"] == base_row["earlier"], f"{row_id}: direction mismatch between adapters")
        strict(
            tail_row["sham_decoy_collision"] == base_row["sham_decoy_collision"],
            f"{row_id}: sham collision mismatch between adapters",
        )
        for condition in expected_conditions:
            strict(
                tail_row["conditions"][condition]["sequence_sha256"]
                == base_row["conditions"][condition]["sequence_sha256"],
                f"{row_id}.{condition}: branch hash mismatch between adapters",
            )
    return validated


def load_no_near_mask(path: str | Path) -> set[str]:
    actual = sha256_file(path)
    strict(actual == PAIR49_INPUT_SHA256["test_no_near_mask"], "no-near sensitivity mask hash mismatch")
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    strict(isinstance(value, list) and len(value) == 105 and all(type(item) is str for item in value), "invalid no-near mask")
    strict(len(set(value)) == 105, "duplicate identifiers in the no-near mask")
    return set(value)


def bootstrap_medians(values: np.ndarray, resamples: int) -> tuple[float, float]:
    strict(values.ndim == 1 and values.size > 0 and np.isfinite(values).all(), "bootstrap input must be finite")
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(values.size, size=(int(resamples), values.size))
    lower, upper = np.quantile(np.median(values[indices], axis=1), [0.025, 0.975])
    return float(lower), float(upper)


def median_by_mask(values: np.ndarray, mask: np.ndarray) -> float | None:
    if not int(mask.sum()):
        return None
    return float(np.median(values[mask]))


def subgroup_medians(values: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, float | None]:
    return {name: median_by_mask(values, mask) for name, mask in masks.items()}


def paired_summary(values: np.ndarray, masks: dict[str, np.ndarray], resamples: int) -> dict[str, Any]:
    strict(values.ndim == 1 and values.size > 0 and np.isfinite(values).all(), "paired summary input must be finite")
    lower, upper = bootstrap_medians(values, resamples)
    return {
        "median": float(np.median(values)),
        "lower_95": lower,
        "upper_95": upper,
        "strictly_positive": int((values > 0).sum()),
        "subgroup_medians": subgroup_medians(values, masks),
    }


def preference_reversal_counts(before: np.ndarray, after: np.ndarray) -> dict[str, int]:
    positive_to_negative = int(((before > 0) & (after < 0)).sum())
    negative_to_positive = int(((before < 0) & (after > 0)).sum())
    return {
        "compared_rows": int(before.size),
        "positive_to_negative": positive_to_negative,
        "negative_to_positive": negative_to_positive,
        "reversed": positive_to_negative + negative_to_positive,
        "ties_in_either": int(((before == 0) | (after == 0)).sum()),
    }


def analyze_validated_rows(
    validated: dict[str, list[dict[str, Any]]],
    no_near_ids: set[str],
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    tail_by_id = {row["id"]: row for row in validated["tail"]}
    base_by_id = {row["id"]: row for row in validated["base"]}
    strict(len(tail_by_id) == EXPECTED_TEST_ROWS and set(tail_by_id) == set(base_by_id), "wrong paired test cohort")
    ordered_ids = sorted(tail_by_id, key=lambda row_id: tail_by_id[row_id]["group"])
    strict(len({tail_by_id[row_id]["group"] for row_id in ordered_ids}) == EXPECTED_TEST_ROWS, "dialogue groups are not unique")
    strict(no_near_ids <= set(ordered_ids), "no-near mask identifiers are outside the receipt cohort")

    def field(adapter_rows: dict[str, Any], statistic: str) -> np.ndarray:
        values = np.array([adapter_rows[row_id]["stats"][statistic] for row_id in ordered_ids], dtype=float)
        strict(values.shape == (EXPECTED_TEST_ROWS,) and np.isfinite(values).all(), f"nonfinite {statistic} vector")
        return values

    def condition_field(adapter_rows: dict[str, Any], condition: str, metric: str) -> np.ndarray:
        values = np.array([adapter_rows[row_id]["conditions"][condition][metric] for row_id in ordered_ids], dtype=float)
        strict(values.shape == (EXPECTED_TEST_ROWS,) and np.isfinite(values).all(), f"nonfinite {condition}.{metric} vector")
        return values

    tail = {statistic: field(tail_by_id, statistic) for statistic in CORE_STAT_KEYS}
    base = {statistic: field(base_by_id, statistic) for statistic in CORE_STAT_KEYS}
    earlier = np.array([bool(tail_by_id[row_id]["earlier"]) for row_id in ordered_ids])
    no_near = np.array([row_id in no_near_ids for row_id in ordered_ids])
    compatible = np.array([bool(tail_by_id[row_id].get("second_revealed", False)) for row_id in ordered_ids])
    sham_collision = np.array([bool(tail_by_id[row_id]["sham_decoy_collision"]) for row_id in ordered_ids])
    masks = {
        "earlier": earlier,
        "later": ~earlier,
        "no_near": no_near,
        "compatible_second_revealed": compatible,
        "conflicting_second_revealed": ~compatible,
        "sham_no_decoy_collision": ~sham_collision,
        "sham_decoy_collision": sham_collision,
    }
    strict(
        int(earlier.sum()) == 66
        and int(no_near.sum()) == 105
        and int(compatible.sum()) == 42
        and int(sham_collision.sum()) == 21,
        "registered subgroup counts changed",
    )

    output: dict[str, Any] = {
        "schema": "mech-r50-analysis-v1",
        "rows": EXPECTED_TEST_ROWS,
        "order": list(CONFIRMATORY_ORDER),
        "bootstrap": {"resamples": int(resamples), "seed": BOOTSTRAP_SEED, "unit": "dialogue", "groups_sorted": True},
        "claim_caption": CLAIM_CAPTION,
        "subgroups": {
            "earlier": int(earlier.sum()),
            "later": int((~earlier).sum()),
            "without_near_matches": int(no_near.sum()),
            "compatible_second_revealed": int(compatible.sum()),
            "conflicting_second_revealed": int((~compatible).sum()),
            "sham_no_decoy_collision": int((~sham_collision).sum()),
            "sham_decoy_collision": int(sham_collision.sum()),
        },
    }

    confirmatory_open = True

    def evaluate(label: str, values: np.ndarray, intended: np.ndarray | None) -> bool:
        nonlocal confirmatory_open
        entry = paired_summary(values, masks, resamples)
        positive = int(entry["strictly_positive"])
        subgroup = entry["subgroup_medians"]
        entry["ties_count_against_positive"] = EXPECTED_TEST_ROWS - positive
        entry["sign_probability"] = sign_probability(EXPECTED_TEST_ROWS, positive)
        if intended is not None:
            intended_subgroups = subgroup_medians(intended, masks)
            entry["intended_slot_subgroup_medians"] = intended_subgroups
            intended_ok = min(float(intended_subgroups["earlier"]), float(intended_subgroups["later"])) > 0
        else:
            intended_ok = True
        gate_passed = bool(
            positive >= MIN_POSITIVE
            and float(entry["lower_95"]) > 0
            and min(float(subgroup["earlier"]), float(subgroup["later"])) > 0
            and intended_ok
        )
        entry["gate_passed"] = gate_passed
        confirmatory_open = confirmatory_open and gate_passed
        entry["cleared_in_frozen_sequence"] = bool(confirmatory_open)
        output[label] = entry
        return gate_passed

    evaluate("S", tail["S"], tail["J"])
    evaluate("D", tail["D"], tail["DJ"])
    evaluate("DminusBase", tail["D"] - base["D"], None)
    evaluate("exchange", tail["exchange"], None)
    output["material_reader"] = bool(output["D"]["cleared_in_frozen_sequence"] and output["D"]["median"] >= 1.0)
    output["claim_caption_cleared"] = bool(
        output["S"]["cleared_in_frozen_sequence"]
        and output["D"]["cleared_in_frozen_sequence"]
        and output["DminusBase"]["cleared_in_frozen_sequence"]
        and output["exchange"]["cleared_in_frozen_sequence"]
    )

    sensitivity: dict[str, Any] = {}
    for statistic in CORE_STAT_KEYS:
        sensitivity[statistic] = paired_summary(tail[statistic], masks, resamples)
        sensitivity["base_" + statistic] = paired_summary(base[statistic], masks, resamples)
    sensitivity["base_X"] = sensitivity["base_exchange"]
    output["sensitivity"] = sensitivity

    gold_shifts: dict[str, Any] = {}
    rank_changes: dict[str, Any] = {}
    reversals: dict[str, Any] = {}
    for adapter_name, adapter_rows in (("tail", tail_by_id), ("base", base_by_id)):
        gold_shifts[adapter_name] = {}
        rank_changes[adapter_name] = {"gold": {}, "rival": {}}
        for label, (left, right) in NORMALIZED_GOLD_COMPARISONS.items():
            lp_difference = condition_field(adapter_rows, left, "lp_gold") - condition_field(adapter_rows, right, "lp_gold")
            gold_shifts[adapter_name][label] = paired_summary(lp_difference, masks, resamples)
            for rank_label, rank_field in (("gold", "rank_g"), ("rival", "rank_r")):
                rank_difference = condition_field(adapter_rows, left, rank_field) - condition_field(adapter_rows, right, rank_field)
                rank_changes[adapter_name][rank_label][label] = paired_summary(rank_difference, masks, resamples)
        cue_reversals = {}
        reversal_any = np.zeros(EXPECTED_TEST_ROWS, dtype=bool)
        reversal_all = np.ones(EXPECTED_TEST_ROWS, dtype=bool)
        for cue in PREFERENCE_CUES:
            before = condition_field(adapter_rows, cue, "m")
            after = condition_field(adapter_rows, cue + "10", "m")
            cue_reversals[cue] = preference_reversal_counts(before, after)
            reversed_here = ((before > 0) & (after < 0)) | ((before < 0) & (after > 0))
            reversal_any |= reversed_here
            reversal_all &= reversed_here
        cue_reversals["any_single_cue"] = {"reversed": int(reversal_any.sum()), "compared_rows": EXPECTED_TEST_ROWS}
        cue_reversals["all_four_single_cues"] = {"reversed": int(reversal_all.sum()), "compared_rows": EXPECTED_TEST_ROWS}
        reversals[adapter_name] = cue_reversals
    output["normalized_gold_log_probability_shifts"] = gold_shifts
    output["vocabulary_rank_changes"] = rank_changes
    output["preference_reversals_11_vs_10"] = reversals
    return output


def analyze_receipt_document(
    document: dict[str, Any],
    no_near_ids: set[str],
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    validated = validate_receipt_document(document)
    analysis = analyze_validated_rows(validated, no_near_ids, resamples=resamples)
    analysis["receipt"] = {
        "item": document.get("item"),
        "commit": document.get("commit"),
        "image_digest": document.get("image_digest"),
    }
    if document.get("item") == "input-factorial":
        ordered_ids = sorted(validated["tail"], key=lambda row: row["group"])
        ordered_ids = [row["id"] for row in ordered_ids]
        exploratory: dict[str, Any] = {}
        vectors: dict[str, dict[str, np.ndarray]] = {}
        masks = {
            name: np.array(mask)
            for name, mask in {
                "all": np.ones(EXPECTED_TEST_ROWS, dtype=bool),
            }.items()
        }
        for adapter in ("tail", "base"):
            by_id = {row["id"]: row for row in validated[adapter]}
            vectors[adapter] = {
                key: np.array([by_id[row_id]["stats"][key] for row_id in ordered_ids], dtype=float)
                for key in INPUT_STAT_KEYS
            }
            exploratory[adapter] = {}
            for key in INPUT_STAT_KEYS:
                entry = paired_summary(vectors[adapter][key], masks, resamples)
                entry["label"] = "exploratory"
                exploratory[adapter][key] = entry
        exploratory["tail_minus_base"] = {}
        for key in INPUT_STAT_KEYS:
            entry = paired_summary(vectors["tail"][key] - vectors["base"][key], masks, resamples)
            entry["label"] = "exploratory"
            exploratory["tail_minus_base"][key] = entry
        analysis["input_factorial_exploratory"] = exploratory
    return analysis


def load_receipt(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    strict(isinstance(value, dict), "receipt file must contain one object")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--no-near-mask",
        default=str(Path(__file__).resolve().parents[1] / "data/mech_r50/testmask49.json"),
    )
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    args = parser.parse_args()
    strict(args.resamples == BOOTSTRAP_RESAMPLES, "confirmatory analysis requires exactly 20000 bootstrap resamples")
    receipt = load_receipt(args.receipt)
    validate_receipt_document(receipt, validate_pinned_inputs=True)
    analysis = analyze_receipt_document(receipt, load_no_near_mask(args.no_near_mask), args.resamples)
    write_json(args.output, analysis)


if __name__ == "__main__":
    main()
