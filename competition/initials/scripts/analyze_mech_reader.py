"""Frozen statistics for the same-initial position-exchange receipts."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from competition.initials.evaluation.jsonl import sha256_file, write_json
from competition.initials.scripts.mech_reader import (
    ALL_CONDITIONS,
    CORE_CONDITIONS,
    PAIR49_INPUT_SHA256,
    calculate_position_stats,
)

CORE_STAT_KEYS = ("J", "DJ", "S", "D", "exchange", "immediate", "late_only", "total", "interaction")
INPUT_STAT_KEYS = ("R", "P", "interaction_RP", "DR", "DP", "PLE_conditional", "interaction_read")
METRIC_FIELDS = ("m", "gold", "rival", "logZ", "lp_gold", "lp_rival")
RANK_FIELDS = ("rank_g", "ties_g", "rank_r", "ties_r")
RECEIPT_SCHEMA = "mech-r50-position-v1"
BOOTSTRAP_SEED = 5001
BOOTSTRAP_RESAMPLES = 20000
MIN_POSITIVE = 75
EXPECTED_TEST_ROWS = 126
EXPECTED_PREFLIGHT_ROWS = 16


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
    for field in RANK_FIELDS:
        strict(type(metrics.get(field)) is int and int(metrics[field]) >= 0, f"{name}.{field} must be a nonnegative integer")
    digest = metrics.get("sequence_sha256")
    strict(
        type(digest) is str and len(digest) == 64 and all(character in "0123456789abcdef" for character in digest),
        f"{name}.sequence_sha256 must be 64 lowercase hexadecimal characters",
    )


def validate_result_row(row: dict[str, Any], expected_conditions: tuple[str, ...], include_input: bool) -> dict[str, float]:
    strict(isinstance(row, dict), "result row must be an object")
    for field in ("id", "group", "row_sha256"):
        strict(type(row.get(field)) is str and bool(row[field]), f"result row missing {field}")
    strict(type(row.get("earlier")) is bool, "result row missing Boolean earlier")
    conditions = row.get("conditions")
    strict(isinstance(conditions, dict), "result row conditions must be an object")
    strict(set(conditions) == set(expected_conditions), f"{row.get('id')}: unregistered or missing condition keys")
    for name, metrics in conditions.items():
        validate_condition_metrics(name, metrics)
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


def validate_receipt_document(document: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    strict(isinstance(document, dict), "receipt must be one JSON object")
    strict(document.get("schema") == RECEIPT_SCHEMA, "receipt schema mismatch")
    strict(document.get("status") == "complete", "receipt is not complete")
    expected_conditions, include_input, expected_rows = receipt_expectations(document)
    inputs = document.get("inputs", {})
    for key, digest in PAIR49_INPUT_SHA256.items():
        if key == "test_no_near_mask":
            continue
        strict(inputs.get(key, {}).get("sha256") == digest, f"input hash mismatch for {key}")
    results = document.get("results")
    strict(isinstance(results, dict) and set(results) == {"base", "tail"}, "receipt must contain base and tail results")
    validated: dict[str, list[dict[str, Any]]] = {}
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

    tail = {statistic: field(tail_by_id, statistic) for statistic in CORE_STAT_KEYS}
    base_d = field(base_by_id, "D")
    earlier = np.array([bool(tail_by_id[row_id]["earlier"]) for row_id in ordered_ids])
    no_near = np.array([row_id in no_near_ids for row_id in ordered_ids])
    compatible = np.array([bool(tail_by_id[row_id].get("second_revealed", False)) for row_id in ordered_ids])
    masks = {
        "earlier": earlier,
        "later": ~earlier,
        "no_near": no_near,
        "compatible_second_revealed": compatible,
        "conflicting_second_revealed": ~compatible,
    }
    strict(int(earlier.sum()) == 66 and int(no_near.sum()) == 105 and int(compatible.sum()) == 42, "registered subgroup counts changed")

    output: dict[str, Any] = {
        "schema": "mech-r50-analysis-v1",
        "rows": EXPECTED_TEST_ROWS,
        "order": ["tail S11", "exchange X", "tail reader D", "paired tail-base D"],
        "bootstrap": {"resamples": int(resamples), "seed": BOOTSTRAP_SEED, "unit": "dialogue", "groups_sorted": True},
        "subgroups": {
            "earlier": int(earlier.sum()),
            "later": int((~earlier).sum()),
            "without_near_matches": int(no_near.sum()),
            "compatible_second_revealed": int(compatible.sum()),
            "conflicting_second_revealed": int((~compatible).sum()),
        },
    }

    confirmatory_open = True

    def evaluate(label: str, values: np.ndarray, intended: np.ndarray | None) -> bool:
        nonlocal confirmatory_open
        median = float(np.median(values))
        positive = int((values > 0).sum())
        lower, upper = bootstrap_medians(values, resamples)
        subgroup = subgroup_medians(values, masks)
        entry = {
            "median": median,
            "lower_95": lower,
            "upper_95": upper,
            "strictly_positive": positive,
            "ties_count_against_positive": EXPECTED_TEST_ROWS - positive,
            "sign_probability": sign_probability(EXPECTED_TEST_ROWS, positive),
            "subgroup_medians": subgroup,
        }
        if intended is not None:
            intended_subgroups = subgroup_medians(intended, masks)
            entry["intended_slot_subgroup_medians"] = intended_subgroups
            intended_ok = min(float(intended_subgroups["earlier"]), float(intended_subgroups["later"])) > 0
        else:
            intended_ok = True
        gate_passed = bool(
            positive >= MIN_POSITIVE
            and lower > 0
            and min(float(subgroup["earlier"]), float(subgroup["later"])) > 0
            and intended_ok
        )
        entry["gate_passed"] = gate_passed
        confirmatory_open = confirmatory_open and gate_passed
        entry["cleared_in_frozen_sequence"] = bool(confirmatory_open)
        output[label] = entry
        return gate_passed

    evaluate("S", tail["S"], tail["J"])
    evaluate("exchange", tail["exchange"], None)
    evaluate("D", tail["D"], tail["DJ"])
    evaluate("DminusBase", tail["D"] - base_d, None)
    output["material_reader"] = bool(output["D"]["cleared_in_frozen_sequence"] and output["D"]["median"] >= 1.0)
    output["sensitivity"] = {
        "J": subgroup_medians(tail["J"], masks),
        "DJ": subgroup_medians(tail["DJ"], masks),
        "immediate": subgroup_medians(tail["immediate"], masks),
        "late_only": subgroup_medians(tail["late_only"], masks),
        "total": subgroup_medians(tail["total"], masks),
        "interaction": subgroup_medians(tail["interaction"], masks),
        "base_D": subgroup_medians(base_d, masks),
    }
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
    exploratory_keys = ("R", "P", "interaction_RP", "DR", "DP", "PLE_conditional", "interaction_read")
    if document.get("item") == "input-factorial":
        tail_by_id = {row["id"]: row for row in validated["tail"]}
        ordered_ids = sorted(tail_by_id, key=lambda row_id: tail_by_id[row_id]["group"])
        exploratory = {}
        for key in exploratory_keys:
            values = np.array([tail_by_id[row_id]["stats"][key] for row_id in ordered_ids], dtype=float)
            lower, upper = bootstrap_medians(values, resamples)
            exploratory[key] = {
                "median": float(np.median(values)),
                "lower_95": lower,
                "upper_95": upper,
                "strictly_positive": int((values > 0).sum()),
                "label": "exploratory",
            }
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
    analysis = analyze_receipt_document(load_receipt(args.receipt), load_no_near_mask(args.no_near_mask), args.resamples)
    write_json(args.output, analysis)


if __name__ == "__main__":
    main()
