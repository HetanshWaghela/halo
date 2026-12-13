"""Receipt validation and frozen-order statistics tests for the round-50 reader analysis."""

import copy

import numpy as np
import pytest

from competition.initials.scripts.analyze_mech_reader import (
    BOOTSTRAP_SEED,
    RECEIPT_SCHEMA,
    ReceiptValidationError,
    analyze_receipt_document,
    bootstrap_medians,
    validate_receipt_document,
)
from competition.initials.scripts.mech_reader import PAIR49_INPUT_SHA256
from competition.initials.tests.test_mech_reader import AUDIT, ROW, run_real_fixture, tiny_reader_model


def synthetic_core_receipt():
    _model, result = run_real_fixture(include_input=False)
    rows = []
    for index in range(126):
        row = copy.deepcopy(result)
        row["id"] = f"row-{index:03d}"
        row["group"] = f"group-{index:03d}"
        row["earlier"] = index < 66
        row["second_revealed"] = index < 42
        rows.append(row)
    inputs = {
        key: {"path": key, "sha256": digest}
        for key, digest in PAIR49_INPUT_SHA256.items()
        if key != "test_no_near_mask"
    }
    return {
        "schema": RECEIPT_SCHEMA,
        "item": "core",
        "status": "complete",
        "inputs": inputs,
        "results": {"tail": copy.deepcopy(rows), "base": copy.deepcopy(rows)},
    }


def test_receipt_validator_accepts_aligned_cohort_and_rejects_stat_tampering():
    document = synthetic_core_receipt()
    validated = validate_receipt_document(document)
    assert len(validated["tail"]) == 126
    tampered = copy.deepcopy(document)
    tampered["results"]["tail"][0]["stats"]["S"] += 1.0
    with pytest.raises(ReceiptValidationError, match="does not match"):
        validate_receipt_document(tampered)
    missing = copy.deepcopy(document)
    del missing["results"]["tail"][0]["conditions"]["jt"]
    with pytest.raises(ReceiptValidationError, match="unregistered or missing condition"):
        validate_receipt_document(missing)
    wrong_hash = copy.deepcopy(document)
    wrong_hash["inputs"]["test_rows"]["sha256"] = "0" * 64
    with pytest.raises(ReceiptValidationError, match="input hash mismatch"):
        validate_receipt_document(wrong_hash)


def test_frozen_order_analysis_counts_splits_and_stops_after_failure():
    document = synthetic_core_receipt()
    no_near = {f"row-{index:03d}" for index in range(105)}
    analysis = analyze_receipt_document(document, no_near, resamples=20)
    assert analysis["schema"] == "mech-r50-analysis-v1"
    assert analysis["rows"] == 126
    assert analysis["bootstrap"]["seed"] == BOOTSTRAP_SEED
    assert analysis["subgroups"] == {
        "earlier": 66,
        "later": 60,
        "without_near_matches": 105,
        "compatible_second_revealed": 42,
        "conflicting_second_revealed": 84,
    }
    assert set(analysis["sensitivity"]) == {"J", "DJ", "immediate", "late_only", "total", "interaction", "base_D"}
    assert analysis["DminusBase"]["median"] == pytest.approx(0.0)
    assert not analysis["DminusBase"]["cleared_in_frozen_sequence"]
    assert "J" in analysis["sensitivity"]


def test_bootstrap_index_shape_and_sorted_group_determinism():
    values = np.linspace(-1.0, 1.0, 126)
    first = bootstrap_medians(values, 20)
    second = bootstrap_medians(values, 20)
    assert first == second


def test_synthetic_fixture_uses_valid_row_audit():
    assert ROW["x"][AUDIT["truepos"]] == 6
    assert ROW["x"][AUDIT["decoy_pos"]] == 6
    model = tiny_reader_model()
    assert len(model.model.language_model.layers) == 35
