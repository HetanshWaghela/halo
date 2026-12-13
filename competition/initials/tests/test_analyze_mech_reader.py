"""Receipt validation and frozen-order statistics tests for the round-50 reader analysis."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from competition.initials.evaluation.jsonl import read_jsonl
from competition.initials.scripts.analyze_mech_reader import (
    BOOTSTRAP_SEED,
    CLAIM_CAPTION,
    CONFIRMATORY_ORDER,
    CORE_STAT_KEYS,
    INPUT_STAT_KEYS,
    RECEIPT_SCHEMA,
    ReceiptValidationError,
    analyze_receipt_document,
    bootstrap_medians,
    validate_receipt_document,
    validate_rows_against_pinned_inputs,
)
from competition.initials.scripts.mech_r50_pins import BASE_MODEL, REVISION, TAIL_ADAPTER_SHA256
from competition.initials.scripts.mech_reader import (
    CORE_CONDITIONS,
    PAIR49_INPUT_SHA256,
    calculate_position_stats,
    token_sequence_sha256,
    validate_pair_row,
)
from competition.initials.tests.test_mech_reader import AUDIT, ROW, run_real_fixture, tiny_reader_model

AMENDMENT_CAPTION = (
    "Swapping two cues changed the gold-versus-rival margin. "
    "In separate single-cue tests, replacing the stored key and value at four later reads reduced position sensitivity."
)


def synthetic_core_receipt():
    _model, result = run_real_fixture(include_input=False)
    rows = []
    for index in range(126):
        row = copy.deepcopy(result)
        row["id"] = f"row-{index:03d}"
        row["group"] = f"group-{index:03d}"
        row["earlier"] = index < 66
        row["second_revealed"] = index < 42
        collision = index < 21
        row["sham_position"] = row["decoy_position"] if collision else row["true_position"] + 1
        row["sham_decoy_collision"] = collision
        rows.append(row)
    inputs = {key: {"path": key, "sha256": digest} for key, digest in PAIR49_INPUT_SHA256.items()}
    return {
        "schema": RECEIPT_SCHEMA,
        "item": "core",
        "status": "complete",
        "base_model": BASE_MODEL,
        "revision": REVISION,
        "adapters": {"tail": dict(TAIL_ADAPTER_SHA256)},
        "inputs": inputs,
        "commit": "0" * 40,
        "image_digest": "sha256:" + "0" * 64,
        "runtime": {"run_id": "synthetic-run"},
        "results": {"tail": copy.deepcopy(rows), "base": copy.deepcopy(rows)},
    }


def recompute_core_stats(row):
    row["stats"] = calculate_position_stats(row["conditions"], include_input_factorial=False)
    return row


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
    wrong_mask = copy.deepcopy(document)
    wrong_mask["inputs"]["test_no_near_mask"]["sha256"] = "0" * 64
    with pytest.raises(ReceiptValidationError, match="input hash mismatch"):
        validate_receipt_document(wrong_mask)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("base_model", "base model pin mismatch"),
        ("revision", "base revision pin mismatch"),
        ("adapters", "tail adapter hash pin mismatch"),
    ],
)
def test_receipt_validator_rejects_identity_mutations(field, message):
    document = synthetic_core_receipt()
    if field == "adapters":
        document["adapters"]["tail"]["adapter_model.safetensors"] = "0" * 64
    else:
        document[field] = "mutated"
    with pytest.raises(ReceiptValidationError, match=message):
        validate_receipt_document(document)


def test_receipt_validator_rejects_adapter_config_hash_mutation():
    document = synthetic_core_receipt()
    document["adapters"]["tail"]["adapter_config.json"] = "0" * 64
    with pytest.raises(ReceiptValidationError, match="tail adapter hash pin mismatch"):
        validate_receipt_document(document)


@pytest.mark.parametrize("key", ["repeat", "identity", "p15t", "p15r"])
def test_receipt_validator_rejects_control_closure_mutations(key):
    document = synthetic_core_receipt()
    document["results"]["tail"][0]["controls"][key] = 0.002
    with pytest.raises(ReceiptValidationError, match="exceeds the control tolerance"):
        validate_receipt_document(document)


@pytest.mark.parametrize("key", ["clean-parity", "jt-parity"])
def test_receipt_validator_rejects_parity_mutations(key):
    document = synthetic_core_receipt()
    document["results"]["tail"][0]["controls"][key] = 0.051
    with pytest.raises(ReceiptValidationError, match="exceeds the BF16 parity tolerance"):
        validate_receipt_document(document)


@pytest.mark.parametrize("key", ["clean-shape-diff", "jt-shape-diff"])
def test_receipt_validator_rejects_nonfinite_shape_differences(key):
    document = synthetic_core_receipt()
    document["results"]["tail"][0]["controls"][key] = float("nan")
    with pytest.raises(ReceiptValidationError, match="is not finite"):
        validate_receipt_document(document)


def test_receipt_validator_rejects_missing_control_keys():
    document = synthetic_core_receipt()
    del document["results"]["tail"][0]["controls"]["jt-parity"]
    with pytest.raises(ReceiptValidationError, match="unregistered or missing control keys"):
        validate_receipt_document(document)


def test_frozen_order_analysis_counts_splits_and_stops_after_failure():
    document = synthetic_core_receipt()
    no_near = {f"row-{index:03d}" for index in range(105)}
    analysis = analyze_receipt_document(document, no_near, resamples=20)
    assert analysis["schema"] == "mech-r50-analysis-v1"
    assert analysis["rows"] == 126
    assert analysis["bootstrap"]["seed"] == BOOTSTRAP_SEED
    assert tuple(analysis["order"]) == CONFIRMATORY_ORDER == (
        "tail S11",
        "tail reader D",
        "paired tail-base D",
        "exchange X",
    )
    assert analysis["claim_caption"] == AMENDMENT_CAPTION == CLAIM_CAPTION
    assert "explains" not in json.dumps(analysis).lower()
    assert analysis["subgroups"] == {
        "earlier": 66,
        "later": 60,
        "without_near_matches": 105,
        "compatible_second_revealed": 42,
        "conflicting_second_revealed": 84,
        "sham_no_decoy_collision": 105,
        "sham_decoy_collision": 21,
    }
    assert analysis["DminusBase"]["median"] == pytest.approx(0.0)
    assert not analysis["DminusBase"]["cleared_in_frozen_sequence"]
    assert not analysis["exchange"]["cleared_in_frozen_sequence"]
    for key in CORE_STAT_KEYS:
        assert {"median", "lower_95", "upper_95", "strictly_positive", "subgroup_medians"} <= set(
            analysis["sensitivity"][key]
        )
        assert "base_" + key in analysis["sensitivity"]
    assert "base_X" in analysis["sensitivity"]
    assert set(analysis["normalized_gold_log_probability_shifts"]) == {"tail", "base"}
    assert set(analysis["normalized_gold_log_probability_shifts"]["tail"]) == {
        "jt_minus_clean",
        "jt_minus_sham",
        "jt_minus_jt10",
    }
    assert set(analysis["vocabulary_rank_changes"]["tail"]) == {"gold", "rival"}
    assert set(analysis["preference_reversals_11_vs_10"]["tail"]) >= {"jt", "jr", "kt", "kr", "any_single_cue"}


def set_consistent_margin(row, condition, margin):
    metrics = row["conditions"][condition]
    metrics["gold"] = float(metrics["rival"]) + margin
    metrics["m"] = margin
    metrics["lp_gold"] = float(metrics["gold"]) - float(metrics["logZ"])


def test_frozen_order_reaches_d_difference_before_exchange_failure():
    document = synthetic_core_receipt()
    margins = {
        "tail": {"jt": 4.0, "jr": 1.0, "kt": 1.0, "kr": 0.0, "jt10": 2.0, "jr10": 1.0, "kt10": 0.5, "kr10": 0.0, "tr": -1.0, "rt": 1.0},
        "base": {"jt": 4.0, "jr": 1.0, "kt": 1.0, "kr": 0.0, "jt10": 4.0, "jr10": 1.0, "kt10": 1.0, "kr10": 0.0, "tr": -1.0, "rt": 1.0},
    }
    for adapter in ("tail", "base"):
        for row in document["results"][adapter]:
            for condition, margin in margins[adapter].items():
                set_consistent_margin(row, condition, margin)
            recompute_core_stats(row)
    no_near = {f"row-{index:03d}" for index in range(105)}
    analysis = analyze_receipt_document(document, no_near, resamples=20)
    assert analysis["S"]["cleared_in_frozen_sequence"] is True
    assert analysis["D"]["cleared_in_frozen_sequence"] is True
    assert analysis["DminusBase"]["cleared_in_frozen_sequence"] is True
    assert analysis["exchange"]["cleared_in_frozen_sequence"] is False
    assert analysis["claim_caption_cleared"] is False


def test_mutated_confirmatory_order_is_not_the_registered_order():
    mutated = ("tail S11", "exchange X", "tail reader D", "paired tail-base D")
    assert mutated != CONFIRMATORY_ORDER
    assert tuple(CONFIRMATORY_ORDER) == ("tail S11", "tail reader D", "paired tail-base D", "exchange X")


def test_raw_preference_reversal_counts_are_paired_between_11_and_10():
    document = synthetic_core_receipt()
    row = document["results"]["tail"][0]
    for condition, margin in (("jt", 1.0), ("jt10", -1.0)):
        metrics = row["conditions"][condition]
        metrics["gold"] = float(metrics["rival"]) + margin
        metrics["m"] = margin
        metrics["lp_gold"] = float(metrics["gold"]) - float(metrics["logZ"])
    recompute_core_stats(row)
    no_near = {f"row-{index:03d}" for index in range(105)}
    analysis = analyze_receipt_document(document, no_near, resamples=20)
    counts = analysis["preference_reversals_11_vs_10"]["tail"]["jt"]
    assert counts["positive_to_negative"] == 1
    assert counts["negative_to_positive"] == 0
    assert counts["reversed"] == 1
    assert analysis["preference_reversals_11_vs_10"]["base"]["jt"]["reversed"] == 0


def test_input_factorial_exports_tail_base_and_paired_differences():
    _model, result = run_real_fixture(include_input=True)
    rows = []
    for index in range(126):
        row = copy.deepcopy(result)
        row["id"] = f"row-{index:03d}"
        row["group"] = f"group-{index:03d}"
        row["earlier"] = index < 66
        row["second_revealed"] = index < 42
        collision = index < 21
        row["sham_position"] = row["decoy_position"] if collision else row["true_position"] + 1
        row["sham_decoy_collision"] = collision
        rows.append(row)
    document = synthetic_core_receipt()
    document["item"] = "input-factorial"
    document["results"] = {"tail": copy.deepcopy(rows), "base": copy.deepcopy(rows)}
    no_near = {f"row-{index:03d}" for index in range(105)}
    analysis = analyze_receipt_document(document, no_near, resamples=20)
    exploratory = analysis["input_factorial_exploratory"]
    assert set(exploratory) == {"tail", "base", "tail_minus_base"}
    for adapter in ("tail", "base", "tail_minus_base"):
        assert set(exploratory[adapter]) == set(INPUT_STAT_KEYS)
        assert {"median", "lower_95", "upper_95", "strictly_positive"} <= set(exploratory[adapter]["R"])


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


def pinned_shape_receipt_rows():
    root = Path(__file__).resolve().parents[1] / "data/mech_r50"
    source = read_jsonl(root / "pair49-test-rows.jsonl")[0]
    audit = read_jsonl(root / "pair49-test-audit.jsonl")[0]
    j, decoy, true_token, rival_token, _gold_id, _rival_id = validate_pair_row(source, audit)

    def edited_digest(edits):
        tokens = list(source["x"])
        for position, token in edits:
            tokens[position] = token
        return token_sequence_sha256(tokens)

    expected = {
        "jt": edited_digest(((j, true_token),)),
        "jr": edited_digest(((j, rival_token),)),
        "kt": edited_digest(((decoy, true_token),)),
        "kr": edited_digest(((decoy, rival_token),)),
        "sham": edited_digest(((source["sham"][0], source["sham"][1]),)),
        "tr": edited_digest(((j, true_token), (decoy, rival_token))),
        "rt": edited_digest(((j, rival_token), (decoy, true_token))),
    }
    conditions = {}
    clean_hash = token_sequence_sha256(source["x"])
    for name in CORE_CONDITIONS:
        digest = clean_hash
        if name in expected:
            digest = expected[name]
        elif name[:2] in expected:
            digest = expected[name[:2]]
        conditions[name] = {"sequence_sha256": digest}
    row = {
        "id": source["id"],
        "group": source["group"],
        "earlier": bool(audit["earlier"]),
        "second_revealed": bool(audit.get("second_revealed", False)),
        "true_position": j,
        "decoy_position": decoy,
        "sham_position": source["sham"][0],
        "row_sha256": clean_hash,
        "conditions": conditions,
    }
    return [copy.deepcopy(row) for _ in range(126)]


def test_pinned_input_derivation_rejects_direction_and_branch_hash_mutations():
    rows = pinned_shape_receipt_rows()
    validate_rows_against_pinned_inputs(rows, "test")
    wrong_direction = copy.deepcopy(rows)
    wrong_direction[0]["earlier"] = not wrong_direction[0]["earlier"]
    with pytest.raises(ReceiptValidationError, match="pinned direction mismatch"):
        validate_rows_against_pinned_inputs(wrong_direction, "test")
    wrong_hash = copy.deepcopy(rows)
    wrong_hash[0]["conditions"]["kt"]["sequence_sha256"] = wrong_hash[0]["conditions"]["jt"]["sequence_sha256"]
    with pytest.raises(ReceiptValidationError, match="pinned branch hash mismatch"):
        validate_rows_against_pinned_inputs(wrong_hash, "test")
