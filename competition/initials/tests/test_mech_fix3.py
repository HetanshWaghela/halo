"""Regression tests for the round-50 mechanism review blockers."""

import copy
import json
from contextlib import contextmanager

import pytest
import torch

from competition.initials.evaluation.jsonl import read_jsonl
from competition.initials.scripts import mech_causal, mech_probe
from competition.initials.scripts.analyze_mech_reader import ReceiptValidationError, validate_receipt_document
from competition.initials.scripts.mech_reader import (
    CORE_CONDITIONS,
    calculate_position_stats,
    token_sequence_sha256,
    validate_pair_row,
)
from competition.initials.tests.test_analyze_mech_reader import synthetic_core_receipt
from competition.initials.tests.test_mech_probe import TinyCausalLM, prepared_row
from competition.initials.tests.test_mech_r50_amendment import install_r50_orchestration_mocks
from competition.initials.tests.test_mech_reader import run_real_fixture


def pinned_valid_core_document():
    root = mech_probe.Path(__file__).resolve().parents[1] / "data/mech_r50"
    rows_in = read_jsonl(root / "pair49-test-rows.jsonl")
    audits = read_jsonl(root / "pair49-test-audit.jsonl")
    _model, fixture = run_real_fixture(include_input=False)

    def shaped_row(source, audit):
        row = copy.deepcopy(fixture)
        j, decoy, true_token, rival_token, _gold, _rival = validate_pair_row(source, audit)

        def digest(edits):
            tokens = list(source["x"])
            for position, token in edits:
                tokens[position] = token
            return token_sequence_sha256(tokens)

        edited = {
            "jt": digest(((j, true_token),)),
            "jr": digest(((j, rival_token),)),
            "kt": digest(((decoy, true_token),)),
            "kr": digest(((decoy, rival_token),)),
            "sham": digest(((source["sham"][0], source["sham"][1]),)),
            "tr": digest(((j, true_token), (decoy, rival_token))),
            "rt": digest(((j, rival_token), (decoy, true_token))),
        }
        clean = token_sequence_sha256(source["x"])
        for name in CORE_CONDITIONS:
            if name in edited:
                value = edited[name]
            elif name[:2] in edited:
                value = edited[name[:2]]
            else:
                value = clean
            row["conditions"][name]["sequence_sha256"] = value
        row.update(
            id=str(source["id"]),
            group=str(source["group"]),
            earlier=bool(audit["earlier"]),
            second_revealed=bool(audit.get("second_revealed", False)),
            true_position=j,
            decoy_position=decoy,
            sham_position=int(source["sham"][0]),
            sham_decoy_collision=bool(int(source["sham"][0]) == decoy),
            row_sha256=clean,
        )
        row["stats"] = calculate_position_stats(row["conditions"], include_input_factorial=False)
        return row

    document = synthetic_core_receipt()
    tail = [shaped_row(source, audit) for source, audit in zip(rows_in, audits, strict=True)]
    document["results"] = {"tail": copy.deepcopy(tail), "base": copy.deepcopy(tail)}
    return document


def test_base_rows_are_independently_checked_against_pinned_positions():
    document = pinned_valid_core_document()
    validate_receipt_document(document, validate_pinned_inputs=True)
    mutated = copy.deepcopy(document)
    mutated["results"]["base"][0]["true_position"] += 1
    with pytest.raises(ReceiptValidationError, match="position"):
        validate_receipt_document(mutated, validate_pinned_inputs=True)


def test_base_rows_are_independently_checked_against_pinned_compatibility():
    document = pinned_valid_core_document()
    mutated = copy.deepcopy(document)
    mutated["results"]["base"][0]["second_revealed"] = not mutated["results"]["base"][0]["second_revealed"]
    with pytest.raises(ReceiptValidationError, match="compatibility"):
        validate_receipt_document(mutated, validate_pinned_inputs=True)


def test_base_rows_are_independently_checked_against_pinned_sham_position():
    document = pinned_valid_core_document()
    mutated = copy.deepcopy(document)
    row = mutated["results"]["base"][0]
    assert row["sham_position"] != row["decoy_position"]
    row["sham_position"] += 1
    if row["sham_position"] == row["decoy_position"]:
        row["sham_position"] += 1
    with pytest.raises(ReceiptValidationError, match="sham position"):
        validate_receipt_document(mutated, validate_pinned_inputs=True)


def test_core_completion_after_the_internal_stop_is_not_reported_ok(tmp_path, monkeypatch):
    install_r50_orchestration_mocks(monkeypatch)

    class Clock:
        now = 0.0

        def monotonic(self):
            return self.now

    clock = Clock()
    monkeypatch.setattr(mech_probe.time, "monotonic", clock.monotonic)
    real_fake_core = mech_probe.run_position_core

    def fake_core(model, text, pairs, adapter, **kwargs):
        result = real_fake_core(model, text, pairs, adapter, **kwargs)
        if adapter == "base":
            clock.now = mech_probe.R50_INTERNAL_STOP_SECONDS + 1.0
        return result

    monkeypatch.setattr(mech_probe, "run_position_core", fake_core)
    returncode = mech_probe.execute_probe_r50_job(
        str(tmp_path / "out"),
        "commit",
        "digest",
        tmp_path / "billing",
    )
    assert returncode == 2
    summary = json.loads((tmp_path / "out" / "r50-summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["error"]["type"] == "ProbeDeadlineExceeded"
    assert "final core forward" in summary["error"]["message"]


@pytest.mark.parametrize(
    ("phase", "function_name", "message"),
    [
        ("preflight", "run_preflight", "final preflight forward"),
        ("parity", "run_test_row_readout_parity", "final test-row parity forward"),
    ],
)
def test_preflight_and_parity_completion_after_the_internal_stop_fail_the_invocation(
    tmp_path, monkeypatch, phase, function_name, message
):
    install_r50_orchestration_mocks(monkeypatch)

    class Clock:
        now = 0.0

        def monotonic(self):
            return self.now

    clock = Clock()
    monkeypatch.setattr(mech_probe.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(
        mech_probe,
        "r50_projection_plan",
        lambda _rate, _elapsed: {
            "core_feasible": True,
            "input_feasible": False,
            "historical_feasible": False,
            "reader_split_feasible": False,
        },
    )
    real_fake_phase = getattr(mech_probe, function_name)

    def expired_after_base(*args, **kwargs):
        result = real_fake_phase(*args, **kwargs)
        if args[3] == "base":
            clock.now = mech_probe.R50_INTERNAL_STOP_SECONDS + 1.0
        return result

    monkeypatch.setattr(mech_probe, function_name, expired_after_base)
    returncode = mech_probe.execute_probe_r50_job(
        str(tmp_path / "out"),
        "commit",
        "digest",
        tmp_path / "billing",
    )
    assert returncode == 2
    summary = json.loads((tmp_path / "out" / "r50-summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["error"]["type"] == "ProbeDeadlineExceeded"
    assert message in summary["error"]["message"]


def test_historical_deadline_is_checked_before_each_forward_inside_a_row(monkeypatch):
    rows = []
    for index in range(mech_probe.R50_HISTORICAL_ROWS):
        row = prepared_row(index)
        row["row_index"] = index
        rows.append(row)
    monkeypatch.setattr(mech_probe, "load_prepared_rows", lambda *args: rows)

    @contextmanager
    def null_context(*args, **kwargs):
        del args, kwargs
        yield

    monkeypatch.setattr(mech_probe, "checked_adapter_context", null_context)
    monkeypatch.setattr(mech_causal, "adapter_context", null_context)

    model = TinyCausalLM().eval()
    text = mech_causal.find_text_model(model)
    norm, lm_head = mech_causal.readout_modules(model)
    expired = {"value": False}
    forwards = {"count": 0}
    real_forward = mech_causal.run_single_forward

    def expire_after_first_forward(*args, **kwargs):
        forwards["count"] += 1
        expired["value"] = True
        return real_forward(*args, **kwargs)

    monkeypatch.setattr(mech_causal, "run_single_forward", expire_after_first_forward)
    with pytest.raises(mech_probe.ProbeDeadlineExceeded, match="before a causal forward"):
        mech_probe.run_historical_replication(
            model,
            text,
            0,
            torch.device("cpu"),
            norm,
            lm_head,
            30.0,
            deadline_exceeded=lambda: expired["value"],
        )
    assert forwards["count"] == 1
