"""CPU regression tests for the round-50 amendment orchestration."""

import json
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

from competition.initials.scripts import mech_probe
from competition.initials.scripts.mech_r50_pins import TAIL_ADAPTER_SHA256
from competition.initials.scripts.mech_reader import PAIR49_INPUT_SHA256, ReaderParityError
from competition.initials.tests.test_mech_reader import AUDIT, ROW, tiny_reader_model


@contextmanager
def null_adapter_context(_model, _adapter, expected_targets=None):
    del expected_targets
    yield


def install_r50_orchestration_mocks(monkeypatch):
    model = tiny_reader_model()
    locked = {
        "preflight": [(ROW, AUDIT)],
        "test": [(ROW, AUDIT)],
        "inputs": {key: {"path": key, "sha256": digest} for key, digest in PAIR49_INPUT_SHA256.items()},
    }
    calls = {"core": [], "input": [], "historical": [], "reader": [], "parity": []}
    monkeypatch.setattr(mech_probe, "load_locked_pairs", lambda: locked)
    monkeypatch.setattr(mech_probe, "verify_adapter_hashes", lambda path, expected: dict(expected))
    monkeypatch.setattr(mech_probe, "load_model_and_tokenizer", lambda *args: (None, model))
    monkeypatch.setattr(mech_probe, "attach_r50_adapter", lambda base: base)
    monkeypatch.setattr(mech_probe, "_anchor_logits", lambda _model, tokens: torch.zeros(1, tokens.shape[1], 96))
    monkeypatch.setattr(mech_probe, "verify_r50_adapter_machine", lambda *args, **kwargs: {"lora_target_modules": 205})
    monkeypatch.setattr(mech_probe, "verify_r50_adapter_tensors", lambda *args, **kwargs: {"compared_factors": 410})
    monkeypatch.setattr(mech_probe, "verify_r50_adapter_anchor", lambda *args, **kwargs: {"passed": True})
    monkeypatch.setattr(mech_probe, "checked_adapter_context", null_adapter_context)

    def fake_preflight(_model, _text, _pairs, adapter, *_args, **_kwargs):
        return {
            "adapter": adapter,
            "rows": [{"id": ROW["id"]}],
            "wall_seconds": 0.001,
            "bf16_seconds": 0.001,
            "fp32_seconds": 0.0,
            "example_forwards": 46,
            "max_control_abs_diff": 0.0,
            "max_full_shape_parity_diff": 0.0,
            "max_sliced_vs_full_diff": 0.0,
            "fp32_readout": {"cases": 8, "max_abs_diff": 0.0, "tolerance": 0.0001, "passed": True},
        }

    def fake_parity(_model, _text, _pairs, adapter, *_args, **_kwargs):
        calls["parity"].append(adapter)
        return {
            "adapter": adapter,
            "rows": [{"id": ROW["id"], "prompts": {"clean": {"passed": True}, "jt": {"passed": True}}}],
            "wall_seconds": 0.001,
            "example_forwards": 2,
            "max_full_shape_parity_diff": 0.0,
            "max_sliced_vs_full_diff": 0.0,
        }

    def fake_core(_model, _text, _pairs, adapter, **_kwargs):
        calls["core"].append(adapter)
        return {"rows": [{"id": ROW["id"], "group": ROW["group"], "row_sha256": "0" * 64, "controls": {}, "stats": {}, "conditions": {}}], "states": [{}], "wall_seconds": 0.001, "example_forwards": 26}

    def fake_input(*args, **kwargs):
        calls["input"].append(args[3])
        return {"rows": [{"id": ROW["id"], "group": ROW["group"], "row_sha256": "0" * 64, "controls": {}, "stats": {}, "conditions": {}}], "wall_seconds": 0.001, "example_forwards": 20}

    def fake_historical(*args, **kwargs):
        del args, kwargs
        calls["historical"].append("ran")
        return {
            adapter: {
                "readout_parity": {"passed": True},
                "localization_valid": True,
                "example_forwards": 12,
            }
            for adapter in ("tail", "base")
        }

    def fake_reader(*args, **kwargs):
        del args, kwargs
        calls["reader"].append("ran")
        return {"rows": [{"id": ROW["id"], "conditions": {}, "stats": {}}], "wall_seconds": 0.001, "example_forwards": 12}

    def fake_make_document(item, rows_by_adapter, _locked, _hashes, runtime, commit, digest):
        return {
            "schema": mech_probe.RECEIPT_SCHEMA,
            "item": item,
            "status": "complete",
            "base_model": mech_probe.BASE_MODEL,
            "revision": mech_probe.REVISION,
            "adapters": {"tail": dict(TAIL_ADAPTER_SHA256)},
            "inputs": locked["inputs"],
            "runtime": runtime,
            "commit": commit,
            "image_digest": digest,
            "results": rows_by_adapter,
        }

    def fake_write_receipt(path, document):
        Path(path).write_text(json.dumps(document), encoding="utf-8")

    monkeypatch.setattr(mech_probe, "run_preflight", fake_preflight)
    monkeypatch.setattr(mech_probe, "run_test_row_readout_parity", fake_parity)
    monkeypatch.setattr(mech_probe, "run_position_core", fake_core)
    monkeypatch.setattr(mech_probe, "run_input_factorial", fake_input)
    monkeypatch.setattr(mech_probe, "run_historical_replication", fake_historical)
    monkeypatch.setattr(mech_probe, "run_reader_split_probe", fake_reader)
    monkeypatch.setattr(mech_probe, "make_position_receipt", fake_make_document)
    monkeypatch.setattr(mech_probe, "write_position_receipt", fake_write_receipt)
    return calls


def test_test_row_parity_failure_stops_before_any_intervention(tmp_path, monkeypatch):
    calls = install_r50_orchestration_mocks(monkeypatch)

    def failing_parity(*args, **kwargs):
        raise ReaderParityError("tail row jt full-shape readout error 0.1 exceeds 0.05")

    monkeypatch.setattr(mech_probe, "run_test_row_readout_parity", failing_parity)
    with pytest.raises(ReaderParityError, match="jt full-shape"):
        mech_probe.probe_r50_documents(tmp_path)
    assert calls["core"] == []
    assert calls["input"] == []
    assert calls["historical"] == []
    assert calls["reader"] == []


def test_r50_entry_returns_nonzero_on_parity_failure(tmp_path, monkeypatch):
    def failing_documents(*args, **kwargs):
        raise ReaderParityError("base row jt full-shape readout error 0.1 exceeds 0.05")

    commits = []
    monkeypatch.setattr(mech_probe, "probe_r50_documents", failing_documents)
    returncode = mech_probe.execute_probe_r50_job(
        str(tmp_path / "out"),
        "commit",
        "digest",
        tmp_path / "billing",
        on_volume_commit=lambda: commits.append("commit"),
    )
    assert returncode == 2
    assert commits == ["commit"]
    summary = json.loads((tmp_path / "out" / "r50-summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["error"]["type"] == "ReaderParityError"
    assert list((tmp_path / "billing").glob("mech-probe-r50-*.json"))


def test_optional_deadline_is_cut_cleanly_with_core_receipt_intact(tmp_path, monkeypatch):
    calls = install_r50_orchestration_mocks(monkeypatch)

    def deadline_input(*args, **kwargs):
        raise mech_probe.ProbeDeadlineExceeded("internal stop reached before an input-factorial row")

    monkeypatch.setattr(mech_probe, "run_input_factorial", deadline_input)
    commits = []
    summary = mech_probe.probe_r50_documents(tmp_path, on_receipt_written=lambda: commits.append("commit"))
    assert summary["status"] == "ok"
    assert (tmp_path / "r50-core.json").is_file()
    assert not (tmp_path / "r50-input-factorial.json").exists()
    assert summary["input_factorial"]["cut_at_internal_stop"] is True
    assert "input-factorial row" in summary["input_factorial"]["reason"]
    assert summary["historical_replication"]["ran"] is False
    assert summary["reader_split"]["ran"] is False
    assert calls["core"] == ["tail", "base"]
    assert calls["historical"] == []
    assert calls["reader"] == []
    assert len(commits) == 5


def test_optional_receipts_cut_order_callback_and_historical_truth(tmp_path, monkeypatch):
    install_r50_orchestration_mocks(monkeypatch)

    def invalid_historical(*args, **kwargs):
        del args, kwargs
        return {
            "tail": {"readout_parity": {"passed": False}, "localization_valid": True, "example_forwards": 12},
            "base": {"readout_parity": {"passed": True}, "localization_valid": True, "example_forwards": 12},
        }

    monkeypatch.setattr(mech_probe, "run_historical_replication", invalid_historical)
    commits = []
    summary = mech_probe.probe_r50_documents(tmp_path, on_receipt_written=lambda: commits.append("commit"))
    assert summary["status"] == "ok"
    assert summary["cut_order_first_to_last"] == ["reader-split", "historical-replication", "input-factorial"]
    assert summary["input_factorial"]["ran"] is True
    assert summary["historical_replication"]["ran"] is True
    assert summary["historical_replication"]["status"] == "failed_controls"
    assert summary["reader_split"]["ran"] is True
    for filename in (
        "r50-preflight.json",
        "r50-test-readout-parity.json",
        "r50-core.json",
        "r50-input-factorial.json",
        "r50-historical-replication.json",
        "r50-reader-split.json",
        "r50-summary.json",
    ):
        assert (tmp_path / filename).is_file()
    historical = json.loads((tmp_path / "r50-historical-replication.json").read_text())
    assert historical["status"] == "failed_controls"
    assert historical["validity"]["tail"]["probe_checks_passed"] is False
    reader = json.loads((tmp_path / "r50-reader-split.json").read_text())
    assert reader["exploratory"] is True
    assert reader["cut_order_first_to_last"] == ["reader-split", "historical-replication", "input-factorial"]
    assert len(commits) == 8
    assert json.loads((tmp_path / "r50-attempt.json").read_text())["run_id"] == summary["run_id"]
    with pytest.raises(RuntimeError, match="nonfresh r50 output directory"):
        mech_probe.probe_r50_documents(tmp_path)


def test_registered_cut_order_mutation_is_caught():
    assert mech_probe.R50_CUT_ORDER == ("reader-split", "historical-replication", "input-factorial")
    assert mech_probe.R50_CUT_ORDER != ("historical-replication", "reader-split", "input-factorial")


def test_test_row_parity_scan_mutation_in_hinted_prompt_is_caught(monkeypatch):
    model = tiny_reader_model()
    text = model.model.language_model

    def mutated_measurement(*args, **kwargs):
        del args, kwargs
        return {
            "id": ROW["id"],
            "prompts": {
                "clean": {"passed": True, "full_vs_native_max_abs": 0.0, "sliced_vs_full_max_abs": 0.0, "tolerance": 0.05},
                "jt": {"passed": False, "full_vs_native_max_abs": 0.1, "sliced_vs_full_max_abs": 0.0, "tolerance": 0.05},
            },
        }

    monkeypatch.setattr(mech_probe, "measure_pair_readout_parity", mutated_measurement)
    with pytest.raises(ReaderParityError, match="jt full-shape readout error"):
        mech_probe.run_test_row_readout_parity(model, text, [(ROW, AUDIT)], "tail", None, None, 30.0)


def test_reader_split_is_cut_before_a_deadline_cut_historical_item(tmp_path, monkeypatch):
    calls = install_r50_orchestration_mocks(monkeypatch)

    def deadline_historical(*args, **kwargs):
        raise mech_probe.ProbeDeadlineExceeded("internal stop reached during historical replication")

    monkeypatch.setattr(mech_probe, "run_historical_replication", deadline_historical)
    summary = mech_probe.probe_r50_documents(tmp_path)
    assert summary["status"] == "ok"
    assert summary["input_factorial"]["ran"] is True
    assert summary["historical_replication"]["cut_at_internal_stop"] is True
    assert summary["reader_split"]["ran"] is False
    assert calls["input"] == ["tail", "base"]
    assert calls["reader"] == []
    assert (tmp_path / "r50-core.json").is_file()
    assert (tmp_path / "r50-input-factorial.json").is_file()
    assert not (tmp_path / "r50-historical-replication.json").exists()
    assert not (tmp_path / "r50-reader-split.json").exists()
