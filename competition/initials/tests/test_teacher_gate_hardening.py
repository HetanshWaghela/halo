"""Adversarial CPU checks for the hardened Friday teacher gate."""

import copy
import inspect
import json
import time
import types
from pathlib import Path

import pytest

import competition.initials.evaluation.beam_search as beam_search
import competition.initials.evaluation.letter_fsa as letter_fsa
import competition.initials.scripts.modal_teacher_gate as teacher_gate
from competition.initials.common.letters import letters_for
from competition.initials.evaluation.jsonl import read_jsonl, sha256_file, sha256_text, write_json, write_jsonl
from competition.initials.teacher.core import TEACHER_MODEL_ID, TEACHER_REVISION, CostCap, normalize_panel_rows
from competition.initials.teacher.gate import (
    GATE300U_SHA256,
    GATE600U_SHA256,
    GateVerdictRefused,
    checked_teacher_gate_verdict,
    pool_target_membership,
    prediction_hit_map,
    style_sample_indices,
    validate_student_exact_artifact,
    validate_student_pool_artifact,
    validate_teacher_identity,
    validate_unseen_gate_rows,
)
from competition.initials.teacher.hosted_style import generate_hosted_style_sample

FIXTURES = Path(__file__).with_name("fixtures")
HUMAN_SOURCES = {"blendedskilltalk", "personachat"}


def gate300_rows():
    return normalize_panel_rows(read_jsonl(FIXTURES / "gate300u-real-ids.jsonl"), "gate300u rows")


def valid_style_review(rows, sample_hash, bad_count=0):
    sample_ids = [str(rows[index]["id"]) for index in style_sample_indices(len(rows), 50)]
    return {
        "schema": 1,
        "sample_sha256": sample_hash,
        "bad_count": bad_count,
        "bad_row_ids": sample_ids[:bad_count],
        "reviewer": "test reviewer",
        "notes": "hardening test",
    }


def valid_verdict():
    sample_hash = "f" * 64
    return {
        "schema": 2,
        "status": "complete",
        "pass": True,
        "run_name": "gate-run",
        "model": {"id": TEACHER_MODEL_ID, "revision": TEACHER_REVISION},
        "input": {
            "gate_rows": {"sha256": GATE300U_SHA256},
            "fallback_rows": {"sha256": GATE600U_SHA256},
            "student_exact": {"sha256": "b" * 64},
            "student_pools": {"sha256": "c" * 64},
        },
        "artifacts": {
            "blind_predictions": {"sha256": "a" * 64},
            "style_sample": {"sha256": sample_hash},
        },
        "decision": {
            "pass": True,
            "mode": "blind_generation",
            "measurement_kind": "blind_generation",
            "net_hits": 40,
            "mcnemar_p": 0.001,
            "by_domain": {"everyday": {"net_hits": 10}, "service": {"net_hits": 10}},
            "human_written_everyday": {"rows": 40, "net_hits": 5},
            "non_soda": {"rows": 190, "net_hits": 15},
            "teacher_hits_absent_from_student_pool": 20,
            "style": {"bad_count": 0, "sample_sha256": sample_hash},
            "checks": {
                "net_hits_at_least_plus_30": True,
                "mcnemar_p_below_0_05": True,
                "everyday_net_at_least_plus_8": True,
                "service_net_at_least_plus_8": True,
                "human_written_everyday_net_not_negative": True,
                "non_soda_net_at_least_plus_10": True,
                "teacher_hits_absent_from_student_pool_at_least_15": True,
                "style_bad_rows_at_most_5": True,
            },
        },
        "generation": {
            "fallback_triggered": False,
            "blind_exact": {"complete": True, "rows_completed": 300, "rows_total": 300},
            "style": {
                "prompt_repair": False,
                "rows": 50,
                "sample_sha256": sample_hash,
                "route": "hf-inference-providers",
                "provider": "deepinfra",
            },
        },
    }


def test_frozen_gate_rejects_id_source_and_letter_mutations():
    rows = gate300_rows()
    validate_unseen_gate_rows(rows, 300)

    mutated = copy.deepcopy(rows)
    mutated[0]["id"] = "not-a-frozen-gate-row"
    with pytest.raises(ValueError, match="frozen id"):
        validate_unseen_gate_rows(mutated, 300)

    mutated = copy.deepcopy(rows)
    for row in mutated:
        if str((row.get("meta") or {}).get("source", "")) in HUMAN_SOURCES:
            row["meta"]["source"] = "soda"
    with pytest.raises(ValueError, match="source composition"):
        validate_unseen_gate_rows(mutated, 300)

    mutated = copy.deepcopy(rows)
    mutated[0]["letters"] = mutated[0]["letters"] + " x"
    mutated[0]["meta"]["letters"] = mutated[0]["letters"]
    with pytest.raises(ValueError, match="letters"):
        validate_unseen_gate_rows(mutated, 300)


def test_pool_membership_requires_raw_draws_and_rejects_summary_disagreement():
    row = gate300_rows()[0]
    base = {
        "id": row["id"],
        "draws": ["not the target"] * 128,
        "pool": {"samples": 128, "target_in_pool": False},
    }
    assert pool_target_membership([row], [base])[row["id"]] is False

    without_draws = {"id": row["id"], "pool": {"samples": 128, "target_in_pool": False}}
    with pytest.raises(ValueError, match="raw draws"):
        pool_target_membership([row], [without_draws])

    disagreement = {**base, "pool": {"samples": 128, "target_in_pool": True}}
    with pytest.raises(ValueError, match="disagrees"):
        pool_target_membership([row], [disagreement])

    inverse = {
        "id": row["id"],
        "draws": [row["target"]] + ["not the target"] * 127,
        "pool": {"samples": 128, "target_in_pool": False},
    }
    with pytest.raises(ValueError, match="disagrees"):
        pool_target_membership([row], [inverse])


def test_prediction_hit_map_rejects_letter_invalid_ranked_text():
    row = gate300_rows()[0]
    artifact = {"id": row["id"], "ranked": [{"text": "not a valid completion"}]}
    with pytest.raises(ValueError, match="does not satisfy"):
        prediction_hit_map([row], [artifact], "artifact")


def student_exact(row):
    return {
        "id": row["id"],
        "system": "initials-v3-checkpoint-13252",
        "prompt_sha256": sha256_text(row["prompt"]),
        "target_sha256": sha256_text(row["target"]),
        "draws": [],
        "ranked": [{"text": row["target"]}],
        "candidates": [{"text": row["target"], "count": 1, "seqlogprob": -0.1}],
        "pool": {"samples": 0, "letter_valid_samples": 0, "letter_mismatch_samples": 0},
        "scores": {"exact_words@1": True},
        "sampler": {"draws": 0, "exact_constraint": True, "seed": 42},
        "beam": {"beam_width": 32},
        "decode": {"mode": "beam", "letter_mismatches": 0},
        "rank": {"mode": "seqlogprob"},
    }


def student_pool(row):
    value = student_exact(row)
    value.update(
        {
            "draws": [row["target"]] * 128,
            "pool": {"samples": 128, "target_in_pool": True},
            "sampler": {"draws": 128, "seed": 42, "temperature": 1.0, "top_p": 1.0},
            "beam": {},
            "decode": {"mode": "filter", "letter_mismatches": 0},
        }
    )
    return value


def test_student_artifact_metadata_is_pinned():
    row = gate300_rows()[0]
    validate_student_exact_artifact([row], [student_exact(row)])
    validate_student_pool_artifact([row], [student_pool(row)])

    wrong_system = student_exact(row)
    wrong_system["system"] = "older-checkpoint"
    with pytest.raises(ValueError, match="system"):
        validate_student_exact_artifact([row], [wrong_system])

    wrong_prompt = student_pool(row)
    wrong_prompt["prompt_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="prompt hash"):
        validate_student_pool_artifact([row], [wrong_prompt])

    wrong_draws = student_pool(row)
    wrong_draws["sampler"]["draws"] = 64
    with pytest.raises(ValueError, match="128 draws"):
        validate_student_pool_artifact([row], [wrong_draws])


def test_student_exact_artifact_rejects_failed_empty_or_sample_counted_rows():
    row = gate300_rows()[0]

    failed = student_exact(row)
    failed["failed"] = True
    with pytest.raises(ValueError, match="row failed"):
        validate_student_exact_artifact([row], [failed])

    empty = student_exact(row)
    empty["candidates"] = []
    with pytest.raises(ValueError, match="non-empty candidate list"):
        validate_student_exact_artifact([row], [empty])

    for key in ("samples", "letter_valid_samples", "letter_mismatch_samples"):
        counted = student_exact(row)
        counted["pool"][key] = 1
        with pytest.raises(ValueError, match="sample counts"):
            validate_student_exact_artifact([row], [counted])


def test_teacher_identity_is_pinned():
    validate_teacher_identity(TEACHER_MODEL_ID, TEACHER_REVISION)
    with pytest.raises(ValueError, match="pinned"):
        validate_teacher_identity("google/gemma-4-31B-it", TEACHER_REVISION)
    with pytest.raises(ValueError, match="pinned"):
        validate_teacher_identity(TEACHER_MODEL_ID, "")


def test_strict_verdict_rejects_false_checks_and_inconsistent_fallback_evidence():
    verdict = valid_verdict()
    checked_teacher_gate_verdict(verdict, TEACHER_MODEL_ID, TEACHER_REVISION)

    forged = valid_verdict()
    forged["decision"]["checks"]["style_bad_rows_at_most_5"] = False
    with pytest.raises(GateVerdictRefused, match="checks"):
        checked_teacher_gate_verdict(forged, TEACHER_MODEL_ID, TEACHER_REVISION)

    local_style = valid_verdict()
    local_style["generation"]["style"]["route"] = "h100-local"
    with pytest.raises(GateVerdictRefused, match="hosted provider"):
        checked_teacher_gate_verdict(local_style, TEACHER_MODEL_ID, TEACHER_REVISION)

    bad_counts = valid_verdict()
    bad_counts["decision"]["net_hits"] = 10
    with pytest.raises(GateVerdictRefused, match="stored counts"):
        checked_teacher_gate_verdict(bad_counts, TEACHER_MODEL_ID, TEACHER_REVISION)

    inconsistent = valid_verdict()
    inconsistent["decision"]["net_hits"] = 80
    inconsistent["decision"]["mode"] = "likelihood_rerank"
    inconsistent["decision"]["measurement_kind"] = "scoring_test"
    inconsistent["decision"]["checks"] = {
        "scoring_test_net_hits_at_least_plus_72": True,
        "style_bad_rows_at_most_5": True,
    }
    inconsistent["artifacts"]["fallback_rerank_predictions"] = inconsistent["artifacts"].pop("blind_predictions")
    inconsistent["generation"]["likelihood_rerank"] = {"complete": True, "rows_completed": 600, "rows_total": 600}
    with pytest.raises(GateVerdictRefused, match="measurement mode"):
        checked_teacher_gate_verdict(inconsistent, TEACHER_MODEL_ID, TEACHER_REVISION)


class HostedStubClient:
    def chat_completion(self, **kwargs):
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(message=types.SimpleNamespace(content="Hosted reply."), finish_reason="stop")
            ],
            usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12),
        )


def make_finalizable_run(tmp_path):
    rows = gate300_rows()
    output_dir = tmp_path / "run"
    input_dir = output_dir / "inputs"
    input_dir.mkdir(parents=True)

    fixture = FIXTURES / "gate300u-real-ids.jsonl"
    gate_copy = input_dir / "gate300u.jsonl"
    gate_copy.write_bytes(fixture.read_bytes())
    student_exact_path = input_dir / "student-exact.jsonl"
    write_jsonl(student_exact_path, [student_exact(row) for row in rows])
    student_pool_path = input_dir / "student-pools.jsonl"
    write_jsonl(student_pool_path, [student_pool(row) for row in rows])

    blind_path = output_dir / "teacher-blind-top3-predictions.jsonl"
    write_jsonl(
        blind_path,
        [
            {
                "id": row["id"],
                "letters": row["letters"],
                "draws": [],
                "ranked": [{"text": row["target"]}],
                "candidates": [],
            }
            for row in rows
        ],
    )
    verdict = {
        "schema": 2,
        "run_name": "run",
        "status": "style_review_required",
        "pass": False,
        "input": {
            "gate_rows": {"copied_to": "gate300u.jsonl", "sha256": sha256_file(gate_copy)},
            "student_exact": {"copied_to": "student-exact.jsonl", "sha256": sha256_file(student_exact_path)},
            "student_pools": {"copied_to": "student-pools.jsonl", "sha256": sha256_file(student_pool_path)},
        },
        "generation": {
            "fallback_triggered": False,
            "blind_exact": {"complete": True, "rows_completed": 300, "rows_total": 300},
            "style": {
                "rows": 0,
                "prompt_repair": False,
                "route": "pending_hf_inference_providers",
                "provider": "deepinfra",
            },
        },
        "artifacts": {
            "blind_predictions": {"path": blind_path.name, "sha256": sha256_file(blind_path)},
        },
    }
    write_json(output_dir / "verdict.json", verdict)
    hosted_path = tmp_path / "hosted-style.jsonl"
    hosted_template = tmp_path / "hosted-review-template.json"
    generate_hosted_style_sample(rows, HostedStubClient(), hosted_path, hosted_template)
    active_hash = sha256_file(hosted_path)
    review = valid_style_review(rows, active_hash)
    style_payload = {
        "text": hosted_path.read_text(encoding="utf-8"),
        "path": str(hosted_path),
        "transport": "argument",
    }
    return teacher_gate, output_dir, review, blind_path, style_payload


def test_finalization_accepts_only_a_complete_bound_run(tmp_path, monkeypatch):
    teacher_gate, output_dir, review, _, style_payload = make_finalizable_run(tmp_path / "teacher-gate")
    monkeypatch.setattr(teacher_gate, "volume", types.SimpleNamespace(commit=lambda: None))
    verdict = teacher_gate._score_existing_run(output_dir, review, style_payload)
    assert verdict["status"] == "complete"
    assert verdict["pass"] is False


def test_finalization_rejects_changed_artifacts_and_incomplete_generation(tmp_path, monkeypatch):
    teacher_gate, output_dir, review, blind_path, style_payload = make_finalizable_run(tmp_path)
    monkeypatch.setattr(teacher_gate, "volume", types.SimpleNamespace(commit=lambda: None))
    blind_path.write_text(blind_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        teacher_gate._score_existing_run(output_dir, review, style_payload)

    teacher_gate, output_dir, review, _, style_payload = make_finalizable_run(tmp_path / "second")
    verdict_path = output_dir / "verdict.json"
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    verdict["generation"]["blind_exact"]["rows_completed"] = 25
    verdict["generation"]["blind_exact"]["complete"] = False
    write_json(verdict_path, verdict)
    with pytest.raises(ValueError, match="incomplete"):
        teacher_gate._score_existing_run(output_dir, review, style_payload)


def test_hosted_repair_reopens_only_a_style_failure_and_binds_the_repaired_sample(tmp_path, monkeypatch):
    teacher_gate, output_dir, review, _, style_payload = make_finalizable_run(tmp_path / "teacher-gate")
    monkeypatch.setattr(teacher_gate, "volume", types.SimpleNamespace(commit=lambda: None))
    verdict = teacher_gate._score_existing_run(output_dir, review, style_payload)
    verdict["decision"]["checks"] = {
        key: True for key in verdict["decision"]["checks"] if key != "style_bad_rows_at_most_5"
    }
    verdict["decision"]["checks"]["style_bad_rows_at_most_5"] = False
    verdict["pass"] = False
    write_json(output_dir / "verdict.json", verdict)

    monkeypatch.setattr(teacher_gate, "VOLUME_ROOT", tmp_path)
    reopened = teacher_gate.repair_teacher_style._raw_f_("run")
    assert reopened["status"] == "style_review_required"
    assert reopened["primary_style_decision"]["checks"]["style_bad_rows_at_most_5"] is False

    rows = gate300_rows()
    repair_path = tmp_path / "hosted-style-repair.jsonl"
    repair_template = tmp_path / "hosted-repair-template.json"
    generate_hosted_style_sample(rows, HostedStubClient(), repair_path, repair_template, prompt_repair=True)
    repair_hash = sha256_file(repair_path)
    repair_review = valid_style_review(rows, repair_hash)
    repair_payload = {
        "text": repair_path.read_text(encoding="utf-8"),
        "path": str(repair_path),
        "transport": "argument",
    }
    final = teacher_gate._score_existing_run(output_dir, repair_review, repair_payload, style_prompt_repair=True)
    assert final["status"] == "complete"
    assert final["generation"]["style_repair_attempted"] is True
    assert final["generation"]["style"]["prompt_repair"] is True
    assert final["generation"]["style"]["route"] == "hf-inference-providers"
    assert final["artifacts"]["repaired_style_sample"]["sha256"] == repair_hash


def test_teacher_gate_has_a_small_nonfinalizable_smoke_mode():
    remote_parameters = inspect.signature(teacher_gate.teacher_gate._raw_f_).parameters
    entrypoint_parameters = inspect.signature(teacher_gate.main.info.raw_f).parameters
    assert "smoke" in remote_parameters
    assert "smoke_rows" in remote_parameters
    assert "smoke" in entrypoint_parameters
    assert "smoke_rows" in entrypoint_parameters

    teacher_gate_module = teacher_gate
    verdict = {
        "status": "smoke_complete",
        "generation": {
            "fallback_triggered": False,
            "blind_exact": {"complete": True, "rows_completed": 5, "rows_total": 5},
            "style": {"rows": 0},
        },
        "artifacts": {},
    }
    with pytest.raises(ValueError, match="style review"):
        teacher_gate_module._require_finalizable_run(Path("/tmp"), verdict)


class FakeTokenizer:
    eos_token_id = 3
    bos_token_id = 2

    def convert_tokens_to_ids(self, token):
        return {"<eos>": 3, "<turn|>": 3}.get(token, -1)


class FakeFSA:
    def __init__(self, tokenizer, end_token_id=None):
        pass

    def fork(self):
        return self


def test_exact_row_finished_after_the_cap_is_not_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(letter_fsa, "LetterFSA", FakeFSA)
    cap = CostCap(max_seconds=100, max_cost_usd=100, gpu_hour_usd=100)

    def slow_search(*args, **kwargs):
        cap.started = time.monotonic() - cap.hard_seconds - 0.01
        candidate = types.SimpleNamespace(
            text="Hi I can’t access my account because i lost my phone.", token_ids=(4, 5, 3), logprob=-0.5
        )
        return [candidate], {"steps": 1, "cache_events": []}

    monkeypatch.setattr(beam_search, "constrained_beam_search", slow_search)
    row = gate300_rows()[0]
    assert letters_for(row["target"]) == row["letters"]
    rendered = {"id": row["id"], "prompt_ids": [2, 4], "prompt_sha256": "x", "prompt_text": "prompt"}
    with pytest.raises(Exception, match="hard cap"):
        teacher_gate._run_exact_rows(
            [row],
            [rendered],
            tmp_path / "teacher.jsonl",
            model=object(),
            tokenizer=FakeTokenizer(),
            device=None,
            beam_width=2,
            cap=cap,
            projection_check=False,
            label="test",
        )
    assert not (tmp_path / "teacher.jsonl").read_text(encoding="utf-8").strip()
