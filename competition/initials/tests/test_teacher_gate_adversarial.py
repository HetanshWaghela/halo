"""Adversarial CPU checks for the round-ten teacher gate.

These are the review lane's adversarial tests, adapted to run inside the
repository against the hardened branch. The fallback raw-draw contract test is
the documented control: it pins intentional behavior rather than a defect.
"""

import copy
import inspect
import json
import sys
import time
import types
from pathlib import Path

import pytest

import competition.initials.evaluation.beam_search as beam_search
import competition.initials.evaluation.letter_fsa as letter_fsa
import competition.initials.scripts.modal_teacher_gate as teacher_gate
from competition.initials.evaluation.jsonl import sha256_file
from competition.initials.scripts import modal_teacher_gate, modal_teacher_prefetch, modal_teacher_tranche

ROOT = Path(__file__).resolve().parents[1]
BRANCH = Path(__file__).resolve().parents[3]
if str(BRANCH) not in sys.path:
    sys.path.insert(0, str(BRANCH))

from competition.initials.data.contamination import normalize_words  # noqa: E402
from competition.initials.teacher.core import CostCap, normalize_panel_rows  # noqa: E402
from competition.initials.teacher.gate import (  # noqa: E402
    GateVerdictRefused,
    checked_teacher_gate_verdict,
    evaluate_teacher_gate,
    pool_target_membership,
    prediction_hit_map,
    unique_pool_texts,
    validate_unseen_gate_rows,
)

GATE300 = BRANCH / "competition/initials/evaluation/validation/gate300u.jsonl"
HUMAN_SOURCES = {"blendedskilltalk", "personachat"}


def load_gate300():
    raw = [json.loads(line) for line in GATE300.read_text(encoding="utf-8").splitlines() if line.strip()]
    return normalize_panel_rows(raw, "gate300u rows")


def compact_row(row_id="row-1", target="I need a taxi", letters="i n a t"):
    return {
        "id": row_id,
        "prompt": f"Conversation so far:\nA: Where should I go?\n\nLetters: {letters}",
        "target": target,
        "letters": letters,
        "meta": {"validation_domain": "service", "source": "abcd"},
    }


class TestFrozenPanelValidation:
    def test_mutating_the_frozen_id_set_is_rejected(self):
        rows = load_gate300()
        rows[0]["id"] = "not-a-frozen-gate-row"
        with pytest.raises(ValueError, match="frozen|sealed|unexpected|id"):
            validate_unseen_gate_rows(rows, 300)

    def test_everyday_human_rows_must_exist(self):
        rows = load_gate300()
        human = [row for row in rows if str(row["meta"].get("source", "")) in HUMAN_SOURCES]
        assert len(human) == 40
        for row in rows:
            if str(row["meta"].get("source", "")) in HUMAN_SOURCES:
                row["meta"]["source"] = "soda"
        with pytest.raises(ValueError, match="human|blendedskilltalk|personachat"):
            validate_unseen_gate_rows(rows, 300)

    def test_row_letters_must_match_prompt_and_target(self):
        rows = load_gate300()
        row = rows[0]
        row["letters"] = row["letters"] + " x"
        row["meta"]["letters"] = row["letters"]
        with pytest.raises(ValueError, match="letters"):
            validate_unseen_gate_rows(rows, 300)


class TestPoolMembership:
    def test_raw_draws_are_required_even_when_pool_summary_is_present(self):
        row = compact_row()
        artifact = {
            "id": row["id"],
            "pool": {"samples": 128, "target_in_pool": True},
        }
        with pytest.raises(ValueError, match="draws"):
            pool_target_membership([row], [artifact])

    def test_pool_summary_and_raw_draws_disagreement_fails_closed(self):
        row = compact_row()
        artifact = {
            "id": row["id"],
            "draws": ["not the target"] * 128,
            "pool": {"samples": 128, "target_in_pool": True},
        }
        with pytest.raises(ValueError, match="disagree|mismatch|inconsistent"):
            pool_target_membership([row], [artifact])

    def test_inverse_pool_summary_and_raw_draws_disagreement_fails_closed(self):
        row = compact_row()
        artifact = {
            "id": row["id"],
            "draws": [row["target"]] + ["not the target"] * 127,
            "pool": {"samples": 128, "target_in_pool": False},
        }
        with pytest.raises(ValueError, match="disagree|mismatch|inconsistent"):
            pool_target_membership([row], [artifact])


class TestHitArtifactStrictness:
    def test_letter_invalid_normalized_hit_is_not_counted(self):
        row = compact_row(target="I need a taxi", letters="i n a t")
        artifact = {
            "id": row["id"],
            "ranked": [
                {"text": "I, need a taxi"},
                {"text": "Please book one"},
                {"text": "No reply"},
            ],
        }
        assert normalize_words(artifact["ranked"][0]["text"]) == normalize_words(row["target"])
        try:
            hits = prediction_hit_map([row], [artifact], "artifact")
        except ValueError:
            return
        assert hits[row["id"]] is False


class TestFallbackCandidateContract:
    def test_fallback_scores_unique_raw_draws_by_design(self):
        artifact = {
            "draws": ["letter-invalid raw draw", "letter-invalid raw draw", "valid reply"],
            "candidates": [{"text": "valid reply", "count": 1, "first_draw": 2, "seqlogprob": -1.0}],
        }
        assert unique_pool_texts(artifact) == ["letter-invalid raw draw", "valid reply"]


class TestVerdictBinding:
    def verdict(self, **overrides):
        value = {
            "schema": 2,
            "status": "complete",
            "pass": True,
            "mode": "blind_generation",
            "measurement_kind": "blind_generation",
            "model": {"id": "approved-teacher", "revision": "a" * 40},
            "input": {
                "gate_rows": {"sha256": "b" * 64},
                "fallback_rows": {"sha256": "c" * 64},
                "student_exact": {"sha256": "d" * 64},
                "student_pools": {"sha256": "e" * 64},
            },
            "generation": {"fallback_triggered": False, "style": {"prompt_repair": False}},
            "decision": {
                "pass": True,
                "mode": "blind_generation",
                "measurement_kind": "blind_generation",
                "checks": {
                    "net_hits_at_least_plus_30": True,
                    "mcnemar_p_below_0_05": True,
                    "everyday_net_at_least_plus_8": True,
                    "service_net_at_least_plus_8": True,
                    "human_written_everyday_net_not_negative": True,
                    "teacher_hits_absent_from_student_pool_at_least_15": True,
                    "style_bad_rows_at_most_5": True,
                },
            },
        }
        value.update(overrides)
        return value

    def test_verdict_without_sealed_input_provenance_is_refused(self):
        verdict = self.verdict()
        verdict.pop("input")
        with pytest.raises(GateVerdictRefused):
            checked_teacher_gate_verdict(verdict, "approved-teacher", "a" * 40)

    def test_verdict_decision_checks_must_be_internally_true(self):
        verdict = self.verdict()
        verdict["decision"] = copy.deepcopy(verdict["decision"])
        verdict["decision"]["checks"]["net_hits_at_least_plus_30"] = False
        with pytest.raises(GateVerdictRefused):
            checked_teacher_gate_verdict(verdict, "approved-teacher", "a" * 40)

    def test_verdict_measurement_mode_is_validated(self):
        verdict = self.verdict(mode="anything", measurement_kind="anything")
        verdict["decision"] = copy.deepcopy(verdict["decision"])
        verdict["decision"]["mode"] = "anything"
        verdict["decision"]["measurement_kind"] = "anything"
        with pytest.raises(GateVerdictRefused):
            checked_teacher_gate_verdict(verdict, "approved-teacher", "a" * 40)

    def test_fallback_verdict_requires_evidence_that_the_fallback_triggered(self):
        verdict = self.verdict(mode="likelihood_rerank", measurement_kind="scoring_test")
        verdict["decision"] = copy.deepcopy(verdict["decision"])
        verdict["decision"]["mode"] = "likelihood_rerank"
        verdict["decision"]["measurement_kind"] = "scoring_test"
        verdict["decision"]["checks"] = {
            "scoring_test_net_hits_at_least_plus_72": True,
            "style_bad_rows_at_most_5": True,
        }
        verdict["generation"] = {"fallback_triggered": False, "style": {"prompt_repair": False}}
        with pytest.raises(GateVerdictRefused):
            checked_teacher_gate_verdict(verdict, "approved-teacher", "a" * 40)


class TestStyleReviewBinding:
    def test_unbound_style_review_is_not_accepted(self):
        rows = load_gate300()
        teacher = {str(row["id"]): True for row in rows}
        student = {str(row["id"]): False for row in rows}
        membership = {str(row["id"]): False for row in rows}
        review_without_sample_hash = {"schema": 1, "bad_count": 0, "bad_row_ids": []}
        try:
            result = evaluate_teacher_gate(
                rows,
                teacher,
                student,
                mode="blind_generation",
                student_pool_target_present=membership,
                style_review=review_without_sample_hash,
            )
        except ValueError:
            return
        assert result["pass"] is False


class TestFinalizationBinding:
    def test_incomplete_generation_cannot_be_finalized_from_stale_complete_artifacts(self, tmp_path, monkeypatch):
        monkeypatch.setattr(teacher_gate.volume, "commit", lambda: None)
        rows = load_gate300()

        def dump_jsonl(path, values):
            path.write_text("".join(json.dumps(value, sort_keys=True) + "\n" for value in values), encoding="utf-8")

        gate_path = tmp_path / "gate300u.jsonl"
        gate_path.write_bytes((BRANCH / "competition/initials/tests/fixtures/gate300u-real-ids.jsonl").read_bytes())
        teacher_path = tmp_path / "teacher-blind-top3-predictions.jsonl"
        student_path = tmp_path / "student-exact.jsonl"
        pool_path = tmp_path / "student-pools.jsonl"
        dump_jsonl(teacher_path, [{"id": row["id"], "ranked": [{"text": row["target"]}]} for row in rows])
        dump_jsonl(student_path, [{"id": row["id"], "ranked": [{"text": "student miss"}]} for row in rows])
        dump_jsonl(
            pool_path,
            [
                {
                    "id": row["id"],
                    "draws": ["not the target"] * 128,
                    "pool": {"samples": 128, "target_in_pool": False},
                }
                for row in rows
            ],
        )
        output_dir = tmp_path / "run"
        output_dir.mkdir()
        for source, name in ((teacher_path, "teacher-blind-top3-predictions.jsonl"),):
            (output_dir / name).write_bytes(source.read_bytes())
        verdict = {
            "schema": 2,
            "status": "error",
            "pass": False,
            "input": {
                "gate_rows": {"path": str(gate_path), "sha256": sha256_file(gate_path)},
                "student_exact": {"path": str(student_path), "sha256": sha256_file(student_path)},
                "student_pools": {"path": str(pool_path), "sha256": sha256_file(pool_path)},
            },
            "generation": {
                "fallback_triggered": False,
                "blind_exact": {"complete": False, "rows_completed": 0},
                "style": {"rows": 0},
            },
        }
        (output_dir / "verdict.json").write_text(json.dumps(verdict), encoding="utf-8")
        review = {"schema": 1, "sample_sha256": "f" * 64, "bad_count": 0, "bad_row_ids": []}
        with pytest.raises((ValueError, RuntimeError), match="incomplete|stale|generation"):
            teacher_gate._score_existing_run(output_dir, review)


class TestTeacherPinning:
    def test_friday_entrypoints_do_not_accept_teacher_overrides(self):
        for entrypoint in (modal_teacher_gate.main, modal_teacher_prefetch.main, modal_teacher_tranche.main):
            signature = inspect.signature(entrypoint.info.raw_f)
            assert "model_id" not in signature.parameters
            assert "revision" not in signature.parameters


class FakeTokenizer:
    eos_token_id = 3
    bos_token_id = 2
    all_special_ids = [0, 1, 2, 3]

    def convert_tokens_to_ids(self, token):
        return {"<eos>": 3, "<turn|>": 3}.get(token, -1)


class FakeFSA:
    def __init__(self, tokenizer, end_token_id=None):
        pass

    def fork(self):
        return self


def fake_candidate():
    return types.SimpleNamespace(text="I need a taxi", token_ids=(4, 5, 3), logprob=-0.5)


class TestCostCapEnforcement:
    def test_exact_row_completing_after_the_cap_is_not_a_complete_row(self, tmp_path, monkeypatch):
        monkeypatch.setattr(letter_fsa, "LetterFSA", FakeFSA)
        monkeypatch.setattr(teacher_gate.volume, "commit", lambda: None)
        cap = CostCap(max_seconds=100, max_cost_usd=100, gpu_hour_usd=100)

        def slow_search(*args, **kwargs):
            cap.started = time.monotonic() - cap.hard_seconds - 0.01
            return [fake_candidate()], {"steps": 1, "cache_events": []}

        monkeypatch.setattr(beam_search, "constrained_beam_search", slow_search)
        row = compact_row()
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
