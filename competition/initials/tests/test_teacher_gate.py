"""CPU tests for the round-ten teacher-gate decision rule."""

import json
import time
from pathlib import Path

import pytest

from competition.initials.evaluation.jsonl import read_jsonl
from competition.initials.teacher.core import (
    TEACHER_MODEL_ID,
    TEACHER_REVISION,
    CapExceeded,
    CostCap,
    conversation_block_from_prompt,
    encode_rendered_prompt,
    end_turn_token_id,
    hit_exact_words_at_3,
    mcnemar_exact_two_sided,
    normalize_panel_rows,
    render_chat_prompt,
    reply_prior_messages,
    strict_letters_match,
    teacher_reply_problem,
    teacher_stop_token_ids,
)
from competition.initials.teacher.gate import (
    BLIND_GENERATION,
    GATE300U_SHA256,
    GATE600U_SHA256,
    LIKELIHOOD_RERANK,
    GateVerdictRefused,
    aac_diagnostic,
    checked_teacher_gate_verdict,
    evaluate_teacher_gate,
    pool_target_membership,
    prediction_hit_map,
    projection_seconds,
    rerank_candidates_by_teacher,
    style_sample_indices,
    validate_unseen_gate_rows,
    validation_domain,
)

FIXTURES = Path(__file__).with_name("fixtures")


class MockTokenizer:
    bos_token_id = 2
    eos_token_id = 1
    pad_token_id = 0

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        self.calls.append(
            {
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "kwargs": kwargs,
            }
        )
        rendered = "<bos>"
        for message in messages:
            rendered += f"<|turn>{message['role']}\n{message['content']}<turn|>\n"
        if add_generation_prompt:
            rendered += "<|turn>model\n<|channel>thought\n<channel|>"
        return rendered

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [2] + [100 + index for index, _ in enumerate(text[:20])]

    def convert_tokens_to_ids(self, token):
        ids = {"<turn|>": 106, "<|tool_response>": 50}
        return ids.get(token, -1)


def load_rows(name):
    return normalize_panel_rows(read_jsonl(FIXTURES / name), name)


def gate300_rows():
    return load_rows("gate300u-real-ids.jsonl")


def gate600_rows():
    return load_rows("gate600u-real-ids.jsonl")


def seen_gate_rows():
    return load_rows("gate300-seen-aac.jsonl")


def style_pass(rows, bad_count=0):
    sample_ids = [str(rows[index]["id"]) for index in style_sample_indices(len(rows), 50)]
    return {
        "schema": 1,
        "sample_sha256": "f" * 64,
        "bad_count": bad_count,
        "bad_row_ids": sample_ids[:bad_count],
        "reviewer": "test reviewer",
        "notes": "synthetic review",
    }


def row_groups(rows):
    service = [row for row in rows if validation_domain(row) == "service"]
    everyday = [row for row in rows if validation_domain(row) == "everyday"]
    human = [
        row
        for row in everyday
        if str((row.get("meta") or {}).get("source", "")).lower() in {"blendedskilltalk", "personachat"}
    ]
    human_ids = {row["id"] for row in human}
    nonhuman = [row for row in everyday if row["id"] not in human_ids]
    assert (len(service), len(human), len(nonhuman)) == (150, 40, 110)
    return {"service": service, "human": human, "nonhuman_everyday": nonhuman}


def states_for_specs(rows, specs):
    groups = row_groups(rows)
    states = {}
    for group_name, spec in specs.items():
        group_rows = groups[group_name]
        index = 0
        for state, count in (
            ("both", spec.get("both", 0)),
            ("teacher_only", spec.get("teacher_only", 0)),
            ("student_only", spec.get("student_only", 0)),
        ):
            for row in group_rows[index : index + count]:
                states[row["id"]] = state
            index += count
        assert index <= len(group_rows), (group_name, spec)
        for row in group_rows[index:]:
            states[row["id"]] = "neither"
    assert len(states) == len(rows)
    return states


def hit_flags(rows, states):
    teacher = {str(row["id"]): states[str(row["id"])] in {"both", "teacher_only"} for row in rows}
    student = {str(row["id"]): states[str(row["id"])] in {"both", "student_only"} for row in rows}
    return teacher, student


def base_states(rows):
    """A balanced teacher gain with teacher hits deliberately below the removed 226 bar."""
    return states_for_specs(
        rows,
        {
            "service": {"both": 80, "teacher_only": 25, "student_only": 5},
            "nonhuman_everyday": {"both": 55, "teacher_only": 20, "student_only": 0},
            "human": {"both": 30, "teacher_only": 5, "student_only": 5},
        },
    )


def blind_verdict(rows, teacher, student, membership, review=None, diagnostic=None):
    return evaluate_teacher_gate(
        rows,
        teacher,
        student,
        mode=BLIND_GENERATION,
        student_pool_target_present=membership,
        style_review=style_pass(rows) if review is None else review,
        diagnostic=diagnostic,
    )


def test_real_gate300u_fixture_has_the_settled_composition():
    rows = gate300_rows()
    assert len(rows) == 300
    assert rows[0]["id"] == "val-gate300u-abcd-000057-t06-clean"
    assert validate_unseen_gate_rows(rows, 300) == {"rows": 300, "everyday_rows": 150, "service_rows": 150}
    groups = row_groups(rows)
    assert len(groups["human"]) == 40
    assert all(validation_domain(row) in {"everyday", "service"} for row in rows)


def test_real_gate600u_fixture_is_a_prefix_extension():
    rows300 = gate300_rows()
    rows600 = gate600_rows()
    assert len(rows600) == 600
    assert validate_unseen_gate_rows(rows600, 600)["everyday_rows"] == 300
    assert [row["id"] for row in rows600[:300]] == [row["id"] for row in rows300]
    assert rows600[:300] == rows300


def test_balanced_gain_below_removed_226_bar_passes():
    rows = gate300_rows()
    states = base_states(rows)
    teacher, student = hit_flags(rows, states)
    assert sum(teacher.values()) == 215
    assert sum(student.values()) == 175
    membership = {str(row["id"]): False for row in rows}
    verdict = blind_verdict(rows, teacher, student, membership)
    assert verdict["teacher_hits"] == 215
    assert verdict["student_hits"] == 175
    assert verdict["net_hits"] == 40
    assert verdict["teacher_hits_absent_from_student_pool"] == 215
    assert verdict["pass"] is True
    assert all(verdict["checks"].values())


def test_service_only_gain_240_against_210_fails():
    rows = gate300_rows()
    states = states_for_specs(
        rows,
        {
            "service": {"both": 115, "teacher_only": 30, "student_only": 0},
            "nonhuman_everyday": {"both": 70},
            "human": {"both": 25},
        },
    )
    teacher, student = hit_flags(rows, states)
    assert sum(teacher.values()) == 240
    assert sum(student.values()) == 210
    verdict = blind_verdict(rows, teacher, student, {str(row["id"]): False for row in rows})
    assert verdict["net_hits"] == 30
    assert verdict["checks"]["net_hits_at_least_plus_30"] is True
    assert verdict["checks"]["mcnemar_p_below_0_05"] is True
    assert verdict["checks"]["service_net_at_least_plus_8"] is True
    assert verdict["checks"]["everyday_net_at_least_plus_8"] is False
    assert verdict["pass"] is False


def test_gain_with_mcnemar_p_at_0_06_fails_even_when_other_numeric_checks_pass():
    rows = gate300_rows()
    states = states_for_specs(
        rows,
        {
            "service": {"teacher_only": 67, "student_only": 52},
            "nonhuman_everyday": {"teacher_only": 57, "student_only": 44},
            "human": {"teacher_only": 10, "student_only": 8},
        },
    )
    teacher, student = hit_flags(rows, states)
    verdict = blind_verdict(rows, teacher, student, {str(row["id"]): False for row in rows})
    assert verdict["net_hits"] == 30
    assert verdict["teacher_only"] == 134
    assert verdict["student_only"] == 104
    assert verdict["mcnemar_p"] == pytest.approx(0.05990875040361677)
    assert verdict["checks"]["mcnemar_p_below_0_05"] is False
    assert all(value for name, value in verdict["checks"].items() if name != "mcnemar_p_below_0_05")
    assert verdict["pass"] is False


def test_non_soda_net_below_plus_10_fails_even_when_soda_carries_the_total():
    rows = gate300_rows()
    states = states_for_specs(
        rows,
        {
            "service": {"both": 80, "teacher_only": 8},
            "nonhuman_everyday": {"both": 55, "teacher_only": 22},
            "human": {"both": 30},
        },
    )
    teacher, student = hit_flags(rows, states)
    verdict = blind_verdict(rows, teacher, student, {str(row["id"]): False for row in rows})
    assert verdict["net_hits"] == 30
    assert verdict["non_soda"]["rows"] == 190
    assert verdict["non_soda"]["net_hits"] == 8
    assert verdict["checks"]["net_hits_at_least_plus_30"] is True
    assert verdict["checks"]["everyday_net_at_least_plus_8"] is True
    assert verdict["checks"]["service_net_at_least_plus_8"] is True
    assert verdict["checks"]["non_soda_net_at_least_plus_10"] is False
    assert verdict["pass"] is False


def test_non_soda_plus_10_boundary_passes_and_plus_9_closes_the_soda_hole():
    rows = gate300_rows()
    passing_states = states_for_specs(
        rows,
        {
            "service": {"both": 80, "teacher_only": 10},
            "nonhuman_everyday": {"both": 55, "teacher_only": 20},
            "human": {"both": 30},
        },
    )
    teacher, student = hit_flags(rows, passing_states)
    passing = blind_verdict(rows, teacher, student, {str(row["id"]): False for row in rows})
    assert passing["net_hits"] == 30
    assert passing["non_soda"]["net_hits"] == 10
    assert passing["checks"]["non_soda_net_at_least_plus_10"] is True
    assert passing["pass"] is True

    hole_states = states_for_specs(
        rows,
        {
            "service": {"both": 80, "teacher_only": 9},
            "nonhuman_everyday": {"both": 55, "teacher_only": 21},
            "human": {"both": 30},
        },
    )
    teacher, student = hit_flags(rows, hole_states)
    hole = blind_verdict(rows, teacher, student, {str(row["id"]): False for row in rows})
    assert hole["net_hits"] == 30
    assert hole["by_source"]["soda"]["net_hits"] == 21
    assert hole["non_soda"]["net_hits"] == 9
    assert hole["human_written_everyday"]["net_hits"] == 0
    assert hole["checks"]["non_soda_net_at_least_plus_10"] is False
    assert hole["pass"] is False


def test_negative_human_written_everyday_net_fails():
    rows = gate300_rows()
    states = dict(base_states(rows))
    groups = row_groups(rows)
    flip_id = next(row["id"] for row in groups["human"] if states[row["id"]] == "teacher_only")
    states[flip_id] = "student_only"
    teacher, student = hit_flags(rows, states)
    verdict = blind_verdict(rows, teacher, student, {str(row["id"]): False for row in rows})
    assert verdict["human_written_everyday"]["rows"] == 40
    assert verdict["human_written_everyday"]["net_hits"] == -2
    assert verdict["checks"]["human_written_everyday_net_not_negative"] is False
    assert verdict["checks"]["net_hits_at_least_plus_30"] is True
    assert verdict["pass"] is False


def synthetic_pool_rows(rows, target_present_ids):
    artifacts = []
    for row in rows:
        target = str(row["target"])
        present = str(row["id"]) in target_present_ids
        draws = ["fixture alternative"] * 128
        if present:
            draws[0] = target
        artifacts.append(
            {
                "id": row["id"],
                "letters": row["letters"],
                "draws": draws,
                "ranked": [{"text": target, "votes": 1, "letter_fit": 0, "first_draw": 0}] if present else [],
                "candidates": [],
                "pool": {
                    "samples": 128,
                    "target_in_pool": present,
                    "unique_candidates": 1,
                    "letter_valid_samples": 128,
                    "letter_mismatch_samples": 0,
                },
            }
        )
    return artifacts


def test_fourteen_teacher_hits_absent_from_student_pool_fails_and_none_absent_passes():
    rows = gate300_rows()
    teacher, student = hit_flags(rows, base_states(rows))
    teacher_hit_ids = [str(row["id"]) for row in rows if teacher[str(row["id"])]]
    absent_ids = set(teacher_hit_ids[:14])
    present_membership = {str(row["id"]): str(row["id"]) not in absent_ids for row in rows}
    verdict = blind_verdict(rows, teacher, student, present_membership)
    assert verdict["teacher_hits_absent_from_student_pool"] == 14
    assert verdict["checks"]["teacher_hits_absent_from_student_pool_at_least_15"] is False
    assert verdict["pass"] is False

    absent_everywhere = {str(row["id"]): False for row in rows}
    assert blind_verdict(rows, teacher, student, absent_everywhere)["pass"] is True


def test_student_pool_grid_shape_and_pairing_with_the_real_gate_ids():
    rows = gate300_rows()
    rows600 = gate600_rows()
    artifacts = []
    for index, row in enumerate(rows600):
        present = index % 3 == 0
        target = str(row["target"])
        artifacts.append(
            {
                "id": row["id"],
                "letters": row["letters"],
                "draws": ([target] if present else []) + ["fixture alternative"] * (128 - int(present)),
                "ranked": [{"text": target, "votes": 1, "letter_fit": 0, "first_draw": 0}] if present else [],
                "candidates": [],
                "pool": {
                    "samples": 128,
                    "target_in_pool": present,
                    "unique_candidates": 1,
                    "letter_valid_samples": 128,
                    "letter_mismatch_samples": 0,
                },
                "scores": {"exact_words@3": present},
            }
        )
    assert len(artifacts) == 600
    assert len(artifacts[0]["draws"]) == 128
    assert {"draws", "ranked", "candidates", "pool", "scores"} <= set(artifacts[0])
    membership = pool_target_membership(rows, artifacts)
    assert len(membership) == 300
    for index, row in enumerate(rows600[:300]):
        assert membership[row["id"]] is (index % 3 == 0)

    synthetic = synthetic_pool_rows(rows, {rows[0]["id"]})
    synthetic_membership = pool_target_membership(rows, synthetic)
    assert synthetic_membership[rows[0]["id"]] is True
    assert synthetic_membership[rows[1]["id"]] is False


def test_fallback_scoring_test_passes_at_plus_72_and_fails_at_plus_71():
    rows = gate600_rows()

    def verdict_for(net):
        teacher = {str(row["id"]): index < net for index, row in enumerate(rows)}
        student = {str(row["id"]): False for row in rows}
        return evaluate_teacher_gate(
            rows,
            teacher,
            student,
            mode=LIKELIHOOD_RERANK,
            style_review=style_pass(rows),
        )

    passing = verdict_for(72)
    assert passing["measurement_kind"] == "scoring_test"
    assert passing["net_hits"] == 72
    assert passing["pass"] is True
    failing = verdict_for(71)
    assert failing["net_hits"] == 71
    assert failing["checks"]["scoring_test_net_hits_at_least_plus_72"] is False
    assert failing["pass"] is False


def test_aac_diagnostic_is_reported_but_never_changes_the_verdict():
    rows = gate300_rows()
    teacher, student = hit_flags(rows, base_states(rows))
    membership = {str(row["id"]): False for row in rows}
    seen = seen_gate_rows()
    aac_rows = [row for row in seen if validation_domain(row) == "aac"]
    assert len(aac_rows) == 75
    negative_teacher = {str(row["id"]): False for row in aac_rows}
    positive_student = {str(row["id"]): True for row in aac_rows}
    terrible = aac_diagnostic(seen, negative_teacher, positive_student)
    assert terrible["net_hits"] == -75
    verdict = blind_verdict(rows, teacher, student, membership, diagnostic=terrible)
    assert verdict["pass"] is True
    assert verdict["aac_diagnostic"]["decision_use"] == "diagnostic_only"
    assert verdict["aac_diagnostic"]["label"] == "rows the student trained on"

    strong_teacher = {str(row["id"]): True for row in aac_rows}
    weak_student = {str(row["id"]): False for row in aac_rows}
    strong = aac_diagnostic(seen, strong_teacher, weak_student)
    service_states = states_for_specs(
        rows,
        {
            "service": {"both": 115, "teacher_only": 30, "student_only": 0},
            "nonhuman_everyday": {"both": 70},
            "human": {"both": 25},
        },
    )
    service_teacher, service_student = hit_flags(rows, service_states)
    failing = blind_verdict(rows, service_teacher, service_student, membership, diagnostic=strong)
    assert strong["net_hits"] == 75
    assert failing["pass"] is False


def test_style_review_is_required_and_six_bad_rows_fail():
    rows = gate300_rows()
    teacher, student = hit_flags(rows, base_states(rows))
    membership = {str(row["id"]): False for row in rows}
    missing = evaluate_teacher_gate(
        rows,
        teacher,
        student,
        mode=BLIND_GENERATION,
        student_pool_target_present=membership,
        style_review=None,
    )
    assert missing["style"]["status"] == "missing"
    assert missing["pass"] is False
    six_bad = blind_verdict(rows, teacher, student, membership, review=style_pass(rows, 6))
    assert six_bad["checks"]["style_bad_rows_at_most_5"] is False
    assert six_bad["pass"] is False
    five_bad = blind_verdict(rows, teacher, student, membership, review=style_pass(rows, 5))
    assert five_bad["pass"] is True


def test_prediction_hit_map_recomputes_exact_top3_from_artifact_ranked_rows():
    rows = gate300_rows()
    artifacts = []
    for index, row in enumerate(rows):
        text = row["target"] if index == 0 else f"wrong answer {index}"
        artifacts.append({"id": row["id"], "ranked": [{"text": "noise"}, {"text": "noise again"}, {"text": text}]})
    hits = prediction_hit_map(rows, artifacts, "synthetic exact artifact", require_letter_valid=False)
    assert hits[rows[0]["id"]] is True
    assert hits[rows[1]["id"]] is False
    artifacts[1]["ranked"][2]["text"] = "still wrong"
    artifacts[1]["ranked"].append({"text": rows[1]["target"]})
    hits = prediction_hit_map(rows, artifacts, "synthetic exact artifact", require_letter_valid=False)
    assert hits[rows[1]["id"]] is False, "the fourth candidate must not count as a top-3 hit"
    artifacts[1].pop("ranked")
    with pytest.raises(ValueError, match="ranked must be a list"):
        prediction_hit_map(rows, artifacts, "synthetic exact artifact", require_letter_valid=False)


def test_rerank_candidates_marks_injected_gold_and_sorts_by_score():
    ranked = rerank_candidates_by_teacher(
        "Please help me.",
        ["noise", "please help me", "other noise"],
        [-5.0, -1.0, -2.0],
    )
    assert ranked[0]["text"] == "please help me"
    assert ranked[0]["gold_injected"] is True
    assert ranked[0]["rank"] == 1
    assert [row["rank"] for row in ranked] == [1, 2, 3]


def test_style_indices_projection_and_mcnemar_helpers():
    indices = style_sample_indices(300, 50)
    assert len(indices) == 50
    assert indices[0] == 0
    assert indices[-1] == 299
    assert projection_seconds(100.0, 25, 300) == pytest.approx(1200.0)
    assert mcnemar_exact_two_sided(0, 0) == 1.0
    assert mcnemar_exact_two_sided(13, 0) == pytest.approx(2 / 2**13)


def test_reply_prior_prompt_hides_letters_and_target():
    row = gate300_rows()[0]
    conversation = conversation_block_from_prompt(row["prompt"])
    assert "Letters:" not in conversation
    messages = reply_prior_messages(conversation)
    assert messages[0]["role"] == "system"
    assert "one natural reply" in messages[0]["content"]
    assert "Letters:" not in messages[1]["content"]
    assert row["target"] not in messages[1]["content"]


def test_mock_chat_template_rendering_and_encoding():
    tokenizer = MockTokenizer()
    messages = reply_prior_messages("Conversation so far:\nA: hello")
    rendered = render_chat_prompt(tokenizer, messages, template_kwargs={"custom_flag": True})
    assert rendered.startswith("<bos><|turn>system\n")
    assert rendered.endswith("<|turn>model\n<|channel>thought\n<channel|>")
    call = tokenizer.calls[0]
    assert call["tokenize"] is False
    assert call["add_generation_prompt"] is True
    assert call["kwargs"]["enable_thinking"] is False
    assert call["kwargs"]["custom_flag"] is True
    ids = encode_rendered_prompt(tokenizer, rendered)
    assert ids[0] == tokenizer.bos_token_id
    assert end_turn_token_id(tokenizer) == 106
    assert teacher_stop_token_ids(tokenizer) == [1, 50, 106]


def test_strict_letters_rejects_digit_prefix_extension():
    assert strict_letters_match("Room 101 is ready", "r 101 i r")
    assert not strict_letters_match("Room 1010 is ready", "r 101 i r")
    assert strict_letters_match("Call Alice now", "ca a n")
    assert strict_letters_match("Catalina Alice now", "ca a n")
    assert not strict_letters_match("Call Bob now", "ca a n")


def test_hit_scoring_uses_existing_exact_at_3_scorer():
    ranked = [
        {"text": "wrong"},
        {"text": "also wrong"},
        {"text": "I need a taxi."},
        {"text": "I need a taxi."},
    ]
    assert hit_exact_words_at_3("i need a taxi", ranked)
    assert not hit_exact_words_at_3("i need a taxi", ranked[:2])


def test_cost_cap_uses_stricter_of_time_and_cost():
    cap = CostCap(max_seconds=10_000, max_cost_usd=6.0, gpu_hour_usd=4.29)
    assert cap.cost_cap_seconds == pytest.approx(6.0 * 3600 / 4.29)
    assert cap.hard_seconds == pytest.approx(6.0 * 3600 / 4.29)
    cap.started = time.monotonic() - cap.hard_seconds - 0.1
    with pytest.raises(CapExceeded):
        cap.check("test")


def test_teacher_reply_quality_rejections():
    assert teacher_reply_problem("B: hello") == "speaker_label"
    assert teacher_reply_problem("hello\nthere") == "multiple_lines"
    assert teacher_reply_problem("<|turn>model hello") == "template_markup"
    assert teacher_reply_problem("As an AI, I can help") == "assistant_boilerplate"
    assert teacher_reply_problem(" ".join(["word"] * 26)) == "over_25_words"
    assert teacher_reply_problem("hello there") is None


def valid_gate_verdict():
    sample_hash = "f" * 64
    artifact_hash = "a" * 64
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
            "blind_predictions": {"sha256": artifact_hash},
            "style_sample": {"sha256": "0" * 64},
            "repaired_style_sample": {"sha256": sample_hash},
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
            "style": {"bad_count": 2, "sample_sha256": sample_hash},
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
                "prompt_repair": True,
                "rows": 50,
                "sample_sha256": sample_hash,
                "route": "hf-inference-providers",
                "provider": "deepinfra",
            },
        },
    }


def test_tranche_gate_verdict_enforcement_and_prompt_repair_choice():
    verdict = valid_gate_verdict()
    info = checked_teacher_gate_verdict(verdict, TEACHER_MODEL_ID, TEACHER_REVISION)
    assert info == {
        "run_name": "gate-run",
        "mode": "blind_generation",
        "measurement_kind": "blind_generation",
        "net_hits": 40,
        "style_bad_count": 2,
        "prompt_repair": True,
    }
    failed = valid_gate_verdict()
    failed["pass"] = False
    failed["decision"]["pass"] = False
    with pytest.raises(GateVerdictRefused):
        checked_teacher_gate_verdict(failed, TEACHER_MODEL_ID, TEACHER_REVISION)
    unfinished = valid_gate_verdict()
    unfinished["status"] = "style_review_required"
    with pytest.raises(GateVerdictRefused):
        checked_teacher_gate_verdict(unfinished, TEACHER_MODEL_ID, TEACHER_REVISION)
    with pytest.raises(GateVerdictRefused):
        checked_teacher_gate_verdict(verdict, "other-model", TEACHER_REVISION)
    forged = valid_gate_verdict()
    forged["decision"]["checks"]["net_hits_at_least_plus_30"] = False
    with pytest.raises(GateVerdictRefused):
        checked_teacher_gate_verdict(forged, TEACHER_MODEL_ID, TEACHER_REVISION)
    unsealed = valid_gate_verdict()
    unsealed["input"]["gate_rows"]["sha256"] = "0" * 64
    with pytest.raises(GateVerdictRefused):
        checked_teacher_gate_verdict(unsealed, TEACHER_MODEL_ID, TEACHER_REVISION)


def test_style_review_fixture_is_valid_json():
    review = json.loads((FIXTURES / "style-review-pass.json").read_text(encoding="utf-8"))
    assert review["bad_count"] == len(review["bad_row_ids"])
