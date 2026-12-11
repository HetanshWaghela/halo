"""CPU tests for the hosted bulk teacher-tranche route."""

import inspect
import json
import threading
import time
import types

import pytest

import competition.initials.scripts.modal_teacher_tranche as modal_teacher_tranche
from competition.initials.evaluation.jsonl import canonical_json, read_jsonl
from competition.initials.teacher.core import (
    TEACHER_MODEL_ID,
    TEACHER_REVISION,
    ReplySeed,
    panel_target_index,
)
from competition.initials.teacher.gate import (
    GATE300U_SHA256,
    GATE600U_SHA256,
    GateVerdictRefused,
)
from competition.initials.teacher.hosted_style import HOSTED_PROVIDER, HOSTED_ROUTE
from competition.initials.teacher.hosted_tranche import (
    HOSTED_TRANCHE_MAX_COST_USD,
    HostedCostCapExceeded,
    HostedProviderError,
    HostedResumeError,
    build_hosted_tranche_plan,
    conservative_row_cost_usd,
    generate_hosted_tranche,
)


def make_seed(index: int) -> ReplySeed:
    return ReplySeed(
        source="abcd",
        license_name="test-license",
        group=f"group-{index}",
        dialogue_id=f"dialogue-{index}",
        turn_index=0,
        scenario_group="abcd:test",
        speaker_role="agent",
        history=(("A", f"Can you help with booking {index}?"),),
        original_target=f"original reply {index}",
        key=f"seed-{index}",
    )


class HTTPError(RuntimeError):
    def __init__(self, status_code: int, message: str = "provider failure"):
        super().__init__(message)
        self.status_code = status_code


class StubClient:
    def __init__(self, replies=None, failures=None, latency: float = 0.0):
        self.replies = replies or {}
        self.failures = {int(key): list(value) for key, value in (failures or {}).items()}
        self.latency = latency
        self.calls = []
        self.max_inflight = 0
        self._inflight = 0
        self._lock = threading.Lock()

    @staticmethod
    def position(kwargs):
        return int(kwargs["seed"]) - 42

    def chat_completion(self, **kwargs):
        position = self.position(kwargs)
        with self._lock:
            self._inflight += 1
            self.max_inflight = max(self.max_inflight, self._inflight)
            self.calls.append(kwargs)
        try:
            if self.latency:
                time.sleep(self.latency)
            with self._lock:
                remaining_failures = self.failures.get(position)
                failure = remaining_failures.pop(0) if remaining_failures else None
            if failure is not None:
                raise failure
            content = self.replies.get(position, f"Sure, I can help with booking {position}.")
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=content),
                        finish_reason="stop",
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=100, completion_tokens=6, total_tokens=106),
            )
        finally:
            with self._lock:
                self._inflight -= 1

    def call_positions(self):
        return [self.position(call) for call in self.calls]


def empty_panel_index():
    return panel_target_index({"panel": []})


def test_hosted_tranche_retries_rate_limits_and_uses_the_style_route_settings(tmp_path):
    sleeps = []
    seeds = [make_seed(index) for index in range(1, 5)]
    client = StubClient(failures={1: [HTTPError(429), HTTPError(429)]}, latency=0.01)
    result = generate_hosted_tranche(
        seeds,
        client,
        tmp_path,
        row_target=4,
        panel_index=empty_panel_index(),
        max_workers=2,
        retries=3,
        backoff_seconds=0.25,
        sleeper=sleeps.append,
    )

    assert result["rows_written"] == 4
    assert result["attempt_rows"] == 4
    assert sleeps == [0.25, 0.5]
    assert client.max_inflight <= 2
    assert client.call_positions().count(1) == 3
    assert client.call_positions().count(2) == 1
    first = client.calls[0]
    assert first["model"] == TEACHER_MODEL_ID
    assert first["max_tokens"] == 80
    assert first["temperature"] == 0.7
    assert first["top_p"] == 0.95
    assert first["stream"] is False
    assert "Letters:" not in first["messages"][1]["content"]

    attempts = read_jsonl(tmp_path / "generation-attempts.jsonl")
    plan = build_hosted_tranche_plan(seeds)
    assert [row["row_id"] for row in attempts] == [row["row_id"] for row in plan]
    assert [row["prompt_sha256"] for row in attempts] == [row["prompt_sha256"] for row in plan]
    assert attempts[0]["route"] == {
        "kind": HOSTED_ROUTE,
        "provider": HOSTED_PROVIDER,
        "model": TEACHER_MODEL_ID,
        "revision": TEACHER_REVISION,
    }
    rows = read_jsonl(tmp_path / "teacher-tranche.jsonl")
    assert [row["id"] for row in rows] == [row["row_id"] for row in plan]
    spend = json.loads((tmp_path / "hosted-spend.json").read_text(encoding="utf-8"))
    assert spend["estimated_cost_usd"] == pytest.approx(result["estimated_cost_usd"])
    assert spend["max_cost_usd"] == HOSTED_TRANCHE_MAX_COST_USD
    assert spend["capped"] is False


def test_hosted_tranche_keeps_the_existing_format_quality_and_panel_drop_reasons(tmp_path):
    seeds = [make_seed(index) for index in range(1, 4)]
    panel_index = panel_target_index({"panel": [{"target": "Please call the customer."}]})
    client = StubClient(
        replies={
            1: "B: I can do that.",
            2: "Please call the customer.",
            3: "I will book it right away.",
        }
    )
    result = generate_hosted_tranche(
        seeds,
        client,
        tmp_path,
        row_target=1,
        panel_index=panel_index,
        max_workers=3,
        retries=1,
        sleeper=lambda _seconds: None,
    )

    attempts = read_jsonl(tmp_path / "generation-attempts.jsonl")
    assert attempts[0]["accepted"] is False
    assert attempts[0]["drop_reasons"] == ["speaker_label"]
    assert attempts[1]["accepted"] is False
    assert "target_exact_panel_overlap" in attempts[1]["drop_reasons"]
    assert attempts[2]["accepted"] is True
    assert result["drop_reasons"]["speaker_label"] == 1
    assert result["decontamination_drops"]["target_exact_panel_overlap"] == 1
    rows = read_jsonl(tmp_path / "teacher-tranche.jsonl")
    assert len(rows) == 1
    assert rows[0]["meta"]["teacher_model"] == TEACHER_MODEL_ID
    assert rows[0]["meta"]["teacher_revision"] == TEACHER_REVISION


def test_provider_error_mid_run_preserves_completed_rows_and_resume_does_not_repeat_them(tmp_path):
    seeds = [make_seed(index) for index in range(1, 5)]
    client = StubClient(failures={2: [HTTPError(500), HTTPError(500)]})
    with pytest.raises(HostedProviderError, match="HTTP 500"):
        generate_hosted_tranche(
            seeds,
            client,
            tmp_path,
            row_target=4,
            panel_index=empty_panel_index(),
            max_workers=2,
            retries=2,
            backoff_seconds=0,
            sleeper=lambda _seconds: None,
        )

    assert client.call_positions().count(1) == 1
    assert client.call_positions().count(2) == 2
    attempts_after_error = read_jsonl(tmp_path / "generation-attempts.jsonl")
    assert [row["key"] for row in attempts_after_error] == ["seed-1"]
    assert (tmp_path / "hosted-spend.json").is_file()

    calls_before_resume = len(client.calls)
    result = generate_hosted_tranche(
        seeds,
        client,
        tmp_path,
        row_target=4,
        panel_index=empty_panel_index(),
        max_workers=2,
        retries=2,
        backoff_seconds=0,
        sleeper=lambda _seconds: None,
    )
    assert result["rows_written"] == 4
    assert result["resumed_attempt_rows"] == 1
    new_positions = client.call_positions()[calls_before_resume:]
    assert 1 not in new_positions
    assert sorted(new_positions) == [2, 3, 4]
    attempts = read_jsonl(tmp_path / "generation-attempts.jsonl")
    assert [row["key"] for row in attempts] == ["seed-1", "seed-2", "seed-3", "seed-4"]

    calls_before_mismatch = len(client.calls)
    with pytest.raises(HostedResumeError, match="prompt hash mismatch"):
        generate_hosted_tranche(
            seeds,
            client,
            tmp_path,
            row_target=4,
            panel_index=empty_panel_index(),
            prompt_repair=True,
            max_workers=2,
            retries=1,
            sleeper=lambda _seconds: None,
        )
    assert len(client.calls) == calls_before_mismatch


def test_hosted_tranche_spend_cap_is_hard_and_incremental(tmp_path):
    seeds = [make_seed(index) for index in range(1, 4)]
    plan = build_hosted_tranche_plan(seeds)
    row_upper = conservative_row_cost_usd(plan[0]["messages"], 0.07, 0.34)
    cap = row_upper * 1.5
    client = StubClient()
    with pytest.raises(HostedCostCapExceeded, match="spend cap"):
        generate_hosted_tranche(
            seeds,
            client,
            tmp_path,
            row_target=3,
            panel_index=empty_panel_index(),
            max_cost_usd=cap,
            max_workers=2,
            retries=1,
            sleeper=lambda _seconds: None,
        )

    assert len(client.calls) == 1
    assert len(read_jsonl(tmp_path / "generation-attempts.jsonl")) == 1
    spend = json.loads((tmp_path / "hosted-spend.json").read_text(encoding="utf-8"))
    assert spend["capped"] is True
    assert spend["attempt_rows"] == 1
    assert spend["estimated_cost_usd"] < cap


def valid_finalized_verdict():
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
        "artifacts": {"blind_predictions": {"sha256": "a" * 64}, "style_sample": {"sha256": sample_hash}},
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
                "route": HOSTED_ROUTE,
                "provider": HOSTED_PROVIDER,
            },
        },
    }


def test_hosted_tranche_refuses_a_missing_or_failed_gate_verdict(tmp_path):
    missing = {"text": "", "remote_path": str(tmp_path / "absent.json"), "transport": "volume"}
    with pytest.raises(FileNotFoundError, match="teacher gate verdict"):
        modal_teacher_tranche._checked_gate_verdict(missing)

    malformed = {"text": "", "transport": "argument"}
    with pytest.raises(ValueError, match="not valid JSON"):
        modal_teacher_tranche._checked_gate_verdict(malformed)

    failed = valid_finalized_verdict()
    failed["pass"] = False
    failed["decision"]["pass"] = False
    with pytest.raises(GateVerdictRefused, match="not a pass"):
        modal_teacher_tranche._checked_gate_verdict({"text": canonical_json(failed), "transport": "argument"})


def test_tranche_entrypoint_defaults_to_hosted_and_exposes_no_teacher_override():
    signature = inspect.signature(modal_teacher_tranche.main.info.raw_f)
    assert signature.parameters["route"].default == "hosted"
    assert signature.parameters["hosted_max_cost_usd"].default == HOSTED_TRANCHE_MAX_COST_USD
    assert "model_id" not in signature.parameters
    assert "revision" not in signature.parameters

    remote_hosted = inspect.signature(modal_teacher_tranche.teacher_tranche_hosted._raw_f_)
    remote_self_hosted = inspect.signature(modal_teacher_tranche.teacher_tranche._raw_f_)
    for parameters in (remote_hosted.parameters, remote_self_hosted.parameters):
        assert "model_id" not in parameters
        assert "revision" not in parameters
