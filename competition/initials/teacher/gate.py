"""Pure decision logic and artifact readers for the teacher gate."""

import hashlib
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from competition.initials.common.letters import letters_for
from competition.initials.evaluation.jsonl import sha256_text
from competition.initials.evaluation.scoring import exact_at_k
from competition.initials.evaluation.text_units import normalize_words
from competition.initials.teacher.core import (
    HOSTED_STYLE_PROVIDER,
    HOSTED_STYLE_ROUTE,
    TEACHER_MODEL_ID,
    TEACHER_REVISION,
    mcnemar_exact_two_sided,
    ranked_from_prediction,
    strict_letters_match,
)

BLIND_GENERATION = "blind_generation"
LIKELIHOOD_RERANK = "likelihood_rerank"
HUMAN_EVERYDAY_SOURCES = frozenset({"blendedskilltalk", "personachat"})
GATE300U_ROWS = 300
GATE600U_ROWS = 600
AAC_DIAGNOSTIC_ROWS = 75
STYLE_BAD_LIMIT = 5
GATE300U_SHA256 = "24bd75ec3f3369ef782e95935776e04b7b3db3c167af052fc40058d4b86f3f61"
GATE600U_SHA256 = "05c2471f4d3e28c7f60ec9b08f555976b43f82b1c5ea03fde92455d45cfb3371"
SEEN_GATE300_SHA256 = "ce450a546f23697c6fa5f8b8e7ce5be3ebacb0209642a3ff9550bd3c8a9cf5a1"
GATE_ID_DIGESTS = {
    300: "b24ee270c2dae2846eb5fe3f69276592b9fa2549e5213c2cdfe482c6a19987bb",
    600: "b0b63f0cf4300b1c2e7913a2771a92356af72ea041992e8f61681023e1ae5620",
}
EXPECTED_SOURCE_COUNTS = {
    300: {
        "soda": 110,
        "multiwoz22": 52,
        "taskmaster2": 42,
        "star": 32,
        "abcd": 24,
        "blendedskilltalk": 21,
        "personachat": 19,
    },
    600: {
        "soda": 220,
        "multiwoz22": 109,
        "taskmaster2": 80,
        "star": 54,
        "abcd": 57,
        "blendedskilltalk": 42,
        "personachat": 38,
    },
}
STUDENT_SYSTEM_TAG = "initials-v3-checkpoint-13252"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256.fullmatch(value))


def validate_teacher_identity(model_id: str, revision: str) -> None:
    if model_id != TEACHER_MODEL_ID or revision != TEACHER_REVISION:
        raise ValueError("the Friday teacher gate is pinned to google/gemma-4-26B-A4B-it at its approved revision")


def _input_hash(value: Any, name: str) -> str:
    if not isinstance(value, dict) or not _sha256(value.get("sha256")):
        raise GateVerdictRefused(f"teacher gate verdict lacks a sha256 for {name}")
    return str(value["sha256"])


class GateVerdictRefused(RuntimeError):
    """Raised when a downstream job is asked to use a teacher gate that did not pass."""


def _numeric(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def _require_recomputed_checks(decision: Mapping[str, Any], mode: str, checks: Mapping[str, Any]) -> None:
    """Require the verdict's Boolean checks to follow from its stored counts."""
    style = decision.get("style") if isinstance(decision.get("style"), dict) else {}
    bad_count = _numeric(style.get("bad_count"))
    expected: dict[str, bool] = {"style_bad_rows_at_most_5": bad_count is not None and bad_count <= STYLE_BAD_LIMIT}
    net_hits = _numeric(decision.get("net_hits"))
    if mode == BLIND_GENERATION:
        domains = decision.get("by_domain") if isinstance(decision.get("by_domain"), dict) else {}
        everyday = domains.get("everyday") if isinstance(domains.get("everyday"), dict) else {}
        service = domains.get("service") if isinstance(domains.get("service"), dict) else {}
        human = (
            decision.get("human_written_everyday") if isinstance(decision.get("human_written_everyday"), dict) else {}
        )
        non_soda = decision.get("non_soda") if isinstance(decision.get("non_soda"), dict) else {}
        absent = _numeric(decision.get("teacher_hits_absent_from_student_pool"))
        if human.get("rows") != 40 or non_soda.get("rows") != 190:
            raise GateVerdictRefused("teacher gate verdict has impossible human or non-SODA row counts")
        mcnemar_p = _numeric(decision.get("mcnemar_p"))
        everyday_net = _numeric(everyday.get("net_hits"))
        service_net = _numeric(service.get("net_hits"))
        human_net = _numeric(human.get("net_hits"))
        non_soda_net = _numeric(non_soda.get("net_hits"))
        expected.update(
            {
                "net_hits_at_least_plus_30": net_hits is not None and net_hits >= 30,
                "mcnemar_p_below_0_05": mcnemar_p is not None and mcnemar_p < 0.05,
                "everyday_net_at_least_plus_8": everyday_net is not None and everyday_net >= 8,
                "service_net_at_least_plus_8": service_net is not None and service_net >= 8,
                "human_written_everyday_net_not_negative": human_net is not None and human_net >= 0,
                "non_soda_net_at_least_plus_10": non_soda_net is not None and non_soda_net >= 10,
                "teacher_hits_absent_from_student_pool_at_least_15": absent is not None and absent >= 15,
            }
        )
    else:
        expected["scoring_test_net_hits_at_least_plus_72"] = net_hits is not None and net_hits >= 72
    for key, recomputed in expected.items():
        if checks.get(key) is not recomputed:
            raise GateVerdictRefused(f"teacher gate verdict check {key} does not follow from its stored counts")


def checked_teacher_gate_verdict(verdict: Mapping[str, Any], model_id: str, revision: str) -> dict[str, Any]:
    """Validate a finalized passing verdict and extract the data-generation prompt choice."""
    if model_id != TEACHER_MODEL_ID or revision != TEACHER_REVISION:
        raise GateVerdictRefused("teacher data generation is pinned to the approved teacher model and revision")
    if verdict.get("schema") != 2 or not str(verdict.get("run_name", "")):
        raise GateVerdictRefused("teacher gate verdict is not a schema-2 named run")
    decision = verdict.get("decision") if isinstance(verdict.get("decision"), dict) else {}
    if verdict.get("pass") is not True or decision.get("pass") is not True:
        raise GateVerdictRefused("teacher gate verdict is not a pass; refusing to generate teacher data")
    if verdict.get("status") != "complete":
        raise GateVerdictRefused("teacher gate verdict is not finalized; refusing to generate teacher data")
    gate_model = verdict.get("model") if isinstance(verdict.get("model"), dict) else {}
    if str(gate_model.get("id", "")) != TEACHER_MODEL_ID or str(gate_model.get("revision", "")) != TEACHER_REVISION:
        raise GateVerdictRefused("teacher gate was run for a different model or revision")

    mode = str(decision.get("mode", ""))
    measurement_kind = str(decision.get("measurement_kind", ""))
    blind_checks = {
        "net_hits_at_least_plus_30",
        "mcnemar_p_below_0_05",
        "everyday_net_at_least_plus_8",
        "service_net_at_least_plus_8",
        "human_written_everyday_net_not_negative",
        "non_soda_net_at_least_plus_10",
        "teacher_hits_absent_from_student_pool_at_least_15",
        "style_bad_rows_at_most_5",
    }
    rerank_checks = {"scoring_test_net_hits_at_least_plus_72", "style_bad_rows_at_most_5"}
    if mode == BLIND_GENERATION and measurement_kind == BLIND_GENERATION:
        expected_checks = blind_checks
        artifact_key = "blind_predictions"
        generation_key = "blind_exact"
        expected_fallback = False
    elif mode == LIKELIHOOD_RERANK and measurement_kind == "scoring_test":
        expected_checks = rerank_checks
        artifact_key = "fallback_rerank_predictions"
        generation_key = "likelihood_rerank"
        expected_fallback = True
    else:
        raise GateVerdictRefused("teacher gate verdict has an unknown measurement mode")
    checks = decision.get("checks") if isinstance(decision.get("checks"), dict) else {}
    if set(checks) != expected_checks or not all(value is True for value in checks.values()):
        raise GateVerdictRefused("teacher gate decision checks are missing, unexpected or false")
    _require_recomputed_checks(decision, mode, checks)

    inputs = verdict.get("input") if isinstance(verdict.get("input"), dict) else {}
    gate_hash = _input_hash(inputs.get("gate_rows"), "gate_rows")
    fallback_hash = _input_hash(inputs.get("fallback_rows"), "fallback_rows")
    _input_hash(inputs.get("student_exact"), "student_exact")
    _input_hash(inputs.get("student_pools"), "student_pools")
    if gate_hash != GATE300U_SHA256 or fallback_hash != GATE600U_SHA256:
        raise GateVerdictRefused("teacher gate verdict is not bound to the sealed unseen panels")

    artifacts = verdict.get("artifacts") if isinstance(verdict.get("artifacts"), dict) else {}
    _input_hash(artifacts.get(artifact_key), artifact_key)
    generation = verdict.get("generation") if isinstance(verdict.get("generation"), dict) else {}
    if generation.get("fallback_triggered") is not expected_fallback:
        raise GateVerdictRefused("teacher gate generation evidence does not match its measurement mode")
    evidence = generation.get(generation_key) if isinstance(generation.get(generation_key), dict) else {}
    if evidence.get("complete") is not True or evidence.get("rows_completed") != evidence.get("rows_total"):
        raise GateVerdictRefused("teacher gate generation evidence is incomplete")
    style = generation.get("style") if isinstance(generation.get("style"), dict) else {}
    if style.get("rows") != 50 or not _sha256(style.get("sample_sha256")):
        raise GateVerdictRefused("teacher gate style generation evidence is incomplete")
    if style.get("route") != HOSTED_STYLE_ROUTE or style.get("provider") != HOSTED_STYLE_PROVIDER:
        raise GateVerdictRefused("teacher gate style evidence is not the pinned hosted provider route")
    style_artifact_key = "repaired_style_sample" if style.get("prompt_repair") else "style_sample"
    style_artifact_hash = _input_hash(artifacts.get(style_artifact_key), style_artifact_key)
    decision_style = decision.get("style") if isinstance(decision.get("style"), dict) else {}
    if not _sha256(decision_style.get("sample_sha256")):
        raise GateVerdictRefused("teacher gate style review is not bound to a sample hash")
    if (
        str(style["sample_sha256"]) != style_artifact_hash
        or str(decision_style["sample_sha256"]) != style_artifact_hash
    ):
        raise GateVerdictRefused("teacher gate style sample hashes disagree")
    return {
        "run_name": str(verdict.get("run_name", "")),
        "mode": mode,
        "measurement_kind": measurement_kind,
        "net_hits": decision.get("net_hits"),
        "style_bad_count": decision_style.get("bad_count"),
        "prompt_repair": bool(style.get("prompt_repair")),
    }


def validation_domain(row: dict[str, Any]) -> str:
    """Return the row's own validation-domain label, without inferring everyday rows as AAC."""
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    value = str(meta.get("validation_domain") or meta.get("validation_domain_group") or "").strip().lower()
    if not value:
        raise ValueError(f"{row.get('id', '<missing id>')}: meta.validation_domain is required")
    return value


def validate_unseen_gate_rows(rows: Sequence[dict[str, Any]], expected_rows: int) -> dict[str, Any]:
    if len(rows) != expected_rows:
        raise ValueError(f"unseen gate rows must contain exactly {expected_rows} rows, got {len(rows)}")
    if expected_rows not in GATE_ID_DIGESTS:
        raise ValueError(f"unsupported unseen gate row count {expected_rows}")
    counts = Counter(validation_domain(row) for row in rows)
    if counts.get("aac"):
        raise ValueError("the unseen gate must not contain AAC rows")
    unexpected = sorted(set(counts) - {"everyday", "service"})
    if unexpected:
        raise ValueError(f"unexpected validation_domain labels: {unexpected}")
    half = expected_rows // 2
    if counts.get("everyday") != half or counts.get("service") != half:
        raise ValueError(f"unseen gate rows must be half everyday and half service, got {dict(counts)}")
    digest = hashlib.sha256((("\n".join(row_ids(rows))) + "\n").encode("utf-8")).hexdigest()
    if digest != GATE_ID_DIGESTS[expected_rows]:
        raise ValueError("unseen gate rows do not match the frozen id sequence")
    human_rows = sum(
        1 for row in rows if str((row.get("meta") or {}).get("source", "")).lower() in HUMAN_EVERYDAY_SOURCES
    )
    if human_rows != (40 if expected_rows == 300 else 80):
        raise ValueError(
            "unseen gate rows do not contain the frozen human-written everyday rows required by the source composition"
        )
    source_counts = Counter(str((row.get("meta") or {}).get("source", "")).lower() for row in rows)
    if dict(source_counts) != EXPECTED_SOURCE_COUNTS[expected_rows]:
        raise ValueError(f"unseen gate rows do not match the frozen source composition: {dict(source_counts)}")
    for index, row in enumerate(rows, 1):
        letters = str(row.get("letters", ""))
        if letters != letters_for(str(row.get("target", ""))):
            raise ValueError(f"{row.get('id', index)}: letters do not match the target")
        marker = "\n\nLetters:"
        prompt = str(row.get("prompt", ""))
        if marker not in prompt or prompt.split(marker, 1)[1].strip() != letters:
            raise ValueError(f"{row.get('id', index)}: prompt letters do not match the row letters")
    return {"rows": len(rows), "everyday_rows": counts["everyday"], "service_rows": counts["service"]}


def row_ids(rows: Sequence[dict[str, Any]], name: str = "rows") -> list[str]:
    ids = []
    seen = set()
    for index, row in enumerate(rows, 1):
        row_id = str(row.get("id", ""))
        if not row_id:
            raise ValueError(f"{name}:{index}: id is required")
        if row_id in seen:
            raise ValueError(f"{name}:{index}: duplicate id {row_id!r}")
        seen.add(row_id)
        ids.append(row_id)
    return ids


def _validate_hit_map(ids: Sequence[str], hits: Mapping[str, bool], name: str) -> None:
    expected = set(ids)
    actual = set(hits)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise ValueError(f"{name} does not pair exactly with the gate ids: missing={len(missing)}, extra={len(extra)}")
    bad = [row_id for row_id in ids if not isinstance(hits[row_id], bool)]
    if bad:
        raise ValueError(f"{name} must contain only booleans; first bad id {bad[0]!r}")


def paired_hit_stats(
    rows: Sequence[dict[str, Any]],
    teacher_hits: Mapping[str, bool],
    student_hits: Mapping[str, bool],
) -> dict[str, Any]:
    """Compute paired hit counts and the exact two-sided McNemar p-value."""
    ids = row_ids(rows)
    _validate_hit_map(ids, teacher_hits, "teacher hits")
    _validate_hit_map(ids, student_hits, "student hits")
    teacher_total = sum(1 for row_id in ids if teacher_hits[row_id])
    student_total = sum(1 for row_id in ids if student_hits[row_id])
    teacher_only = sum(1 for row_id in ids if teacher_hits[row_id] and not student_hits[row_id])
    student_only = sum(1 for row_id in ids if student_hits[row_id] and not teacher_hits[row_id])
    by_domain: dict[str, dict[str, int]] = {}
    for domain in sorted({validation_domain(row) for row in rows}):
        domain_ids = [str(row["id"]) for row in rows if validation_domain(row) == domain]
        teacher = sum(1 for row_id in domain_ids if teacher_hits[row_id])
        student = sum(1 for row_id in domain_ids if student_hits[row_id])
        by_domain[domain] = {
            "rows": len(domain_ids),
            "teacher_hits": teacher,
            "student_hits": student,
            "net_hits": teacher - student,
        }
    by_source: dict[str, dict[str, int]] = {}
    for source in sorted({str((row.get("meta") or {}).get("source", "")).lower() for row in rows}):
        source_ids = [
            str(row["id"]) for row in rows if str((row.get("meta") or {}).get("source", "")).lower() == source
        ]
        teacher = sum(1 for row_id in source_ids if teacher_hits[row_id])
        student = sum(1 for row_id in source_ids if student_hits[row_id])
        by_source[source] = {
            "rows": len(source_ids),
            "teacher_hits": teacher,
            "student_hits": student,
            "net_hits": teacher - student,
        }
    return {
        "rows": len(ids),
        "teacher_hits": teacher_total,
        "student_hits": student_total,
        "net_hits": teacher_total - student_total,
        "teacher_only": teacher_only,
        "student_only": student_only,
        "mcnemar_p": mcnemar_exact_two_sided(teacher_only, student_only),
        "by_domain": by_domain,
        "by_source": by_source,
    }


def _style_bad_count(
    style_review: Mapping[str, Any] | None, rows: Sequence[dict[str, Any]]
) -> tuple[int | None, str, str | None]:
    if style_review is None:
        return None, "missing", None
    if style_review.get("schema") != 1:
        raise ValueError("style review schema must be 1")
    sample_sha256 = style_review.get("sample_sha256")
    if not _sha256(sample_sha256):
        raise ValueError("style review must carry the 64-character sample_sha256")
    if not str(style_review.get("reviewer", "")).strip():
        raise ValueError("style review must name a reviewer")
    bad_count = style_review.get("bad_count")
    if not isinstance(bad_count, int) or isinstance(bad_count, bool) or bad_count < 0 or bad_count > 50:
        raise ValueError("style review bad_count must be an integer from 0 to 50")
    bad_row_ids = style_review.get("bad_row_ids", [])
    if bad_row_ids is None:
        bad_row_ids = []
    if not isinstance(bad_row_ids, list) or len(bad_row_ids) != bad_count:
        raise ValueError("style review bad_row_ids must be a list whose length equals bad_count")
    if len(set(bad_row_ids)) != len(bad_row_ids) or not all(isinstance(row_id, str) for row_id in bad_row_ids):
        raise ValueError("style review bad_row_ids must be unique strings")
    sample_rows = rows[:GATE300U_ROWS]
    valid_ids = {str(sample_rows[index]["id"]) for index in style_sample_indices(len(sample_rows), 50)}
    unknown = sorted(set(bad_row_ids) - valid_ids)
    if unknown:
        raise ValueError(f"style review names rows outside the style sample: {unknown[:3]}")
    return bad_count, "present", str(sample_sha256)


def evaluate_teacher_gate(
    rows: Sequence[dict[str, Any]],
    teacher_hits: Mapping[str, bool],
    student_hits: Mapping[str, bool],
    *,
    mode: str,
    student_pool_target_present: Mapping[str, bool] | None = None,
    style_review: Mapping[str, Any] | None = None,
    diagnostic: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply the round-ten teacher-gate decision rule to paired hit flags.

    The function is pure: it reads no files, network, model state or clock. ``mode`` is
    ``blind_generation`` for the 300-row exact-search comparison or ``likelihood_rerank``
    for the 600-row scoring fallback. The optional diagnostic is copied into the verdict
    but never participates in the pass decision.
    """
    if mode not in {BLIND_GENERATION, LIKELIHOOD_RERANK}:
        raise ValueError(f"mode must be {BLIND_GENERATION!r} or {LIKELIHOOD_RERANK!r}, got {mode!r}")
    expected_rows = GATE300U_ROWS if mode == BLIND_GENERATION else GATE600U_ROWS
    composition = validate_unseen_gate_rows(rows, expected_rows)
    stats = paired_hit_stats(rows, teacher_hits, student_hits)
    bad_count, style_status, style_sample_sha256 = _style_bad_count(style_review, rows)
    style_ok = bad_count is not None and bad_count <= STYLE_BAD_LIMIT

    human_rows = [
        row
        for row in rows
        if validation_domain(row) == "everyday"
        and str((row.get("meta") or {}).get("source", "")).lower() in HUMAN_EVERYDAY_SOURCES
    ]
    human_teacher = sum(1 for row in human_rows if teacher_hits[str(row["id"])])
    human_student = sum(1 for row in human_rows if student_hits[str(row["id"])])
    human_net = human_teacher - human_student
    human_ids = {str(row["id"]) for row in human_rows}
    non_soda_rows = [row for row in rows if validation_domain(row) == "service" or str(row["id"]) in human_ids]
    non_soda_teacher = sum(1 for row in non_soda_rows if teacher_hits[str(row["id"])])
    non_soda_student = sum(1 for row in non_soda_rows if student_hits[str(row["id"])])
    non_soda_net = non_soda_teacher - non_soda_student

    absent_teacher_hits = None
    if mode == BLIND_GENERATION:
        if student_pool_target_present is None:
            raise ValueError("student_pool_target_present is required for the blind-generation gate")
        ids = row_ids(rows)
        _validate_hit_map(ids, student_pool_target_present, "student pool membership")
        absent_teacher_hits = sum(
            1 for row_id in ids if teacher_hits[row_id] and not student_pool_target_present[row_id]
        )
        checks = {
            "net_hits_at_least_plus_30": stats["net_hits"] >= 30,
            "mcnemar_p_below_0_05": stats["mcnemar_p"] < 0.05,
            "everyday_net_at_least_plus_8": stats["by_domain"]["everyday"]["net_hits"] >= 8,
            "service_net_at_least_plus_8": stats["by_domain"]["service"]["net_hits"] >= 8,
            "human_written_everyday_net_not_negative": human_net >= 0,
            "non_soda_net_at_least_plus_10": non_soda_net >= 10,
            "teacher_hits_absent_from_student_pool_at_least_15": absent_teacher_hits >= 15,
            "style_bad_rows_at_most_5": style_ok,
        }
        measurement_kind = "blind_generation"
    else:
        checks = {
            "scoring_test_net_hits_at_least_plus_72": stats["net_hits"] >= 72,
            "style_bad_rows_at_most_5": style_ok,
        }
        measurement_kind = "scoring_test"

    diagnostic_out = None
    if diagnostic is not None:
        diagnostic_out = dict(diagnostic)
        diagnostic_out["decision_use"] = "diagnostic_only"
        diagnostic_out.setdefault("label", "rows the student trained on")

    return {
        "pass": all(checks.values()),
        "mode": mode,
        "measurement_kind": measurement_kind,
        "composition": composition,
        **stats,
        "human_written_everyday": {
            "rows": len(human_rows),
            "sources": sorted(HUMAN_EVERYDAY_SOURCES),
            "teacher_hits": human_teacher,
            "student_hits": human_student,
            "net_hits": human_net,
        },
        "non_soda": {
            "rows": len(non_soda_rows),
            "definition": "150 service rows plus the human-written everyday rows",
            "teacher_hits": non_soda_teacher,
            "student_hits": non_soda_student,
            "net_hits": non_soda_net,
        },
        "teacher_hits_absent_from_student_pool": absent_teacher_hits,
        "style": {
            "status": style_status,
            "bad_count": bad_count,
            "bad_limit": STYLE_BAD_LIMIT,
            "sample_sha256": style_sample_sha256,
            "pass": style_ok,
        },
        "checks": checks,
        "aac_diagnostic": diagnostic_out,
    }


def artifact_rows_by_id(
    artifact_rows: Sequence[dict[str, Any]], expected_ids: Sequence[str], name: str, *, allow_extra: bool = False
) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    duplicates = []
    for index, row in enumerate(artifact_rows, 1):
        row_id = str(row.get("id", ""))
        if not row_id:
            raise ValueError(f"{name}:{index}: id is required")
        if row_id in by_id:
            duplicates.append(row_id)
            continue
        by_id[row_id] = row
    missing = sorted(set(expected_ids) - set(by_id))
    extra = sorted(set(by_id) - set(expected_ids))
    if duplicates or missing or (extra and not allow_extra):
        raise ValueError(
            f"{name} does not pair exactly with the gate ids: "
            f"duplicates={len(duplicates)}, missing={len(missing)}, extra={len(extra)}"
        )
    return by_id


def prediction_hit_map(
    rows: Sequence[dict[str, Any]],
    artifact_rows: Sequence[dict[str, Any]],
    name: str,
    *,
    allow_extra: bool = False,
    require_letter_valid: bool = True,
) -> dict[str, bool]:
    """Recompute exact top-3 hits from grid-artifact rows paired by id."""
    ids = row_ids(rows)
    artifacts = artifact_rows_by_id(artifact_rows, ids, name, allow_extra=allow_extra)
    for row_id in ids:
        ranked = artifacts[row_id].get("ranked")
        if not isinstance(ranked, list):
            raise ValueError(f"{name}:{row_id}: ranked must be a list")
        bad = [entry for entry in ranked if not isinstance(entry, dict) or not isinstance(entry.get("text"), str)]
        if bad:
            raise ValueError(f"{name}:{row_id}: ranked entries must be objects with string text")
        letters = str(rows[ids.index(row_id)]["letters"])
        invalid = [str(entry["text"]) for entry in ranked if not strict_letters_match(str(entry["text"]), letters)]
        if require_letter_valid and invalid:
            raise ValueError(f"{name}:{row_id}: ranked entry does not satisfy the row letters: {invalid[0]!r}")
    return {
        row_id: exact_at_k(
            str(rows[index]["target"]), ranked_from_prediction(artifacts[row_id], str(rows[index]["letters"])), 3
        )
        for index, row_id in enumerate(ids)
    }


def pool_target_membership(
    rows: Sequence[dict[str, Any]],
    pool_artifact_rows: Sequence[dict[str, Any]],
    *,
    expected_draws: int | None = 128,
    name: str = "student pool artifact",
) -> dict[str, bool]:
    """Read whether each target appears in the student's sampled draws in grid-artifact format."""
    ids = row_ids(rows)
    artifacts = artifact_rows_by_id(pool_artifact_rows, ids, name, allow_extra=True)
    membership = {}
    wanted = {str(row["id"]): normalize_words(str(row["target"])) for row in rows}
    for row_id in ids:
        artifact = artifacts[row_id]
        draws = artifact.get("draws")
        if not isinstance(draws, list):
            raise ValueError(f"{name}:{row_id}: raw draws are required")
        if expected_draws is not None and len(draws) != expected_draws:
            raise ValueError(f"{name}:{row_id}: expected {expected_draws} draws, got {len(draws)}")
        computed = any(normalize_words(str(draw)) == wanted[row_id] for draw in draws)
        pool = artifact.get("pool") if isinstance(artifact.get("pool"), dict) else {}
        samples = int(pool.get("samples", 0) or 0)
        if expected_draws is not None and samples != expected_draws:
            raise ValueError(f"{name}:{row_id}: expected a {expected_draws}-draw pool, got {samples}")
        if "target_in_pool" in pool and bool(pool["target_in_pool"]) != computed:
            raise ValueError(f"{name}:{row_id}: pool.target_in_pool disagrees with the raw draws")
        membership[row_id] = computed
    return membership


def _artifact_common_checks(row: dict[str, Any], artifact: dict[str, Any], row_id: str, name: str) -> None:
    if str(artifact.get("system", "")) != STUDENT_SYSTEM_TAG:
        raise ValueError(f"{name}:{row_id}: system is not {STUDENT_SYSTEM_TAG}")
    if str(artifact.get("prompt_sha256", "")) != sha256_text(str(row["prompt"])):
        raise ValueError(f"{name}:{row_id}: prompt hash does not match the sealed row")
    if str(artifact.get("target_sha256", "")) != sha256_text(str(row["target"])):
        raise ValueError(f"{name}:{row_id}: target hash does not match the sealed row")
    if not isinstance(artifact.get("scores"), dict):
        raise ValueError(f"{name}:{row_id}: scores must be an object")


def validate_student_exact_artifact(
    rows: Sequence[dict[str, Any]], artifact_rows: Sequence[dict[str, Any]], name: str = "student exact artifact"
) -> None:
    """Validate the frozen student identity and exact-search metadata before the teacher comparison."""
    ids = row_ids(rows)
    artifacts = artifact_rows_by_id(artifact_rows, ids, name, allow_extra=True)
    for row_id in ids:
        row = rows[ids.index(row_id)]
        artifact = artifacts[row_id]
        _artifact_common_checks(row, artifact, row_id, name)
        if artifact.get("failed"):
            raise ValueError(f"{name}:{row_id}: exact-search row failed and must not be used as a teacher input")
        candidates = artifact.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"{name}:{row_id}: exact-search artifact must have a non-empty candidate list")
        pool = artifact.get("pool") if isinstance(artifact.get("pool"), dict) else {}
        if any(pool.get(key) != 0 for key in ("samples", "letter_valid_samples", "letter_mismatch_samples")):
            raise ValueError(f"{name}:{row_id}: exact-search pool sample counts must all be zero")
        if artifact.get("draws") != []:
            raise ValueError(f"{name}:{row_id}: exact-search artifact must have empty draws")
        sampler = artifact.get("sampler") if isinstance(artifact.get("sampler"), dict) else {}
        if sampler.get("draws") != 0 or sampler.get("exact_constraint") is not True:
            raise ValueError(f"{name}:{row_id}: sampler metadata is not exact constrained search")
        beam = artifact.get("beam") if isinstance(artifact.get("beam"), dict) else {}
        if int(beam.get("beam_width", 0) or 0) != 32:
            raise ValueError(f"{name}:{row_id}: beam width must be the frozen width 32")
        decode = artifact.get("decode") if isinstance(artifact.get("decode"), dict) else {}
        if decode.get("mode") != "beam" or decode.get("letter_mismatches") != 0:
            raise ValueError(f"{name}:{row_id}: decode metadata is not zero-mismatch beam search")
        rank = artifact.get("rank") if isinstance(artifact.get("rank"), dict) else {}
        if rank.get("mode") != "seqlogprob":
            raise ValueError(f"{name}:{row_id}: rank mode must be seqlogprob")


def validate_student_pool_artifact(
    rows: Sequence[dict[str, Any]], artifact_rows: Sequence[dict[str, Any]], name: str = "student pool artifact"
) -> None:
    """Validate the frozen student identity and 128-draw sampling metadata before pool use."""
    ids = row_ids(rows)
    artifacts = artifact_rows_by_id(artifact_rows, ids, name, allow_extra=True)
    for row_id in ids:
        row = rows[ids.index(row_id)]
        artifact = artifacts[row_id]
        _artifact_common_checks(row, artifact, row_id, name)
        sampler = artifact.get("sampler") if isinstance(artifact.get("sampler"), dict) else {}
        if int(sampler.get("draws", 0) or 0) != 128 or int(sampler.get("seed", 0) or 0) != 42:
            raise ValueError(f"{name}:{row_id}: sampler must be seed 42 with 128 draws")
        if float(sampler.get("temperature", 0.0) or 0.0) != 1.0 or float(sampler.get("top_p", 0.0) or 0.0) != 1.0:
            raise ValueError(f"{name}:{row_id}: sampler must use temperature 1.0 and top_p 1.0")
        decode = artifact.get("decode") if isinstance(artifact.get("decode"), dict) else {}
        if decode.get("mode") != "filter":
            raise ValueError(f"{name}:{row_id}: decode mode must be filter")
        rank = artifact.get("rank") if isinstance(artifact.get("rank"), dict) else {}
        if rank.get("mode") != "seqlogprob":
            raise ValueError(f"{name}:{row_id}: rank mode must be seqlogprob")


def unique_pool_texts(artifact_row: dict[str, Any]) -> list[str]:
    """Return normalized-text-deduplicated student draws in first-seen order."""
    draws = artifact_row.get("draws")
    if not isinstance(draws, list):
        candidates = artifact_row.get("candidates")
        if not isinstance(candidates, list):
            return []
        draws = [str(row.get("text", "")) if isinstance(row, dict) else str(row) for row in candidates]
    seen = set()
    texts = []
    for draw in draws:
        text = " ".join(str(draw).strip().split())
        key = normalize_words(text)
        if not key or key in seen:
            continue
        seen.add(key)
        texts.append(text)
    return texts


def aac_diagnostic(
    rows: Sequence[dict[str, Any]],
    teacher_hits: Mapping[str, bool],
    student_hits: Mapping[str, bool],
) -> dict[str, Any]:
    """Compute the non-deciding comparison on rows explicitly labelled AAC."""
    aac_rows = [row for row in rows if validation_domain(row) == "aac"]
    if len(aac_rows) != AAC_DIAGNOSTIC_ROWS:
        raise ValueError(f"the seen-gate AAC diagnostic must contain exactly 75 rows, got {len(aac_rows)}")
    return {
        **paired_hit_stats(aac_rows, teacher_hits, student_hits),
        "label": "rows the student trained on",
        "decision_use": "diagnostic_only",
    }


def evenly_spaced_indices(row_count: int, sample_count: int) -> list[int]:
    if row_count < sample_count or sample_count <= 0:
        raise ValueError("row_count must be at least sample_count, and sample_count must be positive")
    return sorted({(index * (row_count - 1)) // (sample_count - 1) for index in range(sample_count)})


def style_sample_indices(row_count: int, sample_count: int = 50) -> list[int]:
    indices = evenly_spaced_indices(row_count, sample_count)
    if len(indices) != sample_count:
        raise AssertionError("evenly spaced sample indices are not unique")
    return indices


def projection_seconds(elapsed_seconds: float, completed_rows: int, total_rows: int) -> float:
    if completed_rows <= 0 or total_rows <= 0:
        raise ValueError("completed_rows and total_rows must be positive")
    return elapsed_seconds * total_rows / completed_rows


def completion_ids_for_scoring(tokenizer: Any, text: str, end_token_id: int) -> list[int]:
    ids = [int(token) for token in tokenizer.encode(str(text), add_special_tokens=False)]
    if not ids:
        raise ValueError("candidate text tokenized to zero tokens")
    return [*ids, int(end_token_id)]


def rerank_candidates_by_teacher(
    target: str,
    pool_texts: Sequence[str],
    scores: Sequence[float],
) -> list[dict[str, Any]]:
    """Combine student draws plus the gold sentence into score-ranked candidate rows."""
    if len(pool_texts) != len(scores):
        raise ValueError("pool texts and teacher scores must have the same length")
    rows = []
    wanted = normalize_words(target)
    seen = set()
    for index, (text, score) in enumerate(zip(pool_texts, scores, strict=True)):
        normalized = normalize_words(text)
        if normalized in seen:
            continue
        seen.add(normalized)
        rows.append(
            {
                "text": text,
                "count": 1,
                "first_draw": index,
                "logprob": float(score),
                "gold_injected": normalized == wanted,
            }
        )
    rows.sort(key=lambda row: (-float(row["logprob"]), int(row["first_draw"]), str(row["text"])))
    for index, row in enumerate(rows):
        row["rank"] = index + 1
        row["votes"] = row["count"]
        row["letter_fit"] = 0
    return rows
