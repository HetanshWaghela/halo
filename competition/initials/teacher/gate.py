"""Pure decision logic and artifact readers for the teacher gate."""

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from competition.initials.evaluation.scoring import exact_at_k
from competition.initials.evaluation.text_units import normalize_words
from competition.initials.teacher.core import mcnemar_exact_two_sided, ranked_from_prediction

BLIND_GENERATION = "blind_generation"
LIKELIHOOD_RERANK = "likelihood_rerank"
HUMAN_EVERYDAY_SOURCES = frozenset({"blendedskilltalk", "personachat"})
GATE300U_ROWS = 300
GATE600U_ROWS = 600
AAC_DIAGNOSTIC_ROWS = 75
STYLE_BAD_LIMIT = 5


class GateVerdictRefused(RuntimeError):
    """Raised when a downstream job is asked to use a teacher gate that did not pass."""


def checked_teacher_gate_verdict(verdict: Mapping[str, Any], model_id: str, revision: str) -> dict[str, Any]:
    """Validate a finalized passing verdict and extract the data-generation prompt choice."""
    decision = verdict.get("decision") if isinstance(verdict.get("decision"), dict) else {}
    if verdict.get("pass") is not True or not decision.get("pass"):
        raise GateVerdictRefused("teacher gate verdict is not a pass; refusing to generate teacher data")
    if verdict.get("status") != "complete":
        raise GateVerdictRefused("teacher gate verdict is not finalized; refusing to generate teacher data")
    gate_model = verdict.get("model") if isinstance(verdict.get("model"), dict) else {}
    if str(gate_model.get("id", "")) != model_id or str(gate_model.get("revision", "")) != revision:
        raise GateVerdictRefused("teacher gate was run for a different model or revision")
    generation = verdict.get("generation") if isinstance(verdict.get("generation"), dict) else {}
    style = generation.get("style") if isinstance(generation.get("style"), dict) else {}
    decision_style = decision.get("style") if isinstance(decision.get("style"), dict) else {}
    return {
        "run_name": str(verdict.get("run_name", "")),
        "mode": str(decision.get("mode", "")),
        "measurement_kind": str(decision.get("measurement_kind", "")),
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
    counts = Counter(validation_domain(row) for row in rows)
    if counts.get("aac"):
        raise ValueError("the unseen gate must not contain AAC rows")
    unexpected = sorted(set(counts) - {"everyday", "service"})
    if unexpected:
        raise ValueError(f"unexpected validation_domain labels: {unexpected}")
    half = expected_rows // 2
    if counts.get("everyday") != half or counts.get("service") != half:
        raise ValueError(f"unseen gate rows must be half everyday and half service, got {dict(counts)}")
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


def _style_bad_count(style_review: Mapping[str, Any] | None) -> tuple[int | None, str]:
    if style_review is None:
        return None, "missing"
    bad_count = style_review.get("bad_count")
    if not isinstance(bad_count, int) or isinstance(bad_count, bool) or bad_count < 0 or bad_count > 50:
        raise ValueError("style review bad_count must be an integer from 0 to 50")
    bad_row_ids = style_review.get("bad_row_ids", [])
    if bad_row_ids is None:
        bad_row_ids = []
    if not isinstance(bad_row_ids, list) or len(bad_row_ids) != bad_count:
        raise ValueError("style review bad_row_ids must be a list whose length equals bad_count")
    return bad_count, "present"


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
    bad_count, style_status = _style_bad_count(style_review)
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
        "teacher_hits_absent_from_student_pool": absent_teacher_hits,
        "style": {
            "status": style_status,
            "bad_count": bad_count,
            "bad_limit": STYLE_BAD_LIMIT,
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
    rows: Sequence[dict[str, Any]], artifact_rows: Sequence[dict[str, Any]], name: str, *, allow_extra: bool = False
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
        if isinstance(draws, list):
            if expected_draws is not None and len(draws) != expected_draws:
                raise ValueError(f"{name}:{row_id}: expected {expected_draws} draws, got {len(draws)}")
            membership[row_id] = any(normalize_words(str(draw)) == wanted[row_id] for draw in draws)
            continue
        pool = artifact.get("pool") if isinstance(artifact.get("pool"), dict) else {}
        samples = int(pool.get("samples", 0) or 0)
        if expected_draws is not None and samples != expected_draws:
            raise ValueError(f"{name}:{row_id}: expected a {expected_draws}-draw pool, got {samples}")
        if "target_in_pool" not in pool:
            raise ValueError(f"{name}:{row_id}: neither draws nor pool.target_in_pool is present")
        membership[row_id] = bool(pool["target_in_pool"])
    return membership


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
