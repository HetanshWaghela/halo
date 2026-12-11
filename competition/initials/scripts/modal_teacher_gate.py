"""Modal launcher for the Friday teacher gate."""

import gc
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import modal

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.initials.evaluation.decoding import max_tokens_for_letters  # noqa: E402
from competition.initials.evaluation.jsonl import (  # noqa: E402
    canonical_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    write_json,
)
from competition.initials.evaluation.scoring import score_item  # noqa: E402
from competition.initials.evaluation.text_units import normalize_words  # noqa: E402
from competition.initials.scripts.modal_teacher_common import (  # noqa: E402
    VOLUME_ROOT,
    copy_payload,
    deprioritize_modal_client_path,
    jsonl_payload,
    payload_hash,
    read_payload,
    teacher_image,
    teacher_volume,
    write_row,
)
from competition.initials.teacher.core import (  # noqa: E402
    H100_HOUR_USD,
    REPLY_PRIOR_SYSTEM,
    TEACHER_MODEL_ID,
    TEACHER_REVISION,
    CapExceeded,
    CostCap,
    conversation_block_from_prompt,
    encode_rendered_prompt,
    end_turn_token_id,
    exact_beam_ranked,
    file_info,
    normalize_panel_rows,
    render_chat_prompt,
    reply_prior_messages,
)
from competition.initials.teacher.gate import (  # noqa: E402
    BLIND_GENERATION,
    GATE300U_ROWS,
    GATE300U_SHA256,
    GATE600U_ROWS,
    GATE600U_SHA256,
    LIKELIHOOD_RERANK,
    SEEN_GATE300_SHA256,
    aac_diagnostic,
    artifact_rows_by_id,
    completion_ids_for_scoring,
    evaluate_teacher_gate,
    pool_target_membership,
    prediction_hit_map,
    projection_seconds,
    rerank_candidates_by_teacher,
    row_ids,
    unique_pool_texts,
    validate_student_exact_artifact,
    validate_student_pool_artifact,
    validate_teacher_identity,
    validate_unseen_gate_rows,
    validation_domain,
)
from competition.initials.teacher.hosted_style import (  # noqa: E402
    HOSTED_MAX_TOKENS,
    HOSTED_PROVIDER,
    HOSTED_ROUTE,
    HOSTED_TEMPERATURE,
    HOSTED_TOP_P,
    validate_hosted_style_rows,
)

app = modal.App("initials-teacher-gate")
volume = teacher_volume()
image = teacher_image()

PROJECTION_CHECK_ROWS = 25
PROJECTION_LIMIT_SECONDS = 35 * 60
GATE_CAP_SECONDS = int(4.50 * 3600 / H100_HOUR_USD)


def _require_payload_hash(payload: dict[str, Any], expected: str, name: str) -> None:
    actual = payload_hash(payload)
    if actual != expected:
        raise ValueError(f"{name} sha256 mismatch: expected {expected}, got {actual or '<unavailable>'}")


def _complete_generation_evidence(verdict: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    generation = verdict.get("generation") if isinstance(verdict.get("generation"), dict) else {}
    if generation.get("fallback_triggered"):
        return "fallback_rerank_predictions", generation.get("likelihood_rerank") or {}
    return "blind_predictions", generation.get("blind_exact") or {}


def _require_finalizable_run(output_dir: Path, verdict: dict[str, Any]) -> str:
    if verdict.get("status") != "style_review_required":
        raise ValueError("only a completed generation waiting for style review can be finalized")
    artifact_key, evidence = _complete_generation_evidence(verdict)
    if evidence.get("complete") is not True or evidence.get("rows_completed") != evidence.get("rows_total"):
        raise ValueError("generation evidence is incomplete; refusing to finalize stale artifacts")
    generation = verdict.get("generation") if isinstance(verdict.get("generation"), dict) else {}
    style = generation.get("style") if isinstance(generation.get("style"), dict) else {}
    if style.get("rows") not in (0, 50):
        raise ValueError("the style generation state is malformed; refusing to finalize")
    artifacts = verdict.get("artifacts") if isinstance(verdict.get("artifacts"), dict) else {}
    if artifact_key not in artifacts:
        raise ValueError("required prediction artifact metadata is missing")
    active_style_key = "repaired_style_sample" if style.get("prompt_repair") else "style_sample"
    if style.get("rows") == 50 and active_style_key not in artifacts:
        raise ValueError("the active style sample artifact metadata is missing")
    for key, info in artifacts.items():
        filename = str((info or {}).get("path", ""))
        expected = str((info or {}).get("sha256", ""))
        path = output_dir / filename
        if not filename or not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"artifact {key} is missing or changed after generation")
    if style.get("rows") == 50:
        style_path = output_dir / str((artifacts.get(active_style_key) or {}).get("path", ""))
        if not style_path.is_file():
            raise ValueError("the active style sample artifact file is missing")
        sample_hash = sha256_file(style_path)
        if style.get("sample_sha256") != sample_hash:
            raise ValueError("generation style evidence does not match the active style sample")
        return sample_hash
    return ""


def _prompt_integrity(tokenizer: Any, rendered_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rendered_rows:
        return {"rows": 0}
    bos_id = getattr(tokenizer, "bos_token_id", None)
    lengths = [len(row["prompt_ids"]) for row in rendered_rows]
    double_bos = 0
    missing_initial_bos = 0
    if isinstance(bos_id, int) and bos_id >= 0:
        for row in rendered_rows:
            ids = row["prompt_ids"]
            if len(ids) >= 2 and ids[0] == bos_id and ids[1] == bos_id:
                double_bos += 1
            if not ids or ids[0] != bos_id:
                missing_initial_bos += 1
    joined = "".join(row["rendered"] for row in rendered_rows)
    return {
        "rows": len(rendered_rows),
        "prompt_tokens_min": min(lengths),
        "prompt_tokens_mean": sum(lengths) / len(lengths),
        "prompt_tokens_max": max(lengths),
        "double_bos_rows": double_bos,
        "missing_initial_bos_rows": missing_initial_bos,
        "rendered_sha256": hashlib.sha256(joined.encode("utf-8")).hexdigest(),
        "first_prompt_prefix": rendered_rows[0]["rendered"][:120],
        "first_prompt_suffix": rendered_rows[0]["rendered"][-120:],
    }


def _render_rows(
    tokenizer: Any,
    rows: list[dict[str, Any]],
    template_kwargs: dict[str, Any],
    *,
    system_text: str,
    label: str,
) -> list[dict[str, Any]]:
    rendered_rows = []
    for row in rows:
        conversation = conversation_block_from_prompt(row["prompt"])
        messages = reply_prior_messages(conversation, system_text)
        rendered = render_chat_prompt(tokenizer, messages, template_kwargs=template_kwargs)
        prompt_ids = encode_rendered_prompt(tokenizer, rendered)
        rendered_rows.append(
            {
                "id": row["id"],
                "conversation": conversation,
                "messages": messages,
                "rendered": rendered,
                "prompt_ids": prompt_ids,
                "prompt_sha256": sha256_text(rendered),
            }
        )
    integrity = _prompt_integrity(tokenizer, rendered_rows)
    if integrity.get("double_bos_rows"):
        raise ValueError(f"{label}: chat rendering produced a doubled beginning-of-sequence token")
    return rendered_rows


def _load_exact_model(model_id: str, revision: str, trust_remote_code: bool) -> Any:
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    kwargs = {
        "revision": revision or None,
        "trust_remote_code": trust_remote_code,
        "low_cpu_mem_usage": True,
        "device_map": {"": 0},
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, **kwargs)
    except TypeError as error:
        if "dtype" not in str(error):
            raise
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, **kwargs)
    model.eval()
    return model


def _run_exact_rows(
    rows: list[dict[str, Any]],
    rendered_rows: list[dict[str, Any]],
    output_path: Path,
    *,
    model: Any,
    tokenizer: Any,
    device: Any,
    beam_width: int,
    cap: CostCap,
    projection_check: bool,
    label: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from competition.initials.evaluation.beam_search import constrained_beam_search  # noqa: PLC0415
    from competition.initials.evaluation.letter_fsa import LetterFSA  # noqa: PLC0415

    end_token_id = end_turn_token_id(tokenizer)
    fsa = LetterFSA(tokenizer, end_token_id)
    predictions = []
    started = time.monotonic()
    fallback_triggered = False
    projection = None
    with open(output_path, "w", encoding="utf-8") as handle:
        for index, (row, rendered) in enumerate(zip(rows, rendered_rows, strict=True), 1):
            cap.check(f"{label} exact search before row {index}")
            row_started = time.monotonic()
            candidates, search_stats = constrained_beam_search(
                model,
                tokenizer,
                rendered["prompt_ids"],
                row["letters"],
                beam_width,
                max_tokens_for_letters(row["letters"]),
                fsa=fsa,
                device=device,
                return_stats=True,
                deadline_check=lambda index=index: cap.check(f"{label} exact search inside row {index}"),
            )
            cap.check(f"{label} exact search after row {index}")
            ranked_all = exact_beam_ranked(candidates)
            ranked = ranked_all[:3]
            scores = score_item(row["target"], ranked)
            prediction = {
                "id": row["id"],
                "system": "teacher-exact-search",
                "letters": row["letters"],
                "target_sha256": sha256_text(row["target"]),
                "draws": [],
                "ranked": ranked,
                "candidates": ranked_all,
                "scores": scores,
                "hit_exact_words@3": bool(scores["exact_words@3"]),
                "prompt_sha256": rendered["prompt_sha256"],
                "decode": {"mode": "beam", "letter_mismatches": 0, "filter_fallback": False},
                "beam": {
                    **search_stats,
                    "beam_width": beam_width,
                    "returned_candidates": len(ranked_all),
                    "max_new_tokens": max_tokens_for_letters(row["letters"]),
                    "end_token_id": end_token_id,
                    "wall_seconds": time.monotonic() - row_started,
                },
            }
            predictions.append(prediction)
            write_row(handle, prediction)
            if index % 25 == 0 or index == len(rows):
                volume.commit()
            elapsed = time.monotonic() - started
            if projection_check and index == PROJECTION_CHECK_ROWS:
                projection = projection_seconds(elapsed, index, len(rows))
                print(f"exact_projection_rows={len(rows)} seconds={projection:.1f} elapsed={elapsed:.1f}", flush=True)
                if projection > PROJECTION_LIMIT_SECONDS:
                    fallback_triggered = True
                    break
            if index % 25 == 0 or index == len(rows):
                print(
                    f"{label} exact rows={index}/{len(rows)} elapsed={elapsed:.1f}s cap_remaining={cap.remaining():.1f}s",
                    flush=True,
                )
    stats = {
        "rows_completed": len(predictions),
        "rows_total": len(rows),
        "complete": len(predictions) == len(rows) and not fallback_triggered,
        "wall_seconds": time.monotonic() - started,
        "beam_width": beam_width,
        "end_token_id": end_token_id,
        "projection_check_rows": PROJECTION_CHECK_ROWS if projection_check else None,
        "projection_limit_seconds": PROJECTION_LIMIT_SECONDS if projection_check else None,
        "projected_seconds_for_total": projection,
        "fallback_triggered": fallback_triggered,
    }
    return predictions, stats


def _fallback_texts(row: dict[str, Any], pool_artifact: dict[str, Any]) -> list[str]:
    texts = list(unique_pool_texts(pool_artifact))
    target_key = normalize_words(row["target"])
    if target_key and all(normalize_words(text) != target_key for text in texts):
        texts.append(row["target"])
    if not texts:
        raise ValueError(f"{row['id']}: fallback candidate pool is empty")
    return texts


def _run_likelihood_rerank(
    rows: list[dict[str, Any]],
    rendered_rows: list[dict[str, Any]],
    pool_artifact_rows: list[dict[str, Any]],
    output_path: Path,
    *,
    model: Any,
    tokenizer: Any,
    device: Any,
    batch_size: int,
    cap: CostCap,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from competition.initials.evaluation.beam_search import batched_sequence_logprobs  # noqa: PLC0415

    if batch_size <= 0:
        raise ValueError("rerank batch_size must be positive")
    ids = row_ids(rows)
    pool_artifacts = artifact_rows_by_id(pool_artifact_rows, ids, "fallback student pools")
    end_token_id = end_turn_token_id(tokenizer)
    predictions = []
    started = time.monotonic()
    scored_candidates = 0
    with open(output_path, "w", encoding="utf-8") as handle:
        for index, (row, rendered) in enumerate(zip(rows, rendered_rows, strict=True), 1):
            cap.check(f"fallback rerank before row {index}")
            row_started = time.monotonic()
            texts = _fallback_texts(row, pool_artifacts[row["id"]])
            completion_ids = [completion_ids_for_scoring(tokenizer, text, end_token_id) for text in texts]
            scores = batched_sequence_logprobs(
                model,
                rendered["prompt_ids"],
                completion_ids,
                device=device,
                batch_size=batch_size,
                deadline_check=lambda index=index: cap.check(f"fallback rerank inside row {index}"),
            )
            cap.check(f"fallback rerank after row {index}")
            ranked_all = rerank_candidates_by_teacher(row["target"], texts, scores)
            ranked = ranked_all[:3]
            item_scores = score_item(row["target"], ranked)
            prediction = {
                "id": row["id"],
                "system": "teacher-likelihood-rerank",
                "letters": row["letters"],
                "target_sha256": sha256_text(row["target"]),
                "draws": [],
                "ranked": ranked,
                "candidates": ranked_all,
                "scores": item_scores,
                "hit_exact_words@3": bool(item_scores["exact_words@3"]),
                "prompt_sha256": rendered["prompt_sha256"],
                "rerank": {
                    "measurement_kind": "scoring_test",
                    "student_pool_candidates": len(texts),
                    "gold_injected": any(bool(candidate["gold_injected"]) for candidate in ranked_all),
                    "batch_size": batch_size,
                    "wall_seconds": time.monotonic() - row_started,
                },
            }
            predictions.append(prediction)
            write_row(handle, prediction)
            scored_candidates += len(texts)
            if index % 25 == 0 or index == len(rows):
                volume.commit()
                elapsed = time.monotonic() - started
                print(
                    f"fallback rerank rows={index}/{len(rows)} elapsed={elapsed:.1f}s "
                    f"cap_remaining={cap.remaining():.1f}s",
                    flush=True,
                )
    stats = {
        "rows_completed": len(predictions),
        "rows_total": len(rows),
        "complete": len(predictions) == len(rows),
        "wall_seconds": time.monotonic() - started,
        "scored_candidates": scored_candidates,
        "batch_size": batch_size,
        "measurement_kind": "scoring_test",
    }
    return predictions, stats


def _json_object_payload(payload: dict[str, Any] | None, name: str) -> dict[str, Any] | None:
    if payload is None:
        return None
    text = str(payload.get("text") or "")
    if not text and payload.get("remote_path"):
        path = Path(str(payload["remote_path"]))
        if not path.is_file():
            raise FileNotFoundError(f"{name} is not available on the run volume: {path}")
        text = path.read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"{name} is not valid JSON: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{name} must contain one JSON object")
    return value


def _decision_from_artifacts(
    rows: list[dict[str, Any]],
    teacher_artifact_rows: list[dict[str, Any]],
    student_artifact_rows: list[dict[str, Any]],
    *,
    mode: str,
    student_pool_rows: list[dict[str, Any]] | None,
    style_review: dict[str, Any] | None,
    diagnostic: dict[str, Any] | None,
) -> dict[str, Any]:
    teacher_hits = prediction_hit_map(
        rows,
        teacher_artifact_rows,
        "teacher predictions",
        require_letter_valid=mode == BLIND_GENERATION,
    )
    student_hits = prediction_hit_map(rows, student_artifact_rows, "student predictions", allow_extra=True)
    membership = None
    if mode == BLIND_GENERATION:
        if student_pool_rows is None:
            raise ValueError("student pool rows are required for the blind gate")
        membership = pool_target_membership(rows, student_pool_rows)
    return evaluate_teacher_gate(
        rows,
        teacher_hits,
        student_hits,
        mode=mode,
        student_pool_target_present=membership,
        style_review=style_review,
        diagnostic=diagnostic,
    )


def _copy_optional_payload(payload: dict[str, Any] | None, path: Path) -> dict[str, Any] | None:
    return copy_payload(payload, path) if payload is not None else None


def _input_rows(path: Path) -> list[dict[str, Any]]:
    return normalize_panel_rows(read_jsonl(path), str(path))


def _input_path(input_dir: Path, info: dict[str, Any] | None, default_name: str) -> Path:
    if not info:
        raise ValueError(f"missing copied input for {default_name}")
    path = input_dir / str(info["copied_to"]) if info.get("copied_to") else Path(str(info.get("path") or ""))
    if not path.is_file():
        raise FileNotFoundError(f"input for {default_name} is not available: {path}")
    expected_hash = str(info.get("sha256") or "")
    if expected_hash and sha256_file(path) != expected_hash:
        raise ValueError(f"input for {default_name} changed after the gate started: {path}")
    return path


def _copy_hosted_style_sample(output_dir: Path, payload: dict[str, Any], prompt_repair: bool) -> Path:
    if not payload:
        raise ValueError("the hosted style sample is required for finalization")
    filename = "style-sample-hosted-repair.jsonl" if prompt_repair else "style-sample-hosted.jsonl"
    target = output_dir / filename
    if payload.get("text"):
        target.write_text(str(payload["text"]), encoding="utf-8")
    else:
        source = Path(str(payload.get("remote_path", "")))
        if not source.is_file():
            raise FileNotFoundError(f"hosted style sample is not available on the run volume: {source}")
        target.write_bytes(source.read_bytes())
    expected = payload_hash(payload)
    if sha256_file(target) != expected:
        raise ValueError("hosted style sample changed while it was copied into the run directory")
    return target


def _bind_hosted_style_sample(
    output_dir: Path,
    verdict: dict[str, Any],
    rows: list[dict[str, Any]],
    style_sample_payload: dict[str, Any],
    *,
    prompt_repair: bool,
) -> str:
    sample_path = _copy_hosted_style_sample(output_dir, style_sample_payload, prompt_repair)
    sample_rows = read_jsonl(sample_path)
    usage = validate_hosted_style_rows(sample_rows, rows, prompt_repair=prompt_repair)
    sample_hash = sha256_file(sample_path)
    generation = verdict.setdefault("generation", {})
    prior_style = generation.get("style") if isinstance(generation.get("style"), dict) else {}
    if prior_style:
        generation.setdefault("style_h100_diagnostic", prior_style)
    artifacts = verdict.setdefault("artifacts", {})
    if not isinstance(artifacts, dict):
        raise ValueError("verdict artifacts are malformed")
    if prompt_repair:
        if generation.get("style_repair_attempted") or prior_style.get("prompt_repair"):
            raise ValueError("the one allowed style prompt repair has already been used")
        if prior_style.get("rows") != 50:
            raise ValueError("style repair requires the primary 50-row style sample to exist first")
        if "repaired_style_sample" in artifacts:
            raise ValueError("a repaired style sample artifact is already bound")
        generation["style_primary"] = prior_style
        generation["style_repair_attempted"] = True
        artifact_key = "repaired_style_sample"
    else:
        if prior_style.get("prompt_repair"):
            raise ValueError("a repaired run cannot be finalized with the primary style sample")
        if "style_sample" in artifacts:
            artifacts["local_style_sample_diagnostic"] = artifacts["style_sample"]
        artifact_key = "style_sample"
    artifacts[artifact_key] = file_info(sample_path)
    generation["style"] = {
        "rows": usage["rows"],
        "sample_sha256": sample_hash,
        "prompt_repair": prompt_repair,
        "route": HOSTED_ROUTE,
        "provider": HOSTED_PROVIDER,
        "max_new_tokens": HOSTED_MAX_TOKENS,
        "temperature": HOSTED_TEMPERATURE,
        "top_p": HOSTED_TOP_P,
        "usage": {key: usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
    }
    verdict["artifacts"] = artifacts
    verdict["generation"] = generation
    return sample_hash


def _score_existing_run(
    output_dir: Path,
    style_review: dict[str, Any] | None,
    style_sample_payload: dict[str, Any] | None = None,
    *,
    style_prompt_repair: bool = False,
) -> dict[str, Any]:
    verdict_path = output_dir / "verdict.json"
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    _require_finalizable_run(output_dir, verdict)
    input_dir = output_dir / "inputs"
    input_info = verdict.get("input") or {}
    generation = verdict.get("generation") or {}
    fallback = bool(generation.get("fallback_triggered"))
    gate_rows = _input_rows(_input_path(input_dir, input_info.get("gate_rows"), "gate300u.jsonl"))
    active_sample_hash = _bind_hosted_style_sample(
        output_dir,
        verdict,
        gate_rows,
        style_sample_payload or {},
        prompt_repair=style_prompt_repair,
    )
    if style_review is not None and style_review.get("sample_sha256") != active_sample_hash:
        raise ValueError("style review is not bound to the hosted style sample")
    if fallback:
        rows = _input_rows(_input_path(input_dir, input_info.get("fallback_rows"), "gate600u.jsonl"))
        teacher_rows = read_jsonl(output_dir / "teacher-rerank-scoring-predictions.jsonl")
        pool_rows = read_jsonl(_input_path(input_dir, input_info.get("student_pools"), "student-pools.jsonl"))
        decision = _decision_from_artifacts(
            rows,
            teacher_rows,
            pool_rows,
            mode=LIKELIHOOD_RERANK,
            student_pool_rows=None,
            style_review=style_review,
            diagnostic=verdict.get("aac_diagnostic"),
        )
    else:
        rows = _input_rows(_input_path(input_dir, input_info.get("gate_rows"), "gate300u.jsonl"))
        teacher_rows = read_jsonl(output_dir / "teacher-blind-top3-predictions.jsonl")
        student_rows = read_jsonl(_input_path(input_dir, input_info.get("student_exact"), "student-exact.jsonl"))
        pool_rows = read_jsonl(_input_path(input_dir, input_info.get("student_pools"), "student-pools.jsonl"))
        decision = _decision_from_artifacts(
            rows,
            teacher_rows,
            student_rows,
            mode=BLIND_GENERATION,
            student_pool_rows=pool_rows,
            style_review=style_review,
            diagnostic=verdict.get("aac_diagnostic"),
        )
    verdict["decision"] = decision
    verdict["pass"] = bool(decision["pass"])
    verdict["status"] = "complete"
    verdict["style_review_finalized_unix"] = time.time()
    write_json(verdict_path, verdict)
    volume.commit()
    return verdict


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=GATE_CAP_SECONDS + 300)
def teacher_gate(
    gate_payload: dict[str, Any],
    student_exact_payload: dict[str, Any],
    student_pool_payload: dict[str, Any],
    fallback_rows_payload: dict[str, Any],
    *,
    run_name: str,
    model_id: str,
    revision: str,
    trust_remote_code: bool,
    template_kwargs_json: str,
    beam_width: int,
    rerank_batch_size: int,
    max_seconds: float,
    max_cost_usd: float,
    smoke: bool,
    smoke_rows: int,
    diagnostic_rows_payload: dict[str, Any] | None = None,
    diagnostic_student_exact_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    deprioritize_modal_client_path()
    started = time.monotonic()
    cap = CostCap(max_seconds=max_seconds, max_cost_usd=max_cost_usd)
    output_dir = VOLUME_ROOT / "teacher-gate" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    input_dir = output_dir / "inputs"
    blind_path = output_dir / "teacher-blind-top3-predictions.jsonl"
    diagnostic_path = output_dir / "teacher-aac-diagnostic-predictions.jsonl"
    rerank_path = output_dir / "teacher-rerank-scoring-predictions.jsonl"
    verdict_path = output_dir / "verdict.json"
    error = None
    verdict: dict[str, Any] = {
        "schema": 2,
        "run_name": run_name,
        "status": "running",
        "pass": False,
        "model": {"id": model_id, "revision": revision, "trust_remote_code": trust_remote_code},
        "created_unix": time.time(),
    }
    model = None
    try:
        validate_teacher_identity(model_id, revision)
        if smoke and not 1 <= smoke_rows <= 25:
            raise ValueError("smoke_rows must be from 1 to 25")
        if beam_width <= 0:
            raise ValueError("beam_width must be positive")
        _require_payload_hash(gate_payload, GATE300U_SHA256, "gate300u rows")
        _require_payload_hash(fallback_rows_payload, GATE600U_SHA256, "gate600u rows")
        rows = normalize_panel_rows(jsonl_payload(gate_payload, "gate300u rows"), "gate300u rows")
        validate_unseen_gate_rows(rows, GATE300U_ROWS)
        student_exact_rows = jsonl_payload(student_exact_payload, "student exact predictions")
        student_pool_rows = jsonl_payload(student_pool_payload, "student pool predictions")
        validate_student_exact_artifact(rows, student_exact_rows, "student exact predictions")
        validate_student_pool_artifact(rows, student_pool_rows, "student pool predictions")
        student_hits = prediction_hit_map(rows, student_exact_rows, "student exact predictions", allow_extra=True)
        pool_membership = pool_target_membership(rows, student_pool_rows)
        fallback_rows = normalize_panel_rows(jsonl_payload(fallback_rows_payload, "gate600u rows"), "gate600u rows")
        validate_unseen_gate_rows(fallback_rows, GATE600U_ROWS)
        if row_ids(fallback_rows)[:GATE300U_ROWS] != row_ids(rows):
            raise ValueError("the first 300 gate600u ids must be the gate300u ids in the same order")
        if fallback_rows[:GATE300U_ROWS] != rows:
            raise ValueError("the first 300 gate600u rows must match the gate300u rows exactly")
        artifact_rows_by_id(student_pool_rows, row_ids(fallback_rows), "student pool predictions", allow_extra=True)
        validate_student_pool_artifact(fallback_rows, student_pool_rows, "student pool predictions")
        pool_target_membership(fallback_rows, student_pool_rows)

        diagnostic_rows = None
        aac_rows = None
        diagnostic_student_rows = None
        if diagnostic_rows_payload is not None or diagnostic_student_exact_payload is not None:
            if diagnostic_rows_payload is None or diagnostic_student_exact_payload is None:
                raise ValueError("the AAC diagnostic needs both rows and student exact predictions")
            _require_payload_hash(diagnostic_rows_payload, SEEN_GATE300_SHA256, "seen gate300 rows")
            diagnostic_rows = normalize_panel_rows(
                jsonl_payload(diagnostic_rows_payload, "seen gate300 rows"), "seen gate300 rows"
            )
            aac_rows = [row for row in diagnostic_rows if validation_domain(row) == "aac"]
            diagnostic_student_rows = jsonl_payload(
                diagnostic_student_exact_payload, "diagnostic student exact predictions"
            )
            if len(aac_rows) != 75:
                raise ValueError(f"the seen gate300 input must contain exactly 75 AAC rows, got {len(aac_rows)}")
            validate_student_exact_artifact(aac_rows, diagnostic_student_rows, "diagnostic student exact predictions")
            prediction_hit_map(
                aac_rows, diagnostic_student_rows, "diagnostic student exact predictions", allow_extra=True
            )

        verdict["input"] = {
            "gate_rows": copy_payload(gate_payload, input_dir / "gate300u.jsonl"),
            "student_exact": copy_payload(student_exact_payload, input_dir / "student-exact.jsonl"),
            "student_pools": copy_payload(student_pool_payload, input_dir / "student-pools.jsonl"),
            "fallback_rows": copy_payload(fallback_rows_payload, input_dir / "gate600u.jsonl"),
            "diagnostic_rows": _copy_optional_payload(diagnostic_rows_payload, input_dir / "seen-gate300.jsonl"),
            "diagnostic_student_exact": _copy_optional_payload(
                diagnostic_student_exact_payload, input_dir / "diagnostic-student-exact.jsonl"
            ),
        }
        template_kwargs = json.loads(template_kwargs_json or "{}")
        if not isinstance(template_kwargs, dict):
            raise ValueError("template_kwargs_json must decode to an object")
        style_review = None

        import torch  # noqa: PLC0415
        from transformers import AutoTokenizer  # noqa: PLC0415

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available on the teacher gate worker")
        device = torch.device("cuda:0")
        tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision or None, trust_remote_code=trust_remote_code
        )
        end_token_id = end_turn_token_id(tokenizer)
        prompt_info: dict[str, Any] = {"end_token_id": end_token_id, "template_kwargs": template_kwargs}
        exact_rows = rows[:smoke_rows] if smoke else rows
        exact_rendered = _render_rows(
            tokenizer, exact_rows, template_kwargs, system_text=REPLY_PRIOR_SYSTEM, label="blind gate"
        )
        prompt_info["blind_gate"] = _prompt_integrity(tokenizer, exact_rendered)
        fallback_rendered = _render_rows(
            tokenizer, fallback_rows, template_kwargs, system_text=REPLY_PRIOR_SYSTEM, label="fallback rerank"
        )
        prompt_info["fallback_rerank"] = _prompt_integrity(tokenizer, fallback_rendered)
        diagnostic_rendered = None
        if aac_rows is not None:
            diagnostic_rendered = _render_rows(
                tokenizer, aac_rows, template_kwargs, system_text=REPLY_PRIOR_SYSTEM, label="AAC diagnostic"
            )
            prompt_info["aac_diagnostic"] = _prompt_integrity(tokenizer, diagnostic_rendered)
        verdict["prompt_integrity"] = prompt_info

        cap.check("before teacher model load")
        model = _load_exact_model(model_id, revision, trust_remote_code)
        cap.check("after teacher model load")

        if smoke:
            blind_predictions, blind_stats = _run_exact_rows(
                exact_rows,
                exact_rendered,
                blind_path,
                model=model,
                tokenizer=tokenizer,
                device=device,
                beam_width=beam_width,
                cap=cap,
                projection_check=False,
                label="gate300u-smoke",
            )
            verdict["generation"] = {
                "style": {"rows": 0, "prompt_repair": False},
                "blind_exact": blind_stats,
                "fallback_triggered": False,
            }
            verdict["smoke"] = {
                "rows": len(exact_rows),
                "complete": bool(blind_stats["complete"]),
                "decision_use": "operational smoke only; never finalizable",
            }
            verdict["status"] = "smoke_complete" if blind_stats["complete"] else "error"
        else:
            blind_predictions, blind_stats = _run_exact_rows(
                rows,
                exact_rendered,
                blind_path,
                model=model,
                tokenizer=tokenizer,
                device=device,
                beam_width=beam_width,
                cap=cap,
                projection_check=True,
                label="gate300u",
            )
            generation: dict[str, Any] = {
                "style": {
                    "rows": 0,
                    "prompt_repair": False,
                    "route": "pending_hf_inference_providers",
                    "provider": HOSTED_PROVIDER,
                },
                "blind_exact": blind_stats,
                "fallback_triggered": bool(blind_stats["fallback_triggered"]),
            }
            diagnostic_result = None
            diagnostic_stats = None
            decision = None
            if blind_stats["fallback_triggered"]:
                rerank_predictions, rerank_stats = _run_likelihood_rerank(
                    fallback_rows,
                    fallback_rendered,
                    student_pool_rows,
                    rerank_path,
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    batch_size=rerank_batch_size,
                    cap=cap,
                )
                generation["likelihood_rerank"] = rerank_stats
                if not rerank_stats["complete"]:
                    raise RuntimeError("fallback likelihood rerank did not complete all 600 rows")
                decision = _decision_from_artifacts(
                    fallback_rows,
                    rerank_predictions,
                    student_pool_rows,
                    mode=LIKELIHOOD_RERANK,
                    student_pool_rows=None,
                    style_review=style_review,
                    diagnostic=None,
                )
            else:
                if not blind_stats["complete"]:
                    raise RuntimeError("blind exact generation did not complete all 300 rows")
                if aac_rows is not None and diagnostic_rendered is not None and diagnostic_student_rows is not None:
                    diagnostic_predictions, diagnostic_stats = _run_exact_rows(
                        aac_rows,
                        diagnostic_rendered,
                        diagnostic_path,
                        model=model,
                        tokenizer=tokenizer,
                        device=device,
                        beam_width=beam_width,
                        cap=cap,
                        projection_check=False,
                        label="aac-diagnostic",
                    )
                    generation["aac_diagnostic"] = diagnostic_stats
                    if diagnostic_stats["complete"]:
                        diagnostic_teacher_hits = prediction_hit_map(
                            aac_rows, diagnostic_predictions, "teacher AAC diagnostic predictions"
                        )
                        diagnostic_student_hits = prediction_hit_map(
                            aac_rows, diagnostic_student_rows, "student AAC diagnostic predictions", allow_extra=True
                        )
                        diagnostic_result = aac_diagnostic(aac_rows, diagnostic_teacher_hits, diagnostic_student_hits)
                decision = _decision_from_artifacts(
                    rows,
                    blind_predictions,
                    student_exact_rows,
                    mode=BLIND_GENERATION,
                    student_pool_rows=student_pool_rows,
                    style_review=style_review,
                    diagnostic=diagnostic_result,
                )
                decision["student_hits_precheck"] = sum(student_hits.values())
                decision["student_pool_targets_present"] = sum(pool_membership.values())
            verdict["generation"] = generation
            verdict["decision"] = decision
            verdict["aac_diagnostic"] = diagnostic_result
            verdict["pass"] = bool(decision["pass"])
            verdict["status"] = "complete" if style_review is not None else "style_review_required"
    except CapExceeded as exc:
        error = {"type": "cap_exceeded", "message": str(exc)}
        verdict["status"] = "cap_exceeded"
    except Exception as exc:  # the verdict is the operator-facing failure record
        error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc(limit=8)}
        verdict["status"] = "error"
    finally:
        del model
        gc.collect()
        try:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - cleanup must not mask the gate result
            pass
    elapsed = time.monotonic() - started
    artifacts = {}
    for key, path in (
        ("blind_predictions", blind_path),
        ("fallback_rerank_predictions", rerank_path),
        ("aac_diagnostic_predictions", diagnostic_path),
    ):
        if path.is_file():
            artifacts[key] = file_info(path)
    verdict["error"] = error
    verdict["cost"] = {
        **cap.snapshot(),
        "elapsed_seconds_including_output": elapsed,
        "estimated_cost_usd_including_output": elapsed * H100_HOUR_USD / 3600.0,
        "estimated_billed_seconds": math.ceil(elapsed),
    }
    verdict["artifacts"] = artifacts
    write_json(verdict_path, verdict)
    volume.commit()
    print(
        canonical_json({"verdict": str(verdict_path), "status": verdict["status"], "pass": verdict["pass"]}),
        flush=True,
    )
    return verdict


@app.function(image=image, cpu=1.0, memory=4096, volumes={"/mnt/halo": volume}, timeout=10 * 60)
def repair_teacher_style(run_name: str) -> dict[str, Any]:
    """Reopen a completed style-only failure for the one hosted prompt repair."""
    deprioritize_modal_client_path()
    output_dir = VOLUME_ROOT / "teacher-gate" / run_name
    verdict_path = output_dir / "verdict.json"
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    if verdict.get("status") != "complete":
        raise RuntimeError("style repair requires a finalized primary style review")
    generation = verdict.get("generation") if isinstance(verdict.get("generation"), dict) else {}
    style = generation.get("style") if isinstance(generation.get("style"), dict) else {}
    artifacts = verdict.get("artifacts") if isinstance(verdict.get("artifacts"), dict) else {}
    if generation.get("style_repair_attempted") or style.get("prompt_repair"):
        raise RuntimeError("the one allowed teacher style prompt repair has already been used")
    if style.get("rows") != 50 or style.get("route") != HOSTED_ROUTE or style.get("provider") != HOSTED_PROVIDER:
        raise RuntimeError("style repair requires a completed hosted primary style sample")
    if "style_sample" not in artifacts:
        raise RuntimeError("the primary hosted style artifact is missing")
    decision = verdict.get("decision") if isinstance(verdict.get("decision"), dict) else {}
    checks = decision.get("checks") if isinstance(decision.get("checks"), dict) else {}
    non_style = {key: value for key, value in checks.items() if key != "style_bad_rows_at_most_5"}
    if not non_style or not all(value is True for value in non_style.values()):
        raise RuntimeError("style repair is allowed only when every accuracy check already passes")
    if checks.get("style_bad_rows_at_most_5") is not False:
        raise RuntimeError("style repair is allowed only after the primary style check fails")
    artifact_info = artifacts.get("style_sample") or {}
    artifact_path = output_dir / str(artifact_info.get("path", ""))
    if not artifact_path.is_file() or sha256_file(artifact_path) != str(artifact_info.get("sha256", "")):
        raise RuntimeError("the primary hosted style artifact changed after finalization")
    verdict["primary_style_decision"] = decision
    verdict["decision"] = None
    verdict["pass"] = False
    verdict["status"] = "style_review_required"
    verdict["style_repair_reopened_unix"] = time.time()
    write_json(verdict_path, verdict)
    volume.commit()
    print(canonical_json({"verdict": str(verdict_path), "status": verdict["status"]}), flush=True)
    return verdict


@app.function(image=image, cpu=1.0, memory=4096, volumes={"/mnt/halo": volume}, timeout=10 * 60)
def finalize_teacher_gate(
    run_name: str,
    style_review_payload: dict[str, Any],
    style_sample_payload: dict[str, Any],
    *,
    style_prompt_repair: bool,
) -> dict[str, Any]:
    deprioritize_modal_client_path()
    style_review = _json_object_payload(style_review_payload, "style review")
    if style_review is None:
        raise ValueError("a completed style review is required")
    output_dir = VOLUME_ROOT / "teacher-gate" / run_name
    verdict = _score_existing_run(
        output_dir,
        style_review,
        style_sample_payload,
        style_prompt_repair=style_prompt_repair,
    )
    print(canonical_json({"verdict": str(output_dir / "verdict.json"), "pass": verdict["pass"]}), flush=True)
    return verdict


@app.local_entrypoint()
def main(
    gate_rows: str = "",
    student_exact: str = "",
    student_pools: str = "",
    fallback_rows: str = "",
    run_name: str = "teacher-gate-v1",
    model_id: str = TEACHER_MODEL_ID,
    revision: str = TEACHER_REVISION,
    trust_remote_code: bool = False,
    template_kwargs_json: str = "{}",
    style_prompt_repair: bool = False,
    beam_width: int = 32,
    rerank_batch_size: int = 16,
    max_seconds: float = GATE_CAP_SECONDS,
    max_cost_usd: float = 4.50,
    smoke: bool = False,
    smoke_rows: int = 5,
    diagnostic_rows: str = "",
    diagnostic_student_exact: str = "",
    style_review: str = "",
    style_sample: str = "",
    finalize_only: bool = False,
    repair_style_only: bool = False,
) -> None:
    validate_teacher_identity(model_id, revision)
    if finalize_only:
        verdict = finalize_teacher_gate.remote(
            run_name,
            read_payload(style_review, "style-review"),
            read_payload(style_sample, "style-sample"),
            style_prompt_repair=style_prompt_repair,
        )
    elif repair_style_only:
        verdict = repair_teacher_style.remote(run_name)
    else:
        verdict = teacher_gate.remote(
            read_payload(gate_rows, "gate-rows"),
            read_payload(student_exact, "student-exact"),
            read_payload(student_pools, "student-pools"),
            read_payload(fallback_rows, "fallback-rows"),
            run_name=run_name,
            model_id=model_id,
            revision=revision,
            trust_remote_code=trust_remote_code,
            template_kwargs_json=template_kwargs_json,
            beam_width=beam_width,
            rerank_batch_size=rerank_batch_size,
            max_seconds=max_seconds,
            max_cost_usd=max_cost_usd,
            smoke=smoke,
            smoke_rows=smoke_rows,
            diagnostic_rows_payload=read_payload(diagnostic_rows, "diagnostic-rows") if diagnostic_rows else None,
            diagnostic_student_exact_payload=read_payload(diagnostic_student_exact, "diagnostic-student-exact")
            if diagnostic_student_exact
            else None,
        )
    print(json.dumps({"status": verdict["status"], "pass": verdict["pass"], "cost": verdict.get("cost")}, indent=2))
    if verdict["status"] in {"error", "cap_exceeded"}:
        raise SystemExit(1)
