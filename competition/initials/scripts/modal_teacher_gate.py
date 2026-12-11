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
    read_payload,
    teacher_image,
    teacher_volume,
    write_row,
)
from competition.initials.teacher.core import (  # noqa: E402
    H100_HOUR_USD,
    REPLY_PRIOR_SYSTEM,
    REPLY_PRIOR_SYSTEM_REPAIRED,
    TEACHER_MODEL_ID,
    TEACHER_REVISION,
    CapExceeded,
    CostCap,
    clean_candidate_text,
    conversation_block_from_prompt,
    encode_rendered_prompt,
    end_turn_token_id,
    exact_beam_ranked,
    file_info,
    normalize_panel_rows,
    render_chat_prompt,
    reply_prior_messages,
    strip_empty_thought_prefix,
    teacher_stop_token_ids,
)
from competition.initials.teacher.gate import (  # noqa: E402
    BLIND_GENERATION,
    GATE300U_ROWS,
    GATE600U_ROWS,
    LIKELIHOOD_RERANK,
    aac_diagnostic,
    artifact_rows_by_id,
    completion_ids_for_scoring,
    evaluate_teacher_gate,
    pool_target_membership,
    prediction_hit_map,
    projection_seconds,
    rerank_candidates_by_teacher,
    row_ids,
    style_sample_indices,
    unique_pool_texts,
    validate_unseen_gate_rows,
    validation_domain,
)

app = modal.App("initials-teacher-gate")
volume = teacher_volume()
image = teacher_image()

PROJECTION_CHECK_ROWS = 25
PROJECTION_LIMIT_SECONDS = 35 * 60
GATE_CAP_SECONDS = int(4.50 * 3600 / H100_HOUR_USD)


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


def _write_style_template(path: Path, sample_path: Path) -> None:
    write_json(
        path,
        {
            "schema": 1,
            "sample_sha256": file_info(sample_path)["sha256"],
            "bad_count": None,
            "bad_row_ids": [],
            "reviewer": "",
            "notes": "Mark wrong-speaker replies, assistant boilerplate, thought or markup leaks, and unusable text.",
        },
    )


def _run_style_sample(
    rows: list[dict[str, Any]],
    rendered_rows: list[dict[str, Any]],
    output_path: Path,
    template_path: Path,
    *,
    model: Any,
    tokenizer: Any,
    device: Any,
    seed: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    cap: CostCap,
    prompt_repair: bool = False,
) -> dict[str, Any]:
    import torch  # noqa: PLC0415

    if len(rows) != len(rendered_rows):
        raise ValueError("style rows and rendered prompts do not align")
    stop_ids = teacher_stop_token_ids(tokenizer)
    started = time.monotonic()
    written = 0
    with open(output_path, "w", encoding="utf-8") as handle:
        for index, (row, rendered) in enumerate(zip(rows, rendered_rows, strict=True), 1):
            cap.check(f"style reply {index}")
            torch.manual_seed(seed + index)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + index)
            input_ids = torch.tensor([rendered["prompt_ids"]], dtype=torch.long, device=device)
            generate_kwargs = {
                "input_ids": input_ids,
                "max_new_tokens": max_new_tokens,
                "do_sample": temperature > 0,
                "eos_token_id": stop_ids,
                "pad_token_id": stop_ids[0],
                "use_cache": True,
            }
            if temperature > 0:
                generate_kwargs["temperature"] = temperature
                generate_kwargs["top_p"] = top_p
            with torch.inference_mode():
                generated = model.generate(**generate_kwargs)
            generated_token_count = int(generated.shape[-1] - len(rendered["prompt_ids"]))
            completion_ids = generated[0, len(rendered["prompt_ids"]) :].detach().cpu().tolist()
            while completion_ids and completion_ids[-1] in stop_ids:
                completion_ids.pop()
            try:
                raw_text = tokenizer.decode(
                    completion_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
            except TypeError:
                raw_text = tokenizer.decode(completion_ids, skip_special_tokens=False)
            reply = clean_candidate_text(strip_empty_thought_prefix(raw_text))
            write_row(
                handle,
                {
                    "id": row["id"],
                    "source": str((row.get("meta") or {}).get("source", "")),
                    "validation_domain": validation_domain(row),
                    "conversation": rendered["conversation"],
                    "reply": reply,
                    "raw_text": raw_text,
                    "completion_tokens": generated_token_count,
                    "prompt_sha256": rendered["prompt_sha256"],
                },
            )
            written += 1
    volume.commit()
    _write_style_template(template_path, output_path)
    volume.commit()
    return {
        "rows": written,
        "wall_seconds": time.monotonic() - started,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "stop_token_ids": stop_ids,
        "prompt_repair": prompt_repair,
    }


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
            )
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
            )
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
    teacher_hits = prediction_hit_map(rows, teacher_artifact_rows, "teacher predictions")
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


def _score_existing_run(output_dir: Path, style_review: dict[str, Any] | None) -> dict[str, Any]:
    verdict_path = output_dir / "verdict.json"
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    input_dir = output_dir / "inputs"
    input_info = verdict.get("input") or {}
    generation = verdict.get("generation") or {}
    fallback = bool(generation.get("fallback_triggered"))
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


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=GATE_CAP_SECONDS)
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
    style_prompt_repair: bool,
    seed: int,
    beam_width: int,
    rerank_batch_size: int,
    style_max_new_tokens: int,
    style_temperature: float,
    style_top_p: float,
    max_seconds: float,
    max_cost_usd: float,
    diagnostic_rows_payload: dict[str, Any] | None = None,
    diagnostic_student_exact_payload: dict[str, Any] | None = None,
    style_review_payload: dict[str, Any] | None = None,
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
    style_path = output_dir / "style-sample.jsonl"
    style_template_path = output_dir / "style-review-template.json"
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
        if not model_id.strip() or not revision.strip():
            raise ValueError("a pinned teacher model_id and revision are required")
        if beam_width <= 0:
            raise ValueError("beam_width must be positive")
        rows = normalize_panel_rows(jsonl_payload(gate_payload, "gate300u rows"), "gate300u rows")
        validate_unseen_gate_rows(rows, GATE300U_ROWS)
        student_exact_rows = jsonl_payload(student_exact_payload, "student exact predictions")
        student_pool_rows = jsonl_payload(student_pool_payload, "student pool predictions")
        student_hits = prediction_hit_map(rows, student_exact_rows, "student exact predictions", allow_extra=True)
        pool_membership = pool_target_membership(rows, student_pool_rows)
        fallback_rows = normalize_panel_rows(jsonl_payload(fallback_rows_payload, "gate600u rows"), "gate600u rows")
        validate_unseen_gate_rows(fallback_rows, GATE600U_ROWS)
        if row_ids(fallback_rows)[:GATE300U_ROWS] != row_ids(rows):
            raise ValueError("the first 300 gate600u ids must be the gate300u ids in the same order")
        if fallback_rows[:GATE300U_ROWS] != rows:
            raise ValueError("the first 300 gate600u rows must match the gate300u rows exactly")
        artifact_rows_by_id(student_pool_rows, row_ids(fallback_rows), "student pool predictions", allow_extra=True)
        pool_target_membership(fallback_rows, student_pool_rows)

        diagnostic_rows = None
        aac_rows = None
        diagnostic_student_rows = None
        if diagnostic_rows_payload is not None or diagnostic_student_exact_payload is not None:
            if diagnostic_rows_payload is None or diagnostic_student_exact_payload is None:
                raise ValueError("the AAC diagnostic needs both rows and student exact predictions")
            diagnostic_rows = normalize_panel_rows(
                jsonl_payload(diagnostic_rows_payload, "seen gate300 rows"), "seen gate300 rows"
            )
            aac_rows = [row for row in diagnostic_rows if validation_domain(row) == "aac"]
            diagnostic_student_rows = jsonl_payload(
                diagnostic_student_exact_payload, "diagnostic student exact predictions"
            )
            if len(aac_rows) != 75:
                raise ValueError(f"the seen gate300 input must contain exactly 75 AAC rows, got {len(aac_rows)}")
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
        style_review = _json_object_payload(style_review_payload, "style review")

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
        exact_rendered = _render_rows(
            tokenizer, rows, template_kwargs, system_text=REPLY_PRIOR_SYSTEM, label="blind gate"
        )
        prompt_info["blind_gate"] = _prompt_integrity(tokenizer, exact_rendered)
        fallback_rendered = _render_rows(
            tokenizer, fallback_rows, template_kwargs, system_text=REPLY_PRIOR_SYSTEM, label="fallback rerank"
        )
        prompt_info["fallback_rerank"] = _prompt_integrity(tokenizer, fallback_rendered)
        style_indices = style_sample_indices(len(rows), 50)
        style_rows = [rows[index] for index in style_indices]
        style_system = REPLY_PRIOR_SYSTEM_REPAIRED if style_prompt_repair else REPLY_PRIOR_SYSTEM
        style_rendered = _render_rows(
            tokenizer, style_rows, template_kwargs, system_text=style_system, label="style sample"
        )
        prompt_info["style_sample"] = _prompt_integrity(tokenizer, style_rendered)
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

        style_stats = _run_style_sample(
            style_rows,
            style_rendered,
            style_path,
            style_template_path,
            model=model,
            tokenizer=tokenizer,
            device=device,
            seed=seed,
            max_new_tokens=style_max_new_tokens,
            temperature=style_temperature,
            top_p=style_top_p,
            cap=cap,
            prompt_repair=style_prompt_repair,
        )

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
            "style": style_stats,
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
        ("style_sample", style_path),
        ("style_review_template", style_template_path),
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


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=30 * 60)
def repair_teacher_style(
    run_name: str,
    *,
    seed: int,
    style_max_new_tokens: int,
    style_temperature: float,
    style_top_p: float,
    max_seconds: float,
    max_cost_usd: float,
) -> dict[str, Any]:
    """Regenerate only the 50-reply style sample with the one allowed repaired prompt."""
    deprioritize_modal_client_path()
    started = time.monotonic()
    output_dir = VOLUME_ROOT / "teacher-gate" / run_name
    verdict_path = output_dir / "verdict.json"
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    generation = verdict.get("generation") if isinstance(verdict.get("generation"), dict) else {}
    style = generation.get("style") if isinstance(generation.get("style"), dict) else {}
    if generation.get("style_repair_attempted") or style.get("prompt_repair"):
        raise RuntimeError("the one allowed teacher style prompt repair has already been used")
    blind_complete = bool((generation.get("blind_exact") or {}).get("complete")) and not generation.get(
        "fallback_triggered"
    )
    rerank_complete = bool((generation.get("likelihood_rerank") or {}).get("complete"))
    if not (blind_complete or rerank_complete):
        raise RuntimeError("style repair requires a completed generation pass to preserve")
    prior_elapsed = float((verdict.get("cost") or {}).get("elapsed_seconds_including_output") or 0.0)
    cap = CostCap(max_seconds=max_seconds, max_cost_usd=max_cost_usd, elapsed_offset=prior_elapsed)
    cap.check("before style repair input load")
    input_dir = output_dir / "inputs"
    input_info = verdict.get("input") or {}
    rows = _input_rows(_input_path(input_dir, input_info.get("gate_rows"), "gate300u.jsonl"))
    validate_unseen_gate_rows(rows, GATE300U_ROWS)
    indices = style_sample_indices(len(rows), 50)
    sample_rows = [rows[index] for index in indices]
    prompt_info = verdict.get("prompt_integrity") if isinstance(verdict.get("prompt_integrity"), dict) else {}
    template_kwargs = (
        prompt_info.get("template_kwargs") if isinstance(prompt_info.get("template_kwargs"), dict) else {}
    )
    model = None
    error = None
    try:
        import torch  # noqa: PLC0415
        from transformers import AutoTokenizer  # noqa: PLC0415

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available on the teacher style repair worker")
        device = torch.device("cuda:0")
        model_info = verdict.get("model") if isinstance(verdict.get("model"), dict) else {}
        model_id = str(model_info.get("id", ""))
        revision = str(model_info.get("revision", ""))
        trust_remote_code = bool(model_info.get("trust_remote_code"))
        tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision or None, trust_remote_code=trust_remote_code
        )
        rendered = _render_rows(
            tokenizer,
            sample_rows,
            template_kwargs,
            system_text=REPLY_PRIOR_SYSTEM_REPAIRED,
            label="repaired style sample",
        )
        cap.check("before style repair model load")
        model = _load_exact_model(model_id, revision, trust_remote_code)
        cap.check("after style repair model load")
        stats = _run_style_sample(
            sample_rows,
            rendered,
            output_dir / "style-sample-repair.jsonl",
            output_dir / "style-review-repair-template.json",
            model=model,
            tokenizer=tokenizer,
            device=device,
            seed=seed,
            max_new_tokens=style_max_new_tokens,
            temperature=style_temperature,
            top_p=style_top_p,
            cap=cap,
            prompt_repair=True,
        )
        generation["style_primary"] = style
        generation["style"] = stats
        generation["style_repair_attempted"] = True
        verdict["generation"] = generation
        verdict["status"] = "style_review_required"
        verdict["pass"] = False
        verdict["decision"] = None
        artifacts = verdict.get("artifacts") if isinstance(verdict.get("artifacts"), dict) else {}
        for key, path in (
            ("repaired_style_sample", output_dir / "style-sample-repair.jsonl"),
            ("repaired_style_review_template", output_dir / "style-review-repair-template.json"),
        ):
            if path.is_file():
                artifacts[key] = file_info(path)
        verdict["artifacts"] = artifacts
    except Exception as exc:  # the verdict is the operator-facing failure record
        error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc(limit=8)}
        verdict["status"] = "error"
        verdict["error"] = error
    finally:
        del model
        gc.collect()
        try:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - cleanup must not mask the repair result
            pass
    elapsed = prior_elapsed + (time.monotonic() - started)
    verdict["cost"] = {
        **cap.snapshot(),
        "elapsed_seconds_including_output": elapsed,
        "estimated_cost_usd_including_output": elapsed * H100_HOUR_USD / 3600.0,
        "estimated_billed_seconds": math.ceil(elapsed),
    }
    write_json(verdict_path, verdict)
    volume.commit()
    if error is not None:
        raise RuntimeError(error["message"])
    print(canonical_json({"verdict": str(verdict_path), "status": verdict["status"]}), flush=True)
    return verdict


@app.function(image=image, cpu=1.0, memory=4096, volumes={"/mnt/halo": volume}, timeout=10 * 60)
def finalize_teacher_gate(run_name: str, style_review_payload: dict[str, Any]) -> dict[str, Any]:
    deprioritize_modal_client_path()
    style_review = _json_object_payload(style_review_payload, "style review")
    if style_review is None:
        raise ValueError("a completed style review is required")
    output_dir = VOLUME_ROOT / "teacher-gate" / run_name
    verdict = _score_existing_run(output_dir, style_review)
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
    seed: int = 42,
    beam_width: int = 32,
    rerank_batch_size: int = 16,
    style_max_new_tokens: int = 80,
    style_temperature: float = 0.7,
    style_top_p: float = 0.95,
    max_seconds: float = GATE_CAP_SECONDS,
    max_cost_usd: float = 4.50,
    diagnostic_rows: str = "",
    diagnostic_student_exact: str = "",
    style_review: str = "",
    finalize_only: bool = False,
    repair_style_only: bool = False,
) -> None:
    if finalize_only:
        verdict = finalize_teacher_gate.remote(run_name, read_payload(style_review, "style-review"))
    elif repair_style_only:
        verdict = repair_teacher_style.remote(
            run_name,
            seed=seed,
            style_max_new_tokens=style_max_new_tokens,
            style_temperature=style_temperature,
            style_top_p=style_top_p,
            max_seconds=max_seconds,
            max_cost_usd=max_cost_usd,
        )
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
            style_prompt_repair=style_prompt_repair,
            seed=seed,
            beam_width=beam_width,
            rerank_batch_size=rerank_batch_size,
            style_max_new_tokens=style_max_new_tokens,
            style_temperature=style_temperature,
            style_top_p=style_top_p,
            max_seconds=max_seconds,
            max_cost_usd=max_cost_usd,
            diagnostic_rows_payload=read_payload(diagnostic_rows, "diagnostic-rows") if diagnostic_rows else None,
            diagnostic_student_exact_payload=read_payload(diagnostic_student_exact, "diagnostic-student-exact")
            if diagnostic_student_exact
            else None,
            style_review_payload=read_payload(style_review, "style-review") if style_review else None,
        )
    print(json.dumps({"status": verdict["status"], "pass": verdict["pass"], "cost": verdict.get("cost")}, indent=2))
