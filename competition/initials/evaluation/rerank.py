"""Log-probability features and candidate ordering for sampled replies."""

import json
import math
import time
import urllib.error
import urllib.request
from typing import Any

from .decoding import letters_match
from .scoring import rank_draws
from .text_units import normalize_words

RANK_MODES = ("freq", "logprob", "logprob-norm", "freq-logprob", "mix")
SECOND_PASS_RANK_MODES = ("logprob", "logprob-norm", "freq-logprob", "mix")
SEQLOGPROB_RANK_MODES = ("seqlogprob", "seqlogprob-mix")
RUN_RANK_MODES = (*RANK_MODES, *SEQLOGPROB_RANK_MODES)
DEFAULT_MIX_WEIGHT = 1.0
SCORE_BATCH_SIZE = 32
SCORING_SEED = 42


def parse_rank_mode(value: str) -> str:
    if value not in RUN_RANK_MODES:
        raise ValueError(f"rank must be one of {RUN_RANK_MODES}, got {value!r}")
    return value


def validate_rank_decode(rank: str, decode: str) -> None:
    if rank in SEQLOGPROB_RANK_MODES and decode == "regex":
        raise ValueError(
            "seqlogprob requires raw model log-probabilities; "
            "decode=regex applies structured-output masks before vLLM computes them"
        )


def candidates_from_draws(draws: list[str], letters: str) -> list[dict[str, Any]]:
    valid = [draw for draw in draws if letters_match(draw, letters)]
    candidates = []
    for row in rank_draws(valid, letters):
        candidates.append(
            {
                "text": row["text"],
                "count": row["votes"],
                "first_draw": row["first_draw"],
                "tokens": 0,
                "logprob": 0.0,
            }
        )
    return candidates


def target_index(candidates: list[dict[str, Any]], target: str) -> int:
    wanted = normalize_words(target)
    for index, candidate in enumerate(candidates):
        if normalize_words(str(candidate.get("text", ""))) == wanted:
            return index
    return -1


def _normalized_score(candidate: dict[str, Any]) -> float:
    tokens = int(candidate.get("tokens", 0))
    if tokens < 1:
        return float("-inf")
    return float(candidate.get("logprob", 0.0)) / tokens


def _sequence_score(candidate: dict[str, Any]) -> float:
    value = candidate.get("seqlogprob")
    if not isinstance(value, int | float) or not math.isfinite(float(value)):
        return float("-inf")
    return float(value)


def rank_candidates(candidates: list[dict[str, Any]], mode: str, mix_weight: float) -> list[dict[str, Any]]:
    parse_rank_mode(mode)
    rows = []
    for candidate in candidates:
        row = dict(candidate)
        row["votes"] = row["count"]
        row["letter_fit"] = 0
        rows.append(row)

    def ties(row: dict[str, Any]) -> tuple[int, str]:
        return int(row.get("first_draw", 0)), str(row.get("text", ""))

    if mode == "freq":
        rows.sort(key=lambda row: (-int(row["count"]), *ties(row)))
    elif mode == "logprob":
        rows.sort(key=lambda row: (-float(row["logprob"]), -int(row["count"]), *ties(row)))
    elif mode == "logprob-norm":
        rows.sort(key=lambda row: (-_normalized_score(row), -int(row["count"]), *ties(row)))
    elif mode == "freq-logprob":
        rows.sort(key=lambda row: (-int(row["count"]), -float(row["logprob"]), *ties(row)))
    elif mode == "seqlogprob":
        rows.sort(key=lambda row: (-_sequence_score(row), -int(row["count"]), *ties(row)))
    elif mode == "seqlogprob-mix":
        total = sum(int(row["count"]) for row in rows)
        rows.sort(
            key=lambda row: (
                -(math.log(int(row["count"]) / total) + mix_weight * _sequence_score(row)),
                -int(row["count"]),
                *ties(row),
            )
        )
    else:
        rows.sort(
            key=lambda row: (
                -(math.log(int(row["count"])) + mix_weight * _normalized_score(row)),
                -int(row["count"]),
                *ties(row),
            )
        )
    return rows


def _post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"server returned HTTP {error.code}: {body[:1000]}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"server request failed: {error.reason}") from error


def _server_root(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1/chat/completions"):
        return base[: -len("/v1/chat/completions")]
    if base.endswith("/chat/completions"):
        return base[: -len("/chat/completions")]
    if base.endswith("/v1"):
        return base[: -len("/v1")]
    return base


def completions_url(base_url: str) -> str:
    return _server_root(base_url) + "/v1/completions"


def _usage(response: dict[str, Any]) -> dict[str, int]:
    usage = response.get("usage", {})
    return {
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        "total_tokens": int(usage.get("total_tokens", 0) or 0),
    }


def _logprob_at(position: Any, token_id: int, index: int) -> float:
    if not isinstance(position, dict):
        raise RuntimeError(f"prompt logprob position {index} is missing")
    value = position.get(str(token_id), position.get(token_id))
    if isinstance(value, dict) and isinstance(value.get("logprob"), int | float):
        return float(value["logprob"])
    if isinstance(value, int | float):
        return float(value)
    raise RuntimeError(f"prompt logprob position {index} has no logprob for token {token_id}")


def _score_batch_response(
    response: dict[str, Any],
    chunk: list[dict[str, Any]],
    prompt_token_ids: list[int],
    field: str,
) -> None:
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != len(chunk):
        raise RuntimeError(f"scoring response has {len(choices) if isinstance(choices, list) else 'no'} choices")
    base_length = len(prompt_token_ids)
    for choice, candidate in zip(choices, chunk, strict=True):
        full_ids = choice.get("prompt_token_ids")
        prompt_logprobs = choice.get("prompt_logprobs")
        if not isinstance(full_ids, list) or not all(isinstance(token, int) for token in full_ids):
            raise RuntimeError("scoring response has no prompt_token_ids; return_token_ids is required")
        if full_ids[:base_length] != prompt_token_ids:
            raise RuntimeError("scoring prompt tokens differ from the sampled chat prompt")
        candidate_ids = full_ids[base_length:]
        if not candidate_ids:
            raise RuntimeError(f"scoring response has no candidate tokens for {candidate['text']!r}")
        if not isinstance(prompt_logprobs, list) or len(prompt_logprobs) != len(full_ids):
            raise RuntimeError("scoring response prompt_logprobs do not align with prompt_token_ids")
        total = 0.0
        for offset, token_id in enumerate(candidate_ids):
            total += _logprob_at(prompt_logprobs[base_length + offset], token_id, base_length + offset)
        candidate["tokens"] = len(candidate_ids)
        candidate[field] = total


def score_candidates(
    base_url: str,
    model: str,
    prompt_text: str,
    prompt_token_ids: list[int],
    candidates: list[dict[str, Any]],
    timeout: float,
    batch_size: int = SCORE_BATCH_SIZE,
    field: str = "logprob",
) -> dict[str, Any]:
    if not candidates:
        return {
            "model": model,
            "requests": 0,
            "batches": 0,
            "candidates": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "wall_seconds": 0.0,
        }
    if not prompt_text or not prompt_token_ids:
        raise RuntimeError("sampling response did not expose the exact rendered prompt")
    start = time.monotonic()
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    requests = 0
    batches = 0
    for offset in range(0, len(candidates), batch_size):
        chunk = candidates[offset : offset + batch_size]
        payload = {
            "model": model,
            "prompt": [prompt_text + str(candidate["text"]) for candidate in chunk],
            "n": 1,
            "max_tokens": 1,
            "temperature": 0.0,
            "seed": SCORING_SEED,
            "prompt_logprobs": 0,
            "return_token_ids": True,
            "add_special_tokens": False,
        }
        response = _post_json(completions_url(base_url), payload, timeout)
        requests += 1
        batches += 1
        usage = _usage(response)
        for key in totals:
            totals[key] += usage[key]
        _score_batch_response(response, chunk, prompt_token_ids, field)
    return {
        "model": model,
        "requests": requests,
        "batches": batches,
        "candidates": len(candidates),
        **totals,
        "wall_seconds": time.monotonic() - start,
    }


def score_base_candidates(
    base_url: str,
    base_model: str,
    prompt_text: str,
    prompt_token_ids: list[int],
    candidates: list[dict[str, Any]],
    timeout: float,
    batch_size: int = SCORE_BATCH_SIZE,
) -> dict[str, Any]:
    scoring = score_candidates(
        base_url,
        base_model,
        prompt_text,
        prompt_token_ids,
        candidates,
        timeout,
        batch_size=batch_size,
        field="base_logprob",
    )
    return scoring


def pool_for_item(
    candidates: list[dict[str, Any]], target: str, draws: list[str], ranked: list[dict[str, Any]]
) -> dict[str, Any]:
    index = target_index(candidates, target)
    counted_samples = sum(int(candidate.get("count", 0)) for candidate in candidates)
    wanted = normalize_words(target)
    top3 = any(normalize_words(str(row.get("text", ""))) == wanted for row in ranked[:3])
    samples = len(draws)
    valid_samples = min(counted_samples, samples) if samples else 0
    return {
        "target_index": index,
        "target_in_pool": index >= 0,
        "target_in_top3": top3,
        "target_in_pool_not_top3": index >= 0 and not top3,
        "unique_candidates": len(candidates),
        "letter_valid_samples": valid_samples,
        "letter_mismatch_samples": samples - valid_samples,
        "samples": samples,
    }


def pool_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [item.get("pool", {}) for item in items]
    count = len(rows)
    target_hits = sum(1 for row in rows if row.get("target_in_pool"))
    missed_top3 = sum(1 for row in rows if row.get("target_in_pool_not_top3"))
    samples = sum(int(row.get("samples", 0)) for row in rows)
    mismatches = sum(int(row.get("letter_mismatch_samples", 0)) for row in rows)
    uniques = [int(row.get("unique_candidates", 0)) for row in rows]
    scoring = [item.get("scoring", {}) for item in items]
    sample_requests = [item.get("draw_request", {}) for item in items]

    def total(keys: tuple[str, ...], field: str) -> int:
        return sum(int(row.get(field, 0) or 0) for row in keys)

    return {
        "rows": count,
        "pass_at_n": {"hits": target_hits, "rate": target_hits / count if count else 0.0},
        "letter_mismatch_share": {
            "samples": samples,
            "mismatches": mismatches,
            "rate": mismatches / samples if samples else 0.0,
        },
        "unique_candidates_per_row": {
            "total": sum(uniques),
            "mean": sum(uniques) / count if count else 0.0,
            "min": min(uniques) if uniques else 0,
            "max": max(uniques) if uniques else 0,
        },
        "target_in_pool_not_top3": {
            "hits": missed_top3,
            "rate": missed_top3 / count if count else 0.0,
            "share_of_target_in_pool": missed_top3 / target_hits if target_hits else 0.0,
        },
        "scoring_cost": {
            "requests": total(tuple(scoring), "requests"),
            "candidates": total(tuple(scoring), "candidates"),
            "prompt_tokens": total(tuple(scoring), "prompt_tokens"),
            "completion_tokens": total(tuple(scoring), "completion_tokens"),
            "total_tokens": total(tuple(scoring), "total_tokens"),
            "wall_seconds": sum(float(row.get("wall_seconds", 0.0) or 0.0) for row in scoring),
        },
        "sampling_cost": {
            "requests": total(tuple(sample_requests), "requests"),
            "prompt_tokens": sum(
                int((row.get("usage") or {}).get("prompt_tokens", 0) or 0) for row in sample_requests
            ),
            "completion_tokens": sum(
                int((row.get("usage") or {}).get("completion_tokens", 0) or 0) for row in sample_requests
            ),
            "total_tokens": sum(int((row.get("usage") or {}).get("total_tokens", 0) or 0) for row in sample_requests),
        },
    }
