"""Sequence log-probabilities returned with sampled chat choices."""

import json
import math
import urllib.error
import urllib.request
from typing import Any

from .client import completion_choice_text, server_root
from .decoding import letters_match
from .text_units import normalize_words

RAW_LOGPROBS_MODE = "raw_logprobs"


def logsumexp(values: list[float]) -> float:
    if not values:
        return float("-inf")
    peak = max(values)
    return peak + math.log(sum(math.exp(value - peak) for value in values))


def sampled_sequence(choice: Any, index: int) -> dict[str, Any]:
    token_ids = choice.get("token_ids") if isinstance(choice, dict) else None
    if not isinstance(token_ids, list) or not all(
        isinstance(token, int) and not isinstance(token, bool) for token in token_ids
    ):
        raise RuntimeError(f"choice {index} has no token_ids; return_token_ids is required")
    logprobs = choice.get("logprobs") if isinstance(choice, dict) else None
    content = logprobs.get("content") if isinstance(logprobs, dict) else None
    if not isinstance(content, list) or len(content) != len(token_ids):
        raise RuntimeError(f"choice {index} token_ids and logprobs content do not align")
    total = 0.0
    for position, entry in enumerate(content):
        value = entry.get("logprob") if isinstance(entry, dict) else None
        if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(float(value)):
            raise RuntimeError(f"choice {index} logprob position {position} is missing or not finite")
        total += float(value)
    return {
        "text": completion_choice_text(choice),
        "token_ids": tuple(token_ids),
        "seqlogprob": total,
    }


def candidates_from_sequences(sequences: list[dict[str, Any]], letters: str) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for sample_index, sequence in enumerate(sequences):
        text = " ".join(str(sequence["text"]).strip().split())
        if not text or not letters_match(text, letters):
            continue
        key = normalize_words(text)
        if key not in groups:
            groups[key] = {
                "text": text,
                "count": 0,
                "first_draw": sample_index,
                "scores": {},
            }
            order.append(key)
        group = groups[key]
        group["count"] += 1
        group["first_draw"] = min(int(group["first_draw"]), sample_index)
        token_ids = tuple(sequence["token_ids"])
        group["scores"].setdefault(token_ids, float(sequence["seqlogprob"]))

    candidates = []
    for key in order:
        group = groups[key]
        scores = list(group["scores"].values())
        candidates.append(
            {
                "text": group["text"],
                "count": group["count"],
                "first_draw": group["first_draw"],
                "tokens": 0,
                "logprob": 0.0,
                "seqlogprob": logsumexp(scores),
                "sequence_count": len(scores),
            }
        )
    candidates.sort(key=lambda row: (-int(row["count"]), int(row["first_draw"]), str(row["text"])))
    return candidates


def server_logprobs_mode(base_url: str, timeout: float) -> str:
    url = server_root(base_url) + "/server_info?config_format=json"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            document = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"server_info returned HTTP {error.code}: {body[:1000]}") from error
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        detail = getattr(error, "reason", error)
        raise RuntimeError(f"server_info request failed: {detail}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError("server_info did not return JSON") from error
    config = document.get("vllm_config", {}) if isinstance(document, dict) else {}
    model_config = config.get("model_config", {}) if isinstance(config, dict) else {}
    mode = model_config.get("logprobs_mode") if isinstance(model_config, dict) else None
    if not isinstance(mode, str) or not mode:
        raise RuntimeError("server_info did not report vllm_config.model_config.logprobs_mode")
    return mode


def require_raw_logprobs(base_url: str, timeout: float, configured_mode: str | None = None) -> str:
    if configured_mode is not None:
        mode = configured_mode
    else:
        try:
            mode = server_logprobs_mode(base_url, timeout)
        except RuntimeError as error:
            raise RuntimeError(
                "seqlogprob requires the server's logprobs_mode; pass --server-logprobs-mode "
                "when it is known, or enable vLLM's /server_info endpoint"
            ) from error
    if mode != RAW_LOGPROBS_MODE:
        raise RuntimeError(f"seqlogprob requires vLLM logprobs_mode {RAW_LOGPROBS_MODE}, got {mode}")
    return mode
