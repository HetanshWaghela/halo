"""Payloads and sequence-probability ranking for llama.cpp sampling."""

import math
from typing import Any

from .client import completion_choice_text, completion_choices, completion_texts
from .decoding import draws_for_ranking, letters_match, max_tokens_for_letters
from .letter_gbnf import letters_gbnf
from .scoring import rank_draws
from .seqlogprob import logsumexp
from .slip import slip_alignment
from .text_units import normalize_words


def laptop_payload(
    row: dict[str, Any],
    model: str,
    seed: int,
    decoder: str,
    draws: int,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": row["prompt"]}],
        "n": draws,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens_for_letters(row["letters"]),
        "seed": seed,
        "logprobs": True,
        "top_logprobs": 1,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if decoder == "sample-grammar":
        payload["grammar"] = letters_gbnf(row["letters"])
    elif decoder == "sample-slip-grammar":
        payload["grammar"] = letters_gbnf(row["letters"], forgiving=True)
    elif decoder != "sample":
        raise ValueError("decoder must be sample, sample-grammar or sample-slip-grammar")
    return payload


def response_sequences(response: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Extract token-aligned sequence logprobs from a llama.cpp chat response."""
    sequences = []
    for choice in completion_choices(response):
        logprobs = choice.get("logprobs") if isinstance(choice, dict) else None
        content = logprobs.get("content") if isinstance(logprobs, dict) else None
        if not isinstance(content, list) or not content:
            return None
        token_ids = []
        total = 0.0
        for entry in content:
            token_id = entry.get("id") if isinstance(entry, dict) else None
            value = entry.get("logprob") if isinstance(entry, dict) else None
            if (
                not isinstance(token_id, int)
                or isinstance(token_id, bool)
                or not isinstance(value, int | float)
                or isinstance(value, bool)
                or not math.isfinite(float(value))
            ):
                return None
            token_ids.append(token_id)
            total += float(value)
        sequences.append({"text": completion_choice_text(choice), "token_ids": tuple(token_ids), "seqlogprob": total})
    return sequences


def rank_laptop_sequences(
    sequences: list[dict[str, Any]],
    letters: str,
    slip_penalty: float | None = None,
) -> list[dict[str, Any]]:
    """Rank sampled surfaces by log-sum-exp sequence probability across tokenizations."""
    groups: dict[str, dict[str, Any]] = {}
    order = []
    for index, sequence in enumerate(sequences):
        text = " ".join(str(sequence["text"]).strip().split())
        if not text:
            continue
        key = normalize_words(text)
        if key not in groups:
            groups[key] = {"text": text, "count": 0, "first_draw": index, "scores": {}}
            order.append(key)
        group = groups[key]
        group["count"] += 1
        group["first_draw"] = min(int(group["first_draw"]), index)
        group["scores"].setdefault(tuple(sequence["token_ids"]), float(sequence["seqlogprob"]))
    ranked = []
    for key in order:
        group = groups[key]
        edit = slip_alignment(letters, str(group["text"]))
        score = logsumexp(list(group["scores"].values()))
        tier = int(edit is not None)
        if tier and slip_penalty is not None:
            score -= float(slip_penalty)
        ranked.append(
            {
                "text": group["text"],
                "votes": group["count"],
                "letter_fit": 0,
                "first_draw": group["first_draw"],
                "seqlogprob": score,
                "search_tier": tier,
            }
        )
    ranked.sort(key=lambda row: (-float(row["seqlogprob"]), int(row["first_draw"]), str(row["text"])))
    return ranked


def rank_laptop_response(
    response: dict[str, Any], letters: str, decoder: str, slip_penalty: float = 3.05
) -> tuple[list[dict[str, Any]], str]:
    sequences = response_sequences(response)
    if sequences is not None:
        if decoder == "sample":
            matched = [sequence for sequence in sequences if letters_match(str(sequence["text"]), letters)]
            if matched:
                sequences = matched
        penalty = float(slip_penalty) if decoder == "sample-slip-grammar" else None
        return rank_laptop_sequences(sequences, letters, penalty), "seqlogprob"
    texts = completion_texts(response)
    if decoder == "sample":
        texts, _fallback = draws_for_ranking(texts, letters, "filter")
    return rank_draws(texts, letters), "frequency"
