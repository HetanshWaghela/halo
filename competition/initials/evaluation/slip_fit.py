"""Fit the confidence gate and score penalty for one-slip search."""

# ruff: noqa: T201
import argparse
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from .decoding import letters_match
from .jsonl import read_jsonl, write_json
from .slip import slip_alignment
from .text_units import normalize_words, word_count


def _score(candidate: dict[str, Any]) -> float | None:
    value = candidate.get("seqlogprob")
    if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(float(value)):
        return None
    return float(value)


def _length(candidate: dict[str, Any], text: str, token_count: Callable[[str], int] | None) -> int:
    beam_tokens = candidate.get("beam_tokens")
    if isinstance(beam_tokens, int) and not isinstance(beam_tokens, bool) and beam_tokens > 1:
        return beam_tokens - 1
    if token_count is not None:
        return max(1, int(token_count(text)))
    return max(1, word_count(text))


def strict_confidences(
    items: list[dict[str, Any]],
    token_count: Callable[[str], int] | None = None,
) -> list[float]:
    """Return length-normalized best strict scores from stored scored items."""
    values = []
    for item in items:
        best = None
        best_length = 1
        for candidate in item.get("candidates") or item.get("ranked") or []:
            if int(candidate.get("search_tier", 0)) != 0:
                continue
            text = str(candidate.get("text", ""))
            if not letters_match(text, str(item.get("letters", ""))):
                continue
            score = _score(candidate)
            if score is not None and (best is None or score > best):
                best = score
                best_length = _length(candidate, text, token_count)
        if best is not None:
            values.append(best / best_length)
    return values


def fit_confidence_threshold(scores: list[float], max_trigger_rate: float = 0.03) -> float:
    """Choose the highest threshold that triggers tier 1 on at most the clean allowance."""
    if not scores:
        raise ValueError("scores must not be empty")
    if not 0 <= max_trigger_rate < 1:
        raise ValueError("max_trigger_rate must be in [0, 1)")
    allowed = max(1, int(math.floor(len(scores) * max_trigger_rate)))
    ordered = sorted(scores)
    index = min(len(ordered) - 1, allowed)
    return ordered[index]


def best_scores(items: list[dict[str, Any]], letters_key: str, forgiving: bool) -> dict[str, float]:
    """Collect best strict or one-slip sequence scores from a scored item file."""
    scores = {}
    for item in items:
        letters = str(item.get(letters_key, item.get("letters", "")))
        best = None
        for candidate in item.get("candidates") or item.get("ranked") or []:
            text = str(candidate.get("text", ""))
            edit = slip_alignment(letters, text)
            if forgiving:
                valid = edit is not None
            else:
                valid = int(candidate.get("search_tier", 0)) == 0 and letters_match(text, letters)
            if not valid:
                continue
            score = _score(candidate)
            if score is not None:
                best = score if best is None else max(best, score)
        if best is not None:
            scores[str(item.get("id", ""))] = best
    return scores


def surface_counts(draws: list[Any]) -> list[dict[str, Any]]:
    """Aggregate sampled draws into normalized-surface frequency rows."""
    surfaces: dict[str, dict[str, Any]] = {}
    for draw in draws:
        text = " ".join(str(draw).strip().split())
        if not text:
            continue
        key = normalize_words(text)
        row = surfaces.setdefault(key, {"text": text, "count": 0})
        row["count"] += 1
    return list(surfaces.values())


def frequency_scores(items: list[dict[str, Any]], forgiving: bool) -> dict[str, float]:
    """Estimate strict or one-edit scores from sampled-surface frequencies.

    The score is the log count of the most frequent matching surface. Counts are a
    Monte Carlo proxy for sequence probability, so this is used only when no scored
    one-edit candidate pool is stored.
    """
    scores = {}
    for item in items:
        letters = str(item.get("letters", ""))
        best = 0
        for row in surface_counts(item.get("draws") or []):
            text = str(row["text"])
            valid = slip_alignment(letters, text) is not None if forgiving else letters_match(text, letters)
            if valid:
                best = max(best, int(row["count"]))
        if best:
            scores[str(item.get("id", ""))] = math.log(best)
    return scores


def fit_penalty(
    strict_scores: dict[str, float],
    slip_scores: dict[str, float],
    allowed_regressions: int = 1,
) -> float:
    """Return the least nonnegative penalty that keeps at most ``allowed_regressions`` wins."""
    if allowed_regressions < 0:
        raise ValueError("allowed_regressions must be non-negative")
    margins = sorted(
        (slip_scores[row_id] - strict_scores[row_id] for row_id in set(strict_scores) & set(slip_scores)),
        reverse=True,
    )
    if not margins:
        return 0.0
    index = min(allowed_regressions, len(margins) - 1)
    return max(0.0, margins[index] + 1e-6)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--items", type=Path, action="append", required=True, help="validation-side scored-items.jsonl"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", help="tokenizer used to approximate content-token lengths")
    parser.add_argument("--tokenizer-revision")
    parser.add_argument("--max-trigger-rate", type=float, default=0.03)
    parser.add_argument("--allowed-regressions", type=int)
    args = parser.parse_args()

    items = []
    for path in args.items:
        items.extend(read_jsonl(path))
    token_count = None
    normalization = "word-count proxy"
    if args.tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.tokenizer_revision)

        def count_tokens(text: str) -> int:
            return len(tokenizer.encode(text, add_special_tokens=False))

        token_count = count_tokens
        normalization = "tokenizer content tokens, or exact beam content tokens when beam_tokens is stored"
    scores = strict_confidences(items, token_count)
    threshold = fit_confidence_threshold(scores, args.max_trigger_rate)
    trigger_rows = sum(score < threshold for score in scores)
    strict = best_scores(items, "letters", forgiving=False)
    slip = best_scores(items, "letters", forgiving=True)
    shared_rows = sorted(set(strict) & set(slip))
    allowed = args.allowed_regressions
    if allowed is None:
        allowed = int(math.floor(len(items) * 0.002))
    penalty = None
    overtakes = None
    penalty_method = None
    status = "no one-edit candidates in the stored pool"
    if shared_rows:
        penalty = fit_penalty(strict, slip, allowed)
        overtakes = sum(1 for row_id in shared_rows if slip[row_id] - penalty > strict[row_id])
        penalty_method = "stored one-edit sequence scores"
        status = penalty_method
    else:
        frequency_strict = frequency_scores(items, forgiving=False)
        frequency_slip = frequency_scores(items, forgiving=True)
        frequency_rows = sorted(set(frequency_strict) & set(frequency_slip))
        if frequency_rows:
            penalty = fit_penalty(frequency_strict, frequency_slip, allowed)
            overtakes = sum(
                1 for row_id in frequency_rows if frequency_slip[row_id] - penalty > frequency_strict[row_id]
            )
            shared_rows = frequency_rows
            penalty_method = "sampled-surface frequency proxy"
            status = penalty_method + "; exact one-edit sequence scores were unavailable"
    report = {
        "schema": 1,
        "method": "stored sampled-pool proxy unless beam_tokens are present; not an exact-beam fit",
        "items": [str(path) for path in args.items],
        "rows": len(items),
        "scored_rows": len(scores),
        "normalization": normalization,
        "threshold": threshold,
        "trigger_rows": trigger_rows,
        "trigger_rate": trigger_rows / len(scores) if scores else 0.0,
        "max_trigger_rate": args.max_trigger_rate,
        "penalty": penalty,
        "penalty_method": penalty_method,
        "penalty_status": status,
        "allowed_regressions": allowed,
        "shared_strict_slip_rows": len(shared_rows),
        "overtakes_after_penalty": overtakes,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(f"threshold {threshold:.6f}; triggers {trigger_rows}/{len(scores)} ({100 * report['trigger_rate']:.2f}%)")
    if penalty is None:
        print(f"penalty unavailable: {status}")
    else:
        print(f"penalty {penalty:.6f}; overtakes {overtakes}/{len(shared_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
