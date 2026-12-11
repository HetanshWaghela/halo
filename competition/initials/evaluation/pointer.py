"""CPU checks for the weakest-word pointer and top-3 probability calibration."""

import math
from dataclasses import dataclass
from typing import Any

from .text_units import normalize_words


@dataclass(frozen=True)
class PointerResult:
    rows: int
    hits: int
    unique_hits: int
    tied_rows: int

    @property
    def rate(self) -> float:
        return self.hits / self.rows if self.rows else 0.0

    @property
    def unique_rate(self) -> float:
        return self.unique_hits / self.rows if self.rows else 0.0


def words(text: str) -> list[str]:
    return normalize_words(text).split()


def one_word_difference(target: str, candidate: str) -> int | None:
    """Return the only differing position, or ``None`` unless it is a one-word substitution."""
    left = words(target)
    right = words(candidate)
    if len(left) != len(right):
        return None
    changed = [index for index, pair in enumerate(zip(left, right, strict=True)) if pair[0] != pair[1]]
    return changed[0] if len(changed) == 1 else None


def lowest_support_position(best_text: str, candidates: list[dict[str, Any]]) -> tuple[int, list[float]]:
    """Return the leftmost position supported by the fewest unique candidates."""
    best = words(best_text)
    if not best:
        raise ValueError("best suggestion is empty")
    supports: list[float] = []
    for index, word in enumerate(best):
        total = 0
        matched = 0
        for candidate in candidates:
            candidate_words = words(str(candidate.get("text", "")))
            total += 1
            if index < len(candidate_words) and candidate_words[index] == word:
                matched += 1
        supports.append(matched / total if total else 0.0)
    return min(range(len(supports)), key=supports.__getitem__), supports


def recovered_targets(items: list[dict[str, Any]]) -> dict[str, str]:
    """Recover plaintext targets when the stored pool contains the target surface."""
    targets = {}
    for item in items:
        index = int(item.get("target_index", -1))
        candidates = item.get("candidates") or []
        if 0 <= index < len(candidates):
            targets[str(item.get("id", ""))] = str(candidates[index].get("text", ""))
    return targets


def pointer_accuracy(
    items: list[dict[str, Any]],
    targets: dict[str, str] | None = None,
    strict_only: bool = True,
    miss_k: int = 3,
) -> PointerResult:
    """Measure whether lowest positional support names the sole wrong word."""
    if targets is None:
        targets = recovered_targets(items)
    rows = 0
    hits = 0
    unique_hits = 0
    ties = 0
    for item in items:
        if strict_only and not (item.get("wording") == "new" and not bool(item.get("near_duplicate", False))):
            continue
        if item.get("scores", {}).get(f"exact_words@{miss_k}", False):
            continue
        ranked = item.get("ranked") or []
        target = targets.get(str(item.get("id", "")))
        if not ranked or not target:
            continue
        wrong = one_word_difference(target, str(ranked[0].get("text", "")))
        if wrong is None:
            continue
        pointed, supports = lowest_support_position(str(ranked[0]["text"]), item.get("candidates") or [])
        rows += 1
        correct = pointed == wrong
        tied = sum(value == supports[pointed] for value in supports) > 1
        hits += correct
        unique_hits += correct and not tied
        ties += tied
    return PointerResult(rows=rows, hits=hits, unique_hits=unique_hits, tied_rows=ties)


def top3_probability(item: dict[str, Any], temperature: float) -> float:
    """Return the calibrated candidate posterior assigned to the top three."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scores = sorted(
        (float(candidate.get("seqlogprob", float("-inf"))) for candidate in item.get("candidates") or []),
        reverse=True,
    )
    scores = [score for score in scores if math.isfinite(score)]
    if not scores:
        return 0.0
    peak = scores[0]
    weights = [math.exp((score - peak) / temperature) for score in scores]
    return sum(weights[:3]) / sum(weights)


def mean_top3_probability(items: list[dict[str, Any]], temperature: float) -> float:
    if not items:
        raise ValueError("items must not be empty")
    return sum(top3_probability(item, temperature) for item in items) / len(items)


def select_items(
    items: list[dict[str, Any]],
    strict_only: bool = False,
) -> tuple[list[dict[str, Any]], list[bool]]:
    """Select rows and read whether the human target appeared in the displayed top three."""
    selected: list[dict[str, Any]] = []
    outcomes: list[bool] = []
    for item in items:
        if strict_only and not (item.get("wording") == "new" and not bool(item.get("near_duplicate", False))):
            continue
        outcomes.append(bool(item.get("scores", {}).get("exact_words@3", False)))
        selected.append(item)
    return selected, outcomes


def fit_temperature(items: list[dict[str, Any]], outcomes: list[bool]) -> float:
    """Fit one temperature so mean predicted top-3 mass matches the observed rate."""
    if len(items) != len(outcomes) or not items:
        raise ValueError("items and outcomes must have the same nonzero length")
    observed = sum(outcomes) / len(outcomes)

    def mean_at(temperature: float) -> float:
        return mean_top3_probability(items, temperature)

    low, high = 1e-8, 1e8
    for _ in range(240):
        middle = math.sqrt(low * high)
        if mean_at(middle) > observed:
            low = middle
        else:
            high = middle
    return math.sqrt(low * high)


def calibration_summary(
    fit_items: list[dict[str, Any]],
    fit_outcomes: list[bool],
    eval_items: list[dict[str, Any]],
    eval_outcomes: list[bool],
) -> dict[str, float]:
    temperature = fit_temperature(fit_items, fit_outcomes)
    fit_observed = sum(fit_outcomes) / len(fit_outcomes)
    eval_observed = sum(eval_outcomes) / len(eval_outcomes)
    fit_predicted = mean_top3_probability(fit_items, temperature)
    eval_predicted = mean_top3_probability(eval_items, temperature)
    return {
        "temperature": temperature,
        "fit_rows": len(fit_items),
        "fit_predicted": fit_predicted,
        "fit_observed": fit_observed,
        "eval_rows": len(eval_items),
        "eval_predicted": eval_predicted,
        "eval_observed": eval_observed,
        "eval_error": eval_predicted - eval_observed,
    }
