"""Rank model draws and score exact matches."""

from collections import Counter
from typing import Any

from ._compat import letters_for, slots_match
from .text_units import letter_distance, normalize_punctuation, normalize_words


def typed_letter_fit(text: str, letters: str) -> int:
    if any(len(symbol) > 1 for symbol in letters.split()) and slots_match(text, letters):
        return 0
    return letter_distance(letters, text, letters_for)


def rank_draws(draws: list[str], letters: str) -> list[dict[str, Any]]:
    """Rank unique draws by normalized vote count, then fit to the typed letters."""
    first_seen: dict[str, int] = {}
    original: dict[str, str] = {}
    normalized_draws: list[str] = []
    for index, draw in enumerate(draws):
        text = " ".join(draw.strip().split())
        if not text:
            continue
        key = normalize_words(text)
        if key not in first_seen:
            first_seen[key] = index
            original[key] = text
        normalized_draws.append(key)
    votes = Counter(normalized_draws)
    ranked = []
    for key, count in votes.items():
        text = original[key]
        ranked.append(
            {
                "text": text,
                "votes": count,
                "letter_fit": typed_letter_fit(text, letters),
                "first_draw": first_seen[key],
            }
        )
    ranked.sort(key=lambda row: (-row["votes"], row["letter_fit"], row["first_draw"], row["text"]))
    return ranked


def exact_at_k(target: str, ranked: list[dict[str, Any]], k: int, punctuation_kept: bool = False) -> bool:
    normalize = normalize_punctuation if punctuation_kept else normalize_words
    wanted = normalize(target)
    return any(normalize(row["text"]) == wanted for row in ranked[:k])


def score_item(target: str, ranked: list[dict[str, Any]]) -> dict[str, bool]:
    scores: dict[str, bool] = {}
    for kind, punctuation in (("words", False), ("punctuation", True)):
        for k in (1, 3, 5):
            scores[f"exact_{kind}@{k}"] = exact_at_k(target, ranked, k, punctuation)
    return scores


def summarize_scores(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate score fields over items, keeping the split dimensions used by the panels."""
    metric_names = [f"exact_{kind}@{k}" for kind in ("words", "punctuation") for k in (1, 3, 5)]

    def bundle(rows: list[dict[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {"items": len(rows)}
        for metric in metric_names:
            hits = sum(1 for row in rows if row.get("scores", {}).get(metric, False))
            result[metric] = {"hits": hits, "rate": hits / len(rows) if rows else 0.0}
        return result

    strict_items = [item for item in items if item.get("wording") == "new" and not bool(item.get("near_duplicate"))]
    summary: dict[str, Any] = {"all": bundle(items), "strict": bundle(strict_items), "by_wording": {}, "by_noise": {}}
    for key, rows in sorted(_group(items, "wording").items()):
        summary["by_wording"][key] = bundle(rows)
    for key, rows in sorted(_group(items, "noise").items()):
        summary["by_noise"][key] = bundle(rows)
    return summary


def _group(items: list[dict[str, Any]], field: str) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        grouped.setdefault(str(item.get(field, "unknown")), []).append(item)
    return grouped
