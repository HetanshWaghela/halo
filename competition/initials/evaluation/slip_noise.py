"""Stored-frequency simulation of gated one-slip search on noisy Turk rows."""

# ruff: noqa: T201
import argparse
import math
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from .decoding import letters_match
from .jsonl import read_jsonl, write_json
from .slip import slip_alignment
from .slip_fit import fit_confidence_threshold, surface_counts
from .text_units import normalize_words, word_count


def load_message_targets(path: Path) -> dict[str, str]:
    """Load target text from the original chat-shaped Turk row file."""
    targets = {}
    for row in read_jsonl(path):
        messages = row.get("messages") or []
        if len(messages) >= 2:
            targets[str(row.get("id", ""))] = str(messages[1].get("content", ""))
    return targets


def target_for_id(row_id: str, targets: dict[str, str]) -> str | None:
    if row_id in targets:
        return targets[row_id]
    prefix = row_id.rsplit("-", 1)[0] if "-" in row_id else row_id
    return targets.get(prefix)


def strict_and_slip_surfaces(item: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    letters = str(item.get("letters", ""))
    strict = []
    slip = []
    for surface in surface_counts(item.get("draws") or []):
        text = str(surface["text"])
        if letters_match(text, letters):
            strict.append(surface)
        elif slip_alignment(letters, text) is not None:
            slip.append(surface)

    def count_order(row: dict[str, Any]) -> tuple[int, str]:
        return (-int(row["count"]), str(row["text"]))

    return sorted(strict, key=count_order), sorted(slip, key=count_order)


def frequency_confidence(
    strict: list[dict[str, Any]],
    draw_count: int,
    token_count: Callable[[str], int],
) -> float:
    """Length-normalized log-frequency confidence for the best strict surface."""
    if not strict:
        return float("-inf")
    text = str(strict[0]["text"])
    return math.log(int(strict[0]["count"]) / max(1, draw_count)) / max(1, int(token_count(text)))


def merge_frequency_rows(
    strict: list[dict[str, Any]],
    slip: list[dict[str, Any]],
    penalty: float,
) -> list[dict[str, Any]]:
    """Merge frequency-ranked strict and one-slip rows after the log-probability penalty."""
    rows = []
    for tier, surfaces in ((0, strict), (1, slip)):
        for surface in surfaces:
            score = math.log(int(surface["count"])) - (float(penalty) if tier else 0.0)
            rows.append((score, surface))
    rows.sort(key=lambda row: (-row[0], str(row[1]["text"])))
    return [surface for _score, surface in rows]


def evaluate_noise_rows(
    items: list[dict[str, Any]],
    targets: dict[str, str],
    token_count: Callable[[str], int],
    threshold: float,
    penalty: float,
) -> dict[str, Any]:
    """Compare strict and forgiving frequency-ranked top three on joined noisy rows."""
    rows = []
    for item in items:
        target = target_for_id(str(item.get("id", "")), targets)
        if not target:
            continue
        strict, slip = strict_and_slip_surfaces(item)
        confidence = frequency_confidence(strict, len(item.get("draws") or []), token_count)
        triggered = confidence < threshold
        ungated = merge_frequency_rows(strict, slip, penalty)
        gated = merge_frequency_rows(strict, slip, penalty) if triggered else strict
        wanted = normalize_words(target)

        def hit(ranked: list[dict[str, Any]], wanted: str = wanted) -> bool:
            return any(normalize_words(str(surface["text"])) == wanted for surface in ranked[:3])

        rows.append(
            {
                "id": str(item.get("id", "")),
                "strict_group": item.get("wording") == "new" and not bool(item.get("near_duplicate", False)),
                "target": target,
                "triggered": triggered,
                "confidence": confidence,
                "strict_hit": hit(strict),
                "gated_hit": hit(gated),
                "ungated_hit": hit(ungated),
                "target_strict": letters_match(target, str(item.get("letters", ""))),
                "target_oneedit": slip_alignment(str(item.get("letters", "")), target) is not None,
            }
        )

    def summarize(selected: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(selected)
        strict_hits = sum(row["strict_hit"] for row in selected)
        gated_hits = sum(row["gated_hit"] for row in selected)
        ungated_hits = sum(row["ungated_hit"] for row in selected)
        return {
            "rows": total,
            "trigger_rows": sum(row["triggered"] for row in selected),
            "trigger_rate": sum(row["triggered"] for row in selected) / total if total else 0.0,
            "strict_exact3": strict_hits,
            "gated_exact3": gated_hits,
            "ungated_exact3": ungated_hits,
            "gated_gain_rows": sum(row["gated_hit"] and not row["strict_hit"] for row in selected),
            "gated_loss_rows": sum(row["strict_hit"] and not row["gated_hit"] for row in selected),
            "ungated_gain_rows": sum(row["ungated_hit"] and not row["strict_hit"] for row in selected),
            "ungated_loss_rows": sum(row["strict_hit"] and not row["ungated_hit"] for row in selected),
            "gated_delta_points": 100.0 * (gated_hits - strict_hits) / total if total else 0.0,
            "ungated_delta_points": 100.0 * (ungated_hits - strict_hits) / total if total else 0.0,
        }

    alignment = Counter(
        "strict" if row["target_strict"] else "oneedit" if row["target_oneedit"] else "other" for row in rows
    )
    return {
        "joined_rows": len(rows),
        "target_alignment": dict(alignment),
        "all": summarize(rows),
        "strict_new": summarize([row for row in rows if row["strict_group"]]),
        "gain_ids": [row["id"] for row in rows if row["gated_hit"] and not row["strict_hit"]],
        "loss_ids": [row["id"] for row in rows if row["strict_hit"] and not row["gated_hit"]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, required=True, help="noisy scored-items.jsonl with raw draws")
    parser.add_argument("--rows", type=Path, required=True, help="original chat-shaped rows with plaintext targets")
    parser.add_argument("--fit-items", type=Path, required=True, help="clean validation scored-items.jsonl")
    parser.add_argument("--clean-items", type=Path, help="optional clean scored-items.jsonl for the regression check")
    parser.add_argument("--clean-rows", type=Path, help="chat-shaped plaintext rows for --clean-items")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", help="tokenizer used for the frequency-confidence proxy")
    parser.add_argument("--tokenizer-revision")
    parser.add_argument("--max-trigger-rate", type=float, default=0.028)
    parser.add_argument("--penalty", type=float, default=3.05)
    args = parser.parse_args()

    token_count: Callable[[str], int] = word_count
    normalization = "word-count frequency proxy"
    if args.tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.tokenizer_revision)

        def count_tokens(text: str) -> int:
            return len(tokenizer.encode(text, add_special_tokens=False))

        token_count = count_tokens
        normalization = "tokenizer-length frequency proxy"

    fit_items = read_jsonl(args.fit_items)
    fit_confidences = []
    for item in fit_items:
        strict, _slip = strict_and_slip_surfaces(item)
        fit_confidences.append(frequency_confidence(strict, len(item.get("draws") or []), token_count))
    frequency_threshold = fit_confidence_threshold(fit_confidences, args.max_trigger_rate)

    items = read_jsonl(args.items)
    targets = load_message_targets(args.rows)
    result = evaluate_noise_rows(items, targets, token_count, frequency_threshold, args.penalty)
    if args.clean_items or args.clean_rows:
        if not (args.clean_items and args.clean_rows):
            parser.error("--clean-items and --clean-rows must be given together")
        clean_items = read_jsonl(args.clean_items)
        clean_targets = load_message_targets(args.clean_rows)
        result["clean"] = evaluate_noise_rows(
            clean_items, clean_targets, token_count, frequency_threshold, args.penalty
        )
    result.update(
        {
            "schema": 1,
            "method": "sampled-surface frequency simulation, not exact-beam scoring",
            "normalization": normalization,
            "frequency_threshold": frequency_threshold,
            "fit_trigger_rows": sum(score < frequency_threshold for score in fit_confidences),
            "fit_rows": len(fit_confidences),
            "penalty": args.penalty,
            "items": str(args.items),
            "rows": str(args.rows),
            "fit_items": str(args.fit_items),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(
        f"gated noise delta {result['all']['gated_delta_points']:.2f} points; "
        f"gain {result['all']['gated_gain_rows']}, loss {result['all']['gated_loss_rows']}"
    )
    print(f"ungated noise delta {result['all']['ungated_delta_points']:.2f} points")
    if "clean" in result:
        clean = result["clean"]["all"]
        print(
            f"clean delta {clean['gated_delta_points']:.2f} points; triggers "
            f"{clean['trigger_rows']}/{clean['rows']} ({100 * clean['trigger_rate']:.2f}%), "
            f"loss {clean['gated_loss_rows']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
