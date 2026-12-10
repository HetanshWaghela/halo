"""Effort accounting for first-letter typing under the locked interaction rules."""

# ruff: noqa: T201
import argparse
from pathlib import Path
from typing import Any

from ._compat import letters_for
from .corrections import summarize_correction_items
from .jsonl import read_jsonl, sha256_file, write_json, write_jsonl
from .repair import initial_key_presses, manual_completion
from .scoring import exact_at_k
from .text_units import scan_keyboard_units

VISIBLE_SUGGESTIONS = 3


def completion_actions(sentence: str) -> int:
    """Count the characters needed to finish every word after its typed symbols are kept."""
    total = 0
    for unit in scan_keyboard_units(sentence):
        typed_symbols = len(letters_for(unit).split())
        total += max(len(unit) - typed_symbols, 0)
    return total


def static_interaction(target: str, letters: str, ranked: list[dict[str, Any]]) -> dict[str, int | bool]:
    """Apply the written rule without benefitting from unrecorded later model replies.

    A hit costs the letter keys, one request and one selection. On a miss the letter keys and
    the request are still spent, the displayed list has been read, and every unfinished character
    is completed in place.
    """
    letter_keys = initial_key_presses(letters)
    hit_rank = None
    for index, row in enumerate(ranked[:VISIBLE_SUGGESTIONS], 1):
        if exact_at_k(target, [row], 1):
            hit_rank = index
            break
    if hit_rank is not None:
        return {
            "hit": True,
            "hit_rank": hit_rank,
            "actions": letter_keys + 2,
            "letter_keys": letter_keys,
            "requests": 1,
            "selections": 1,
            "completion_keys": 0,
            "suggestions_read": hit_rank,
        }
    repair = completion_actions(target)
    return {
        "hit": False,
        "hit_rank": 0,
        "actions": letter_keys + 1 + repair,
        "letter_keys": letter_keys,
        "requests": 1,
        "selections": 0,
        "completion_keys": repair,
        "suggestions_read": min(len(ranked), VISIBLE_SUGGESTIONS),
    }


def correction_interaction(target: str, letters: str, correction: dict[str, Any]) -> dict[str, int | bool]:
    """Charge the initial screen plus post-screen correction actions and any manual fallback."""
    letter_keys = initial_key_presses(letters)
    charged = int(correction.get("charged_actions", 0))
    hit = bool(correction.get("success"))
    if hit:
        selection = 1 if charged == 0 else 0
        return {
            "hit": True,
            "hit_rank": 1,
            "actions": letter_keys + 1 + charged + selection,
            "letter_keys": letter_keys,
            "requests": 1 + int(correction.get("searches", 0)),
            "selections": 1,
            "completion_keys": 0,
            "suggestions_read": VISIBLE_SUGGESTIONS,
            "correction_actions": charged,
        }
    best = str((correction.get("final") or {}).get("best", ""))
    completion = manual_completion(target, best)
    completion_keys = int(completion["presses"])
    return {
        "hit": False,
        "hit_rank": 0,
        "actions": letter_keys + 1 + charged + completion_keys,
        "letter_keys": letter_keys,
        "requests": 1 + int(correction.get("searches", 0)),
        "selections": 0,
        "completion_keys": completion_keys,
        "suggestions_read": VISIBLE_SUGGESTIONS,
        "correction_actions": charged,
    }


def evaluate_interaction(items_path: Path, predictions_path: Path, output_dir: Path) -> dict[str, Any]:
    targets: dict[str, tuple[str, str]] = {}
    for row in read_jsonl(items_path):
        row_id = str(row.get("id", ""))
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        target = str(row.get("messages", [{}])[-1].get("content", row.get("sentence", row.get("target", ""))))
        targets[row_id] = (target, str(meta.get("letters", "")))
    rows = []
    for prediction in read_jsonl(predictions_path):
        row_id = str(prediction.get("id", ""))
        if row_id not in targets:
            raise ValueError(f"prediction id {row_id!r} is not in {items_path}")
        target, letters = targets[row_id]
        letters = str(prediction.get("letters") or letters or letters_for(target))
        if isinstance(prediction.get("correction_sim"), dict):
            effort = correction_interaction(target, letters, prediction["correction_sim"])
        else:
            effort = static_interaction(target, letters, prediction.get("ranked", []))
        rows.append({**prediction, "effort": effort})
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "interaction-items.jsonl"
    write_jsonl(output_path, rows)
    count = len(rows)
    actions = sum(int(row["effort"]["actions"]) for row in rows)
    reads = sum(int(row["effort"]["suggestions_read"]) for row in rows)
    hits = sum(1 for row in rows if row["effort"]["hit"])
    summary = {
        "schema": 1,
        "items": count,
        "hits_in_visible_list": hits,
        "actions": actions,
        "actions_per_sentence": actions / count if count else 0.0,
        "suggestions_read": reads,
        "suggestions_read_per_sentence": reads / count if count else 0.0,
        "interaction_items_sha256": sha256_file(output_path),
        "correction": summarize_correction_items(rows),
    }
    write_json(output_dir / "interaction-summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply the first-letter effort rules to stored predictions")
    parser.add_argument("--items", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    summary = evaluate_interaction(args.items, args.predictions, args.output_dir)
    print(f"items={summary['items']}")
    print(f"actions_per_sentence={summary['actions_per_sentence']:.3f}")
    print(f"suggestions_read_per_sentence={summary['suggestions_read_per_sentence']:.3f}")
    print(f"hits_in_visible_list={summary['hits_in_visible_list']}")


if __name__ == "__main__":
    main()
