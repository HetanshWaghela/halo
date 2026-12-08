"""Saved-phrase reference system."""

# ruff: noqa: T201
import argparse
from pathlib import Path
from typing import Any

from .._compat import letters_for
from ..jsonl import read_jsonl, sha256_file, write_json, write_jsonl
from ..scoring import score_item, summarize_scores
from ..text_units import letter_distance


def load_phrases(path: Path) -> list[str]:
    phrases = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not phrases:
        raise ValueError(f"{path} has no phrases")
    return phrases


def rank_phrases(phrases: list[str], letters: str) -> list[dict[str, Any]]:
    rows = []
    for index, phrase in enumerate(phrases):
        distance = letter_distance(letters, phrase, letters_for)
        rows.append((distance, index, phrase))
    rows.sort()
    return [
        {"text": phrase, "votes": 1, "letter_fit": distance, "first_draw": index}
        for distance, index, phrase in rows[:5]
    ]


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    phrases = load_phrases(args.phrases)
    rows = read_jsonl(args.items)
    if args.max_items is not None:
        rows = rows[: args.max_items]
    items = []
    for index, row in enumerate(rows, 1):
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError(f"{args.items}:{index}: evaluation rows must contain target sentences")
        target = str(messages[-1].get("content", ""))
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        letters = str(meta.get("letters") or letters_for(target))
        row_id = str(row.get("id", f"row-{index}"))
        ranked = rank_phrases(phrases, letters)
        items.append(
            {
                "id": row_id,
                "system": args.label,
                "seed": 0,
                "group": str(meta.get("group", row_id)),
                "source": str(meta.get("source", "unknown")),
                "split": str(meta.get("split", "unknown")),
                "noise": str(meta.get("noise", "unknown")),
                "wording": str(meta.get("wording", "unknown")),
                "letters": letters,
                "predictor": {"kind": "saved-phrase-list", "phrases": len(phrases)},
                "draws": [entry["text"] for entry in ranked],
                "ranked": ranked,
                "scores": score_item(target, ranked),
            }
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "per-item.jsonl"
    write_jsonl(raw_path, items)
    scored_path = args.output_dir / "scored-items.jsonl"
    write_jsonl(scored_path, items)
    summary = {
        "schema": 1,
        "system": args.label,
        "items": str(args.items),
        "items_sha256": sha256_file(args.items),
        "phrases": str(args.phrases),
        "phrases_sha256": sha256_file(args.phrases),
        "artifacts": {"per_item_sha256": sha256_file(raw_path), "scored_items_sha256": sha256_file(scored_path)},
        "scores": summarize_scores(items),
    }
    write_json(args.output_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Saved-phrase reference system")
    parser.add_argument("--items", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--label", default="saved-phrase-list")
    parser.add_argument("--phrases", type=Path, default=Path(__file__).with_name("phrases.txt"))
    parser.add_argument("--max-items", type=int)
    args = parser.parse_args()
    summary = evaluate(args)
    rows = summary["scores"]["all"]["items"]
    for metric in ("exact_words@1", "exact_words@3", "exact_words@5", "exact_punctuation@3"):
        data = summary["scores"]["all"][metric]
        print(f"{metric}={data['hits']}/{rows} ({100.0 * data['rate']:.2f}%)")


if __name__ == "__main__":
    main()
