"""Literal full-text typing effort reference."""

# ruff: noqa: T201
import argparse
from pathlib import Path
from typing import Any

from ..jsonl import read_jsonl, sha256_file, write_json, write_jsonl


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    rows = read_jsonl(args.items)
    if args.max_items is not None:
        rows = rows[: args.max_items]
    items: list[dict[str, Any]] = []
    for index, row in enumerate(rows, 1):
        target = str(row.get("messages", [{}])[-1].get("content", row.get("sentence", row.get("target", ""))))
        if not target:
            raise ValueError(f"{args.items}:{index}: target is missing")
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        row_id = str(row.get("id", f"row-{index}"))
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
                "exact_not_applicable": True,
                "draws": [],
                "ranked": [],
                "effort": {
                    "actions": len(target),
                    "suggestions_read": 0,
                    "literal_actions": len(target),
                },
            }
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    item_path = args.output_dir / "scored-items.jsonl"
    write_jsonl(item_path, items)
    actions = sum(int(item["effort"]["actions"]) for item in items)
    summary = {
        "schema": 1,
        "system": args.label,
        "items": str(args.items),
        "items_sha256": sha256_file(args.items),
        "exact_not_applicable": True,
        "effort": {"actions": actions, "actions_per_sentence": actions / len(items) if items else 0.0},
        "artifacts": {"scored_items_sha256": sha256_file(item_path)},
    }
    write_json(args.output_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Literal typing effort reference")
    parser.add_argument("--items", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--label", default="literal-typing")
    parser.add_argument("--max-items", type=int)
    args = parser.parse_args()
    summary = evaluate(args)
    print(f"items={len(read_jsonl(args.output_dir / 'scored-items.jsonl'))}")
    print(f"actions_per_sentence={summary['effort']['actions_per_sentence']:.3f}")


if __name__ == "__main__":
    main()
