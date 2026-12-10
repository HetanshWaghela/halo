"""Build the absent-capitalised-detail memory evaluation rows from dev and Taskmaster-1."""

# ruff: noqa: T201
import argparse
from pathlib import Path

from competition.initials.evaluation.jsonl import read_jsonl, sha256_file, write_json, write_jsonl
from competition.initials.evaluation.memory import build_name_rows, write_memory_evaluation_store


def build(items_dev: Path, items_tm1: Path, output_dir: Path, distractors: int = 20) -> dict:
    dev_rows = read_jsonl(items_dev)
    tm1_rows = read_jsonl(items_tm1)
    rows = build_name_rows(dev_rows, tm1_rows, distractor_count=distractors)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = output_dir / "name-rows.jsonl"
    store_path = output_dir / "name-memory-store.json"
    write_jsonl(rows_path, rows)
    store_info = write_memory_evaluation_store(rows, store_path)
    summary = {
        "schema": 1,
        "inputs": {
            "dev": {"path": str(items_dev), "sha256": sha256_file(items_dev)},
            "taskmaster1": {"path": str(items_tm1), "sha256": sha256_file(items_tm1)},
        },
        "selection": "new-wording rows whose target has a capitalised detail absent from the conversation",
        "rows": len(rows),
        "by_source_panel": {
            panel: sum(1 for row in rows if (row.get("meta") or {}).get("source_panel") == panel)
            for panel in ("dev", "tm1")
        },
        "distractor_names_per_row": distractors,
        "memory_store": {**store_info, "sha256": sha256_file(store_path)},
        "artifacts": {"name_rows_sha256": sha256_file(rows_path)},
    }
    write_json(output_dir / "name-rows-summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--taskmaster1", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--distractors", type=int, default=20)
    args = parser.parse_args()
    if args.distractors < 0:
        parser.error("--distractors must be non-negative")
    summary = build(args.dev, args.taskmaster1, args.output_dir, args.distractors)
    print(
        f"rows={summary['rows']} dev={summary['by_source_panel']['dev']} "
        f"tm1={summary['by_source_panel']['tm1']} distractors={summary['distractor_names_per_row']}"
    )
    print(f"wrote {args.output_dir}")


if __name__ == "__main__":
    main()
