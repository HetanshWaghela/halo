"""Rescore stored general-skills outputs with the current scorer."""

import argparse
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.initials.evaluation.general import score_answer, summarize_categories, validate_rows  # noqa: E402
from competition.initials.evaluation.jsonl import read_jsonl, sha256_file, write_json, write_jsonl  # noqa: E402


def prompt_map(rows: list[dict[str, Any]], input_path: Path) -> dict[str, dict[str, Any]]:
    validate_rows(rows, input_path)
    prompts = {}
    for index, row in enumerate(rows, 1):
        row_id = str(row["id"])
        if row_id in prompts:
            raise ValueError(f"{input_path}:{index}: duplicate id {row_id!r}")
        prompts[row_id] = row
    return prompts


def validate_item_rows(rows: list[dict[str, Any]], items_path: Path) -> None:
    for index, row in enumerate(rows, 1):
        for field in ("id", "category", "scoring"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"{items_path}:{index}: rows need a non-empty {field}")
        for field in ("base_output", "tuned_output"):
            if not isinstance(row.get(field), str):
                raise ValueError(f"{items_path}:{index}: rows need a string {field}")


def model_name(rows: list[dict[str, Any]], field: str, items_path: Path) -> str:
    values = {str(row.get(field, "")) for row in rows}
    if len(values) != 1:
        raise ValueError(f"{items_path}: rows need one consistent {field}")
    return next(iter(values))


def rescore_rows(
    item_rows: list[dict[str, Any]], prompts: dict[str, dict[str, Any]], items_path: Path
) -> list[dict[str, Any]]:
    rescored = []
    for index, row in enumerate(item_rows, 1):
        row_id = str(row["id"])
        prompt_row = prompts.get(row_id)
        if prompt_row is None:
            raise ValueError(f"{items_path}:{index}: no prompt row for id {row_id!r}")
        for field in ("category", "scoring"):
            if row[field] != prompt_row[field]:
                raise ValueError(f"{items_path}:{index}: {field} is {row[field]!r}, expected {prompt_row[field]!r}")
        method = str(prompt_row["scoring"])
        answer = str(prompt_row["answer"])
        updated = dict(row)
        updated["base_correct"] = score_answer(str(row["base_output"]), answer, method, prompt_row)
        updated["tuned_correct"] = score_answer(str(row["tuned_output"]), answer, method, prompt_row)
        rescored.append(updated)
    return rescored


def rescore_general(args: argparse.Namespace) -> dict[str, Any]:
    prompt_rows = read_jsonl(args.input)
    prompts = prompt_map(prompt_rows, args.input)
    item_rows = read_jsonl(args.items)
    if not item_rows:
        raise ValueError("no stored general-skills items")
    validate_item_rows(item_rows, args.items)
    result_rows = rescore_rows(item_rows, prompts, args.items)
    categories, failing_categories, max_drop = summarize_categories(result_rows, args.seed, args.fail_drop)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "general-items.jsonl", result_rows)
    summary = {
        "schema": 1,
        "input": str(args.input),
        "input_sha256": sha256_file(args.input),
        "seed": args.seed,
        "base_model": model_name(result_rows, "base_model", args.items),
        "tuned_model": model_name(result_rows, "tuned_model", args.items),
        "categories": categories,
        "max_drop_points": max_drop,
        "fail_drop_points": args.fail_drop,
        "failing_categories": failing_categories,
        "passes": not failing_categories,
    }
    write_json(args.output_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Rescore stored general-skills outputs")
    parser.add_argument("--items", required=True, type=Path, help="existing general-items.jsonl")
    parser.add_argument("--input", required=True, type=Path, help="general prompts JSONL with answers")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fail-drop", type=float, default=2.0)
    args = parser.parse_args()
    if args.fail_drop < 0:
        parser.error("--fail-drop must be non-negative")
    summary = rescore_general(args)
    for category, data in sorted(summary["categories"].items()):
        print(
            f"{category}: base={data['base_hits']}/{data['items']} tuned={data['tuned_hits']}/{data['items']} "
            f"drop={data['drop_points']:.2f} points ci95={data['tuned_minus_base_points_ci95']}"
        )
    print(f"max_drop_points={summary['max_drop_points']:.2f} fail_drop={args.fail_drop:.2f}")
    print("PASS" if summary["passes"] else "FAIL")
    raise SystemExit(0 if summary["passes"] else 1)


if __name__ == "__main__":
    main()
