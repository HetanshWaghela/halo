"""Run the monotone correction simulator on a stored ranked-candidate pool."""

# ruff: noqa: T201
import argparse
from pathlib import Path
from typing import Any

from competition.initials.evaluation.corrections import (
    fixed_pool_query,
    simulate_monotone_correction,
    summarize_correction_items,
)
from competition.initials.evaluation.jsonl import read_jsonl, sha256_file, write_json, write_jsonl
from competition.initials.evaluation.run import load_rows
from competition.initials.evaluation.scoring import exact_at_k


def evaluate_stored_pool(
    items_path: Path,
    per_item_path: Path,
    output_dir: Path,
    max_steps: int = 3,
    pool_limit: int | None = None,
) -> dict[str, Any]:
    rows = load_rows(items_path)
    predictions = {str(row.get("id", "")): row for row in read_jsonl(per_item_path)}
    output_rows = []
    missing = []
    initial_hits = 0
    for row in rows:
        row_id = str(row.get("id", ""))
        prediction = predictions.get(row_id)
        if prediction is None:
            missing.append(row_id)
            continue
        ranked = prediction.get("ranked") or []
        initial_hit = exact_at_k(row["target"], ranked, 3)
        initial_hits += initial_hit
        ranked_texts = [str(entry.get("text", "")) for entry in ranked if isinstance(entry, dict)]
        query_texts = ranked_texts[:pool_limit] if pool_limit is not None else ranked_texts
        query = fixed_pool_query(query_texts)
        result = simulate_monotone_correction(row["target"], row["letters"], ranked_texts, query, max_steps)
        result["fixed_pool_upper_bound"] = True
        output_rows.append(
            {
                "id": row_id,
                "target_sha256": prediction.get("target_sha256"),
                "letters": row["letters"],
                "initial_exact_words@3": initial_hit,
                "pool_unique_candidates": len(
                    {str(entry.get("text", "")) for entry in ranked if isinstance(entry, dict)}
                ),
                "correction_sim": result,
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    per_item_output = output_dir / "correction-per-item.jsonl"
    write_jsonl(per_item_output, output_rows)
    aggregate = summarize_correction_items([row["correction_sim"] for row in output_rows])
    count = len(output_rows)
    summary = {
        "schema": 1,
        "inputs": {
            "items": {"path": str(items_path), "sha256": sha256_file(items_path)},
            "per_item": {"path": str(per_item_path), "sha256": sha256_file(per_item_path)},
        },
        "items": count,
        "missing_predictions": len(missing),
        "pool_limit": pool_limit,
        "initial_exact_words@3": {"hits": initial_hits, "rate": initial_hits / count if count else 0.0},
        "fixed_pool_note": "correction queries filter the stored ranked pool; unlike live exact search they cannot introduce a sentence absent from that pool",
        "counting": {
            "charged_actions": "post-initial actions: one for choosing the closest frame, one per typed correction character, one for final selection; a literal edit is one action plus replacement characters after the already typed initial",
            "regression_metric": "regression events divided by correct user actions, using normalized word Levenshtein distance",
        },
        "correction": aggregate,
        "artifacts": {"correction_per_item_sha256": sha256_file(per_item_output)},
    }
    write_json(output_dir / "correction-summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, required=True, help="source evaluation rows with prompts and targets")
    parser.add_argument("--per-item", type=Path, required=True, help="stored per-item ranked predictions")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--pool-limit", type=int)
    args = parser.parse_args()
    if args.max_steps < 0:
        parser.error("--max-steps must be non-negative")
    summary = evaluate_stored_pool(
        args.items, args.per_item, args.output_dir, args.max_steps, pool_limit=args.pool_limit
    )
    correction = summary["correction"]
    print(f"items={summary['items']} initial_exact@3={summary['initial_exact_words@3']['rate']:.4f}")
    print(
        "correction success={successful}/{items} after1={one:.4f} after2={two:.4f} regression_share={share:.4f}".format(
            successful=correction["successful"],
            items=correction["items"],
            one=correction["success_after_charged_actions"]["1"],
            two=correction["success_after_charged_actions"]["2"],
            share=correction["regression_action_share"],
        )
    )
    print(f"wrote {args.output_dir}")


if __name__ == "__main__":
    main()
