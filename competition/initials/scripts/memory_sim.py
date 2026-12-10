"""Measure the fixed-pool effect of the memory word bonus on absent-name rows."""

# ruff: noqa: T201
import argparse
import copy
from pathlib import Path
from typing import Any

from competition.initials.evaluation.jsonl import read_jsonl, sha256_file, write_json, write_jsonl
from competition.initials.evaluation.memory import apply_memory_bonus
from competition.initials.evaluation.scoring import exact_at_k


def _read_predictions(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row.get("id", "")): row for row in read_jsonl(path)}


def evaluate_memory_pool(
    name_rows_path: Path,
    dev_per_item: Path,
    tm1_per_item: Path,
    output_dir: Path,
    row_limit: int | None = None,
    bonus: float = 2.0,
    candidate_limit: int | None = None,
) -> dict[str, Any]:
    rows = read_jsonl(name_rows_path)
    if row_limit is not None:
        rows = rows[:row_limit]
    predictions = {
        "dev": _read_predictions(dev_per_item),
        "tm1": _read_predictions(tm1_per_item),
    }
    output_rows = []
    missing = []
    for row in rows:
        meta = row.get("meta") or {}
        source = str(meta.get("source_panel", ""))
        prediction = predictions.get(source, {}).get(str(row.get("id", "")))
        if prediction is None:
            missing.append(str(row.get("id", "")))
            continue
        memory = meta.get("memory") or {}
        entries = [dict(entry) for entry in memory.get("entries") or []]
        target_names = {str(entry.get("text", "")) for entry in entries if entry.get("role") == "target"}
        distractors = {str(entry.get("text", "")) for entry in entries if entry.get("role") == "distractor"}
        candidates = copy.deepcopy(prediction.get("candidates") or [])
        candidates.sort(
            key=lambda candidate: (
                -float(candidate.get("seqlogprob", 0.0)),
                int(candidate.get("first_draw", 0)),
                str(candidate.get("text", "")),
            )
        )
        if candidate_limit is not None:
            candidates = candidates[:candidate_limit]
        baseline_hit = exact_at_k(
            str((row.get("messages") or [{}])[-1].get("content", "")), prediction.get("ranked") or [], 3
        )
        bonus_candidates = apply_memory_bonus(candidates, str(meta.get("letters", "")), entries, bonus)
        memory_hit = exact_at_k(str((row.get("messages") or [{}])[-1].get("content", "")), bonus_candidates, 3)
        top3 = bonus_candidates[:3]
        target_matches = sorted(
            {
                match
                for row_candidate in top3
                for match in row_candidate.get("memory_matches", [])
                if match in target_names
            }
        )
        distractor_matches = sorted(
            {
                match
                for row_candidate in top3
                for match in row_candidate.get("memory_matches", [])
                if match in distractors
            }
        )
        output_rows.append(
            {
                "id": row.get("id"),
                "source_panel": source,
                "baseline_exact_words@3": baseline_hit,
                "memory_exact_words@3": memory_hit,
                "target_memory_matches@3": target_matches,
                "distractor_memory_matches@3": distractor_matches,
                "candidate_count": len(candidates),
                "memory_bonus": bonus,
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    per_item_path = output_dir / "memory-per-item.jsonl"
    write_jsonl(per_item_path, output_rows)
    count = len(output_rows)
    baseline_hits = sum(bool(row["baseline_exact_words@3"]) for row in output_rows)
    memory_hits = sum(bool(row["memory_exact_words@3"]) for row in output_rows)
    distractor_rows = sum(bool(row["distractor_memory_matches@3"]) for row in output_rows)
    target_match_rows = sum(bool(row["target_memory_matches@3"]) for row in output_rows)
    by_source = {}
    for source in ("dev", "tm1"):
        source_rows = [row for row in output_rows if row["source_panel"] == source]
        source_count = len(source_rows)
        by_source[source] = {
            "rows": source_count,
            "baseline_exact_words@3": sum(bool(row["baseline_exact_words@3"]) for row in source_rows) / source_count
            if source_count
            else 0.0,
            "memory_exact_words@3": sum(bool(row["memory_exact_words@3"]) for row in source_rows) / source_count
            if source_count
            else 0.0,
        }
    summary = {
        "schema": 1,
        "inputs": {
            "name_rows": {"path": str(name_rows_path), "sha256": sha256_file(name_rows_path)},
            "dev_per_item": {"path": str(dev_per_item), "sha256": sha256_file(dev_per_item)},
            "tm1_per_item": {"path": str(tm1_per_item), "sha256": sha256_file(tm1_per_item)},
        },
        "items": count,
        "missing_predictions": len(missing),
        "bonus": bonus,
        "candidate_limit": candidate_limit,
        "fixed_pool_note": "post-hoc bonus over the stored candidate pool; it cannot measure beam-expansion rescue or prompt-line effects",
        "baseline_exact_words@3": {"hits": baseline_hits, "rate": baseline_hits / count if count else 0.0},
        "memory_exact_words@3": {"hits": memory_hits, "rate": memory_hits / count if count else 0.0},
        "top3_gain_percentage_points": ((memory_hits - baseline_hits) / count * 100.0) if count else 0.0,
        "target_memory_match_rows@3": {"rows": target_match_rows, "rate": target_match_rows / count if count else 0.0},
        "distractor_memory_match_rows@3": {"rows": distractor_rows, "rate": distractor_rows / count if count else 0.0},
        "by_source_panel": by_source,
        "artifacts": {"memory_per_item_sha256": sha256_file(per_item_path)},
    }
    write_json(output_dir / "memory-summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name-rows", type=Path, required=True)
    parser.add_argument("--dev-per-item", type=Path, required=True)
    parser.add_argument("--tm1-per-item", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--row-limit", type=int)
    parser.add_argument("--bonus", type=float, default=2.0)
    parser.add_argument("--candidate-limit", type=int)
    args = parser.parse_args()
    summary = evaluate_memory_pool(
        args.name_rows,
        args.dev_per_item,
        args.tm1_per_item,
        args.output_dir,
        row_limit=args.row_limit,
        bonus=args.bonus,
        candidate_limit=args.candidate_limit,
    )
    print(
        f"items={summary['items']} missing={summary['missing_predictions']} "
        f"exact3={summary['baseline_exact_words@3']['rate']:.4f}->{summary['memory_exact_words@3']['rate']:.4f} "
        f"gain={summary['top3_gain_percentage_points']:.2f}pp distractors={summary['distractor_memory_match_rows@3']['rate']:.4f}"
    )
    print(f"wrote {args.output_dir}")


if __name__ == "__main__":
    main()
