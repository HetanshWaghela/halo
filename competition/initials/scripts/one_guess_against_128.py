"""Recompute the post-hoc first-draw comparison from frozen row files."""

# ruff: noqa: T201
import argparse
from pathlib import Path
from typing import Any

import numpy as np

from competition.initials.evaluation.decoding import letters_match
from competition.initials.evaluation.jsonl import iter_jsonl, sha256_file, write_json
from competition.initials.evaluation.run import load_rows
from competition.initials.evaluation.scoring import exact_at_k
from competition.initials.evaluation.text_units import normalize_words
from competition.initials.scripts.compare_frozen_rows import PANEL_ORDER, REPEAT_SEEDS
from competition.initials.scripts.recompute_frozen_evidence import (
    local_row_path,
    reconstructed_ranked,
    remote_row_path,
    validate_input_contract,
)

TRAINED_SYSTEM = "shipped"
BASE_SYSTEM = "four-shot-base"
SYSTEMS = ("plain-base", "four-shot-base", "shipped")
DRAW_METRICS = ("first_raw", "first3_raw", "top3_final", "pool_valid", "pool_any")
METRIC_LABELS = {
    "first_raw": "first raw draw",
    "first3_raw": "anywhere in the first three raw draws",
    "top3_final": "final ranked top three",
    "pool_valid": "anywhere in the letter-valid 128-draw pool",
    "pool_any": "anywhere in 128 draws including letter-violating matches",
}
BOOTSTRAP_COMPARISONS = (
    ("first_raw_minus_pool_valid", TRAINED_SYSTEM, "first_raw", BASE_SYSTEM, "pool_valid"),
    ("first3_raw_minus_pool_valid", TRAINED_SYSTEM, "first3_raw", BASE_SYSTEM, "pool_valid"),
    ("top3_final_minus_pool_valid", TRAINED_SYSTEM, "top3_final", BASE_SYSTEM, "pool_valid"),
)


def normalized_surface(text: str) -> str:
    return normalize_words(" ".join(str(text).strip().split()))


def row_outcome(item: dict[str, Any], source: dict[str, Any], context: str, expected_draws: int = 128) -> dict[str, Any]:
    row_id = str(item.get("id"))
    letters = str(item.get("letters", ""))
    if letters != source["letters"]:
        raise ValueError(f"{context}:{row_id}: row letters do not match the frozen input")
    draws = [str(draw) for draw in item.get("draws") or []]
    if len(draws) != expected_draws:
        raise ValueError(f"{context}:{row_id}: expected {expected_draws} raw draws, got {len(draws)}")
    valid = [letters_match(draw, letters) for draw in draws]
    wanted = normalized_surface(source["target"])
    normalized = [normalized_surface(draw) for draw in draws]
    ranked = reconstructed_ranked(item, letters, sum(valid), f"{context}:{row_id}")
    return {
        "id": row_id,
        "cluster": str(source.get("group") or row_id),
        "strict": bool(source["wording"] == "new" and not source.get("near_duplicate", False)),
        "first_raw": bool(normalized and valid[0] and normalized[0] == wanted),
        "first3_raw": any(is_valid and text == wanted for text, is_valid in zip(normalized[:3], valid[:3], strict=True)),
        "top3_final": exact_at_k(str(source["target"]), ranked, 3),
        "pool_valid": wanted in {text for text, is_valid in zip(normalized, valid, strict=True) if is_valid},
        "pool_any": wanted in set(normalized),
    }


def load_panel_outcomes(
    row_cache: Path,
    contract: dict[str, dict[str, Any]],
    system: str,
    seed: int,
    panel: str,
    input_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    path = local_row_path(row_cache, system, seed, panel)
    if not path.is_file():
        raise FileNotFoundError(f"missing row file {path}")
    inputs = {str(row["id"]): row for row in input_rows}
    outcomes = {}
    for item in iter_jsonl(path):
        row_id = str(item.get("id"))
        if row_id not in inputs:
            raise ValueError(f"{path}: row id {row_id!r} is not in the frozen input")
        if row_id in outcomes:
            raise ValueError(f"{path}: duplicate row id {row_id!r}")
        outcomes[row_id] = row_outcome(item, inputs[row_id], f"{system}/seed{seed}/{panel}")
    missing = sorted(set(inputs) - set(outcomes))
    if missing:
        raise ValueError(f"{path}: {len(missing)} frozen rows are missing, first {missing[0]!r}")
    ordered = [outcomes[str(row["id"])] for row in input_rows]
    clusters = []
    cluster_index = {}
    for outcome in ordered:
        cluster = str(outcome["cluster"])
        if cluster not in cluster_index:
            cluster_index[cluster] = len(clusters)
            clusters.append(cluster)
    return {
        "path": str(path),
        "remote_path": remote_row_path(system, seed, panel),
        "sha256": sha256_file(path),
        "rows": ordered,
        "row_order": [str(row["id"]) for row in input_rows],
        "clusters": clusters,
        "cluster_indexes": [cluster_index[str(row["cluster"])] for row in ordered],
    }


def load_all_outcomes(row_cache: Path) -> dict[str, Any]:
    contract = validate_input_contract()
    panels: dict[str, Any] = {}
    cells: dict[str, Any] = {}
    for panel in PANEL_ORDER:
        info = contract[panel]
        rows = load_rows(info["path"])[: int(info["eval_rows"])]
        panels[panel] = {"input_rows": rows, "sha256": info["sha256"], "eval_rows": int(info["eval_rows"])}
    for system in SYSTEMS:
        for seed in REPEAT_SEEDS:
            for panel in PANEL_ORDER:
                key = f"{system}/seed{seed}/{panel}"
                cells[key] = load_panel_outcomes(row_cache, contract, system, seed, panel, panels[panel]["input_rows"])
    return {"contract": contract, "panels": panels, "cells": cells}


def hit_rate(rows: list[dict[str, Any]], metric: str, strict: bool = False) -> dict[str, Any]:
    selected = [row for row in rows if row["strict"]] if strict else rows
    hits = sum(bool(row[metric]) for row in selected)
    items = len(selected)
    return {"hits": hits, "items": items, "rate": hits / items if items else 0.0}


def aggregate_rates(data: dict[str, Any]) -> dict[str, Any]:
    output = {}
    for system in SYSTEMS:
        system_metrics = {}
        for metric in DRAW_METRICS:
            by_panel = {}
            seed_panel_values = []
            for panel in PANEL_ORDER:
                seed_values = []
                seed_rows = {}
                for seed in REPEAT_SEEDS:
                    rows = data["cells"][f"{system}/seed{seed}/{panel}"]["rows"]
                    all_rate = hit_rate(rows, metric)
                    strict_rate = hit_rate(rows, metric, strict=True)
                    seed_rows[str(seed)] = {"all": all_rate, "strict": strict_rate}
                    seed_values.append((all_rate["rate"], strict_rate["rate"]))
                    seed_panel_values.append((all_rate["rate"], strict_rate["rate"]))
                by_panel[panel] = {
                    "all": {"rate": sum(value[0] for value in seed_values) / len(seed_values)},
                    "strict": {"rate": sum(value[1] for value in seed_values) / len(seed_values)},
                    "by_seed": seed_rows,
                }
            system_metrics[metric] = {
                "equal_weight": {
                    "all": {"rate": sum(value[0] for value in seed_panel_values) / len(seed_panel_values)},
                    "strict": {"rate": sum(value[1] for value in seed_panel_values) / len(seed_panel_values)},
                },
                "by_panel": by_panel,
            }
        output[system] = system_metrics
    return output


def cluster_counts(rows: list[dict[str, Any]], metric: str) -> dict[str, np.ndarray]:
    clusters = []
    indexes = []
    lookup = {}
    for row in rows:
        cluster = str(row["cluster"])
        if cluster not in lookup:
            lookup[cluster] = len(clusters)
            clusters.append(cluster)
        indexes.append(lookup[cluster])
    count = len(clusters)
    all_hits = np.zeros(count, dtype=np.int32)
    all_items = np.zeros(count, dtype=np.int32)
    strict_hits = np.zeros(count, dtype=np.int32)
    strict_items = np.zeros(count, dtype=np.int32)
    for row, index in zip(rows, indexes, strict=True):
        hit = int(bool(row[metric]))
        all_hits[index] += hit
        all_items[index] += 1
        strict = int(bool(row["strict"]))
        strict_hits[index] += hit * strict
        strict_items[index] += strict
    return {
        "all_hits": all_hits,
        "all_items": all_items,
        "strict_hits": strict_hits,
        "strict_items": strict_items,
        "clusters": clusters,
    }


def percentile_interval(values: np.ndarray) -> dict[str, float]:
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {"low": float("nan"), "high": float("nan"), "finite_replicates": 0}
    return {
        "low": float(np.percentile(finite, 2.5)),
        "high": float(np.percentile(finite, 97.5)),
        "finite_replicates": int(len(finite)),
    }


def bootstrap_differences(data: dict[str, Any], replicates: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    output = {}
    for label, trained_system, trained_metric, base_system, base_metric in BOOTSTRAP_COMPARISONS:
        all_difference = np.zeros(replicates, dtype=np.float64)
        strict_difference = np.zeros(replicates, dtype=np.float64)
        strict_valid = np.ones(replicates, dtype=bool)
        for panel in PANEL_ORDER:
            stats = {}
            for system, metric in ((trained_system, trained_metric), (base_system, base_metric)):
                stats[(system, metric)] = {
                    seed: cluster_counts(data["cells"][f"{system}/seed{seed}/{panel}"]["rows"], metric)
                    for seed in REPEAT_SEEDS
                }
            first_stats = stats[(trained_system, trained_metric)][REPEAT_SEEDS[0]]
            cluster_count = len(first_stats["clusters"])
            offset = 0
            while offset < replicates:
                size = min(1000, replicates - offset)
                sample = rng.integers(0, cluster_count, size=(size, cluster_count))
                trained_all = np.zeros(size, dtype=np.float64)
                base_all = np.zeros(size, dtype=np.float64)
                trained_strict = np.zeros(size, dtype=np.float64)
                base_strict = np.zeros(size, dtype=np.float64)
                strict_ok = np.ones(size, dtype=bool)
                for repeat_seed in REPEAT_SEEDS:
                    trained_stats = stats[(trained_system, trained_metric)][repeat_seed]
                    base_stats = stats[(base_system, base_metric)][repeat_seed]
                    trained_items = trained_stats["all_items"][sample].sum(axis=1)
                    base_items = base_stats["all_items"][sample].sum(axis=1)
                    trained_all += trained_stats["all_hits"][sample].sum(axis=1) / trained_items
                    base_all += base_stats["all_hits"][sample].sum(axis=1) / base_items
                    trained_strict_items = trained_stats["strict_items"][sample].sum(axis=1)
                    base_strict_items = base_stats["strict_items"][sample].sum(axis=1)
                    strict_ok &= trained_strict_items > 0
                    strict_ok &= base_strict_items > 0
                    trained_strict += trained_stats["strict_hits"][sample].sum(axis=1) / np.maximum(
                        trained_strict_items, 1
                    )
                    base_strict += base_stats["strict_hits"][sample].sum(axis=1) / np.maximum(base_strict_items, 1)
                scale = 1.0 / len(REPEAT_SEEDS)
                all_difference[offset : offset + size] += (trained_all - base_all) * scale / len(PANEL_ORDER)
                strict_difference[offset : offset + size] += (trained_strict - base_strict) * scale / len(PANEL_ORDER)
                strict_valid[offset : offset + size] &= strict_ok
                offset += size
        strict_difference = strict_difference.astype(np.float64)
        strict_difference[~strict_valid] = np.nan
        output[label] = {
            "trained_system": trained_system,
            "trained_metric": trained_metric,
            "base_system": base_system,
            "base_metric": base_metric,
            "replicates": replicates,
            "seed": seed,
            "cluster": "dialogue group, resampled once per panel and applied to every system and seed",
            "all": percentile_interval(all_difference),
            "strict": percentile_interval(strict_difference),
        }
    return output


def percent_rate(rate: float) -> float:
    return round(100.0 * rate, 4)


def summary_table(rates: dict[str, Any], bootstrap: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for metric in DRAW_METRICS:
        row = {"metric": metric, "label": METRIC_LABELS[metric]}
        for system in SYSTEMS:
            row[system] = {
                "all_percent": percent_rate(rates[system][metric]["equal_weight"]["all"]["rate"]),
                "strict_percent": percent_rate(rates[system][metric]["equal_weight"]["strict"]["rate"]),
            }
        rows.append(row)
    comparisons = {}
    for label, trained_system, trained_metric, base_system, base_metric in BOOTSTRAP_COMPARISONS:
        trained_all = rates[trained_system][trained_metric]["equal_weight"]["all"]["rate"]
        base_all = rates[base_system][base_metric]["equal_weight"]["all"]["rate"]
        trained_strict = rates[trained_system][trained_metric]["equal_weight"]["strict"]["rate"]
        base_strict = rates[base_system][base_metric]["equal_weight"]["strict"]["rate"]
        comparisons[label] = {
            "all_difference_points": 100.0 * (trained_all - base_all),
            "strict_difference_points": 100.0 * (trained_strict - base_strict),
            "bootstrap": bootstrap[label],
        }
    return {"metrics": rows, "comparisons": comparisons}


def per_panel_table(rates: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for panel in PANEL_ORDER:
        row = {"panel": panel}
        for system in SYSTEMS:
            row[system] = {
                metric: {
                    "all_percent": percent_rate(rates[system][metric]["by_panel"][panel]["all"]["rate"]),
                    "strict_percent": percent_rate(rates[system][metric]["by_panel"][panel]["strict"]["rate"]),
                }
                for metric in DRAW_METRICS
            }
        rows.append(row)
    return rows


def build_analysis(row_cache: Path, replicates: int = 10_000, bootstrap_seed: int = 42) -> dict[str, Any]:
    data = load_all_outcomes(row_cache)
    rates = aggregate_rates(data)
    bootstrap = bootstrap_differences(data, replicates, bootstrap_seed)
    return {
        "schema": 1,
        "kind": "posthoc-one-guess-against-128",
        "analysis_status": "post-hoc analysis; the first-draw comparison was identified after the frozen evaluation",
        "panel_order": list(PANEL_ORDER),
        "seeds": list(REPEAT_SEEDS),
        "systems": list(SYSTEMS),
        "raw_draw_rule": "the original raw draw positions are used; letter-invalid draws count as unsuccessful draws and are not replaced",
        "strict_rule": "wording=new and near_duplicate=false",
        "rates": rates,
        "summary": summary_table(rates, bootstrap),
        "per_panel": per_panel_table(rates),
        "bootstrap": bootstrap,
        "row_files": {
            key: {"path": cell["path"], "remote_path": cell["remote_path"], "sha256": cell["sha256"]}
            for key, cell in sorted(data["cells"].items())
        },
    }


def print_headline(document: dict[str, Any]) -> None:
    comparison = document["summary"]["comparisons"]["first_raw_minus_pool_valid"]
    trained = document["rates"][TRAINED_SYSTEM]["first_raw"]["equal_weight"]
    base = document["rates"][BASE_SYSTEM]["pool_valid"]["equal_weight"]
    violating = document["rates"][BASE_SYSTEM]["pool_any"]["equal_weight"]
    print("post-hoc one-guess-against-128")
    print(f"trained first raw draw all={100.0 * trained['all']['rate']:.2f}% strict={100.0 * trained['strict']['rate']:.2f}%")
    print(f"four-shot base anywhere in 128 all={100.0 * base['all']['rate']:.2f}% strict={100.0 * base['strict']['rate']:.2f}%")
    print(
        "difference all="
        f"{comparison['all_difference_points']:.2f} points "
        f"[{100.0 * comparison['bootstrap']['all']['low']:.2f}, {100.0 * comparison['bootstrap']['all']['high']:.2f}]"
    )
    print(
        "difference strict="
        f"{comparison['strict_difference_points']:.2f} points "
        f"[{100.0 * comparison['bootstrap']['strict']['low']:.2f}, {100.0 * comparison['bootstrap']['strict']['high']:.2f}]"
    )
    print(f"four-shot base with letter-violating matches all={100.0 * violating['all']['rate']:.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args()
    if args.replicates < 1:
        raise ValueError("--replicates must be positive")
    document = build_analysis(args.row_cache, args.replicates, args.bootstrap_seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, document)
    print_headline(document)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
