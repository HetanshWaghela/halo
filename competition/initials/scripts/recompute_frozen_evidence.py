"""Recompute the frozen-panels evidence table from row-level artifacts."""

# ruff: noqa: T201
import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import Any

try:
    from competition.initials.evaluation.decoding import letters_match, visible_ranked_candidates
    from competition.initials.evaluation.jsonl import iter_jsonl, sha256_file, write_json
    from competition.initials.evaluation.rerank import rank_candidates
    from competition.initials.evaluation.run import BASE_MODEL_NAME, load_rows
    from competition.initials.evaluation.scoring import exact_at_k
    from competition.initials.evaluation.text_units import normalize_words
    from competition.initials.scripts.compare_frozen_rows import PANEL_ORDER, REPEAT_SEEDS, frozen_panel_contract
except ModuleNotFoundError:
    from evaluation.decoding import letters_match, visible_ranked_candidates
    from evaluation.jsonl import iter_jsonl, sha256_file, write_json
    from evaluation.rerank import rank_candidates
    from evaluation.run import BASE_MODEL_NAME, load_rows
    from evaluation.scoring import exact_at_k
    from evaluation.text_units import normalize_words
    from scripts.compare_frozen_rows import PANEL_ORDER, REPEAT_SEEDS, frozen_panel_contract

VOLUME = "initials-halo-runs"
BASE_RUN = "r10-evalprep-base-frozen-public-20261211T235044Z"
SHIPPED_RUN = "final-frozen-test-round14-1024"
BASE_MODEL_SLUG = "nvidia-NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
SHIPPED_TAGS = {
    42: "friday-instruction-tail-checkpoint-1024-filter-draws128-temperature1-topp1-rank-seqlogprob-data-v3",
    17: "friday-instruction-tail-checkpoint-1024-filter-draws128-temperature1-topp1-rank-seqlogprob-seed17-data-v3",
    73: "friday-instruction-tail-checkpoint-1024-filter-draws128-temperature1-topp1-rank-seqlogprob-seed73-data-v3",
}
METRICS = ("letter_valid", "target_in_valid_pool", "exact_at_3", "strict_exact_at_3")
METRIC_LABELS = {
    "letter_valid": "raw samples satisfying the initials",
    "target_in_valid_pool": "intended sentence anywhere in the valid 128-sample pool",
    "exact_at_3": "exact@3",
    "strict_exact_at_3": "exact@3 on unseen, non-near-duplicate wording",
}
SYSTEMS = ("plain-base", "four-shot-base", "shipped")
SYSTEM_LABELS = {"plain-base": "Plain base", "four-shot-base": "Four-shot base", "shipped": "Shipped"}


def remote_row_path(system: str, seed: int, panel: str) -> str:
    if system in {"plain-base", "four-shot-base"}:
        variant = "plain" if system == "plain-base" else "instructed"
        return (
            f"/results/{BASE_RUN}/evaluations/"
            f"frozen-{variant}-{BASE_MODEL_SLUG}-seed-{seed}/{panel}/scored-items.jsonl"
        )
    if system == "shipped":
        tag = SHIPPED_TAGS[seed]
        if panel == "tm1":
            tag = tag.replace("filter-draws128", "filter-rows1000-draws128")
        return f"/results/{SHIPPED_RUN}/{tag}/{panel}/scored-items.jsonl"
    raise ValueError(f"unknown system {system!r}")


def local_row_path(cache: Path, system: str, seed: int, panel: str) -> Path:
    return cache / system / f"seed-{seed}" / panel / "scored-items.jsonl"


def fetch_missing_rows(row_cache: Path) -> list[str]:
    fetched = []
    for system in SYSTEMS:
        for seed in REPEAT_SEEDS:
            for panel in PANEL_ORDER:
                destination = local_row_path(row_cache, system, seed, panel)
                if destination.is_file() and destination.stat().st_size:
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                remote = remote_row_path(system, seed, panel)
                print(f"fetching {remote}")
                subprocess.run(["modal", "volume", "get", VOLUME, remote, str(destination)], check=True)
                if not destination.is_file() or not destination.stat().st_size:
                    raise RuntimeError(f"download produced no file: {destination}")
                fetched.append(str(destination))
    return fetched


def close_rate(actual: float, expected: float, context: str) -> None:
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{context}: recomputed rate {actual:.15f} != summary rate {expected:.15f}")


def close_count(actual: int, expected: int, context: str) -> None:
    if actual != expected:
        raise ValueError(f"{context}: recomputed count {actual} != summary count {expected}")


def reconstructed_ranked(item: dict[str, Any], letters: str, valid_draws: int, context: str) -> list[dict[str, Any]]:
    """Rebuild the displayed ranking from the saved candidate pool and ranking contract."""
    candidates = [dict(row) for row in item.get("candidates") or []]
    candidate_draws = sum(int(row.get("count", 0)) for row in candidates)
    if candidate_draws != valid_draws:
        raise ValueError(f"{context}: candidate counts cover {candidate_draws} valid draws, expected {valid_draws}")
    rank_info = item.get("rank") or {}
    rank_mode = str(rank_info.get("mode", "seqlogprob"))
    mix_weight = float(rank_info.get("mix_weight", 1.0))
    ranked = rank_candidates(candidates, rank_mode, mix_weight) if candidates else []
    decode_mode = str((item.get("decode") or {}).get("mode", "filter"))
    visible = visible_ranked_candidates(ranked, letters, decode_mode)
    stored_texts = [str(row.get("text", "")) for row in item.get("ranked") or []]
    rebuilt_texts = [str(row.get("text", "")) for row in visible]
    if stored_texts != rebuilt_texts:
        raise ValueError(f"{context}: rebuilt displayed ranking does not match the stored ranking")
    return visible


def compute_panel_rows(row_path: Path, input_rows: list[dict[str, Any]], context: str) -> dict[str, Any]:
    inputs = {str(row["id"]): row for row in input_rows}
    rows_seen: set[str] = set()
    samples = 0
    valid_samples = 0
    items = 0
    pool_hits = 0
    exact_hits = 0
    strict_items = 0
    strict_hits = 0
    stored_score_mismatches = []
    for item in iter_jsonl(row_path):
        row_id = str(item.get("id"))
        if row_id not in inputs:
            raise ValueError(f"{context}: row id {row_id!r} is not in the frozen input")
        if row_id in rows_seen:
            raise ValueError(f"{context}: duplicate row id {row_id!r}")
        rows_seen.add(row_id)
        source = inputs[row_id]
        letters = str(item.get("letters", ""))
        if letters != source["letters"]:
            raise ValueError(f"{context}:{row_id}: row letters do not match the frozen input")
        for field in ("wording", "noise", "split", "group", "source"):
            if str(item.get(field, "")) != str(source[field]):
                raise ValueError(f"{context}:{row_id}: {field} does not match the frozen input")
        if bool(item.get("near_duplicate", False)) != bool(source.get("near_duplicate", False)):
            raise ValueError(f"{context}:{row_id}: near_duplicate does not match the frozen input")
        draws = [str(draw) for draw in item.get("draws") or []]
        if not draws:
            raise ValueError(f"{context}:{row_id}: no draws")
        valid = [letters_match(draw, letters) for draw in draws]
        samples += len(draws)
        valid_samples += sum(valid)
        target = str(source["target"])
        wanted = normalize_words(target)
        in_pool = any(
            is_valid and normalize_words(" ".join(draw.strip().split())) == wanted
            for draw, is_valid in zip(draws, valid, strict=True)
        )
        pool_hits += int(in_pool)
        ranked = reconstructed_ranked(item, letters, sum(valid), f"{context}:{row_id}")
        exact3 = exact_at_k(target, ranked, 3)
        exact_hits += int(exact3)
        stored = (item.get("scores") or {}).get("exact_words@3")
        if isinstance(stored, bool) and stored != exact3:
            stored_score_mismatches.append(row_id)
        is_strict = source["wording"] == "new" and not bool(source.get("near_duplicate", False))
        strict_items += int(is_strict)
        strict_hits += int(is_strict and exact3)
        items += 1
    missing = sorted(set(inputs) - rows_seen)
    if missing:
        raise ValueError(f"{context}: {len(missing)} frozen rows are missing, first {missing[0]!r}")
    if items != len(input_rows):
        raise ValueError(f"{context}: row file has {items} rows, expected {len(input_rows)}")
    if stored_score_mismatches:
        raise ValueError(f"{context}: stored exact_words@3 differs on {stored_score_mismatches[:3]}")
    return {
        "items": items,
        "samples": samples,
        "valid_samples": valid_samples,
        "pool_hits": pool_hits,
        "exact_hits": exact_hits,
        "strict_items": strict_items,
        "strict_hits": strict_hits,
        "rates": {
            "letter_valid": valid_samples / samples if samples else 0.0,
            "target_in_valid_pool": pool_hits / items if items else 0.0,
            "exact_at_3": exact_hits / items if items else 0.0,
            "strict_exact_at_3": strict_hits / strict_items if strict_items else 0.0,
        },
    }


def base_summary_panel(base_root: Path, system: str, seed: int, panel: str) -> dict[str, float | int]:
    variant = "plain" if system == "plain-base" else "instructed"
    path = base_root / "evaluations" / f"frozen-{variant}-{BASE_MODEL_SLUG}-seed-{seed}" / "aggregate-summary.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    for row in document.get("panels", []):
        if row.get("panel") == panel:
            return {
                "exact_at_3": float(row["all"]["rate"]),
                "exact_hits": int(row["all"]["hits"]),
                "items": int(row["all"]["items"]),
                "strict_exact_at_3": float(row["strict"]["rate"]),
                "strict_hits": int(row["strict"]["hits"]),
                "strict_items": int(row["strict"]["items"]),
            }
    raise ValueError(f"{path}: no panel {panel}")


def shipped_summary_panel(shipped_root: Path, seed: int, panel: str) -> dict[str, float | int]:
    path = shipped_root / f"seed{seed}" / f"{panel}-summary.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    return {
        "letter_valid": 1.0 - float(document["pool"]["letter_mismatch_share"]["rate"]),
        "valid_samples": int(document["pool"]["letter_mismatch_share"]["samples"])
        - int(document["pool"]["letter_mismatch_share"]["mismatches"]),
        "samples": int(document["pool"]["letter_mismatch_share"]["samples"]),
        "target_in_valid_pool": float(document["pool"]["pass_at_n"]["rate"]),
        "pool_hits": int(document["pool"]["pass_at_n"]["hits"]),
        "exact_at_3": float(document["scores"]["all"]["exact_words@3"]["rate"]),
        "exact_hits": int(document["scores"]["all"]["exact_words@3"]["hits"]),
        "items": int(document["scores"]["all"]["items"]),
        "strict_exact_at_3": float(document["scores"]["strict"]["exact_words@3"]["rate"]),
        "strict_hits": int(document["scores"]["strict"]["exact_words@3"]["hits"]),
        "strict_items": int(document["scores"]["strict"]["items"]),
    }


def validate_input_contract() -> dict[str, dict[str, Any]]:
    contract = frozen_panel_contract()
    for panel, info in contract.items():
        actual = sha256_file(info["path"])
        if actual != info["sha256"]:
            raise ValueError(f"{panel}: committed input hash {actual} != manifest hash {info['sha256']}")
    return contract


def validate_against_summary(
    system: str,
    seed: int,
    panel: str,
    measured: dict[str, Any],
    base_root: Path,
    shipped_root: Path,
) -> dict[str, Any]:
    expected = (
        base_summary_panel(base_root, system, seed, panel)
        if system in {"plain-base", "four-shot-base"}
        else shipped_summary_panel(shipped_root, seed, panel)
    )
    context = f"{system}/seed{seed}/{panel}"
    compared = []
    for metric in METRICS:
        if metric not in expected:
            continue
        close_rate(float(measured["rates"][metric]), float(expected[metric]), f"{context} {metric}")
        compared.append(metric)
    count_fields = {
        "items": "items",
        "samples": "samples",
        "valid_samples": "valid_samples",
        "pool_hits": "pool_hits",
        "exact_hits": "exact_hits",
        "strict_items": "strict_items",
        "strict_hits": "strict_hits",
    }
    for measured_field, expected_field in count_fields.items():
        if expected_field in expected:
            close_count(int(measured[measured_field]), int(expected[expected_field]), f"{context} {expected_field}")
    return {"compared_metrics": compared, "status": "matched"}


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def aggregate_cells(cells: dict[tuple[str, int, str], dict[str, Any]]) -> dict[str, Any]:
    systems: dict[str, Any] = {}
    for system in SYSTEMS:
        system_rows = {}
        for metric in METRICS:
            all_values = []
            by_seed = {}
            by_panel = {}
            for seed in REPEAT_SEEDS:
                seed_values = []
                for panel in PANEL_ORDER:
                    value = float(cells[(system, seed, panel)]["rates"][metric])
                    seed_values.append(value)
                    all_values.append(value)
                    by_panel.setdefault(panel, []).append(value)
                by_seed[str(seed)] = mean(seed_values)
            system_rows[metric] = {
                "rate": mean(all_values),
                "percent": 100.0 * mean(all_values),
                "by_seed": {seed: {"rate": rate, "percent": 100.0 * rate} for seed, rate in by_seed.items()},
                "by_panel": {
                    panel: {"rate": mean(values), "percent": 100.0 * mean(values)} for panel, values in by_panel.items()
                },
            }
        systems[system] = {"label": SYSTEM_LABELS[system], "metrics": system_rows}
    return systems


def percent(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def markdown_table(systems: dict[str, Any]) -> str:
    lines = [
        "| Measurement | Plain base | Four-shot base | Shipped |",
        "|---|---:|---:|---:|",
    ]
    for metric in METRICS:
        values = [percent(float(systems[system]["metrics"][metric]["rate"])) for system in SYSTEMS]
        lines.append(f"| {METRIC_LABELS[metric]} | {values[0]} | {values[1]} | {values[2]} |")
    return "\n".join(lines) + "\n"


def build_evidence(base_root: Path, shipped_root: Path, row_cache: Path) -> dict[str, Any]:
    contract = validate_input_contract()
    cells: dict[tuple[str, int, str], dict[str, Any]] = {}
    validations = []
    for system in SYSTEMS:
        for seed in REPEAT_SEEDS:
            for panel in PANEL_ORDER:
                info = contract[panel]
                input_rows = load_rows(info["path"])[: int(info["eval_rows"])]
                path = local_row_path(row_cache, system, seed, panel)
                if not path.is_file():
                    raise FileNotFoundError(f"missing row file {path}; rerun with --fetch")
                context = f"{system}/seed{seed}/{panel} at {path}"
                measured = compute_panel_rows(path, input_rows, context)
                validation = validate_against_summary(system, seed, panel, measured, base_root, shipped_root)
                key = (system, seed, panel)
                cells[key] = {
                    **measured,
                    "path": str(path),
                    "remote_path": remote_row_path(system, seed, panel),
                    "sha256": sha256_file(path),
                    "validation": validation,
                }
                validations.append({"system": system, "seed": seed, "panel": panel, **validation})
    systems = aggregate_cells(cells)
    table = markdown_table(systems)
    return {
        "schema": 1,
        "kind": "frozen-evidence-recompute",
        "panel_order": list(PANEL_ORDER),
        "seeds": list(REPEAT_SEEDS),
        "systems": systems,
        "cells": {
            f"{system}/seed{seed}/{panel}": value for (system, seed, panel), value in sorted(cells.items())
        },
        "validation": {
            "input_hashes": {panel: info["sha256"] for panel, info in contract.items()},
            "summary_checks": validations,
        },
        "markdown": table,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-root", type=Path, required=True, help="base-frozen artifact root")
    parser.add_argument("--shipped-root", type=Path, required=True, help="directory with seed<NN>/<panel>-summary.json")
    parser.add_argument("--row-cache", type=Path, required=True, help="local row-file cache, outside the repository")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true", help="fetch missing scored-items files one at a time")
    args = parser.parse_args()
    if args.fetch:
        fetched = fetch_missing_rows(args.row_cache)
        print(f"fetched {len(fetched)} missing row files")
    document = build_evidence(args.base_root, args.shipped_root, args.row_cache)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "frozen-evidence.json", document)
    (args.output_dir / "frozen-evidence.md").write_text(document["markdown"], encoding="utf-8")
    print(document["markdown"], end="")


if __name__ == "__main__":
    main()
