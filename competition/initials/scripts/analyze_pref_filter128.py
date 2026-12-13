"""Analyze paired round-22 preference filter-128 results and apply the ship gate."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from competition.initials.evaluation.jsonl import write_json
from competition.initials.evaluation.text_units import normalize_words
from competition.initials.scripts.decide_tail import VALIDATION_PANELS, DecisionError, typing_comparison

EXPECTED_PANEL_ROWS = {"val-long-u": 524, "val-everyday-u": 1000, "val-short-u": 1500}
FILTER_DRAWS = 128
ESCALATION_DRAWS = 32


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise DecisionError(f"missing file: {path}") from error
    except json.JSONDecodeError as error:
        raise DecisionError(f"{path}: invalid JSON: {error}") from error
    if not isinstance(value, dict):
        raise DecisionError(f"{path}: expected a JSON object")
    return value


def load_entry(
    entry_dir: Path, label: str, *, decode: str, draws: int, require_full_panels: bool = True
) -> dict[str, Any]:
    path = entry_dir / "evaluation-summary.json"
    document = read_json(path)
    if str(document.get("decode")) != decode:
        raise DecisionError(f"{label}: decode must be {decode}, got {document.get('decode')!r}")
    if int(document.get("draws", 0)) != draws:
        raise DecisionError(f"{label}: draws must be {draws}, got {document.get('draws')!r}")
    if str(document.get("rank")) != "seqlogprob":
        raise DecisionError(f"{label}: rank must be seqlogprob, got {document.get('rank')!r}")
    for key in ("commit", "display_rule"):
        if not document.get(key):
            raise DecisionError(f"{label}: evaluation summary lacks {key}; regenerate it with the paired-grid code")
    panels = document.get("panels") or {}
    missing = [panel for panel in VALIDATION_PANELS if panel not in panels]
    if missing:
        raise DecisionError(f"{label}: missing validation panels {missing}")
    if require_full_panels:
        bad = {
            panel: int((panels.get(panel) or {}).get("input", {}).get("rows", 0))
            for panel in VALIDATION_PANELS
            if int((panels.get(panel) or {}).get("input", {}).get("rows", 0)) != EXPECTED_PANEL_ROWS[panel]
        }
        if bad:
            raise DecisionError(f"{label}: full-panel row counts differ from the 3,024-row contract: {bad}")
    return document


def require_same_measurement_rule(
    first: dict[str, Any], second: dict[str, Any], first_label: str, second_label: str
) -> None:
    """Refuse to pair rows produced by different code commits or candidate-display rules."""
    for key in ("commit", "display_rule"):
        if first.get(key) != second.get(key):
            raise DecisionError(
                f"cannot pair {first_label} with {second_label}: {key} differs "
                f"({first.get(key)!r} versus {second.get(key)!r})"
            )


def read_scored_rows(entry_dir: Path, panel: str) -> list[dict[str, Any]]:
    path = entry_dir / panel / "scored-items.jsonl"
    rows = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError as error:
        raise DecisionError(f"missing scored items: {path}") from error
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise DecisionError(f"{path}:{line_number}: invalid JSONL: {error}") from error
        if not isinstance(row, dict) or not row.get("id"):
            raise DecisionError(f"{path}:{line_number}: every row must be an object with an id")
        rows.append(row)
    ids = Counter(str(row["id"]) for row in rows)
    duplicates = sorted(row_id for row_id, count in ids.items() if count > 1)
    if duplicates:
        raise DecisionError(f"{path}: duplicate row ids, including {duplicates[:5]}")
    return rows


def target_index_in_ranked(row: dict[str, Any]) -> int:
    wanted = normalize_words(str(row.get("target", "")))
    for index, candidate in enumerate(row.get("ranked") or []):
        if normalize_words(str(candidate.get("text", ""))) == wanted:
            return index
    return -1


def target_candidate(row: dict[str, Any]) -> dict[str, Any] | None:
    wanted = normalize_words(str(row.get("target", "")))
    for candidate in row.get("candidates") or []:
        if normalize_words(str(candidate.get("text", ""))) == wanted:
            return candidate
    return None


def one_word_away_from_top3(row: dict[str, Any]) -> bool:
    target = normalize_words(str(row.get("target", ""))).split()
    if not target:
        return False
    for candidate in (row.get("ranked") or [])[:3]:
        words = normalize_words(str(candidate.get("text", ""))).split()
        if len(words) == len(target) and sum(left != right for left, right in zip(target, words, strict=True)) == 1:
            return True
    return False


def miss_bucket(row: dict[str, Any]) -> str:
    rank = target_index_in_ranked(row)
    if 0 <= rank < 3:
        return "won_top3"
    if 3 <= rank < 10:
        return "rank_4_to_10"
    if rank >= 10:
        return "rank_11_or_below"
    if one_word_away_from_top3(row):
        return "pool_absent_one_word"
    return "pool_absent_other"


def panel_measurement(rows: list[dict[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(miss_bucket(row), []).append(row)
    for bucket, bucket_rows in sorted(grouped.items()):
        draw_shares = []
        seqlogprobs = []
        for row in bucket_rows:
            candidate = target_candidate(row)
            if candidate is None:
                continue
            samples = int((row.get("pool") or {}).get("samples", 0))
            count = int(candidate.get("count", 0))
            if samples:
                draw_shares.append(count / samples)
            value = candidate.get("seqlogprob")
            if value is not None and math.isfinite(float(value)):
                seqlogprobs.append(float(value))
        buckets[bucket] = {
            "rows": len(bucket_rows),
            "share": len(bucket_rows) / len(rows) if rows else 0.0,
            "gold_rows_in_128": len(draw_shares),
            "gold_mean_empirical_draw_share": mean(draw_shares) if draw_shares else None,
            "gold_mean_seqlogprob": mean(seqlogprobs) if seqlogprobs else None,
        }
    return {
        "rows": len(rows),
        "exact_at_3": mean(1.0 if (row.get("scores") or {}).get("exact_words@3") else 0.0 for row in rows)
        if rows
        else 0.0,
        "gold_in_128_coverage": mean(1.0 if (row.get("pool") or {}).get("target_in_pool") else 0.0 for row in rows)
        if rows
        else 0.0,
        "buckets": buckets,
    }


def measurements_by_panel(entry_dir: Path) -> dict[str, dict[str, Any]]:
    return {panel: panel_measurement(read_scored_rows(entry_dir, panel)) for panel in VALIDATION_PANELS}


def transition_counts(
    baseline_rows: list[dict[str, Any]], arm_rows: list[dict[str, Any]], field: str
) -> dict[str, int]:
    baseline_by_id = {str(row["id"]): row for row in baseline_rows}
    arm_by_id = {str(row["id"]): row for row in arm_rows}
    if set(baseline_by_id) != set(arm_by_id):
        raise DecisionError("transition pairing failed: row ids differ")
    rescued = 0
    lost = 0
    for row_id, baseline in baseline_by_id.items():
        arm = arm_by_id[row_id]
        if field == "exact_at_3":
            before = bool((baseline.get("scores") or {}).get("exact_words@3"))
            after = bool((arm.get("scores") or {}).get("exact_words@3"))
        elif field == "gold_in_128":
            before = bool((baseline.get("pool") or {}).get("target_in_pool"))
            after = bool((arm.get("pool") or {}).get("target_in_pool"))
        else:
            raise ValueError(f"unknown transition field {field!r}")
        rescued += int(after and not before)
        lost += int(before and not after)
    return {"rescued": rescued, "lost": lost, "rows": len(baseline_rows)}


def paired_filter_analysis(
    arm_entry: Path,
    baseline_entry: Path,
    *,
    bootstrap_draws: int,
    bootstrap_seed: int,
    require_full_panels: bool = True,
) -> dict[str, Any]:
    baseline_document = load_entry(
        baseline_entry, "filter baseline", decode="filter", draws=FILTER_DRAWS, require_full_panels=require_full_panels
    )
    arm_document = load_entry(
        arm_entry, "filter arm", decode="filter", draws=FILTER_DRAWS, require_full_panels=require_full_panels
    )
    require_same_measurement_rule(baseline_document, arm_document, "filter baseline", "filter arm")
    comparison = typing_comparison(arm_entry, baseline_entry, bootstrap_draws, bootstrap_seed)
    exact_transitions = {}
    coverage_transitions = {}
    for panel in VALIDATION_PANELS:
        baseline_rows = read_scored_rows(baseline_entry, panel)
        arm_rows = read_scored_rows(arm_entry, panel)
        exact_transitions[panel] = transition_counts(baseline_rows, arm_rows, "exact_at_3")
        coverage_transitions[panel] = transition_counts(baseline_rows, arm_rows, "gold_in_128")
    return {
        "comparison": comparison,
        "baseline_measurements": measurements_by_panel(baseline_entry),
        "arm_measurements": measurements_by_panel(arm_entry),
        "exact_at_3_transitions": exact_transitions,
        "gold_in_128_transitions": coverage_transitions,
    }


def escalation_delta(
    arm_entry: Path,
    baseline_entry: Path,
    *,
    bootstrap_draws: int,
    bootstrap_seed: int,
    require_full_panels: bool = True,
) -> dict[str, Any]:
    baseline_document = load_entry(
        baseline_entry,
        "escalation baseline",
        decode="escalate",
        draws=ESCALATION_DRAWS,
        require_full_panels=require_full_panels,
    )
    arm_document = load_entry(
        arm_entry, "escalation arm", decode="escalate", draws=ESCALATION_DRAWS, require_full_panels=require_full_panels
    )
    require_same_measurement_rule(baseline_document, arm_document, "escalation baseline", "escalation arm")
    comparison = typing_comparison(arm_entry, baseline_entry, bootstrap_draws, bootstrap_seed)
    return {"comparison": comparison, "delta_points": comparison["mean_diff_points"]}


def ship_gate(primary: dict[str, Any], escalation: dict[str, Any] | None) -> dict[str, Any]:
    comparison = primary["comparison"]
    panel_min = min(float(panel["mean_diff_points"]) for panel in comparison["panels"])
    checks = {
        "paired_gain_at_least_2_points": float(comparison["mean_diff_points"]) >= 2.0,
        "dialogue_bootstrap_lower_bound_positive": float(comparison["ci95_points"][0]) > 0.0,
        "no_panel_below_minus_2_5": panel_min >= -2.5,
        "escalation_delta_at_least_zero": escalation is not None and float(escalation["delta_points"]) >= 0.0,
    }
    return {
        "ship": all(checks.values()),
        "checks": checks,
        "panel_minimum_points": panel_min,
        "missing_escalation": escalation is None,
    }


def attribution_gate(b_vs_a: dict[str, Any]) -> dict[str, Any]:
    comparison = b_vs_a["comparison"]
    credited = float(comparison["ci95_points"][0]) > 0.0
    return {
        "dmp_smpo_credit_over_matched_sft": credited,
        "mean_diff_points": comparison["mean_diff_points"],
        "ci95_points": comparison["ci95_points"],
    }


def markdown_summary(document: dict[str, Any]) -> str:
    primary = document["primary_b_vs_tail"]
    comparison = primary["comparison"]
    gate = document["ship_gate"]
    lines = [
        "# Round-22 preference filter-128 analysis",
        "",
        f"Ship gate: **{'PASS' if gate['ship'] else 'FAIL'}**.",
        "",
        f"- B minus tail exact@3: {comparison['mean_diff_points']:+.2f} points, dialogue-bootstrap 95% interval "
        f"{comparison['ci95_points'][0]:+.2f} to {comparison['ci95_points'][1]:+.2f}.",
        f"- Panel minimum: {gate['panel_minimum_points']:+.2f} points.",
    ]
    if document.get("escalation") is not None:
        lines.append(f"- Escalation delta: {document['escalation']['delta_points']:+.2f} points.")
    else:
        lines.append("- Escalation delta: missing, so the ship gate fails closed.")
    if document.get("b_vs_a") is not None:
        attribution = document["attribution"]
        lines.append(
            f"- B minus A: {attribution['mean_diff_points']:+.2f} points, lower bound "
            f"{attribution['ci95_points'][0]:+.2f}; DMP-SMPO credit: {attribution['dmp_smpo_credit_over_matched_sft']}."
        )
    lines.extend(
        [
            "",
            "| Panel | Baseline exact@3 | Arm exact@3 | Gold-in-128 baseline | Gold-in-128 arm | Rescued | Lost |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for panel in VALIDATION_PANELS:
        baseline = primary["baseline_measurements"][panel]
        arm = primary["arm_measurements"][panel]
        transitions = primary["exact_at_3_transitions"][panel]
        lines.append(
            f"| {panel} | {100.0 * baseline['exact_at_3']:.2f}% | {100.0 * arm['exact_at_3']:.2f}% | "
            f"{100.0 * baseline['gold_in_128_coverage']:.2f}% | {100.0 * arm['gold_in_128_coverage']:.2f}% | "
            f"{transitions['rescued']} | {transitions['lost']} |"
        )
    lines.append("")
    lines.append(
        "The JSON artifact contains gold empirical draw share and sequence log-probability by miss bucket for every panel."
    )
    return "\n".join(lines) + "\n"


def analyze(
    baseline_entry: Path,
    arm_b_entry: Path,
    output_dir: Path,
    *,
    arm_a_entry: Path | None = None,
    tail_resample_entry: Path | None = None,
    escalation_baseline_entry: Path | None = None,
    escalation_arm_b_entry: Path | None = None,
    bootstrap_draws: int = 10_000,
    bootstrap_seed: int = 42,
    require_full_panels: bool = True,
) -> dict[str, Any]:
    primary = paired_filter_analysis(
        arm_b_entry,
        baseline_entry,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=bootstrap_seed,
        require_full_panels=require_full_panels,
    )
    b_vs_a = None
    attribution = None
    if arm_a_entry is not None:
        b_vs_a = paired_filter_analysis(
            arm_b_entry,
            arm_a_entry,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=bootstrap_seed + 10,
            require_full_panels=require_full_panels,
        )
        attribution = attribution_gate(b_vs_a)
    noise_floor = None
    if tail_resample_entry is not None:
        noise_floor = paired_filter_analysis(
            baseline_entry,
            tail_resample_entry,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=bootstrap_seed + 20,
            require_full_panels=require_full_panels,
        )
    escalation = None
    if escalation_baseline_entry is not None or escalation_arm_b_entry is not None:
        if escalation_baseline_entry is None or escalation_arm_b_entry is None:
            raise DecisionError("both escalation baseline and escalation arm-B entries are required")
        escalation = escalation_delta(
            escalation_arm_b_entry,
            escalation_baseline_entry,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=bootstrap_seed + 30,
            require_full_panels=require_full_panels,
        )
    document = {
        "schema": 1,
        "kind": "pref-r22-filter128-analysis",
        "inputs": {
            "baseline_entry": str(baseline_entry),
            "arm_b_entry": str(arm_b_entry),
            "arm_a_entry": str(arm_a_entry) if arm_a_entry else None,
            "tail_resample_entry": str(tail_resample_entry) if tail_resample_entry else None,
            "escalation_baseline_entry": str(escalation_baseline_entry) if escalation_baseline_entry else None,
            "escalation_arm_b_entry": str(escalation_arm_b_entry) if escalation_arm_b_entry else None,
        },
        "primary_b_vs_tail": primary,
        "b_vs_a": b_vs_a,
        "attribution": attribution,
        "noise_floor_tail_seed42_vs_resample": noise_floor,
        "escalation": escalation,
        "ship_gate": ship_gate(primary, escalation),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "pref-filter128-analysis.json", document)
    (output_dir / "pref-filter128-analysis.md").write_text(markdown_summary(document), encoding="utf-8")
    return document


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-entry", type=Path, required=True)
    parser.add_argument("--arm-b-entry", type=Path, required=True)
    parser.add_argument("--arm-a-entry", type=Path)
    parser.add_argument("--tail-resample-entry", type=Path)
    parser.add_argument("--escalation-baseline-entry", type=Path)
    parser.add_argument("--escalation-arm-b-entry", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--allow-partial-panels", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    document = analyze(
        args.baseline_entry,
        args.arm_b_entry,
        args.output_dir,
        arm_a_entry=args.arm_a_entry,
        tail_resample_entry=args.tail_resample_entry,
        escalation_baseline_entry=args.escalation_baseline_entry,
        escalation_arm_b_entry=args.escalation_arm_b_entry,
        bootstrap_draws=args.bootstrap_draws,
        bootstrap_seed=args.bootstrap_seed,
        require_full_panels=not args.allow_partial_panels,
    )
    print(
        json.dumps({"ship": document["ship_gate"]["ship"], "checks": document["ship_gate"]["checks"]}, sort_keys=True)
    )


if __name__ == "__main__":
    main()
