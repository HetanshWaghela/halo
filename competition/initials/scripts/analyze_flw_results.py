"""Analyze the split First Lost Word filter-128 and general-gate results."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from competition.initials.evaluation.jsonl import write_json
from competition.initials.scripts import modal_serve
from competition.initials.scripts.analyze_pref_filter128 import (
    FILTER_DRAWS,
    load_entry,
    read_scored_rows,
    require_same_measurement_rule,
    transition_counts,
)
from competition.initials.scripts.decide_tail import (
    VALIDATION_PANELS,
    DecisionError,
    decide_three_repeat,
    dialogue_bootstrap,
    item_bootstrap,
    mean,
)

SEEDS = (42, 17, 73)
ARM_MODELS = ("tail", "ce", "matched_random", "flw")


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


def arm_model(run: str, checkpoint: int = 1024) -> str:
    return f"/mnt/halo/weighted-ce/{run}/checkpoint-{checkpoint}"


def default_models(build_id: str = "v1") -> dict[str, str]:
    return {
        "tail": "/mnt/halo/adapters/round10/friday-instruction-tail/checkpoint-1024",
        "ce": arm_model(f"wce-r10-arm-ce-{build_id}"),
        "matched_random": arm_model(f"wce-r10-arm-matched-random-{build_id}"),
        "flw": arm_model(f"wce-r10-arm-flw-{build_id}"),
        "flw512": arm_model(f"wce-r10-arm-flw-{build_id}", 512),
    }


class EntryLocator:
    """Map a grid model and seed to the deterministic output directory of one downloaded grid root."""

    def __init__(self, sources: list[tuple[Path, Path]]):
        self.entries: dict[tuple[str, int], tuple[Path, dict[str, Any]]] = {}
        for grid_path, results_root in sources:
            for entry in modal_serve.expand_grid_entries(modal_serve.load_grid(grid_path)):
                key = (str(entry["model"]), int(entry["seed"]))
                if key in self.entries:
                    raise DecisionError(f"duplicate grid entry for model {key[0]} seed {key[1]}")
                self.entries[key] = (results_root / str(entry["output_tag"]), entry)

    def entry(self, model: str, seed: int) -> Path:
        key = (model, int(seed))
        if key not in self.entries:
            raise DecisionError(f"no grid entry for model {model} seed {seed}")
        path, _entry = self.entries[key]
        if not (path / "evaluation-summary.json").is_file():
            raise DecisionError(f"missing downloaded evaluation entry: {path}")
        return path


def validate_filter_entry(path: Path, label: str, seed: int) -> dict[str, Any]:
    document = load_entry(path, label, decode="filter", draws=FILTER_DRAWS)
    if int(document.get("seed", -1)) != seed:
        raise DecisionError(f"{label}: expected seed {seed}, got {document.get('seed')!r}")
    return document


def load_validated_entries(
    locator: EntryLocator, model: str, seeds: tuple[int, ...], label: str
) -> dict[int, tuple[Path, dict[str, Any]]]:
    output = {}
    for seed in seeds:
        path = locator.entry(model, seed)
        output[seed] = (path, validate_filter_entry(path, f"{label} seed {seed}", seed))
    return output


def require_same_rule_across_seeds(entries: dict[int, tuple[Path, dict[str, Any]]], label: str) -> None:
    ordered = list(entries.items())
    for (first_seed, (_first_path, first)), (second_seed, (_second_path, second)) in zip(
        ordered, ordered[1:], strict=False
    ):
        require_same_measurement_rule(first, second, f"{label} seed {first_seed}", f"{label} seed {second_seed}")


def seed_average_rows(entries: dict[int, Path], panel: str, label: str) -> list[dict[str, Any]]:
    """Average exact@3 and pool@128 over seeds for every input row, preserving row identity."""
    by_seed = {seed: read_scored_rows(path, panel) for seed, path in entries.items()}
    first_seed = sorted(by_seed)[0]
    reference_order = [str(row["id"]) for row in by_seed[first_seed]]
    reference_ids = set(reference_order)
    for seed, rows in by_seed.items():
        if {str(row["id"]) for row in rows} != reference_ids:
            raise DecisionError(
                f"{label}: row ids differ across seeds on {panel}; seed {seed} does not match seed {first_seed}"
            )
    indexed = {seed: {str(row["id"]): row for row in rows} for seed, rows in by_seed.items()}
    output = []
    for row_id in reference_order:
        rows = [indexed[seed][row_id] for seed in sorted(indexed)]
        first = rows[0]
        group = str(first.get("group") or (first.get("meta") or {}).get("group") or row_id)
        exact_by_seed = {}
        pool_by_seed = {}
        for seed, row in zip(sorted(indexed), rows, strict=True):
            for field in ("prompt_sha256", "target_sha256"):
                if row.get(field) != first.get(field):
                    raise DecisionError(f"{label}: row {row_id} has different {field} across seeds")
            row_group = str(row.get("group") or (row.get("meta") or {}).get("group") or row_id)
            if row_group != group:
                raise DecisionError(f"{label}: row {row_id} has different dialogue groups across seeds")
            exact_by_seed[str(seed)] = bool((row.get("scores") or {}).get("exact_words@3"))
            pool_by_seed[str(seed)] = bool((row.get("pool") or {}).get("target_in_pool"))
        output.append(
            {
                "id": row_id,
                "group": group,
                "prompt_sha256": first.get("prompt_sha256"),
                "target_sha256": first.get("target_sha256"),
                "exact_at_3_by_seed": exact_by_seed,
                "pool_at_128_by_seed": pool_by_seed,
                "exact_at_3": mean(1.0 if hit else 0.0 for hit in exact_by_seed.values()),
                "pool_at_128": mean(1.0 if hit else 0.0 for hit in pool_by_seed.values()),
            }
        )
    return output


def pair_averaged_panel(
    panel: str, arm_rows: list[dict[str, Any]], baseline_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    arm_by_id = {row["id"]: row for row in arm_rows}
    baseline_by_id = {row["id"]: row for row in baseline_rows}
    if set(arm_by_id) != set(baseline_by_id):
        raise DecisionError(f"pairing failed on panel {panel}: row ids differ")
    paired = []
    for baseline in baseline_rows:
        row_id = baseline["id"]
        arm = arm_by_id[row_id]
        for field in ("prompt_sha256", "target_sha256"):
            if arm[field] != baseline[field]:
                raise DecisionError(f"pairing failed on panel {panel}: row {row_id} has different {field} values")
        if arm["group"] != baseline["group"]:
            raise DecisionError(f"pairing failed on panel {panel}: row {row_id} has different dialogue groups")
        paired.append(
            {
                "id": row_id,
                "group": arm["group"],
                "diff": float(arm["exact_at_3"]) - float(baseline["exact_at_3"]),
                "arm_exact_at_3": float(arm["exact_at_3"]),
                "baseline_exact_at_3": float(baseline["exact_at_3"]),
                "arm_pool_at_128": float(arm["pool_at_128"]),
                "baseline_pool_at_128": float(baseline["pool_at_128"]),
                "arm_exact_at_3_by_seed": arm["exact_at_3_by_seed"],
                "baseline_exact_at_3_by_seed": baseline["exact_at_3_by_seed"],
                "arm_pool_at_128_by_seed": arm["pool_at_128_by_seed"],
                "baseline_pool_at_128_by_seed": baseline["pool_at_128_by_seed"],
            }
        )
    return paired


def bootstrap_comparison(
    panels: dict[str, list[dict[str, Any]]], bootstrap_draws: int, bootstrap_seed: int
) -> dict[str, Any]:
    details = []
    for panel in VALIDATION_PANELS:
        rows = panels[panel]
        panel_diff = mean(float(row["diff"]) for row in rows)
        details.append(
            {
                "panel": panel,
                "rows": len(rows),
                "dialogues": len({row["group"] for row in rows}),
                "arm_exact_at_3": mean(float(row["arm_exact_at_3"]) for row in rows),
                "baseline_exact_at_3": mean(float(row["baseline_exact_at_3"]) for row in rows),
                "arm_pool_at_128": mean(float(row["arm_pool_at_128"]) for row in rows),
                "baseline_pool_at_128": mean(float(row["baseline_pool_at_128"]) for row in rows),
                "mean_diff": panel_diff,
                "mean_diff_points": 100.0 * panel_diff,
            }
        )
    point = mean(detail["mean_diff"] for detail in details)
    low, high = dialogue_bootstrap(panels, draws=bootstrap_draws, seed=bootstrap_seed)
    long_rows = panels["val-long-u"]
    long_groups: dict[str, list[float]] = defaultdict(list)
    for row in long_rows:
        long_groups[str(row["group"])].append(float(row["diff"]))
    long_low, long_high = item_bootstrap(list(long_groups.values()), draws=bootstrap_draws, seed=bootstrap_seed + 1)
    return {
        "mean_diff_points": 100.0 * point,
        "ci95_points": (100.0 * low, 100.0 * high),
        "panels": details,
        "long_sentence": {
            "mean_diff_points": 100.0 * mean(float(row["diff"]) for row in long_rows),
            "ci95_points": (100.0 * long_low, 100.0 * long_high),
        },
    }


def paired_seed_averaged_analysis(
    arm_entries: dict[int, tuple[Path, dict[str, Any]]],
    baseline_entries: dict[int, tuple[Path, dict[str, Any]]],
    *,
    arm_label: str,
    baseline_label: str,
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    if sorted(arm_entries) != sorted(baseline_entries):
        raise DecisionError(f"{arm_label} and {baseline_label} seeds differ")
    require_same_rule_across_seeds(arm_entries, arm_label)
    require_same_rule_across_seeds(baseline_entries, baseline_label)
    first_seed = sorted(arm_entries)[0]
    require_same_measurement_rule(
        arm_entries[first_seed][1],
        baseline_entries[first_seed][1],
        f"{arm_label} seed {first_seed}",
        f"{baseline_label} seed {first_seed}",
    )
    panels = {}
    per_row = {}
    per_seed_transitions = {}
    for panel in VALIDATION_PANELS:
        arm_rows = seed_average_rows({seed: value[0] for seed, value in arm_entries.items()}, panel, arm_label)
        baseline_rows = seed_average_rows(
            {seed: value[0] for seed, value in baseline_entries.items()}, panel, baseline_label
        )
        panels[panel] = pair_averaged_panel(panel, arm_rows, baseline_rows)
        per_row[panel] = panels[panel]
        per_seed_transitions[panel] = {}
        for seed in sorted(arm_entries):
            per_seed_transitions[panel][str(seed)] = {
                "exact_at_3": transition_counts(
                    read_scored_rows(baseline_entries[seed][0], panel),
                    read_scored_rows(arm_entries[seed][0], panel),
                    "exact_at_3",
                ),
                "gold_in_128": transition_counts(
                    read_scored_rows(baseline_entries[seed][0], panel),
                    read_scored_rows(arm_entries[seed][0], panel),
                    "gold_in_128",
                ),
            }
    return {
        "seeds": sorted(arm_entries),
        "comparison": bootstrap_comparison(panels, bootstrap_draws, bootstrap_seed),
        "per_row": per_row,
        "per_seed_transitions": per_seed_transitions,
        "entries": {
            arm_label: {str(seed): str(value[0]) for seed, value in arm_entries.items()},
            baseline_label: {str(seed): str(value[0]) for seed, value in baseline_entries.items()},
        },
    }


def screen_analysis(
    locator: EntryLocator, models: dict[str, str], bootstrap_draws: int, bootstrap_seed: int
) -> dict[str, Any]:
    tail = load_validated_entries(locator, models["tail"], (42,), "tail")
    flw1024 = load_validated_entries(locator, models["flw"], (42,), "flw@1024")
    flw512 = load_validated_entries(locator, models["flw512"], (42,), "flw@512")
    primary = paired_seed_averaged_analysis(
        flw1024,
        tail,
        arm_label="flw@1024",
        baseline_label="tail",
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=bootstrap_seed,
    )
    diagnostic = paired_seed_averaged_analysis(
        flw512,
        tail,
        arm_label="flw@512",
        baseline_label="tail",
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=bootstrap_seed + 1,
    )
    delta = float(primary["comparison"]["mean_diff_points"])
    return {
        "flw1024_vs_tail": primary,
        "flw512_vs_tail_diagnostic_only": diagnostic,
        "flw1024_minus_tail_points": delta,
        "stage_b_required": delta >= 1.0,
        "stage_b_rule": "run Stage B only when flw@1024 is at least +1.0 exact@3 over tail on seed 42",
    }


def final_gate(
    flw_vs_tail: dict[str, Any],
    flw_vs_ce: dict[str, Any],
    flw_vs_control: dict[str, Any],
    general: dict[str, Any] | None,
) -> dict[str, Any]:
    comparison = flw_vs_tail["comparison"]
    panel_min = min(float(panel["mean_diff_points"]) for panel in comparison["panels"])
    checks = {
        "flw_gain_over_tail_at_least_2_points": float(comparison["mean_diff_points"]) >= 2.0,
        "flw_tail_bootstrap_lower_bound_positive": float(comparison["ci95_points"][0]) > 0.0,
        "no_panel_below_minus_2_5": panel_min >= -2.5,
        "flw_ce_bootstrap_lower_bound_positive": float(flw_vs_ce["comparison"]["ci95_points"][0]) > 0.0,
        "flw_matched_random_bootstrap_lower_bound_positive": float(flw_vs_control["comparison"]["ci95_points"][0])
        > 0.0,
        "general_gate_passes": bool(general and general.get("adopt_tail") is True),
    }
    return {
        "ship_flw": all(checks.values()),
        "checks": checks,
        "panel_minimum_points": panel_min,
        "method_claim": checks["flw_ce_bootstrap_lower_bound_positive"]
        and checks["flw_matched_random_bootstrap_lower_bound_positive"],
    }


def analyze(
    stage_a_grid: Path,
    stage_a_results: Path,
    output_dir: Path,
    *,
    stage_b_grid: Path | None = None,
    stage_b_results: Path | None = None,
    general_flw_entries: list[Path] | None = None,
    general_reference_entries: list[Path] | None = None,
    general_input: Path = Path("competition/initials/data/general_prompts.jsonl"),
    build_id: str = "v1",
    bootstrap_draws: int = 10_000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    sources = [(stage_a_grid, stage_a_results)]
    if stage_b_grid is not None or stage_b_results is not None:
        if stage_b_grid is None or stage_b_results is None:
            raise DecisionError("Stage-B grid and results root must be supplied together")
        sources.append((stage_b_grid, stage_b_results))
    locator = EntryLocator(sources)
    models = default_models(build_id)
    screen = screen_analysis(locator, models, bootstrap_draws, bootstrap_seed)
    document: dict[str, Any] = {
        "schema": 1,
        "kind": "flw-filter128-analysis",
        "screen": screen,
        "inputs": {
            "stage_a_grid": str(stage_a_grid),
            "stage_a_results": str(stage_a_results),
            "stage_b_grid": str(stage_b_grid) if stage_b_grid else None,
            "stage_b_results": str(stage_b_results) if stage_b_results else None,
        },
        "bootstrap": {"draws": bootstrap_draws, "seed": bootstrap_seed},
    }
    if stage_b_grid is not None:
        tail = load_validated_entries(locator, models["tail"], SEEDS, "tail")
        flw = load_validated_entries(locator, models["flw"], SEEDS, "flw@1024")
        ce = load_validated_entries(locator, models["ce"], SEEDS, "ce@1024")
        control = load_validated_entries(locator, models["matched_random"], SEEDS, "matched_random@1024")
        comparisons = {
            "flw_vs_tail": paired_seed_averaged_analysis(
                flw,
                tail,
                arm_label="flw",
                baseline_label="tail",
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=bootstrap_seed + 10,
            ),
            "flw_vs_ce": paired_seed_averaged_analysis(
                flw,
                ce,
                arm_label="flw",
                baseline_label="ce",
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=bootstrap_seed + 20,
            ),
            "flw_vs_matched_random": paired_seed_averaged_analysis(
                flw,
                control,
                arm_label="flw",
                baseline_label="matched_random",
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=bootstrap_seed + 30,
            ),
            "ce_vs_tail": paired_seed_averaged_analysis(
                ce,
                tail,
                arm_label="ce",
                baseline_label="tail",
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=bootstrap_seed + 40,
            ),
            "matched_random_vs_tail": paired_seed_averaged_analysis(
                control,
                tail,
                arm_label="matched_random",
                baseline_label="tail",
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=bootstrap_seed + 50,
            ),
        }
        document["three_seed_comparisons"] = comparisons
        general = None
        if general_flw_entries or general_reference_entries:
            if not general_flw_entries or not general_reference_entries:
                raise DecisionError("general gate needs three flw entries and three existing v3-reference entries")
            general = decide_three_repeat(
                general_flw_entries,
                general_reference_entries,
                general_input,
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=bootstrap_seed + 60,
            )
            general["meaning_in_this_analysis"] = (
                "adopt_tail means the flw candidate passes the existing base-anchored three-repeat general gate against the v3 reference"
            )
        document["general_gate"] = general
        document["ship_gate"] = final_gate(
            comparisons["flw_vs_tail"], comparisons["flw_vs_ce"], comparisons["flw_vs_matched_random"], general
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "flw-analysis.json", document)
    return document


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-a-grid", type=Path, required=True)
    parser.add_argument("--stage-a-results", type=Path, required=True)
    parser.add_argument("--stage-b-grid", type=Path)
    parser.add_argument("--stage-b-results", type=Path)
    parser.add_argument("--general-flw-entry", type=Path, action="append", default=[])
    parser.add_argument("--general-reference-entry", type=Path, action="append", default=[])
    parser.add_argument("--general-input", type=Path, default=Path("competition/initials/data/general_prompts.jsonl"))
    parser.add_argument("--build-id", default="v1")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    document = analyze(
        args.stage_a_grid,
        args.stage_a_results,
        args.output_dir,
        stage_b_grid=args.stage_b_grid,
        stage_b_results=args.stage_b_results,
        general_flw_entries=args.general_flw_entry,
        general_reference_entries=args.general_reference_entry,
        general_input=args.general_input,
        build_id=args.build_id,
        bootstrap_draws=args.bootstrap_draws,
        bootstrap_seed=args.bootstrap_seed,
    )
    screen = document["screen"]
    print(
        f"screen flw@1024 minus tail: {screen['flw1024_minus_tail_points']:+.2f} points; "
        f"Stage B required: {screen['stage_b_required']}"
    )
    if "ship_gate" in document:
        print(f"ship gate: {document['ship_gate']['ship_flw']}")


if __name__ == "__main__":
    main()
