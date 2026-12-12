"""Build the submission manifest's measured frozen-panel result points."""

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RECEIPT = REPO_ROOT / "submission" / "frozen-evidence.json"
SHIPPED = "shipped"
BASELINE_SYSTEMS = ("plain-base", "four-shot-base")
SYSTEM_LABELS = {"plain-base": "plain base", "four-shot-base": "four-shot base"}


def load_receipt(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != 1 or document.get("kind") != "frozen-evidence-recompute":
        raise ValueError(f"{path} is not a schema-1 frozen-evidence-recompute receipt")
    return document


def exact_rate(cell: dict[str, Any]) -> Fraction:
    hits = cell.get("exact_hits")
    items = cell.get("items")
    if not isinstance(hits, int) or not isinstance(items, int) or items <= 0 or hits < 0 or hits > items:
        raise ValueError(f"invalid exact hit count in receipt cell: {hits!r}/{items!r}")
    return hits / items


def mean(values: list[float]) -> float:
    return math.fsum(values) / len(values) if values else 0.0


def validate_cell(cell: dict[str, Any], key: str) -> None:
    if not isinstance(cell, dict):
        raise ValueError(f"receipt cell {key} is not an object")
    exact_rate(cell)
    validation = cell.get("validation")
    if not isinstance(validation, dict) or validation.get("status") != "matched":
        raise ValueError(f"receipt cell {key} does not have a matched validation")


def close_percent(actual: Fraction, expected: float, context: str) -> None:
    actual_float = float(actual)
    if not math.isclose(actual_float, expected, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"{context}: recomputed percent {actual_float!r} != receipt aggregate {expected!r}")


def measured_table(receipt: dict[str, Any]) -> dict[str, Any]:
    panels = receipt.get("panel_order")
    seeds = receipt.get("seeds")
    systems = receipt.get("systems")
    cells = receipt.get("cells")
    if not isinstance(panels, list) or len(panels) != 6 or not all(isinstance(panel, str) for panel in panels):
        raise ValueError("receipt panel_order is not six panel names")
    if not isinstance(seeds, list) or not seeds or not all(isinstance(seed, int) for seed in seeds):
        raise ValueError("receipt seeds is not a non-empty integer list")
    if not isinstance(systems, dict) or not isinstance(cells, dict):
        raise ValueError("receipt is missing systems or cells")
    wanted_systems = [SHIPPED, *BASELINE_SYSTEMS]
    for system in wanted_systems:
        if system not in systems:
            raise ValueError(f"receipt is missing system {system}")

    table: dict[str, Any] = {"panels": panels, "seeds": seeds, "systems": {}}
    expected_cell_count = len(wanted_systems) * len(seeds) * len(panels)
    if len(cells) != expected_cell_count:
        raise ValueError(f"receipt has {len(cells)} cells, expected {expected_cell_count}")

    for system in wanted_systems:
        by_panel = {}
        by_seed = {}
        micro_by_seed = {}
        for panel in panels:
            rates = []
            for seed in seeds:
                key = f"{system}/seed{seed}/{panel}"
                if key not in cells:
                    raise ValueError(f"receipt is missing cell {key}")
                cell = cells[key]
                validate_cell(cell, key)
                rates.append(exact_rate(cell))
            by_panel[panel] = mean(rates)
        for seed in seeds:
            panel_rates = []
            total_hits = 0
            total_items = 0
            for panel in panels:
                cell = cells[f"{system}/seed{seed}/{panel}"]
                panel_rates.append(exact_rate(cell))
                total_hits += int(cell["exact_hits"])
                total_items += int(cell["items"])
            by_seed[seed] = mean(panel_rates)
            micro_by_seed[seed] = total_hits / total_items

        metric = systems[system].get("metrics", {}).get("exact_at_3", {})
        close_percent(100 * mean(list(by_panel.values())), float(metric.get("percent")), f"{system} equal-weight aggregate")
        for panel in panels:
            expected = metric.get("by_panel", {}).get(panel, {}).get("percent")
            close_percent(100 * by_panel[panel], float(expected), f"{system} {panel}")
        for seed in seeds:
            expected = metric.get("by_seed", {}).get(str(seed), {}).get("percent")
            close_percent(100 * by_seed[seed], float(expected), f"{system} seed {seed}")

        table["systems"][system] = {
            "by_panel": by_panel,
            "by_seed": by_seed,
            "micro": mean(list(micro_by_seed.values())),
            "micro_by_seed": micro_by_seed,
            "equal_weight": mean(list(by_panel.values())),
        }
    return table


def point(label: str, baseline: float, value: float) -> dict[str, Any]:
    return {"label": label, "baseline": baseline, "value": value}


def build_points(receipt: dict[str, Any]) -> list[dict[str, Any]]:
    table = measured_table(receipt)
    panels = table["panels"]
    seeds = table["seeds"]
    seed_text = ",".join(str(seed) for seed in seeds)
    points = []
    for system in BASELINE_SYSTEMS:
        reference = SYSTEM_LABELS[system]
        baseline = table["systems"][system]
        value = table["systems"][SHIPPED]
        points.append(
            point(
                f"equal-weight mean over six frozen panels; {reference} reference; seeds {seed_text}",
                float(100 * baseline["equal_weight"]),
                float(100 * value["equal_weight"]),
            )
        )
        for panel in panels:
            panel_mean = "frozen panel tm1 mean over the first 1,000 rows" if panel == "tm1" else f"frozen panel {panel} mean"
            points.append(
                point(
                    f"{panel_mean}; {reference} reference; seeds {seed_text}",
                    float(100 * baseline["by_panel"][panel]),
                    float(100 * value["by_panel"][panel]),
                )
            )
        rows_per_seed = sum(
            int(receipt["cells"][f"{system}/seed{seeds[0]}/{panel}"]["items"]) for panel in panels
        )
        points.append(
            point(
                f"micro mean over {rows_per_seed} rows per seed; {reference} reference; seeds {seed_text}",
                float(100 * baseline["micro"]),
                float(100 * value["micro"]),
            )
        )
        for seed in seeds:
            points.append(
                point(
                    f"seed {seed} equal-weight mean over six frozen panels; {reference} reference",
                    float(100 * baseline["by_seed"][seed]),
                    float(100 * value["by_seed"][seed]),
                )
            )
    return points


def yaml_number(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError(f"non-finite result point {value!r}")
    return repr(value)


def points_yaml(points: list[dict[str, Any]]) -> str:
    lines = ["points:"]
    for row in points:
        label = json.dumps(row["label"], ensure_ascii=False)
        lines.append(
            f"  - {{label: {label}, baseline: {yaml_number(row['baseline'])}, value: {yaml_number(row['value'])}}}"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    args = parser.parse_args()
    print(points_yaml(build_points(load_receipt(args.receipt))), end="")


if __name__ == "__main__":
    main()
