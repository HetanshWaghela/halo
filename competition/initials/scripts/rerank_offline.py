"""Compare candidate rankers on saved scored-items files."""

import argparse
import math
import sys
from pathlib import Path
from typing import Any

try:
    from competition.initials.evaluation.jsonl import read_jsonl
    from competition.initials.evaluation.rerank import RANK_MODES
except ImportError:
    from evaluation.jsonl import read_jsonl
    from evaluation.rerank import RANK_MODES

DEFAULT_WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)


def _ties(row: tuple[int, dict[str, Any]]) -> tuple[int, str]:
    candidate = row[1]
    return int(candidate.get("first_draw", 0)), str(candidate.get("text", ""))


def ordered_candidates(
    candidates: list[dict[str, Any]], ranker: str, weight: float
) -> list[tuple[int, dict[str, Any]]]:
    rows = list(enumerate(candidates))
    if ranker == "freq":
        rows.sort(key=lambda row: (-int(row[1].get("count", 0)), *_ties(row)))
    elif ranker == "logprob":
        rows.sort(key=lambda row: (-float(row[1].get("logprob", 0.0)), -int(row[1].get("count", 0)), *_ties(row)))
    elif ranker == "logprob-norm":
        rows.sort(
            key=lambda row: (
                -float(row[1].get("logprob", 0.0)) / max(1, int(row[1].get("tokens", 0))),
                -int(row[1].get("count", 0)),
                *_ties(row),
            )
        )
    elif ranker == "freq-logprob":
        rows.sort(key=lambda row: (-int(row[1].get("count", 0)), -float(row[1].get("logprob", 0.0)), *_ties(row)))
    elif ranker == "mix":
        rows.sort(
            key=lambda row: (
                -(
                    math.log(max(1, int(row[1].get("count", 0))))
                    + weight * float(row[1].get("logprob", 0.0)) / max(1, int(row[1].get("tokens", 0)))
                ),
                -int(row[1].get("count", 0)),
                *_ties(row),
            )
        )
    else:
        raise ValueError(f"unknown ranker {ranker!r}")
    return rows


def exact_metrics(items: list[dict[str, Any]], ranker: str, weight: float = 1.0) -> dict[str, Any]:
    result = {"items": len(items)}
    for width in (1, 3, 5):
        hits = 0
        for item in items:
            target = int(item.get("target_index", -1))
            if target < 0:
                continue
            order = ordered_candidates(list(item.get("candidates", [])), ranker, weight)
            position = next((index for index, row in enumerate(order) if row[0] == target), None)
            hits += int(position is not None and position < width)
        result[f"exact@{width}"] = {"hits": hits, "rate": hits / len(items) if items else 0.0}
    return result


def pool_upper_bound(items: list[dict[str, Any]]) -> dict[str, Any]:
    hits = sum(1 for item in items if int(item.get("target_index", -1)) >= 0)
    return {"hits": hits, "rate": hits / len(items) if items else 0.0}


def load_panel(path: Path) -> tuple[str, list[dict[str, Any]]]:
    scored = path / "scored-items.jsonl" if path.is_dir() else path
    if not scored.is_file():
        raise ValueError(f"missing scored-items.jsonl at {scored}")
    return scored.parent.name, read_jsonl(scored)


def discover_panels(path: Path) -> list[tuple[str, list[dict[str, Any]]]]:
    if (path / "scored-items.jsonl").is_file() or path.is_file():
        return [load_panel(path)]
    panels = []
    for child in sorted(path.iterdir()):
        if child.is_dir() and (child / "scored-items.jsonl").is_file():
            panels.append(load_panel(child))
    if not panels:
        raise ValueError(f"{path} contains no panel scored-items.jsonl files")
    return panels


def parse_weights(value: str) -> list[float]:
    try:
        weights = [float(part) for part in value.split(",") if part.strip()]
    except ValueError as error:
        raise ValueError("weights must be a comma-separated list of numbers") from error
    if not weights or any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("weights must be finite non-negative numbers")
    return weights


def choose_weight(items: list[dict[str, Any]], weights: list[float]) -> tuple[float, list[dict[str, Any]]]:
    rows = []
    for weight in weights:
        metrics = exact_metrics(items, "mix", weight)
        rows.append({"weight": weight, **metrics})
    rows.sort(
        key=lambda row: (
            -row["exact@3"]["rate"],
            -row["exact@1"]["rate"],
            -row["exact@5"]["rate"],
            float(row["weight"]),
        )
    )
    return float(rows[0]["weight"]), rows


def print_metrics(name: str, metrics: dict[str, Any]) -> None:
    parts = [
        f"exact@{width}={metrics[f'exact@{width}']['hits']}/{metrics['items']} ({100.0 * metrics[f'exact@{width}']['rate']:.2f}%)"
        for width in (1, 3, 5)
    ]
    print(f"{name}: " + " ".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerank saved first-letter candidates offline")
    parser.add_argument("results", type=Path, nargs="+", help="result folders or panel roots")
    parser.add_argument("--dev-panel", default="dev", help="panel name used to select the mix weight")
    parser.add_argument("--weights", default=",".join(str(weight) for weight in DEFAULT_WEIGHTS))
    args = parser.parse_args()
    try:
        weights = parse_weights(args.weights)
        panels: dict[str, list[dict[str, Any]]] = {}
        for root in args.results:
            for name, items in discover_panels(root):
                if name in panels:
                    raise ValueError(f"duplicate panel {name!r}")
                panels[name] = items
        if not panels:
            raise ValueError("no panels found")
        dev_name = args.dev_panel if args.dev_panel in panels else next(iter(panels))
        selected, grid = choose_weight(panels[dev_name], weights)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error

    print(f"mix_weight_selected_on={dev_name} w={selected:g}")
    print(f"mix_weight_grid_on={dev_name}")
    for row in grid:
        print_metrics(f"  w={row['weight']:g}", row)
    for name in sorted(panels):
        items = panels[name]
        upper = pool_upper_bound(items)
        print(
            f"panel={name} rows={len(items)} target_in_pool={upper['hits']}/{len(items)} ({100.0 * upper['rate']:.2f}%)"
        )
        for ranker in RANK_MODES:
            if ranker == "mix":
                print_metrics(f"  {ranker} w={selected:g}", exact_metrics(items, ranker, selected))
            else:
                print_metrics(f"  {ranker}", exact_metrics(items, ranker))
        if name != dev_name:
            print("  mix weight grid at fixed dev-selected rule inputs (not retuned):")
            for weight in weights:
                print_metrics(f"    w={weight:g}", exact_metrics(items, "mix", weight))


if __name__ == "__main__":
    main()
