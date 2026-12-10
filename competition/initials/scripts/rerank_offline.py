"""Compare candidate rankers on saved scored-items files."""

import argparse
import math
import sys
from pathlib import Path
from typing import Any

try:
    from competition.initials.evaluation.jsonl import read_jsonl
    from competition.initials.evaluation.rerank import DEFAULT_MIX_WEIGHT, SECOND_PASS_RANK_MODES, rank_candidates
except ImportError:
    from evaluation.jsonl import read_jsonl
    from evaluation.rerank import (
        DEFAULT_MIX_WEIGHT,
        SECOND_PASS_RANK_MODES,
        rank_candidates,
    )


def panel_items(path: Path) -> list[tuple[str, list[dict[str, Any]]]]:
    if path.is_file():
        return [(path.parent.name, read_jsonl(path))]
    if (path / "scored-items.jsonl").is_file():
        return [(path.name, read_jsonl(path / "scored-items.jsonl"))]
    panels = []
    for child in sorted(path.iterdir()):
        if child.is_dir() and (child / "scored-items.jsonl").is_file():
            panels.append((child.name, read_jsonl(child / "scored-items.jsonl")))
    if not panels:
        raise FileNotFoundError(f"no panel scored-items.jsonl files under {path}")
    return panels


def ordered_candidates(
    candidates: list[dict[str, Any]], ranker: str, weight: float
) -> list[tuple[int, dict[str, Any]]]:
    rows = []
    for index, candidate in enumerate(candidates):
        row = dict(candidate)
        row["_candidate_index"] = index
        rows.append(row)
    return [
        (int(row["_candidate_index"]), candidates[int(row["_candidate_index"])])
        for row in rank_candidates(rows, ranker, weight)
    ]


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


def choose_weight(
    items: list[dict[str, Any]], weights: list[float], mode: str = "mix"
) -> tuple[float, list[dict[str, Any]]]:
    rows = []
    for weight in weights:
        metrics = exact_metrics(items, mode, weight)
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


def _finite_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(float(value))


def _positive_token_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def has_second_pass_scores(item: dict[str, Any]) -> bool:
    rank = item.get("rank")
    if isinstance(rank, dict) and rank.get("score_candidates") is False:
        return False
    candidates = item.get("candidates")
    if not isinstance(candidates, list):
        return False
    if not candidates:
        return True
    if not all(isinstance(candidate, dict) for candidate in candidates):
        return False
    return all(
        _positive_token_count(candidate.get("tokens")) and _finite_number(candidate.get("logprob"))
        for candidate in candidates
    )


def has_sequence_scores(item: dict[str, Any]) -> bool:
    candidates = item.get("candidates")
    if not isinstance(candidates, list):
        return False
    if not candidates:
        return True
    return all(isinstance(candidate, dict) and _finite_number(candidate.get("seqlogprob")) for candidate in candidates)


def score_partitions(items: list[dict[str, Any]]) -> dict[str, tuple[list[dict[str, Any]], int]]:
    second = [item for item in items if has_second_pass_scores(item)]
    sequence = [item for item in items if has_sequence_scores(item)]
    return {
        "second": (second, len(items) - len(second)),
        "sequence": (sequence, len(items) - len(sequence)),
    }


def print_metrics(label: str, metrics: dict[str, Any]) -> None:
    parts = []
    for width in (1, 3, 5):
        data = metrics[f"exact@{width}"]
        parts.append(f"exact@{width}={data['hits']}/{metrics['items']} ({100.0 * data['rate']:.2f}%)")
    print(f"{label}: " + " ".join(parts))


def print_panel(name: str, items: list[dict[str, Any]], mix_weight: float, sequence_weight: float) -> None:
    partitions = score_partitions(items)
    second_items, second_excluded = partitions["second"]
    sequence_items, sequence_excluded = partitions["sequence"]
    target_hits = sum(1 for item in items if int(item.get("target_index", -1)) >= 0)
    rate = target_hits / len(items) if items else 0.0
    print(f"panel={name} rows={len(items)} target_in_pool={target_hits}/{len(items)} ({100.0 * rate:.2f}%)")
    if second_excluded and second_items:
        print(f"panel={name} rankers=second-pass excluded_unscored_rows={second_excluded}/{len(items)}")
    if sequence_excluded and sequence_items:
        print(f"panel={name} rankers=sequence excluded_unscored_rows={sequence_excluded}/{len(items)}")
    print_metrics("freq", exact_metrics(items, "freq", mix_weight))
    if second_items:
        for mode in SECOND_PASS_RANK_MODES:
            label = f"mix w={mix_weight:g}" if mode == "mix" else mode
            print_metrics(label, exact_metrics(second_items, mode, mix_weight))
    else:
        print(f"panel={name} rankers=second-pass unavailable: excluded_unscored_rows={second_excluded}/{len(items)}")
    if sequence_items:
        print_metrics("seqlogprob", exact_metrics(sequence_items, "seqlogprob", sequence_weight))
        print_metrics(
            f"seqlogprob-mix w={sequence_weight:g}",
            exact_metrics(sequence_items, "seqlogprob-mix", sequence_weight),
        )
    else:
        print(f"panel={name} rankers=sequence unavailable: excluded_unscored_rows={sequence_excluded}/{len(items)}")


def print_weight_grid(name: str, items: list[dict[str, Any]], weights: list[float], mode: str) -> None:
    if not items:
        return
    if mode == "mix":
        print(f"mix_weight_grid_on={name}")
    print(f"panel={name} grid={mode}")
    for weight in weights:
        print_metrics(f"w={weight:g}", exact_metrics(items, mode, weight))


def evaluate(args: argparse.Namespace) -> None:
    weights = parse_weights(args.weights)
    panel_map: dict[str, list[dict[str, Any]]] = {}
    roots = args.results if isinstance(args.results, list) else [args.results]
    for root in roots:
        for name, items in panel_items(root):
            if name in panel_map:
                raise ValueError(f"duplicate panel {name!r}")
            panel_map[name] = items
    if not panel_map:
        raise ValueError("no panels found")
    panels = [(name, panel_map[name], score_partitions(panel_map[name])) for name in sorted(panel_map)]
    second_rows = sum(len(partitions["second"][0]) for _, _, partitions in panels)
    sequence_rows = sum(len(partitions["sequence"][0]) for _, _, partitions in panels)
    if second_rows == 0 and sequence_rows == 0:
        raise ValueError("no rows have collected log-probability scores")

    dev_name = args.dev_panel if args.dev_panel in panel_map else next(iter(panel_map))
    dev_items = panel_map[dev_name]
    dev_partitions = score_partitions(dev_items)

    mix_weight = None
    if second_rows:
        second_dev, _ = dev_partitions["second"]
        if not second_dev:
            raise ValueError(f"panel {dev_name} has no rows with collected second-pass scores")
        mix_weight, _ = choose_weight(second_dev, weights, "mix")
        print(f"mix_weight_selected_on={dev_name} w={mix_weight:g}")

    sequence_weight = None
    if sequence_rows:
        sequence_dev, _ = dev_partitions["sequence"]
        if not sequence_dev:
            raise ValueError(f"panel {dev_name} has no rows with collected sequence scores")
        sequence_weight, _ = choose_weight(sequence_dev, weights, "seqlogprob-mix")
        print(f"seqlogprob_mix_weight_selected_on={dev_name} w={sequence_weight:g}")

    print(f"dev_rows={len(dev_items)}")
    for name, items, partitions in panels:
        print_panel(
            name,
            items,
            mix_weight if mix_weight is not None else DEFAULT_MIX_WEIGHT,
            sequence_weight if sequence_weight is not None else DEFAULT_MIX_WEIGHT,
        )
        if name == dev_name:
            if mix_weight is not None:
                print_weight_grid(name, partitions["second"][0], weights, "mix")
            if sequence_weight is not None:
                print_weight_grid(name, partitions["sequence"][0], weights, "seqlogprob-mix")
    for name, _, partitions in panels:
        if name == dev_name:
            continue
        if mix_weight is not None:
            print_weight_grid(name, partitions["second"][0], weights, "mix")
        if sequence_weight is not None:
            print_weight_grid(name, partitions["sequence"][0], weights, "seqlogprob-mix")


def parse_weights(text: str) -> list[float]:
    try:
        weights = [float(part.strip()) for part in text.split(",") if part.strip()]
    except ValueError as error:
        raise ValueError("weights must be comma-separated numbers") from error
    if not weights or any(weight < 0 or not math.isfinite(weight) for weight in weights):
        raise ValueError("weights must be finite non-negative numbers")
    return weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+", help="result folders or panel roots")
    parser.add_argument("--weights", default="0,0.25,0.5,1,2,4")
    parser.add_argument("--dev-panel", default="dev")
    args = parser.parse_args()
    try:
        evaluate(args)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
