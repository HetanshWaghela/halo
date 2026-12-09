"""Rebuild the results table from stored per-item outputs."""

# ruff: noqa: T201
import argparse
import random
from pathlib import Path
from typing import Any

from .jsonl import read_jsonl, sha256_file, write_json

BOOTSTRAP_REPETITIONS = 2000
BOOTSTRAP_SEED = 42
METRICS = [f"exact_{kind}@{k}" for kind in ("words", "punctuation") for k in (1, 3, 5)]


def _input_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            interaction = path / "interaction-items.jsonl"
            scored = path / "scored-items.jsonl"
            if interaction.is_file():
                files.append(interaction)
            elif scored.is_file():
                files.append(scored)
            else:
                raise FileNotFoundError(f"{path} has neither interaction-items.jsonl nor scored-items.jsonl")
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(path)
    return files


def load_items(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in _input_files(paths):
        for row in read_jsonl(path):
            if not row.get("system") or not row.get("id"):
                raise ValueError(f"{path}: rows need system and id fields")
            rows.append(row)
    if not rows:
        raise ValueError("no result rows")
    return rows


def average_by_item(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Average repeated seeds within each item and system."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["system"]), str(row["id"])), []).append(row)
    systems: dict[str, dict[str, dict[str, Any]]] = {}
    for (system, item_id), item_rows in sorted(grouped.items()):
        first = item_rows[0]
        value: dict[str, Any] = {
            "group": str(first.get("group", item_id)),
            "wording": str(first.get("wording", "unknown")),
            "noise": str(first.get("noise", "unknown")),
            "near_duplicate": any(bool(row.get("near_duplicate")) for row in item_rows),
            "seeds": len(item_rows),
            "oracle_output": any(row.get("oracle_output") for row in item_rows),
            "exact_not_applicable": any(row.get("exact_not_applicable") for row in item_rows),
        }
        for metric in METRICS:
            values = [1.0 if row.get("scores", {}).get(metric) else 0.0 for row in item_rows if row.get("scores")]
            if values:
                value[metric] = sum(values) / len(values)
        effort_values = [row.get("effort", {}) for row in item_rows if isinstance(row.get("effort"), dict)]
        if effort_values:
            for field in ("actions", "suggestions_read"):
                value[field] = sum(float(effort.get(field, 0.0)) for effort in effort_values) / len(effort_values)
        systems.setdefault(system, {})[item_id] = value
    return systems


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _bootstrap_means(grouped: dict[str, list[float]], repetitions: int = BOOTSTRAP_REPETITIONS) -> list[float]:
    rng = random.Random(BOOTSTRAP_SEED)
    groups = sorted(grouped)
    if not groups:
        return []
    means = []
    for _ in range(repetitions):
        values: list[float] = []
        for _ in range(len(groups)):
            values.extend(grouped[rng.choice(groups)])
        means.append(_mean(values))
    means.sort()
    return means


def _interval(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    low = values[int(0.025 * (len(values) - 1))]
    high = values[int(0.975 * (len(values) - 1))]
    return low, high


def _groups(items: dict[str, dict[str, Any]], metric: str, subset: str | None = None) -> dict[str, list[float]]:
    grouped: dict[str, list[float]] = {}
    for item in items.values():
        if metric not in item:
            continue
        if subset == "noisy" and item.get("noise") in {"clean", "unknown", ""}:
            continue
        grouped.setdefault(str(item["group"]), []).append(float(item[metric]))
    return grouped


def _rate_stats(
    items: dict[str, dict[str, Any]],
    metric: str,
    wording: str | None = None,
    noisy: bool = False,
    strict: bool = False,
) -> dict[str, Any]:
    subset_items = {
        item_id: item
        for item_id, item in items.items()
        if metric in item
        and (wording is None or item.get("wording") == wording)
        and (not noisy or item.get("noise") not in {"clean", "unknown", ""})
        and (not strict or (item.get("wording") == "new" and not item.get("near_duplicate")))
    }
    values = [float(item[metric]) for item in subset_items.values()]
    grouped: dict[str, list[float]] = {}
    for item in subset_items.values():
        grouped.setdefault(str(item["group"]), []).append(float(item[metric]))
    low, high = _interval(_bootstrap_means(grouped))
    return {
        "items": len(values),
        "hits": sum(values),
        "rate": _mean(values),
        "ci95": [low, high],
    }


def system_stats(items: dict[str, dict[str, Any]]) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for metric in METRICS:
        stats[metric] = {
            "strict": _rate_stats(items, metric, strict=True),
            "new": _rate_stats(items, metric, "new"),
            "repeated": _rate_stats(items, metric, "repeated"),
            "noisy": _rate_stats(items, metric, noisy=True),
            "all": _rate_stats(items, metric),
        }
    effort_items = [item for item in items.values() if "actions" in item]
    if effort_items:
        stats["effort"] = {
            "items": len(effort_items),
            "actions": sum(float(item["actions"]) for item in effort_items),
            "actions_per_sentence": _mean([float(item["actions"]) for item in effort_items]),
            "suggestions_read_per_sentence": _mean(
                [float(item.get("suggestions_read", 0.0)) for item in effort_items]
            ),
        }
    stats["oracle_output"] = any(item.get("oracle_output") for item in items.values())
    stats["exact_not_applicable"] = any(item.get("exact_not_applicable") for item in items.values())
    return stats


def paired_difference(
    tuned: dict[str, dict[str, Any]],
    reference: dict[str, dict[str, Any]],
    metric: str = "exact_words@3",
    wording: str | None = "new",
    strict: bool = False,
) -> dict[str, Any]:
    common = sorted(set(tuned) & set(reference))
    rows = []
    for item_id in common:
        left, right = tuned[item_id], reference[item_id]
        if metric not in left or metric not in right or left.get("group") != right.get("group"):
            continue
        if wording is not None and (left.get("wording") != wording or right.get("wording") != wording):
            continue
        if strict and (left.get("wording") != "new" or left.get("near_duplicate") or right.get("near_duplicate")):
            continue
        rows.append((str(left["group"]), float(left[metric]) - float(right[metric])))
    grouped: dict[str, list[float]] = {}
    for group, difference in rows:
        grouped.setdefault(group, []).append(difference)
    means = _bootstrap_means(grouped)
    low, high = _interval(means)
    values = [difference for _group, difference in rows]
    return {"items": len(values), "mean_difference": _mean(values), "ci95": [low, high]}


def _percent(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def _hits_text(value: float) -> str:
    return str(int(value)) if value.is_integer() else f"{value:.1f}"


def _cell(stats: dict[str, Any], not_applicable: bool = False) -> str:
    if not_applicable or stats["items"] == 0:
        return "not applicable" if not_applicable else ""
    low, high = stats["ci95"]
    return (
        f"{_hits_text(stats['hits'])}/{stats['items']} "
        f"({_percent(stats['rate'])}, 95% CI {_percent(low)} to {_percent(high)})"
    )


def _system_sort(name: str) -> tuple[int, str]:
    order = [
        "literal",
        "word-keyboard",
        "saved-phrase",
        "trigram",
        "fewkeys",
        "base",
        "tuned",
        "4-bit",
    ]
    for index, marker in enumerate(order):
        if marker in name:
            return index, name
    return len(order), name


def markdown_table(systems: dict[str, dict[str, Any]], paired: dict[str, Any] | None) -> str:
    lines = [
        "| System, same locked items | Exact in 3, strict new wording | Exact in 3, new wording | Exact in 3, repeated phrases | With one typing error | Actions per sentence | Suggestions read |",
        "|---|---|---|---|---|---|---|",
    ]
    for system in sorted(systems, key=_system_sort):
        stats = systems[system]
        not_applicable = stats.get("oracle_output") or stats.get("exact_not_applicable")
        exact_strict = _cell(stats["exact_words@3"]["strict"], not_applicable)
        exact_new = _cell(stats["exact_words@3"]["new"], not_applicable)
        exact_repeated = _cell(stats["exact_words@3"]["repeated"], not_applicable)
        noisy = _cell(stats["exact_words@3"]["noisy"], not_applicable)
        effort = stats.get("effort", {})
        actions = f"{effort['actions_per_sentence']:.2f}" if effort else ""
        reads = f"{effort['suggestions_read_per_sentence']:.2f}" if effort else ""
        label = system
        if paired and "tuned" in system:
            low, high = paired["ci95"]
            label += (
                f" (paired gain {_percent(paired['mean_difference'])}, 95% CI {_percent(low)} to {_percent(high)})"
            )
        lines.append(f"| {label} | {exact_strict} | {exact_new} | {exact_repeated} | {noisy} | {actions} | {reads} |")
    return "\n".join(lines) + "\n"


def aggregate(
    paths: list[Path], output_dir: Path, tuned_name: str | None, reference_name: str | None
) -> dict[str, Any]:
    rows = load_items(paths)
    by_item = average_by_item(rows)
    systems = {system: system_stats(items) for system, items in sorted(by_item.items())}
    paired = None
    if tuned_name and reference_name:
        if tuned_name not in by_item or reference_name not in by_item:
            raise ValueError("paired system names must exactly match stored system fields")
        paired = paired_difference(by_item[tuned_name], by_item[reference_name])
    table = markdown_table(systems, paired)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "table.md").write_text(table, encoding="utf-8")
    document = {
        "schema": 1,
        "bootstrap": {
            "repetitions": BOOTSTRAP_REPETITIONS,
            "seed": BOOTSTRAP_SEED,
            "unit": "conversation",
            "seeds_within_item": "averaged",
        },
        "systems": systems,
        "paired_difference": paired,
        "table_sha256": sha256_file(output_dir / "table.md"),
    }
    write_json(output_dir / "aggregate.json", document)
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate stored evaluation outputs")
    parser.add_argument(
        "--results", nargs="+", required=True, type=Path, help="result directories or scored-items JSONL files"
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--tuned", help="system name of the tuned row for the paired difference")
    parser.add_argument("--reference", help="system name of the reference row for the paired difference")
    args = parser.parse_args()
    document = aggregate(args.results, args.output_dir, args.tuned, args.reference)
    print((args.output_dir / "table.md").read_text(encoding="utf-8"), end="")
    print(f"wrote {args.output_dir / 'aggregate.json'} table_sha256={document['table_sha256']}")


if __name__ == "__main__":
    main()
