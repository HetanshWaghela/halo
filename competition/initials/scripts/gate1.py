"""Apply the pilot gate to stored evaluation rows."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.initials.evaluation.aggregate import average_by_item, load_items, paired_difference  # noqa: E402

METRIC = "exact_words@3"
NEW_WORDING_MINIMUM = 500
GAIN_MINIMUM_POINTS = 8.0
PLAIN_TOOL_MARGIN_POINTS = 5.0
GENERAL_DROP_LIMIT_POINTS = 2.0
EPSILON = 1e-9


def load_result_items(path: Path) -> dict[str, Any]:
    rows = load_items([path])
    systems = average_by_item(rows)
    if len(systems) != 1:
        names = ", ".join(sorted(systems)) or "none"
        raise ValueError(f"{path} holds {len(systems)} systems ({names}); one folder must hold one system")
    system, items = next(iter(systems.items()))
    return {"path": path, "system": system, "items": items}


def require_same_items(reference: dict[str, Any], other: dict[str, Any]) -> None:
    reference_ids = set(reference["items"])
    other_ids = set(other["items"])
    if reference_ids != other_ids:
        missing = sorted(reference_ids - other_ids)
        extra = sorted(other_ids - reference_ids)
        raise ValueError(
            f"{other['path']} item ids do not match {reference['path']}: "
            f"missing={len(missing)} extra={len(extra)} "
            f"first_missing={missing[:3]} first_extra={extra[:3]}"
        )
    for item_id in sorted(reference_ids):
        left = reference["items"][item_id]
        right = other["items"][item_id]
        for field in ("group", "noise", "wording"):
            if left.get(field) != right.get(field):
                raise ValueError(
                    f"{other['path']} disagrees with {reference['path']} for {item_id}: "
                    f"{field} is {right.get(field)!r}, expected {left.get(field)!r}"
                )


def require_metric(result: dict[str, Any], items: dict[str, dict[str, Any]], role: str) -> None:
    missing = sorted(item_id for item_id, item in items.items() if METRIC not in item)
    if missing:
        raise ValueError(f"{result['path']} has no {METRIC} score for {len(missing)} {role} items: {missing[:3]}")


def metric_stats(items: dict[str, dict[str, Any]]) -> dict[str, Any]:
    values = [float(item[METRIC]) for item in items.values() if METRIC in item]
    return {"items": len(values), "hits": sum(values), "rate": sum(values) / len(values) if values else 0.0}


def metric_row(result: dict[str, Any], items: dict[str, dict[str, Any]]) -> dict[str, Any]:
    row = metric_stats(items)
    row["system"] = result["system"]
    row["path"] = str(result["path"])
    return row


def exact_applicable(items: dict[str, dict[str, Any]]) -> bool:
    return not any(item.get("oracle_output") or item.get("exact_not_applicable") for item in items.values())


def filter_items(items: dict[str, dict[str, Any]], wording: str | None = None) -> dict[str, dict[str, Any]]:
    return {item_id: item for item_id, item in items.items() if wording is None or item.get("wording") == wording}


def prepare_population(
    base: dict[str, Any], tuned: dict[str, Any], plains: list[dict[str, Any]]
) -> tuple[
    str, dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[tuple[dict[str, Any], dict[str, dict[str, Any]]]]
]:
    require_same_items(base, tuned)
    for plain in plains:
        require_same_items(base, plain)
    new_count = sum(1 for item in base["items"].values() if item.get("wording") == "new")
    population = "new-wording" if new_count >= NEW_WORDING_MINIMUM else "all"
    wording = "new" if population == "new-wording" else None
    base_items = filter_items(base["items"], wording)
    tuned_items = filter_items(tuned["items"], wording)
    plain_items = [(plain, filter_items(plain["items"], wording)) for plain in plains]
    return population, base_items, tuned_items, plain_items


def load_general_categories(path: Path) -> dict[str, Any]:
    summary_path = path / "summary.json" if path.is_dir() else path
    document = json.loads(summary_path.read_text(encoding="utf-8"))
    general = document if "categories" in document else document.get("general", {})
    categories = general.get("categories", {})
    if not categories:
        raise ValueError(f"{summary_path} has no general-skills categories")
    for category, data in categories.items():
        if "drop_points" not in data or "items" not in data:
            raise ValueError(f"{summary_path} general category {category!r} needs drop_points and items")
    return categories


def worst_general_drop(categories: dict[str, Any]) -> dict[str, Any]:
    category, data = sorted(categories.items(), key=lambda item: (-float(item[1]["drop_points"]), item[0]))[0]
    return {"category": category, "drop_points": float(data["drop_points"]), "items": int(data["items"])}


def best_plain(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return sorted(rows, key=lambda row: (-float(row["rate"]), str(row["system"])))[0]


def evaluate_population(
    base: dict[str, Any],
    tuned: dict[str, Any],
    population: str,
    base_items: dict[str, dict[str, Any]],
    tuned_items: dict[str, dict[str, Any]],
    plain_items: list[tuple[dict[str, Any], dict[str, dict[str, Any]]]],
    require_plain: bool = True,
) -> dict[str, Any]:
    require_metric(base, base_items, "base")
    require_metric(tuned, tuned_items, "tuned")
    valid_plains = []
    skipped = []
    for plain, items in plain_items:
        if exact_applicable(items):
            require_metric(plain, items, "plain-tool")
            valid_plains.append((plain, items))
        else:
            skipped.append(plain["system"])
    if require_plain and not valid_plains:
        raise ValueError("no plain-tool folder carries exact scores; oracle and effort references cannot set the bar")

    base_row = metric_row(base, base_items)
    tuned_row = metric_row(tuned, tuned_items)
    plain_rows = [metric_row(plain, items) for plain, items in valid_plains]
    best = best_plain(plain_rows) if plain_rows else None
    paired = paired_difference(tuned_items, base_items, METRIC)
    gain_points = 100.0 * (tuned_row["rate"] - base_row["rate"])
    paired_points = {
        "items": paired["items"],
        "mean_difference_points": 100.0 * paired["mean_difference"],
        "ci95_points": [100.0 * paired["ci95"][0], 100.0 * paired["ci95"][1]],
    }
    return {
        "population": population,
        "items": len(base_items),
        "base": base_row,
        "tuned": tuned_row,
        "plain": plain_rows,
        "plain_skipped_oracle_or_not_applicable": skipped,
        "best_plain": best,
        "gain_points": gain_points,
        "paired_difference": paired_points,
    }


def evaluate_tm1(
    base: dict[str, Any] | None, tuned: dict[str, Any] | None, plains: list[dict[str, Any]]
) -> dict[str, Any] | None:
    if base is None and tuned is None and not plains:
        return None
    if base is None or tuned is None:
        raise ValueError("Taskmaster-1 reporting needs both --base-tm1 and --tuned-tm1")
    require_same_items(base, tuned)
    for plain in plains:
        require_same_items(base, plain)
    base_items = filter_items(base["items"], "new")
    tuned_items = filter_items(tuned["items"], "new")
    plain_items = [(plain, filter_items(plain["items"], "new")) for plain in plains]
    result = evaluate_population(base, tuned, "new-wording", base_items, tuned_items, plain_items, require_plain=False)
    result["information_only"] = True
    return result


def evaluate_gate(
    base_dev: dict[str, Any],
    tuned_dev: dict[str, Any],
    plain_devs: list[dict[str, Any]],
    general_categories: dict[str, Any],
    base_tm1: dict[str, Any] | None = None,
    tuned_tm1: dict[str, Any] | None = None,
    plain_tm1s: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    new_count = sum(1 for item in base_dev["items"].values() if item.get("wording") == "new")
    population, base_items, tuned_items, plain_items = prepare_population(base_dev, tuned_dev, plain_devs)
    dev = evaluate_population(base_dev, tuned_dev, population, base_items, tuned_items, plain_items)
    general = worst_general_drop(general_categories)
    checks = {
        "tuned_minus_base_at_least_8_points": {
            "pass": dev["gain_points"] + EPSILON >= GAIN_MINIMUM_POINTS,
            "value_points": dev["gain_points"],
            "threshold_points": GAIN_MINIMUM_POINTS,
        },
        "paired_lower_bound_positive": {
            "pass": dev["paired_difference"]["ci95_points"][0] > EPSILON,
            "value_points": dev["paired_difference"]["ci95_points"][0],
            "threshold_points": 0.0,
        },
        "within_5_points_of_best_plain_tool": {
            "pass": 100.0 * dev["tuned"]["rate"] + EPSILON
            >= 100.0 * dev["best_plain"]["rate"] - PLAIN_TOOL_MARGIN_POINTS,
            "value_points": 100.0 * (dev["tuned"]["rate"] - dev["best_plain"]["rate"]),
            "threshold_points": -PLAIN_TOOL_MARGIN_POINTS,
            "best_plain": dev["best_plain"]["system"],
        },
        "worst_general_drop_at_most_2_points": {
            "pass": general["drop_points"] <= GENERAL_DROP_LIMIT_POINTS + EPSILON,
            "value_points": general["drop_points"],
            "threshold_points": GENERAL_DROP_LIMIT_POINTS,
            "category": general["category"],
        },
    }
    tm1 = evaluate_tm1(base_tm1, tuned_tm1, plain_tm1s or [])
    return {
        "schema": 1,
        "metric": METRIC,
        "dev": {
            **dev,
            "new_wording_items": new_count,
            "all_items": len(base_dev["items"]),
        },
        "general": general,
        "taskmaster1": tm1,
        "checks": checks,
        "passes": all(check["pass"] for check in checks.values()),
    }


def evaluate_paths(
    base_dev: Path,
    tuned_dev: Path,
    plain_devs: list[Path],
    general: Path,
    base_tm1: Path | None = None,
    tuned_tm1: Path | None = None,
    plain_tm1s: list[Path] | None = None,
) -> dict[str, Any]:
    return evaluate_gate(
        load_result_items(base_dev),
        load_result_items(tuned_dev),
        [load_result_items(path) for path in plain_devs],
        load_general_categories(general),
        load_result_items(base_tm1) if base_tm1 else None,
        load_result_items(tuned_tm1) if tuned_tm1 else None,
        [load_result_items(path) for path in plain_tm1s or []],
    )


def _percent(rate: float) -> str:
    return f"{100.0 * rate:.2f}%"


def _score_text(row: dict[str, Any]) -> str:
    hits = row["hits"]
    hits_text = str(int(hits)) if float(hits).is_integer() else f"{hits:.1f}"
    return f"{hits_text}/{row['items']} ({_percent(row['rate'])})"


def _check_text(name: str, check: dict[str, Any]) -> str:
    verdict = "PASS" if check["pass"] else "FAIL"
    return f"{name}: {verdict} (value={check['value_points']:.2f} points, threshold={check['threshold_points']:.2f} points)"


def format_report(result: dict[str, Any]) -> str:
    dev = result["dev"]
    if dev["population"] == "new-wording":
        population_line = (
            f"dev population: new-wording turns (new-wording items={dev['new_wording_items']}, "
            f"all dev items={dev['all_items']})"
        )
    else:
        population_line = (
            f"dev population: all dev turns because new-wording items={dev['new_wording_items']} "
            f"is under {NEW_WORDING_MINIMUM} (all dev items={dev['all_items']})"
        )
    paired = dev["paired_difference"]
    low, high = paired["ci95_points"]
    lines = [
        population_line,
        f"base {METRIC}: {_score_text(dev['base'])}",
        f"tuned {METRIC}: {_score_text(dev['tuned'])}",
        f"tuned minus base: {dev['gain_points']:.2f} points; paired 95% CI {low:.2f} to {high:.2f} points "
        f"over {paired['items']} matched items",
    ]
    for row in sorted(dev["plain"], key=lambda item: str(item["system"])):
        lines.append(f"plain {row['system']} {METRIC}: {_score_text(row)}")
    if dev["plain_skipped_oracle_or_not_applicable"]:
        lines.append(
            "plain references not ranked by exact score: " + ", ".join(dev["plain_skipped_oracle_or_not_applicable"])
        )
    lines.extend(
        [
            f"best plain tool: {dev['best_plain']['system']} at {_percent(dev['best_plain']['rate'])}; "
            f"tuned minus best plain {100.0 * (dev['tuned']['rate'] - dev['best_plain']['rate']):.2f} points",
            f"worst general drop: {result['general']['category']} {result['general']['drop_points']:.2f} points "
            f"over {result['general']['items']} items",
        ]
    )
    for name, check in result["checks"].items():
        lines.append(_check_text(name, check))
    tm1 = result.get("taskmaster1")
    if tm1:
        if tm1["best_plain"]:
            plain_text = f"best plain {tm1['best_plain']['system']}={_score_text(tm1['best_plain'])}"
        else:
            plain_text = "no plain-tool folders given"
        lines.append(
            "Taskmaster-1 new wording, information only: "
            f"tuned={_score_text(tm1['tuned'])}, base={_score_text(tm1['base'])}, {plain_text}"
        )
    lines.append("gate1 PASS" if result["passes"] else "gate1 FAIL")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply gate 1 to stored dev evaluation rows")
    parser.add_argument("--base-dev", required=True, type=Path, help="base model dev result folder")
    parser.add_argument("--tuned-dev", required=True, type=Path, help="tuned model dev result folder")
    parser.add_argument("--plain-dev", required=True, action="append", type=Path, help="plain-tool dev result folder")
    parser.add_argument("--general", required=True, type=Path, help="general summary.json or its folder")
    parser.add_argument("--base-tm1", type=Path, help="base model Taskmaster-1 result folder")
    parser.add_argument("--tuned-tm1", type=Path, help="tuned model Taskmaster-1 result folder")
    parser.add_argument(
        "--plain-tm1", action="append", type=Path, default=[], help="plain-tool Taskmaster-1 result folder"
    )
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args()
    try:
        result = evaluate_paths(
            args.base_dev,
            args.tuned_dev,
            args.plain_dev,
            args.general,
            args.base_tm1,
            args.tuned_tm1,
            args.plain_tm1,
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"gate1 error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(format_report(result))
    raise SystemExit(0 if result["passes"] else 1)


if __name__ == "__main__":
    main()
