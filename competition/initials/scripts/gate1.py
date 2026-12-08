"""Evaluate the pilot sweep's first gate from two evaluation summaries."""

import argparse
import json
from pathlib import Path
from typing import Any

TM1_MINIMUM_RATE = 0.19
GAIN_MINIMUM_POINTS = 8.0
GENERAL_DROP_LIMIT_POINTS = 2.0
METRIC = "exact_words@3"
EPSILON = 1e-9


def load_summary(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or "panels" not in document:
        raise ValueError(f"{path} is not an evaluation summary")
    return document


def tm1_new_exact3(document: dict[str, Any], path: Path) -> dict[str, Any]:
    panel = document.get("panels", {}).get("tm1")
    if not isinstance(panel, dict):
        raise ValueError(f"{path} has no tm1 panel")
    metrics = panel.get("metrics", {}).get("new", {})
    if METRIC not in metrics:
        raise ValueError(f"{path} has no new-wording {METRIC} score for tm1")
    items = panel.get("by_wording_items", {}).get("new")
    if not items:
        raise ValueError(f"{path} has no new-wording tm1 items")
    return {"hits": metrics[METRIC]["hits"], "rate": metrics[METRIC]["rate"], "items": items}


def general_worst_drop(document: dict[str, Any]) -> dict[str, Any]:
    categories = document.get("general", {}).get("categories", {})
    if not categories:
        raise ValueError("evaluation summary has no general categories")
    category, data = max(categories.items(), key=lambda item: item[1]["drop_points"])
    return {"category": category, "drop_points": data["drop_points"], "items": data["items"]}


def evaluate_gate(base: dict[str, Any], tuned: dict[str, Any], base_path: Path, tuned_path: Path) -> dict[str, Any]:
    base_tm1 = tm1_new_exact3(base, base_path)
    tuned_tm1 = tm1_new_exact3(tuned, tuned_path)
    general = general_worst_drop(tuned)
    gain_points = 100.0 * (tuned_tm1["rate"] - base_tm1["rate"])
    checks = {
        "tm1_minimum": tuned_tm1["rate"] + EPSILON >= TM1_MINIMUM_RATE,
        "gain_minimum": gain_points + EPSILON >= GAIN_MINIMUM_POINTS,
        "general_drop": general["drop_points"] <= GENERAL_DROP_LIMIT_POINTS + EPSILON,
    }
    return {
        "base_tm1": base_tm1,
        "tuned_tm1": tuned_tm1,
        "gain_points": gain_points,
        "general": general,
        "checks": checks,
        "passes": all(checks.values()),
    }


def format_report(result: dict[str, Any]) -> str:
    base = result["base_tm1"]
    tuned = result["tuned_tm1"]
    general = result["general"]
    lines = [
        "tm1 new {metric}: tuned={tuned_hits}/{tuned_items} ({tuned_rate:.2%}), "
        "base={base_hits}/{base_items} ({base_rate:.2%}), gain={gain:.2f} points".format(
            metric=METRIC,
            tuned_hits=tuned["hits"],
            tuned_items=tuned["items"],
            base_hits=base["hits"],
            base_items=base["items"],
            tuned_rate=tuned["rate"],
            base_rate=base["rate"],
            gain=result["gain_points"],
        ),
        f"thresholds: tm1 at least {TM1_MINIMUM_RATE:.2%}, gain at least {GAIN_MINIMUM_POINTS:.2f} points, "
        f"general drop at most {GENERAL_DROP_LIMIT_POINTS:.2f} points",
        f"worst general drop: {general['category']} {general['drop_points']:.2f} points over {general['items']} items",
    ]
    for name, passed in sorted(result["checks"].items()):
        lines.append(f"{name}: {'PASS' if passed else 'FAIL'}")
    lines.append("gate1 PASS" if result["passes"] else "gate1 FAIL")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate gate 1 from base and tuned evaluation summaries")
    parser.add_argument("--base", required=True, type=Path, help="base evaluation-summary.json")
    parser.add_argument("--tuned", required=True, type=Path, help="tuned evaluation-summary.json")
    args = parser.parse_args()
    result = evaluate_gate(load_summary(args.base), load_summary(args.tuned), args.base, args.tuned)
    print(format_report(result))
    raise SystemExit(0 if result["passes"] else 1)


if __name__ == "__main__":
    main()
