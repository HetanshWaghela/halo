"""Evaluate the self-pointer and one-temperature top-3 calibration on stored pools."""

# ruff: noqa: T201
import argparse
from pathlib import Path
from typing import Any

from .jsonl import read_jsonl, write_json
from .pointer import calibration_summary, pointer_accuracy, recovered_targets, select_items
from .run import load_rows


def _panel(value: str) -> tuple[str, Path, Path | None]:
    try:
        name, rest = value.split("=", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("panels must be name=<scored-items.jsonl>[,<rows.jsonl>]") from error
    if not name:
        raise argparse.ArgumentTypeError("panel name must not be empty")
    parts = rest.split(",", 1)
    rows = Path(parts[1]) if len(parts) == 2 and parts[1] else None
    return name, Path(parts[0]), rows


def _targets(items: list[dict[str, Any]], rows_path: Path | None) -> dict[str, str]:
    if rows_path is None:
        return recovered_targets(items)
    return {row["id"]: row["target"] for row in load_rows(rows_path)}


def _pointer_report(result: Any) -> dict[str, Any]:
    return {**vars(result), "rate": result.rate, "unique_rate": result.unique_rate}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=_panel, required=True, help="dev panel as name=scored-items[,rows]")
    parser.add_argument("--eval", dest="eval_panels", type=_panel, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    fit_name, fit_items_path, fit_rows_path = args.fit
    fit_items = read_jsonl(fit_items_path)
    fit_targets = _targets(fit_items, fit_rows_path)
    fit_selected, fit_outcomes = select_items(fit_items)

    report: dict[str, Any] = {
        "schema": 1,
        "fit": {
            "panel": fit_name,
            "items": str(fit_items_path),
            "rows": str(fit_rows_path) if fit_rows_path else None,
            "target_source": "rows-file" if fit_rows_path else "stored-target-candidates",
            "target_rows": len(fit_targets),
            "pointer_strict": _pointer_report(pointer_accuracy(fit_items, fit_targets)),
            "pointer_all": _pointer_report(pointer_accuracy(fit_items, fit_targets, strict_only=False)),
        },
        "panels": {},
        "calibration": {},
    }
    fit_temperature = None
    for name, items_path, rows_path in args.eval_panels:
        items = read_jsonl(items_path)
        targets = _targets(items, rows_path)
        strict_pointer = pointer_accuracy(items, targets)
        all_pointer = pointer_accuracy(items, targets, strict_only=False)
        selected, outcomes = select_items(items, strict_only=True)
        calibration = calibration_summary(fit_selected, fit_outcomes, selected, outcomes)
        fit_temperature = calibration["temperature"]
        report["panels"][name] = {
            "items": str(items_path),
            "rows": str(rows_path) if rows_path else None,
            "target_source": "rows-file" if rows_path else "stored-target-candidates",
            "target_rows": len(targets),
            "pointer_strict": _pointer_report(strict_pointer),
            "pointer_all": _pointer_report(all_pointer),
            "calibration": calibration,
        }
    report["calibration"] = {"temperature": fit_temperature, "unit": "log-probability scaling"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    for name, panel in report["panels"].items():
        strict_pointer = panel["pointer_strict"]
        all_pointer = panel["pointer_all"]
        calibration = panel["calibration"]
        print(
            f"{name} pointer strict {strict_pointer['hits']}/{strict_pointer['rows']} "
            f"({100 * strict_pointer['rate']:.1f}%), all {all_pointer['hits']}/{all_pointer['rows']} "
            f"({100 * all_pointer['rate']:.1f}%)"
        )
        print(
            f"{name} top3 calibration predicted={100 * calibration['eval_predicted']:.1f}% "
            f"observed={100 * calibration['eval_observed']:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
