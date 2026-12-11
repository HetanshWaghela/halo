"""Apply the round-10 continuation-tail adoption gate to paired evaluation artifacts."""

import argparse
import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from competition.initials.evaluation.constraints import check_constraint
from competition.initials.evaluation.jsonl import read_jsonl, write_json
from competition.initials.evaluation.rule_verifiers import HELDOUT_TYPE_FAMILY

BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 42
VALIDATION_PANELS = ("val-long-u", "val-everyday-u", "val-short-u")
EXPECTED_HELDOUT_CHECKS = 154
EXPECTED_HELDOUT_ITEMS = 135


class DecisionError(RuntimeError):
    pass


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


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


def load_entry(path: Path, label: str) -> tuple[Path, dict[str, Any]]:
    direct = path / "evaluation-summary.json"
    if direct.is_file():
        return path, read_json(direct)
    if not path.is_dir():
        raise DecisionError(f"{label} results path does not exist: {path}")
    matches = []
    for child in sorted(path.iterdir()):
        summary = child / "evaluation-summary.json"
        if not child.is_dir() or not summary.is_file():
            continue
        document = read_json(summary)
        panels = document.get("panels") or {}
        if isinstance(panels, dict) and all(panel in panels for panel in VALIDATION_PANELS):
            matches.append((child, document))
    if len(matches) != 1:
        raise DecisionError(
            f"{label} results path must be one entry directory or contain exactly one validation entry; "
            f"found {len(matches)} under {path}"
        )
    return matches[0]


def close_number(actual: Any, expected: float) -> bool:
    try:
        return abs(float(actual) - expected) <= 1e-9
    except (TypeError, ValueError):
        return False


def validate_entry(document: dict[str, Any], path: Path, label: str) -> None:
    panels = document.get("panels") or {}
    missing = [panel for panel in VALIDATION_PANELS if panel not in panels]
    if missing:
        raise DecisionError(f"{label} entry {path} is missing validation panels {missing}")
    if int(document.get("draws", 0)) != 32:
        raise DecisionError(f"{label} entry {path} must use 32 draws, got {document.get('draws')!r}")
    if str(document.get("rank", "")) != "seqlogprob":
        raise DecisionError(f"{label} entry {path} must use seqlogprob ranking, got {document.get('rank')!r}")
    if not close_number(document.get("temperature", 1.0), 1.0) or not close_number(document.get("top_p", 1.0), 1.0):
        raise DecisionError(f"{label} entry {path} must use temperature 1.0 and top-p 1.0")


def slim_panel_row(row: dict[str, Any], path: Path, line_number: int) -> dict[str, Any]:
    row_id = row.get("id")
    if not row_id:
        raise DecisionError(f"{path}:{line_number}: row has no id")
    scores = row.get("scores") or {}
    if not isinstance(scores, dict) or "exact_words@3" not in scores:
        raise DecisionError(f"{path}:{line_number}: row {row_id} lacks exact_words@3")
    return {
        "id": str(row_id),
        "group": str(row.get("group") or (row.get("meta") or {}).get("group") or row_id),
        "prompt_sha256": row.get("prompt_sha256"),
        "target_sha256": row.get("target_sha256"),
        "hit": bool(scores["exact_words@3"]),
        "rank_mode": str((row.get("rank") or {}).get("mode", "")),
    }


def panel_rows(entry_dir: Path, panel: str) -> list[dict[str, Any]]:
    path = entry_dir / panel / "scored-items.jsonl"
    if not path.is_file():
        raise DecisionError(f"missing scored items: {path}")
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise DecisionError(f"{path}:{line_number}: invalid JSONL: {error}") from error
        if not isinstance(value, dict):
            raise DecisionError(f"{path}:{line_number}: every row must be a JSON object")
        rows.append(slim_panel_row(value, path, line_number))
    if not rows:
        raise DecisionError(f"{path}: no rows")
    ids = [row["id"] for row in rows]
    duplicates = sorted(item for item, count in Counter(ids).items() if count > 1)
    if duplicates:
        raise DecisionError(f"{path}: duplicate row ids, including {duplicates[:5]}")
    return rows


def pair_panel(
    panel: str, tail_rows: list[dict[str, Any]], reference_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    tail_by_id = {row["id"]: row for row in tail_rows}
    reference_by_id = {row["id"]: row for row in reference_rows}
    if set(tail_by_id) != set(reference_by_id):
        raise DecisionError(f"pairing failed on panel {panel}: row ids differ")
    paired = []
    for tail in tail_rows:
        row_id = tail["id"]
        reference = reference_by_id[row_id]
        for field, label in (("prompt_sha256", "prompt"), ("target_sha256", "target")):
            if not isinstance(tail.get(field), str) or not isinstance(reference.get(field), str):
                raise DecisionError(f"pairing failed on panel {panel}: row {row_id} has no {label} hash")
            if tail[field] != reference[field]:
                raise DecisionError(f"pairing failed on panel {panel}: row {row_id} has different {label} hashes")
        if tail["group"] != reference["group"]:
            raise DecisionError(f"pairing failed on panel {panel}: row {row_id} has different dialogue groups")
        if tail["rank_mode"] != "seqlogprob" or reference["rank_mode"] != "seqlogprob":
            raise DecisionError(f"pairing failed on panel {panel}: row {row_id} is not seqlogprob ranked")
        paired.append(
            {
                "id": row_id,
                "group": tail["group"],
                "diff": (1.0 if tail["hit"] else 0.0) - (1.0 if reference["hit"] else 0.0),
                "tail_hit": tail["hit"],
                "reference_hit": reference["hit"],
            }
        )
    return paired


def percentile_interval(values: list[float]) -> tuple[float, float]:
    if not values:
        raise DecisionError("bootstrap produced no values")
    ordered = sorted(values)
    return ordered[int(0.025 * (len(ordered) - 1))], ordered[int(0.975 * (len(ordered) - 1))]


def dialogue_bootstrap(
    panels: dict[str, list[dict[str, Any]]], draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED
) -> tuple[float, float]:
    ordered_panels = [(panel, panels[panel]) for panel in VALIDATION_PANELS]
    observed = [float(row["diff"]) for _panel, rows in ordered_panels for row in rows]
    if observed and len(set(observed)) == 1:
        constant = mean(mean(float(row["diff"]) for row in rows) for _panel, rows in ordered_panels)
        return constant, constant
    rng = random.Random(seed)
    statistics = []
    grouped = []
    for _panel, rows in ordered_panels:
        groups: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            groups[str(row["group"])].append(float(row["diff"]))
        grouped.append(list(groups.values()))
    for _ in range(draws):
        panel_means = []
        for groups in grouped:
            sample = [rng.choice(groups) for _ in range(len(groups))]
            panel_means.append(mean(value for group in sample for value in group))
        statistics.append(mean(panel_means))
    return percentile_interval(statistics)


def item_bootstrap(
    groups: list[list[float]], draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED
) -> tuple[float, float]:
    observed = [value for group in groups for value in group]
    if observed and len(set(observed)) == 1:
        constant = mean(observed)
        return constant, constant
    rng = random.Random(seed)
    statistics = []
    for _ in range(draws):
        sample = [rng.choice(groups) for _ in range(len(groups))]
        statistics.append(mean(value for group in sample for value in group))
    return percentile_interval(statistics)


def typing_comparison(
    tail_dir: Path, reference_dir: Path, bootstrap_draws: int, bootstrap_seed: int
) -> dict[str, Any]:
    panels = {}
    details = []
    for panel in VALIDATION_PANELS:
        rows = pair_panel(panel, panel_rows(tail_dir, panel), panel_rows(reference_dir, panel))
        panels[panel] = rows
        details.append(
            {
                "panel": panel,
                "rows": len(rows),
                "dialogues": len({row["group"] for row in rows}),
                "tail_rate": mean(1.0 if row["tail_hit"] else 0.0 for row in rows),
                "reference_rate": mean(1.0 if row["reference_hit"] else 0.0 for row in rows),
                "mean_diff": mean(float(row["diff"]) for row in rows),
            }
        )
    point = mean(detail["mean_diff"] for detail in details)
    low, high = dialogue_bootstrap(panels, draws=bootstrap_draws, seed=bootstrap_seed)
    long_rows = panels["val-long-u"]
    long_point = mean(float(row["diff"]) for row in long_rows)
    long_groups: dict[str, list[float]] = defaultdict(list)
    for row in long_rows:
        long_groups[str(row["group"])].append(float(row["diff"]))
    long_low, long_high = item_bootstrap(list(long_groups.values()), draws=bootstrap_draws, seed=bootstrap_seed + 1)
    return {
        "mean_diff_points": 100.0 * point,
        "ci95_points": (100.0 * low, 100.0 * high),
        "panels": details,
        "long_sentence": {
            "mean_diff_points": 100.0 * long_point,
            "ci95_points": (100.0 * long_low, 100.0 * long_high),
            "claim_win": 100.0 * long_point >= 4.0 and 100.0 * long_low > 0.0,
        },
    }


def instruction_metrics(
    entry_dir: Path,
    input_rows: list[dict[str, Any]],
    label: str,
    bootstrap_draws: int,
    bootstrap_seed: int,
    expected_checks: int = EXPECTED_HELDOUT_CHECKS,
    expected_items: int = EXPECTED_HELDOUT_ITEMS,
) -> dict[str, Any]:
    artifact_path = entry_dir / "general" / "general-items.jsonl"
    if not artifact_path.is_file():
        raise DecisionError(f"{label} entry has no general-items artifact: {artifact_path}")
    artifact_rows = [row for row in read_jsonl(artifact_path) if row.get("category") == "instruction"]
    prompts = [row for row in input_rows if row.get("category") == "instruction"]
    artifact_by_id = {str(row.get("id")): row for row in artifact_rows}
    prompt_by_id = {str(row.get("id")): row for row in prompts}
    if set(artifact_by_id) != set(prompt_by_id):
        raise DecisionError(
            f"{label} instruction artifact ids do not match the input panel: "
            f"artifact={len(artifact_by_id)}, input={len(prompt_by_id)}"
        )
    overall_groups = []
    heldout_groups: list[list[float]] = []
    heldout_items = 0
    heldout_checks = 0
    for row_id, prompt in prompt_by_id.items():
        artifact = artifact_by_id[row_id]
        base_hit = bool(artifact.get("base_correct"))
        tuned_hit = bool(artifact.get("tuned_correct"))
        overall_groups.append([(1.0 if base_hit else 0.0) - (1.0 if tuned_hit else 0.0)])
        check_diffs = []
        checks = prompt.get("checks") or []
        if not isinstance(checks, list):
            raise DecisionError(f"input instruction row {row_id} has invalid checks")
        for check in checks:
            if not isinstance(check, dict) or str(check.get("type")) not in HELDOUT_TYPE_FAMILY:
                continue
            base_pass = check_constraint(str(artifact.get("base_output") or ""), check)
            tuned_pass = check_constraint(str(artifact.get("tuned_output") or ""), check)
            check_diffs.append((1.0 if base_pass else 0.0) - (1.0 if tuned_pass else 0.0))
        if check_diffs:
            heldout_items += 1
            heldout_checks += len(check_diffs)
            heldout_groups.append(check_diffs)
    if heldout_checks != expected_checks or heldout_items != expected_items:
        raise DecisionError(
            f"{label} held-out-family coverage is {heldout_checks} checks in {heldout_items} items, "
            f"expected {expected_checks} in {expected_items}"
        )
    overall_point = mean(value for group in overall_groups for value in group)
    overall_low, overall_high = item_bootstrap(overall_groups, draws=bootstrap_draws, seed=bootstrap_seed)
    heldout_point = mean(value for group in heldout_groups for value in group)
    heldout_low, heldout_high = item_bootstrap(heldout_groups, draws=bootstrap_draws, seed=bootstrap_seed + 2)
    return {
        "items": len(prompts),
        "overall_drop_points": 100.0 * overall_point,
        "overall_ci95_points": (100.0 * overall_low, 100.0 * overall_high),
        "heldout_items": heldout_items,
        "heldout_checks": heldout_checks,
        "heldout_drop_points": 100.0 * heldout_point,
        "heldout_ci95_points": (100.0 * heldout_low, 100.0 * heldout_high),
    }


def decide(
    tail_entry: Path,
    reference_entry: Path,
    general_input: Path,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    expected_heldout_checks: int = EXPECTED_HELDOUT_CHECKS,
    expected_heldout_items: int = EXPECTED_HELDOUT_ITEMS,
) -> dict[str, Any]:
    tail_dir, tail_doc = load_entry(tail_entry, "tail")
    reference_dir, reference_doc = load_entry(reference_entry, "reference")
    validate_entry(tail_doc, tail_dir, "tail")
    validate_entry(reference_doc, reference_dir, "reference")
    if not isinstance(tail_doc.get("seed"), int) or tail_doc.get("seed") != reference_doc.get("seed"):
        raise DecisionError("tail and reference validation entries must use the same recorded seed")
    input_rows = read_jsonl(general_input)
    typing = typing_comparison(tail_dir, reference_dir, bootstrap_draws, bootstrap_seed)
    tail_instruction = instruction_metrics(
        tail_dir,
        input_rows,
        "tail",
        bootstrap_draws,
        bootstrap_seed,
        expected_checks=expected_heldout_checks,
        expected_items=expected_heldout_items,
    )
    reference_instruction = instruction_metrics(
        reference_dir,
        input_rows,
        "reference",
        bootstrap_draws,
        bootstrap_seed + 10,
        expected_checks=expected_heldout_checks,
        expected_items=expected_heldout_items,
    )
    checks = {
        "overall_instruction_drop_at_most_4_points": tail_instruction["overall_drop_points"] <= 4.0,
        "heldout_family_drop_not_worse_than_v3_main": (
            tail_instruction["heldout_drop_points"] <= reference_instruction["heldout_drop_points"]
        ),
        "typing_point_drop_at_most_1_point": typing["mean_diff_points"] >= -1.0,
        "typing_lower_bound_above_minus_2_points": typing["ci95_points"][0] > -2.0,
    }
    adopted = all(checks.values())
    return {
        "schema": 1,
        "adopt_tail": adopted,
        "decision": "adopt" if adopted else "do_not_adopt",
        "checks": checks,
        "typing": typing,
        "instruction": {"tail": tail_instruction, "v3_main": reference_instruction},
        "inputs": {
            "tail_entry": str(tail_dir),
            "reference_entry": str(reference_dir),
            "general_input": str(general_input),
            "validation_panels": list(VALIDATION_PANELS),
        },
        "method": {
            "typing": "equal-weight mean of panel mean differences; 95% bootstrap interval resamples dialogues within each panel",
            "heldout_family": "per-check base-minus-tuned drop, bootstrapped by instruction item",
            "long_sentence_win": "val-long-u mean difference at least +4 points with lower bound above zero; descriptive only",
        },
        "bootstrap": {"draws": bootstrap_draws, "seed": bootstrap_seed},
    }


def render_text(result: dict[str, Any]) -> str:
    typing = result["typing"]
    tail = result["instruction"]["tail"]
    reference = result["instruction"]["v3_main"]
    lines = [
        "# Round-10 tail decision",
        "",
        f"Decision: **{result['decision']}**",
        "",
        f"- Overall instruction drop: {tail['overall_drop_points']:.2f} points "
        f"(limit 4.00; 95% interval {tail['overall_ci95_points'][0]:.2f} to {tail['overall_ci95_points'][1]:.2f}).",
        f"- Held-out-family drop: tail {tail['heldout_drop_points']:.2f} points, "
        f"v3 main {reference['heldout_drop_points']:.2f} points; "
        f"tail interval {tail['heldout_ci95_points'][0]:.2f} to {tail['heldout_ci95_points'][1]:.2f} "
        f"over {tail['heldout_checks']} checks in {tail['heldout_items']} items.",
        f"- Typing difference from v3 main: {typing['mean_diff_points']:.2f} points "
        f"(95% interval {typing['ci95_points'][0]:.2f} to {typing['ci95_points'][1]:.2f}).",
        f"- Long-sentence win claim: {typing['long_sentence']['claim_win']} "
        f"({typing['long_sentence']['mean_diff_points']:.2f} points, interval "
        f"{typing['long_sentence']['ci95_points'][0]:.2f} to {typing['long_sentence']['ci95_points'][1]:.2f}).",
        "",
        "| check | pass |",
        "|---|---:|",
    ]
    for name, passed in result["checks"].items():
        lines.append(f"| `{name}` | {passed} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tail-entry", required=True, type=Path)
    parser.add_argument("--reference-entry", required=True, type=Path)
    parser.add_argument("--general-input", required=True, type=Path)
    parser.add_argument("--bootstrap-draws", type=int, default=BOOTSTRAP_DRAWS)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--expected-heldout-checks", type=int, default=EXPECTED_HELDOUT_CHECKS)
    parser.add_argument("--expected-heldout-items", type=int, default=EXPECTED_HELDOUT_ITEMS)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--text-out", type=Path)
    args = parser.parse_args()
    if args.bootstrap_draws < 100:
        parser.error("--bootstrap-draws must be at least 100")
    result = decide(
        args.tail_entry,
        args.reference_entry,
        args.general_input,
        bootstrap_draws=args.bootstrap_draws,
        bootstrap_seed=args.bootstrap_seed,
        expected_heldout_checks=args.expected_heldout_checks,
        expected_heldout_items=args.expected_heldout_items,
    )
    if args.json_out:
        write_json(args.json_out, result)
    text = render_text(result)
    if args.text_out:
        args.text_out.parent.mkdir(parents=True, exist_ok=True)
        args.text_out.write_text(text, encoding="utf-8")
    print(text, end="")
    raise SystemExit(0 if result["adopt_tail"] else 1)


if __name__ == "__main__":
    main()
