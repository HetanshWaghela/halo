"""Apply the round-11 continuation-tail screen and three-repeat shipping gates."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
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
EXPECTED_REPEAT_SEEDS = (42, 17, 73)
REQUIRED_GENERAL_CATEGORIES = {"arithmetic", "instruction", "knowledge", "tool"}
ADVANCE_DECISION = "advance to the three-repeat full general check"
NO_ADVANCE_DECISION = "do not advance to the three-repeat full general check"
ADOPT_DECISION = "adopt"
DO_NOT_ADOPT_DECISION = "do not adopt"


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


def load_general_entries(path: Path, label: str) -> list[tuple[Path, dict[str, Any]]]:
    direct = path / "evaluation-summary.json"
    if direct.is_file():
        return [(path, read_json(direct))]
    if not path.is_dir():
        raise DecisionError(f"{label} results path does not exist: {path}")
    matches = []
    for child in sorted(path.iterdir()):
        summary = child / "evaluation-summary.json"
        if child.is_dir() and summary.is_file():
            matches.append((child, read_json(summary)))
    if not matches:
        raise DecisionError(f"{label} results path contains no evaluation entries: {path}")
    return matches


def close_number(actual: Any, expected: float) -> bool:
    try:
        return abs(float(actual) - expected) <= 1e-9
    except (TypeError, ValueError):
        return False


def validate_screen_entry(document: dict[str, Any], path: Path, label: str) -> None:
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
        panel_diff = mean(float(row["diff"]) for row in rows)
        details.append(
            {
                "panel": panel,
                "rows": len(rows),
                "dialogues": len({row["group"] for row in rows}),
                "tail_rate": mean(1.0 if row["tail_hit"] else 0.0 for row in rows),
                "reference_rate": mean(1.0 if row["reference_hit"] else 0.0 for row in rows),
                "mean_diff": panel_diff,
                "mean_diff_points": 100.0 * panel_diff,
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


def general_artifact_rows(entry_dir: Path, label: str) -> list[dict[str, Any]]:
    artifact_path = entry_dir / "general" / "general-items.jsonl"
    if not artifact_path.is_file():
        raise DecisionError(f"{label} entry has no general-items artifact: {artifact_path}")
    rows = list(read_jsonl(artifact_path))
    if not rows:
        raise DecisionError(f"{label} general-items artifact is empty: {artifact_path}")
    ids = [str(row.get("id")) for row in rows]
    duplicates = sorted(item for item, count in Counter(ids).items() if count > 1)
    if duplicates:
        raise DecisionError(f"{label} general-items artifact has duplicate row ids, including {duplicates[:5]}")
    return rows


def require_matching_ids(
    artifact_rows: list[dict[str, Any]], input_rows: list[dict[str, Any]], label: str, scope: str
) -> dict[str, dict[str, Any]]:
    artifact_by_id = {str(row.get("id")): row for row in artifact_rows}
    input_by_id = {str(row.get("id")): row for row in input_rows}
    if len(input_by_id) != len(input_rows):
        raise DecisionError(f"{scope} input panel contains duplicate row ids")
    if set(artifact_by_id) != set(input_by_id):
        raise DecisionError(
            f"{label} {scope} artifact ids do not match the input panel: "
            f"artifact={len(artifact_by_id)}, input={len(input_by_id)}"
        )
    return artifact_by_id


def require_bool(row: dict[str, Any], field: str, label: str) -> bool:
    value = row.get(field)
    if not isinstance(value, bool):
        raise DecisionError(f"{label} general row {row.get('id')} has non-Boolean {field}: {value!r}")
    return value


def heldout_checks(prompt: dict[str, Any], row_id: str) -> list[tuple[int, dict[str, Any]]]:
    checks = prompt.get("checks") or []
    if not isinstance(checks, list):
        raise DecisionError(f"input instruction row {row_id} has invalid checks")
    return [
        (index, check)
        for index, check in enumerate(checks)
        if isinstance(check, dict) and str(check.get("type")) in HELDOUT_TYPE_FAMILY
    ]


def paired_instruction_analysis(
    tail_dir: Path,
    reference_dir: Path,
    input_rows: list[dict[str, Any]],
    bootstrap_draws: int,
    bootstrap_seed: int,
    expected_checks: int,
    expected_items: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    prompts = [row for row in input_rows if row.get("category") == "instruction"]
    tail_rows = [row for row in general_artifact_rows(tail_dir, "tail") if row.get("category") == "instruction"]
    reference_rows = [
        row for row in general_artifact_rows(reference_dir, "reference") if row.get("category") == "instruction"
    ]
    tail_by_id = require_matching_ids(tail_rows, prompts, "tail", "instruction")
    reference_by_id = require_matching_ids(reference_rows, prompts, "reference", "instruction")

    tail_overall_groups = []
    reference_overall_groups = []
    tail_heldout_groups: list[list[float]] = []
    reference_heldout_groups: list[list[float]] = []
    paired_groups: list[list[float]] = []
    pair_rows = []
    heldout_items = 0
    heldout_check_count = 0
    for prompt in prompts:
        row_id = str(prompt.get("id"))
        tail = tail_by_id[row_id]
        reference = reference_by_id[row_id]
        tail_base_hit = require_bool(tail, "base_correct", "tail")
        tail_tuned_hit = require_bool(tail, "tuned_correct", "tail")
        reference_base_hit = require_bool(reference, "base_correct", "reference")
        reference_tuned_hit = require_bool(reference, "tuned_correct", "reference")
        tail_overall_groups.append([(1.0 if tail_base_hit else 0.0) - (1.0 if tail_tuned_hit else 0.0)])
        reference_overall_groups.append([(1.0 if reference_base_hit else 0.0) - (1.0 if reference_tuned_hit else 0.0)])

        checks = heldout_checks(prompt, row_id)
        if not checks:
            continue
        tail_base_output = str(tail.get("base_output") or "")
        reference_base_output = str(reference.get("base_output") or "")
        if tail_base_output != reference_base_output:
            raise DecisionError(
                f"base outputs differ between tail and reference for held-out-family pairing on row {row_id}"
            )
        heldout_items += 1
        heldout_check_count += len(checks)
        tail_check_diffs = []
        reference_check_diffs = []
        paired_check_diffs = []
        for check_index, check in checks:
            base_pass = check_constraint(tail_base_output, check)
            tail_pass = check_constraint(str(tail.get("tuned_output") or ""), check)
            reference_pass = check_constraint(str(reference.get("tuned_output") or ""), check)
            tail_diff = (1.0 if base_pass else 0.0) - (1.0 if tail_pass else 0.0)
            reference_diff = (1.0 if base_pass else 0.0) - (1.0 if reference_pass else 0.0)
            paired_diff = tail_diff - reference_diff
            tail_check_diffs.append(tail_diff)
            reference_check_diffs.append(reference_diff)
            paired_check_diffs.append(paired_diff)
            pair_rows.append(
                {
                    "item_id": row_id,
                    "check_index": check_index,
                    "check_type": str(check.get("type")),
                    "tail_diff": tail_diff,
                    "reference_diff": reference_diff,
                    "paired_difference": paired_diff,
                }
            )
        tail_heldout_groups.append(tail_check_diffs)
        reference_heldout_groups.append(reference_check_diffs)
        paired_groups.append(paired_check_diffs)

    if heldout_check_count != expected_checks or heldout_items != expected_items:
        raise DecisionError(
            f"held-out-family coverage is {heldout_check_count} checks in {heldout_items} items, "
            f"expected {expected_checks} in {expected_items}"
        )

    tail_overall_point = mean(value for group in tail_overall_groups for value in group)
    reference_overall_point = mean(value for group in reference_overall_groups for value in group)
    tail_overall_low, tail_overall_high = item_bootstrap(
        tail_overall_groups, draws=bootstrap_draws, seed=bootstrap_seed
    )
    reference_overall_low, reference_overall_high = item_bootstrap(
        reference_overall_groups, draws=bootstrap_draws, seed=bootstrap_seed + 10
    )
    tail_heldout_point = mean(value for group in tail_heldout_groups for value in group)
    reference_heldout_point = mean(value for group in reference_heldout_groups for value in group)
    paired_point = mean(value for group in paired_groups for value in group)
    tail_heldout_low, tail_heldout_high = item_bootstrap(
        tail_heldout_groups, draws=bootstrap_draws, seed=bootstrap_seed + 2
    )
    reference_heldout_low, reference_heldout_high = item_bootstrap(
        reference_heldout_groups, draws=bootstrap_draws, seed=bootstrap_seed + 12
    )
    paired_low, paired_high = item_bootstrap(paired_groups, draws=bootstrap_draws, seed=bootstrap_seed + 22)
    metrics = {
        "tail": {
            "items": len(prompts),
            "overall_drop_points": 100.0 * tail_overall_point,
            "overall_ci95_points": (100.0 * tail_overall_low, 100.0 * tail_overall_high),
            "heldout_drop_points": 100.0 * tail_heldout_point,
            "heldout_ci95_points": (100.0 * tail_heldout_low, 100.0 * tail_heldout_high),
        },
        "v3_main": {
            "items": len(prompts),
            "overall_drop_points": 100.0 * reference_overall_point,
            "overall_ci95_points": (100.0 * reference_overall_low, 100.0 * reference_overall_high),
            "heldout_drop_points": 100.0 * reference_heldout_point,
            "heldout_ci95_points": (100.0 * reference_heldout_low, 100.0 * reference_heldout_high),
        },
        "heldout_pair": {
            "items": heldout_items,
            "checks": heldout_check_count,
            "base_outputs_identical": True,
            "paired_difference_points": 100.0 * paired_point,
            "paired_difference_ci95_points": (100.0 * paired_low, 100.0 * paired_high),
        },
    }
    return metrics, pair_rows


def instruction_metrics(
    entry_dir: Path,
    input_rows: list[dict[str, Any]],
    label: str,
    bootstrap_draws: int,
    bootstrap_seed: int,
    expected_checks: int = EXPECTED_HELDOUT_CHECKS,
    expected_items: int = EXPECTED_HELDOUT_ITEMS,
) -> dict[str, Any]:
    del label
    metrics, _pair_rows = paired_instruction_analysis(
        entry_dir,
        entry_dir,
        input_rows,
        bootstrap_draws,
        bootstrap_seed,
        expected_checks,
        expected_items,
    )
    tail = dict(metrics["tail"])
    tail["heldout_items"] = metrics["heldout_pair"]["items"]
    tail["heldout_checks"] = metrics["heldout_pair"]["checks"]
    return tail


def one_seed_checks(typing: dict[str, Any], instruction: dict[str, Any]) -> dict[str, bool]:
    return {
        "overall_instruction_drop_at_most_4_8_points_on_screen": (instruction["tail"]["overall_drop_points"] <= 4.8),
        "heldout_family_drop_within_1_5_points_of_v3_main": (
            instruction["heldout_pair"]["paired_difference_points"] <= 1.5
        ),
        "typing_equal_weight_mean_at_least_minus_1_point": typing["mean_diff_points"] >= -1.0,
        "typing_lower_bound_above_minus_2_5_points": typing["ci95_points"][0] > -2.5,
        "no_typing_panel_below_minus_2_5_points": all(panel["mean_diff_points"] >= -2.5 for panel in typing["panels"]),
    }


def checkpoint_label(path: Path, document: dict[str, Any]) -> str:
    model_spec = str((document.get("model") or {}).get("spec") or "")
    for text in (model_spec, str(path)):
        match = re.search(r"checkpoint-(\d+)", text)
        if match:
            return f"checkpoint-{match.group(1)}"
    return path.name


def checkpoint_steps(label: str) -> int:
    match = re.fullmatch(r"checkpoint-(\d+)", label)
    return int(match.group(1)) if match else 0


def normalize_tail_entries(tail_entry: Path | Sequence[Path]) -> list[Path]:
    if isinstance(tail_entry, Path):
        return [tail_entry]
    entries = list(tail_entry)
    if not entries:
        raise DecisionError("at least one tail entry is required")
    return entries


def evaluate_screen_checkpoint(
    tail_entry: Path,
    reference_dir: Path,
    input_rows: list[dict[str, Any]],
    bootstrap_draws: int,
    bootstrap_seed: int,
    expected_heldout_checks: int,
    expected_heldout_items: int,
) -> dict[str, Any]:
    tail_dir, tail_doc = load_entry(tail_entry, "tail")
    validate_screen_entry(tail_doc, tail_dir, "tail")
    typing = typing_comparison(tail_dir, reference_dir, bootstrap_draws, bootstrap_seed)
    instruction, _pair_rows = paired_instruction_analysis(
        tail_dir,
        reference_dir,
        input_rows,
        bootstrap_draws,
        bootstrap_seed,
        expected_heldout_checks,
        expected_heldout_items,
    )
    checks = one_seed_checks(typing, instruction)
    label = checkpoint_label(tail_dir, tail_doc)
    return {
        "label": label,
        "steps": checkpoint_steps(label),
        "entry": str(tail_dir),
        "seed": tail_doc.get("seed"),
        "checks": checks,
        "passes_screen": all(checks.values()),
        "typing": typing,
        "instruction": instruction,
    }


def candidate_order(candidate: dict[str, Any]) -> tuple[float, float, int, str]:
    return (
        float(candidate["instruction"]["tail"]["overall_drop_points"]),
        -float(candidate["typing"]["mean_diff_points"]),
        int(candidate["steps"]),
        str(candidate["label"]),
    )


def decide(
    tail_entry: Path | Sequence[Path],
    reference_entry: Path,
    general_input: Path,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    expected_heldout_checks: int = EXPECTED_HELDOUT_CHECKS,
    expected_heldout_items: int = EXPECTED_HELDOUT_ITEMS,
) -> dict[str, Any]:
    tail_entries = normalize_tail_entries(tail_entry)
    if len(tail_entries) > 2:
        raise DecisionError("the one-seed screen accepts at most the checkpoint-512 and checkpoint-1024 entries")
    reference_dir, reference_doc = load_entry(reference_entry, "reference")
    validate_screen_entry(reference_doc, reference_dir, "reference")
    input_rows = read_jsonl(general_input)
    candidates = []
    for entry in tail_entries:
        candidate = evaluate_screen_checkpoint(
            entry,
            reference_dir,
            input_rows,
            bootstrap_draws,
            bootstrap_seed,
            expected_heldout_checks,
            expected_heldout_items,
        )
        candidates.append(candidate)
    labels = [candidate["label"] for candidate in candidates]
    if len(labels) != len(set(labels)):
        raise DecisionError(f"tail checkpoint labels are not distinct: {labels}")
    for candidate in candidates:
        if candidate["seed"] != reference_doc.get("seed"):
            raise DecisionError("tail and reference validation entries must use the same recorded seed")

    ordered = sorted(candidates, key=candidate_order)
    diagnostic = ordered[0]
    passing = [candidate for candidate in ordered if candidate["passes_screen"]]
    selected = passing[0] if passing else None
    advance = selected is not None
    reported = selected or diagnostic
    return {
        "schema": 2,
        "mode": "one-seed-screen",
        "advance_to_three_repeat_full_general_check": advance,
        "decision": ADVANCE_DECISION if advance else NO_ADVANCE_DECISION,
        "selected_checkpoint": selected,
        "best_failing_checkpoint": None if selected else diagnostic,
        "checkpoints": candidates,
        "checks": reported["checks"],
        "typing": reported["typing"],
        "instruction": reported["instruction"],
        "inputs": {
            "tail_entries": [candidate["entry"] for candidate in candidates],
            "reference_entry": str(reference_dir),
            "general_input": str(general_input),
            "validation_panels": list(VALIDATION_PANELS),
        },
        "method": {
            "checkpoint_choice": "the passing checkpoint with the lower one-seed instruction drop; typing breaks a tie",
            "typing": "equal-weight mean of panel mean differences; 95% bootstrap interval resamples dialogues within each panel",
            "heldout_family": "tail and v3 main are paired on the same held-out-family checks after asserting identical base outputs",
            "exit_meaning": "exit 0 means advance to the three-repeat full general check, not adoption",
            "long_sentence_win": "val-long-u mean difference at least +4 points with lower bound above zero; descriptive only",
        },
        "bootstrap": {"draws": bootstrap_draws, "seed": bootstrap_seed},
    }


def normalize_entry_paths(paths: Path | Sequence[Path]) -> list[Path]:
    if isinstance(paths, Path):
        return [paths]
    return list(paths)


def repeat_entries(paths: Path | Sequence[Path], label: str) -> dict[int, tuple[Path, dict[str, Any]]]:
    entries = []
    for path in normalize_entry_paths(paths):
        entries.extend(load_general_entries(path, label))
    by_seed = {}
    for entry_dir, document in entries:
        seed = document.get("seed")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise DecisionError(f"{label} entry {entry_dir} has no integer seed")
        if seed in by_seed:
            raise DecisionError(f"{label} has two entries for seed {seed}: {by_seed[seed][0]} and {entry_dir}")
        by_seed[seed] = (entry_dir, document)
    if set(by_seed) != set(EXPECTED_REPEAT_SEEDS):
        raise DecisionError(
            f"{label} three-repeat entries must use seeds {sorted(EXPECTED_REPEAT_SEEDS)}; got {sorted(by_seed)}"
        )
    return by_seed


def validate_full_general_coverage(
    artifact_rows: list[dict[str, Any]], input_rows: list[dict[str, Any]], label: str
) -> dict[str, dict[str, Any]]:
    categories = {str(row.get("category")) for row in input_rows}
    missing = sorted(REQUIRED_GENERAL_CATEGORIES - categories)
    if missing:
        raise DecisionError(f"full general input is missing categories {missing}")
    artifact_by_id = require_matching_ids(artifact_rows, input_rows, label, "full-general")
    input_by_id = {str(row.get("id")): row for row in input_rows}
    for row_id, artifact in artifact_by_id.items():
        if str(artifact.get("category")) != str(input_by_id[row_id].get("category")):
            raise DecisionError(f"{label} full-general row {row_id} category does not match the input panel")
    return artifact_by_id


def repeat_category_metrics(artifact_rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    categories: dict[str, dict[str, Any]] = {}
    for category in sorted({str(row.get("category")) for row in artifact_rows}):
        subset = [row for row in artifact_rows if str(row.get("category")) == category]
        base_hits = sum(require_bool(row, "base_correct", label) for row in subset)
        tuned_hits = sum(require_bool(row, "tuned_correct", label) for row in subset)
        categories[category] = {
            "items": len(subset),
            "base_hits": base_hits,
            "tuned_hits": tuned_hits,
            "drop_points": 100.0 * (base_hits / len(subset) - tuned_hits / len(subset)),
        }
    for row in artifact_rows:
        require_bool(row, "base_cap_hit", label)
        require_bool(row, "tuned_cap_hit", label)
    return {
        "categories": categories,
        "cap_hits": {
            "base": sum(bool(row["base_cap_hit"]) for row in artifact_rows),
            "tuned": sum(bool(row["tuned_cap_hit"]) for row in artifact_rows),
        },
        "instruction_cap_hits": {
            "base": sum(bool(row["base_cap_hit"]) for row in artifact_rows if row.get("category") == "instruction"),
            "tuned": sum(bool(row["tuned_cap_hit"]) for row in artifact_rows if row.get("category") == "instruction"),
        },
    }


def three_repeat_gate_checks(
    instruction_mean: float,
    instruction_worst: float,
    other_category_means: dict[str, float],
    cap_results: list[dict[str, int]],
    heldout_paired_difference: float,
) -> dict[str, bool]:
    return {
        "instruction_mean_drop_at_most_4_points": instruction_mean <= 4.0,
        "instruction_worst_repeat_drop_at_most_4_5_points": instruction_worst <= 4.5,
        "other_category_mean_drops_at_most_2_5_points": all(value <= 2.5 for value in other_category_means.values()),
        "cap_hits_within_3_of_base_in_every_repeat": all(
            abs(result["tuned"] - result["base"]) <= 3 for result in cap_results
        ),
        "heldout_family_drop_within_0_5_point_of_v3_main": heldout_paired_difference <= 0.5,
    }


def combine_repeat_pairs(
    repeat_pairs: dict[int, list[dict[str, Any]]], bootstrap_draws: int, bootstrap_seed: int
) -> dict[str, Any]:
    grouped: dict[tuple[int, str], list[float]] = defaultdict(list)
    check_count = 0
    item_keys = set()
    for seed, rows in sorted(repeat_pairs.items()):
        check_count += len(rows)
        item_keys.update((seed, row["item_id"]) for row in rows)
        for row in rows:
            grouped[(seed, row["item_id"])].append(float(row["paired_difference"]))
    point = mean(value for group in grouped.values() for value in group)
    low, high = item_bootstrap(list(grouped.values()), draws=bootstrap_draws, seed=bootstrap_seed + 32)
    return {
        "items": len(item_keys),
        "checks": check_count,
        "base_outputs_identical": True,
        "paired_difference_points": 100.0 * point,
        "paired_difference_ci95_points": (100.0 * low, 100.0 * high),
    }


def decide_three_repeat(
    tail_entries: Path | Sequence[Path],
    reference_entries: Path | Sequence[Path],
    general_input: Path,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    expected_heldout_checks: int = EXPECTED_HELDOUT_CHECKS,
    expected_heldout_items: int = EXPECTED_HELDOUT_ITEMS,
) -> dict[str, Any]:
    input_rows = read_jsonl(general_input)
    tail_by_seed = repeat_entries(tail_entries, "tail")
    reference_by_seed = repeat_entries(reference_entries, "reference")
    repeats = []
    repeat_pairs = {}
    for seed in EXPECTED_REPEAT_SEEDS:
        tail_dir, _tail_doc = tail_by_seed[seed]
        reference_dir, _reference_doc = reference_by_seed[seed]
        tail_rows = general_artifact_rows(tail_dir, "tail")
        reference_rows = general_artifact_rows(reference_dir, "reference")
        validate_full_general_coverage(tail_rows, input_rows, "tail")
        validate_full_general_coverage(reference_rows, input_rows, "reference")
        instruction, pair_rows = paired_instruction_analysis(
            tail_dir,
            reference_dir,
            input_rows,
            bootstrap_draws,
            bootstrap_seed + seed,
            expected_heldout_checks,
            expected_heldout_items,
        )
        repeat_pairs[seed] = pair_rows
        measured = repeat_category_metrics(tail_rows, "tail")
        repeats.append(
            {
                "seed": seed,
                "entry": str(tail_dir),
                "instruction_drop_points": instruction["tail"]["overall_drop_points"],
                "heldout_pair": instruction["heldout_pair"],
                "categories": measured["categories"],
                "cap_hits": measured["cap_hits"],
                "instruction_cap_hits": measured["instruction_cap_hits"],
            }
        )

    instruction_drops = [repeat["instruction_drop_points"] for repeat in repeats]
    instruction_mean = mean(instruction_drops)
    instruction_worst = max(instruction_drops)
    category_names = sorted({category for repeat in repeats for category in repeat["categories"]})
    category_means = {
        category: mean(repeat["categories"][category]["drop_points"] for repeat in repeats)
        for category in category_names
    }
    category_worst = {
        category: max(repeat["categories"][category]["drop_points"] for repeat in repeats)
        for category in category_names
    }
    other_category_means = {category: value for category, value in category_means.items() if category != "instruction"}
    combined_pair = combine_repeat_pairs(repeat_pairs, bootstrap_draws, bootstrap_seed)
    if combined_pair["checks"] != 3 * expected_heldout_checks:
        raise DecisionError(
            f"three-repeat held-out-family coverage is {combined_pair['checks']} checks, "
            f"expected {3 * expected_heldout_checks}"
        )
    cap_results = [repeat["cap_hits"] for repeat in repeats]
    checks = three_repeat_gate_checks(
        instruction_mean,
        instruction_worst,
        other_category_means,
        cap_results,
        combined_pair["paired_difference_points"],
    )
    adopted = all(checks.values())
    return {
        "schema": 2,
        "mode": "three-repeat-full-general",
        "adopt_tail": adopted,
        "decision": ADOPT_DECISION if adopted else DO_NOT_ADOPT_DECISION,
        "checks": checks,
        "instruction": {
            "mean_drop_points": instruction_mean,
            "worst_repeat_drop_points": instruction_worst,
            "repeat_drop_points": instruction_drops,
        },
        "categories": {
            category: {
                "mean_drop_points": category_means[category],
                "worst_repeat_drop_points": category_worst[category],
            }
            for category in category_names
        },
        "cap_hits": cap_results,
        "heldout_pair": combined_pair,
        "repeats": repeats,
        "inputs": {
            "tail_entries": [str(tail_by_seed[seed][0]) for seed in EXPECTED_REPEAT_SEEDS],
            "reference_entries": [str(reference_by_seed[seed][0]) for seed in EXPECTED_REPEAT_SEEDS],
            "general_input": str(general_input),
        },
        "method": {
            "shipping_gates": "three-repeat instruction mean at most 4.0, worst repeat at most 4.5, other category means at most 2.5, cap hits within 3 of base in every repeat",
            "heldout_family": "tail and v3 main are paired across all three repeats after asserting identical base outputs",
            "exit_meaning": "exit 0 means the shipping gates pass and the tail may be adopted",
        },
        "bootstrap": {"draws": bootstrap_draws, "seed": bootstrap_seed},
    }


def render_text(result: dict[str, Any]) -> str:
    if result["mode"] == "three-repeat-full-general":
        return render_three_repeat_text(result)
    return render_screen_text(result)


def render_screen_text(result: dict[str, Any]) -> str:
    typing = result["typing"]
    tail = result["instruction"]["tail"]
    reference = result["instruction"]["v3_main"]
    pair = result["instruction"]["heldout_pair"]
    selected = result["selected_checkpoint"]
    lines = [
        "# Round-11 tail screen decision",
        "",
        f"Decision: {result['decision']}",
        "",
        "Exit 0 means advance to the three-repeat full general check, not adoption.",
        "",
    ]
    if selected:
        lines.append(
            f"Selected checkpoint: {selected['label']} with instruction drop "
            f"{selected['instruction']['tail']['overall_drop_points']:.2f} points."
        )
    else:
        lines.append("No checkpoint passed the screen.")
    lines.extend(
        [
            "",
            f"- Overall instruction drop: {tail['overall_drop_points']:.2f} points "
            f"(screen limit 4.80; 95% interval {tail['overall_ci95_points'][0]:.2f} to {tail['overall_ci95_points'][1]:.2f}).",
            f"- Held-out-family drop: tail {tail['heldout_drop_points']:.2f} points, "
            f"v3 main {reference['heldout_drop_points']:.2f} points; paired tail-minus-reference difference "
            f"{pair['paired_difference_points']:.2f} points with 95% interval "
            f"{pair['paired_difference_ci95_points'][0]:.2f} to {pair['paired_difference_ci95_points'][1]:.2f} "
            f"over {pair['checks']} checks in {pair['items']} items.",
            f"- Typing difference from v3 main: {typing['mean_diff_points']:.2f} points "
            f"(95% interval {typing['ci95_points'][0]:.2f} to {typing['ci95_points'][1]:.2f}).",
            f"- Long-sentence win claim: {typing['long_sentence']['claim_win']} "
            f"({typing['long_sentence']['mean_diff_points']:.2f} points, interval "
            f"{typing['long_sentence']['ci95_points'][0]:.2f} to {typing['long_sentence']['ci95_points'][1]:.2f}).",
            "",
            "| checkpoint | instruction drop | typing difference | passes screen |",
            "|---|---:|---:|---:|",
        ]
    )
    for candidate in result["checkpoints"]:
        lines.append(
            f"| `{candidate['label']}` | {candidate['instruction']['tail']['overall_drop_points']:.2f} | "
            f"{candidate['typing']['mean_diff_points']:.2f} | {candidate['passes_screen']} |"
        )
    lines.extend(["", "| check | pass |", "|---|---:|"])
    for name, passed in result["checks"].items():
        lines.append(f"| `{name}` | {passed} |")
    return "\n".join(lines) + "\n"


def render_three_repeat_text(result: dict[str, Any]) -> str:
    lines = [
        "# Round-11 tail three-repeat decision",
        "",
        f"Decision: {result['decision']}",
        "",
        f"- Instruction drop: mean {result['instruction']['mean_drop_points']:.2f} points, "
        f"worst repeat {result['instruction']['worst_repeat_drop_points']:.2f} points.",
        "- Held-out-family paired tail-minus-v3 difference: "
        f"{result['heldout_pair']['paired_difference_points']:.2f} points over "
        f"{result['heldout_pair']['checks']} checks, 95% interval "
        f"{result['heldout_pair']['paired_difference_ci95_points'][0]:.2f} to "
        f"{result['heldout_pair']['paired_difference_ci95_points'][1]:.2f}.",
        "",
        "| category | mean drop | worst repeat |",
        "|---|---:|---:|",
    ]
    for category, values in sorted(result["categories"].items()):
        lines.append(f"| `{category}` | {values['mean_drop_points']:.2f} | {values['worst_repeat_drop_points']:.2f} |")
    lines.extend(["", "| repeat seed | base cap hits | tuned cap hits |", "|---:|---:|---:|"])
    for repeat in result["repeats"]:
        lines.append(f"| {repeat['seed']} | {repeat['cap_hits']['base']} | {repeat['cap_hits']['tuned']} |")
    lines.extend(["", "| check | pass |", "|---|---:|"])
    for name, passed in result["checks"].items():
        lines.append(f"| `{name}` | {passed} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tail-entry", required=True, type=Path, action="append")
    parser.add_argument("--reference-entry", required=True, type=Path, action="append")
    parser.add_argument("--general-input", required=True, type=Path)
    parser.add_argument("--three-repeat", action="store_true")
    parser.add_argument("--bootstrap-draws", type=int, default=BOOTSTRAP_DRAWS)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--expected-heldout-checks", type=int, default=EXPECTED_HELDOUT_CHECKS)
    parser.add_argument("--expected-heldout-items", type=int, default=EXPECTED_HELDOUT_ITEMS)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--text-out", type=Path)
    args = parser.parse_args()
    if args.bootstrap_draws < 100:
        parser.error("--bootstrap-draws must be at least 100")
    if args.three_repeat:
        result = decide_three_repeat(
            args.tail_entry,
            args.reference_entry,
            args.general_input,
            bootstrap_draws=args.bootstrap_draws,
            bootstrap_seed=args.bootstrap_seed,
            expected_heldout_checks=args.expected_heldout_checks,
            expected_heldout_items=args.expected_heldout_items,
        )
        exit_passes = bool(result["adopt_tail"])
    else:
        if len(args.reference_entry) != 1:
            parser.error("the one-seed screen accepts exactly one --reference-entry")
        result = decide(
            args.tail_entry,
            args.reference_entry[0],
            args.general_input,
            bootstrap_draws=args.bootstrap_draws,
            bootstrap_seed=args.bootstrap_seed,
            expected_heldout_checks=args.expected_heldout_checks,
            expected_heldout_items=args.expected_heldout_items,
        )
        exit_passes = bool(result["advance_to_three_repeat_full_general_check"])
    if args.json_out:
        write_json(args.json_out, result)
    text = render_text(result)
    if args.text_out:
        args.text_out.parent.mkdir(parents=True, exist_ok=True)
        args.text_out.write_text(text, encoding="utf-8")
    print(text, end="")
    raise SystemExit(0 if exit_passes else 1)


if __name__ == "__main__":
    main()
