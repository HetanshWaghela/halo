"""Analyze downloaded artifacts from the sealed fresh-set prospective runs."""

# ruff: noqa: T201
import argparse
import json
import re
from pathlib import Path
from typing import Any

from competition.initials.evaluation.jsonl import iter_jsonl, read_jsonl, sha256_file, write_json
from competition.initials.evaluation.prospective import (
    AUTHORSHIP_PANEL,
    MAIN_PANEL,
    authorship_generation_metrics,
    eval_panel_hashes,
    load_answer_map,
    paired_bootstrap_difference,
    replication_metrics,
    teacher_forced_metrics,
)

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
SEEDS = [42, 17, 73]
REPLICATION_SYSTEMS = ("tail", "candidate", "four-shot-base", "constrained-base")
REQUIRED_REPLICATION_SYSTEMS = ("tail", "four-shot-base", "constrained-base")
TAIL_ADAPTER_CONFIG_SHA256 = "d2c239523cb0ab5078e6471693dacc006b721c01f434493d7e1fa30c49557410"
TAIL_ADAPTER_WEIGHT_SHA256 = "7e8c17b0174984f89546de06d92321bf6c29f2ef606317065b1d6a0250cd8560"
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
REPLICATION_METRICS = ("first_raw", "first3_raw", "top3_final", "pool_valid", "pool_any")
AUTHORSHIP_RATE_KEYS = (
    "own_context_recovery_top3",
    "own_context_recovery_top1",
    "no_context_recovery_top3",
    "swapped_prefers_counterpart",
    "context_change_flips_correctly",
    "override_restores_target_top1",
    "override_restores_target_top3",
)


def sha256_hex(value: Any) -> str:
    text = str(value or "").lower()
    return text if SHA256_PATTERN.fullmatch(text) else ""


def nested_file_sha256(identity: dict[str, Any], filename: str) -> str:
    files = identity.get("files")
    if not isinstance(files, dict):
        return ""
    info = files.get(filename)
    if not isinstance(info, dict):
        return ""
    return sha256_hex(info.get("sha256"))


def normalize_adapter_identity(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{context} is missing an adapter fingerprint")
    weight = (
        sha256_hex(value.get("weight_sha256"))
        or sha256_hex(value.get("adapter_weight_sha256"))
        or sha256_hex(value.get("adapter_model_sha256"))
        or nested_file_sha256(value, "adapter_model.safetensors")
    )
    config = (
        sha256_hex(value.get("config_sha256"))
        or sha256_hex(value.get("adapter_config_sha256"))
        or nested_file_sha256(value, "adapter_config.json")
    )
    if not weight or not config:
        raise ValueError(f"{context} has an incomplete adapter fingerprint")
    normalized = {
        "path": str(value.get("path") or ""),
        "tag": str(value.get("tag") or value.get("run_name") or ""),
        "config_sha256": config,
        "weight_file": str(value.get("weight_file") or "adapter_model.safetensors"),
        "weight_sha256": weight,
    }
    expected_weight = sha256_hex(value.get("expected_weight_sha256"))
    if expected_weight:
        normalized["expected_weight_sha256"] = expected_weight
    return normalized


def summary_adapter_identity(summary: dict[str, Any], context: str) -> dict[str, Any] | None:
    if "adapter" in summary:
        return normalize_adapter_identity(summary["adapter"], context)
    if "adapter_identity" in summary:
        return normalize_adapter_identity(summary["adapter_identity"], context)
    return None


def discover_candidate_adapter_pins(root: Path) -> dict[str, dict[str, Any]]:
    paths = discover_artifact_paths(root, "grid-summary.json")
    if not paths:
        return {}
    if len(paths) != 1:
        raise ValueError(f"expected one grid-summary.json run manifest, found {len(paths)}")
    document = json.loads(paths[0].read_text(encoding="utf-8"))
    adapter_pin = document.get("adapter_pin")
    if not isinstance(adapter_pin, dict):
        raise ValueError(f"{paths[0]} is missing the adapter pin")
    tail = normalize_adapter_identity(adapter_pin, f"{paths[0]} tail adapter pin")
    if (
        tail["weight_sha256"] != TAIL_ADAPTER_WEIGHT_SHA256
        or tail["config_sha256"] != TAIL_ADAPTER_CONFIG_SHA256
    ):
        raise ValueError(f"{paths[0]} tail adapter pin does not match the pinned tail adapter")
    candidate_value = adapter_pin.get("candidate")
    if candidate_value is None:
        return {}
    candidate = normalize_adapter_identity(candidate_value, f"{paths[0]} candidate adapter pin")
    if candidate["weight_sha256"] == TAIL_ADAPTER_WEIGHT_SHA256:
        raise ValueError("candidate adapter is identical to the tail adapter")
    return {candidate["weight_sha256"]: candidate}


def classify_system(
    model: str,
    prompt_variant: str,
    decode: str,
    adapter: dict[str, Any] | None,
    candidate_pins: dict[str, dict[str, Any]],
) -> str:
    if model != BASE_MODEL:
        if adapter is None:
            raise ValueError(f"{model!r} is missing an adapter fingerprint")
        weight = adapter["weight_sha256"]
        config = adapter["config_sha256"]
        if weight == TAIL_ADAPTER_WEIGHT_SHA256 and config == TAIL_ADAPTER_CONFIG_SHA256:
            return "tail"
        expected = candidate_pins.get(weight)
        if expected is not None and config == expected["config_sha256"]:
            return "candidate"
        raise ValueError(
            f"unknown trained adapter fingerprint for {model!r}: "
            f"weight_sha256={weight} config_sha256={config}"
        )
    if decode == "regex":
        return "constrained-base"
    if prompt_variant == "instructed":
        return "four-shot-base"
    return "plain-base"


def analysis_systems(candidate_present: bool) -> tuple[str, ...]:
    return REPLICATION_SYSTEMS if candidate_present else REQUIRED_REPLICATION_SYSTEMS


def is_smoke_artifact(root: Path, path: Path) -> bool:
    relative = path.relative_to(root)
    return bool(relative.parts) and relative.parts[0] == "smoke"


def discover_artifact_paths(root: Path, filename: str) -> list[Path]:
    return [path for path in sorted(root.rglob(filename)) if not is_smoke_artifact(root, path)]


def discover_scored_runs(
    root: Path, candidate_pins: dict[str, dict[str, Any]]
) -> dict[tuple[str, int, str], dict[str, Any]]:
    found = {}
    for path in discover_artifact_paths(root, "scored-items.jsonl"):
        summary_path = path.with_name("summary.json")
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        prompt_variant = str((summary.get("prompt") or {}).get("variant") or "plain")
        decode = str((summary.get("decode") or {}).get("mode") or "")
        model = str(summary.get("model", ""))
        adapter = summary_adapter_identity(summary, f"{summary_path} adapter identity")
        system = classify_system(model, prompt_variant, decode, adapter, candidate_pins)
        seed = int(summary.get("seed", 0))
        panel = str(summary.get("split") or path.parent.name)
        key = (system, seed, panel)
        if key in found:
            raise ValueError(f"duplicate scored run for {key}: {path} and {found[key]['path']}")
        found[key] = {
            "path": path,
            "summary_path": summary_path,
            "sha256": sha256_file(path),
            "system": system,
            "seed": seed,
            "panel": panel,
            "model": summary.get("model", ""),
            "adapter": adapter,
            "prompt_variant": prompt_variant,
            "decode": decode,
            "items": list(iter_jsonl(path)),
            "input_sha256": str((summary.get("input") or {}).get("sha256") or ""),
            "answers_sha256": str((summary.get("answers") or {}).get("sha256") or ""),
        }
    return found


def mean_rate(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def replication_subset_metrics(seed_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        metric: {
            "rate": mean_rate([seed_results[str(seed)]["metrics"][metric]["rate"] for seed in SEEDS]),
            "by_seed": {str(seed): seed_results[str(seed)]["metrics"][metric] for seed in SEEDS},
        }
        for metric in REPLICATION_METRICS
    }


def replication_comparison_results(
    cells: dict[tuple[str, int], list[dict[str, Any]]], candidate_present: bool
) -> dict[str, Any]:
    comparisons = {}
    trained_systems = ("tail", "candidate") if candidate_present else ("tail",)
    for trained_system in trained_systems:
        for base_system in ("four-shot-base", "constrained-base"):
            for trained_metric in ("first_raw", "first3_raw", "top3_final"):
                label = f"{trained_system}_{trained_metric}_minus_{base_system}_pool_valid"
                comparisons[label] = paired_bootstrap_difference(
                    cells, trained_system, trained_metric, base_system, "pool_valid", SEEDS
                )
    if candidate_present:
        for metric in ("first_raw", "first3_raw", "top3_final", "pool_valid"):
            comparisons[f"candidate_{metric}_minus_tail_{metric}"] = paired_bootstrap_difference(
                cells, "candidate", metric, "tail", metric, SEEDS
            )
    return comparisons


def analyze_replication(
    runs: dict[tuple[str, int, str], dict[str, Any]], answers: dict[str, str], candidate_present: bool
) -> dict[str, Any]:
    systems = analysis_systems(candidate_present)
    missing = [(system, seed) for system in systems for seed in SEEDS if (system, seed, MAIN_PANEL) not in runs]
    if missing:
        raise ValueError(f"missing fresh-main scored runs for {missing}")
    subset_labels = {
        "all_rows": "all rows, including natural generic replies that overlap training text",
        "strict_unseen_wording": "rows relabeled wording=new with near_duplicate=false",
    }
    subset_systems = {subset: {} for subset in subset_labels}
    cells = {}
    strict_cells = {}
    artifacts = []
    for system in systems:
        seed_subsets = {subset: {} for subset in subset_labels}
        for seed in SEEDS:
            run = runs[(system, seed, MAIN_PANEL)]
            result = replication_metrics(run["items"], answers)
            rows = result["rows"]
            cells[(system, seed)] = rows
            strict_cells[(system, seed)] = [row for row in rows if row["strict"]]
            for subset in subset_labels:
                seed_subsets[subset][str(seed)] = result["subsets"][subset]
            artifacts.append(
                {
                    "system": system,
                    "seed": seed,
                    "path": str(run["path"]),
                    "sha256": run["sha256"],
                    "model": run["model"],
                    "adapter": run["adapter"],
                    "decode": run["decode"],
                    "prompt_variant": run["prompt_variant"],
                }
            )
        for subset in subset_labels:
            report = {
                "label": subset_labels[subset],
                "items_by_seed": {str(seed): seed_subsets[subset][str(seed)]["items"] for seed in SEEDS},
                "metrics": replication_subset_metrics(seed_subsets[subset]),
            }
            if subset == "strict_unseen_wording":
                report["excluded_items_by_seed"] = {
                    str(seed): seed_subsets[subset][str(seed)]["excluded_items"] for seed in SEEDS
                }
            subset_systems[subset][system] = report
            if subset == "all_rows":
                subset_systems[subset][system].update(report["metrics"])
    comparison_subsets = {
        "all_rows": {
            "label": subset_labels["all_rows"],
            "comparisons": replication_comparison_results(cells, candidate_present),
        },
        "strict_unseen_wording": {
            "label": subset_labels["strict_unseen_wording"],
            "comparisons": replication_comparison_results(strict_cells, candidate_present),
        },
    }
    subsets = {
        subset: {
            "label": subset_labels[subset],
            "systems": subset_systems[subset],
            "comparisons": comparison_subsets[subset]["comparisons"],
        }
        for subset in subset_labels
    }
    return {
        "candidate_present": candidate_present,
        "systems": subsets["all_rows"]["systems"],
        "comparisons": subsets["all_rows"]["comparisons"],
        "comparison_subsets": comparison_subsets,
        "subsets": subsets,
        "artifacts": artifacts,
    }


def authorship_rate_summary(seed_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    output = {}
    for key in AUTHORSHIP_RATE_KEYS:
        output[key] = {
            "rate": mean_rate([seed_results[seed][key]["rate"] for seed in seed_results]),
            "by_seed": {seed: seed_results[seed][key] for seed in seed_results},
        }
    output["letter_violations"] = {
        "invalid_draws": sum(int(seed_results[seed]["letter_violations"]["invalid_draws"]) for seed in seed_results),
        "draws": sum(int(seed_results[seed]["letter_violations"]["draws"]) for seed in seed_results),
    }
    output["letter_violations"]["rate"] = (
        output["letter_violations"]["invalid_draws"] / output["letter_violations"]["draws"]
        if output["letter_violations"]["draws"]
        else 0.0
    )
    return output


def authorship_bootstrap_metric_rows(result: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    rows = result["rows"]
    return {
        "own_context_recovery_top1": [row for row in rows if row["condition"] == "own"],
        "swapped_prefers_counterpart": [row for row in rows if row["condition"] == "swapped"],
        "context_change_flips_correctly": [row for row in rows if row["condition"] == "swapped"],
        "override_restores_target_top3": [row for row in rows if row["condition"] == "override"],
    }


def analyze_authorship(
    runs: dict[tuple[str, int, str], dict[str, Any]],
    answers: dict[str, str],
    scoring_specs: dict[str, dict[str, Any]],
    candidate_present: bool,
) -> dict[str, Any]:
    systems = analysis_systems(candidate_present)
    missing = [(system, seed) for system in systems for seed in SEEDS if (system, seed, AUTHORSHIP_PANEL) not in runs]
    if missing:
        raise ValueError(f"missing fresh-authorship scored runs for {missing}")
    per_system = {}
    artifacts = []
    bootstrap_cells: dict[str, dict[tuple[str, int], list[dict[str, Any]]]] = {
        key: {} for key in authorship_bootstrap_metric_rows({"rows": []})
    }
    for system in systems:
        seed_results = {}
        metric_cells = {key: {} for key in bootstrap_cells}
        for seed in SEEDS:
            run = runs[(system, seed, AUTHORSHIP_PANEL)]
            result = authorship_generation_metrics(run["items"], answers, scoring_specs)
            seed_results[str(seed)] = result
            for metric, rows in authorship_bootstrap_metric_rows(result).items():
                ordered = []
                for row in rows:
                    copied = dict(row)
                    copied["id"] = f"{row['pair']}-{row['side']}"
                    copied["group"] = row["pair"]
                    metric_name = {
                        "own_context_recovery_top1": "top1_final",
                        "swapped_prefers_counterpart": "swapped_prefers_counterpart",
                        "context_change_flips_correctly": "flip_correct",
                        "override_restores_target_top3": "override_restored_top3",
                    }[metric]
                    copied[metric] = copied[metric_name]
                    ordered.append(copied)
                metric_cells[metric][(system, seed)] = ordered
            artifacts.append(
                {
                    "system": system,
                    "seed": seed,
                    "path": str(run["path"]),
                    "sha256": run["sha256"],
                    "model": run["model"],
                    "adapter": run["adapter"],
                    "decode": run["decode"],
                    "prompt_variant": run["prompt_variant"],
                }
            )
        per_system[system] = authorship_rate_summary(seed_results)
        for metric in bootstrap_cells:
            bootstrap_cells[metric].update(metric_cells[metric])
    comparisons = {}
    for metric in bootstrap_cells:
        metric_key = metric
        trained_systems = ("tail", "candidate") if candidate_present else ("tail",)
        for trained_system in trained_systems:
            for base_system in ("four-shot-base", "constrained-base"):
                comparisons[f"{trained_system}_{metric}_minus_{base_system}"] = paired_bootstrap_difference(
                    bootstrap_cells[metric], trained_system, metric_key, base_system, metric_key, SEEDS
                )
        if candidate_present:
            comparisons[f"candidate_{metric}_minus_tail_{metric}"] = paired_bootstrap_difference(
                bootstrap_cells[metric], "candidate", metric_key, "tail", metric_key, SEEDS
            )
    return {
        "candidate_present": candidate_present,
        "systems": per_system,
        "comparisons": comparisons,
        "artifacts": artifacts,
    }


def discover_teacher_scores(root: Path, candidate_pins: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    seen = {}
    for path in discover_artifact_paths(root, "teacher-forced-scores.jsonl"):
        summary_path = path.with_name("teacher-forced-summary.json")
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        rows = list(iter_jsonl(path))
        model = str(summary.get("model", ""))
        adapter = summary_adapter_identity(summary, f"{summary_path} adapter identity")
        prompt_variant = str(summary.get("prompt_variant", ""))
        seed = int(summary.get("seed", 0))
        system = classify_system(model, prompt_variant, "filter", adapter, candidate_pins)
        key = (system, seed, prompt_variant)
        if key in seen:
            raise ValueError(f"duplicate teacher-forced role for {key}: {path} and {seen[key]}")
        seen[key] = path
        output.append(
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "system": system,
                "model": summary.get("model", ""),
                "adapter": adapter,
                "prompt_variant": prompt_variant,
                "seed": seed,
                "rows": rows,
                "metrics": teacher_forced_metrics(rows),
            }
        )
    return output


def discover_memory_summaries(root: Path) -> list[dict[str, Any]]:
    output = []
    for path in sorted(root.rglob("memory-privacy-summary.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        document["path"] = str(path)
        document["sha256"] = sha256_file(path)
        document["system"] = str(document.get("system") or path.parent.name)
        output.append(document)
    return output


def auxiliary_completeness(document: dict[str, Any]) -> dict[str, Any]:
    teacher_systems = {str(row.get("system")) for row in document["authorship_teacher_forced"]}
    expected = {"tail", "four-shot-base"}
    if document.get("candidate_present"):
        expected.add("candidate")
    return {
        "expected_teacher_forced_systems": sorted(expected),
        "missing_teacher_forced_systems": sorted(expected - teacher_systems),
        "complete": not (expected - teacher_systems),
    }


def check_manifest_hashes(
    runs: dict[tuple[str, int, str], dict[str, Any]], manifest: dict[str, Any]
) -> list[str]:
    problems = []
    for key, run in sorted(runs.items()):
        expected = eval_panel_hashes(manifest, run["panel"])
        for field in ("input_sha256", "answers_sha256"):
            if run.get(field) != expected[field]:
                problems.append(f"{key}: {field} does not match the eval manifest")
    return problems


def analyze(root: Path, fresh_eval_dir: Path, output_path: Path) -> dict[str, Any]:
    candidate_pins = discover_candidate_adapter_pins(root)
    runs = discover_scored_runs(root, candidate_pins)
    candidate_present = bool(candidate_pins) or any(system == "candidate" for system, _seed, _panel in runs)
    manifest = json.loads((fresh_eval_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_problems = check_manifest_hashes(runs, manifest)
    main_answers = load_answer_map(fresh_eval_dir / "main" / "hidden-answers.jsonl")
    authorship_answers = load_answer_map(fresh_eval_dir / "authorship" / "hidden-answers.jsonl")
    scoring_specs = {
        str(row["id"]): row for row in read_jsonl(fresh_eval_dir / "authorship" / "scoring-input.jsonl")
    }
    replication = analyze_replication(runs, main_answers, candidate_present)
    authorship_generation = analyze_authorship(runs, authorship_answers, scoring_specs, candidate_present)
    document = {
        "schema": 1,
        "kind": "sealed-fresh-prospective-analysis",
        "artifact_root": {"path": str(root), "note": "local copy of immutable post-seal run artifacts"},
        "fresh_eval_dir": str(fresh_eval_dir),
        "candidate_present": candidate_present,
        "manifest_hash_problems": manifest_problems,
        "manifest_hashes_match": not manifest_problems,
        "replication": replication,
        "authorship_generation": authorship_generation,
        "authorship_teacher_forced": discover_teacher_scores(root, candidate_pins),
        "memory_privacy": discover_memory_summaries(root),
    }
    document["auxiliary_completeness"] = auxiliary_completeness(document)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, document)
    if manifest_problems:
        raise ValueError("run input or answer hashes do not match the eval manifest")
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--fresh-eval-dir", type=Path, default=Path("submission/fresh/eval"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    document = analyze(args.run_root, args.fresh_eval_dir, args.output)
    replication = document["replication"]
    all_rows = replication["subsets"]["all_rows"]["systems"]
    strict_rows = replication["subsets"]["strict_unseen_wording"]["systems"]
    print(
        "fresh replication first_raw all-rows: "
        + ", ".join(f"{system}={100.0 * data['metrics']['first_raw']['rate']:.2f}%" for system, data in all_rows.items())
    )
    print(
        "fresh replication first_raw strict-unseen-wording: "
        + ", ".join(
            f"{system}={100.0 * data['metrics']['first_raw']['rate']:.2f}%" for system, data in strict_rows.items()
        )
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
