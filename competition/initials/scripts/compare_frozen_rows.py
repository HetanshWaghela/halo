"""Validate frozen evaluation rows and write the tail-against-base comparison table."""

import argparse
import json
from functools import cache
from pathlib import Path
from typing import Any

from competition.initials.evaluation.decoding import visible_ranked_candidates
from competition.initials.evaluation.jsonl import read_jsonl, write_json
from competition.initials.evaluation.run import BASE_MODEL_NAME, load_rows
from competition.initials.evaluation.scoring import score_item

INITIALS_ROOT = Path(__file__).resolve().parents[1]
FROZEN_DIR = INITIALS_ROOT / "evaluation" / "frozen"
FROZEN_MANIFEST = FROZEN_DIR / "frozen-panels.manifest.json"
PANEL_ORDER = ("tm1-cai", "turk", "turk-corrected", "dev", "tm3", "tm1")
REPEAT_SEEDS = (42, 17, 73)
PROMPT_VARIANTS = ("plain", "instructed")
TAIL_MODEL = "friday-instruction-tail-checkpoint-1024"
TM1_ROW_LIMIT = 1000


@cache
def frozen_panel_contract() -> dict[str, dict[str, Any]]:
    manifest = json.loads(FROZEN_MANIFEST.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError(f"{FROZEN_MANIFEST} has no files object")
    contract = {}
    for panel in PANEL_ORDER:
        filename = f"{panel}.jsonl"
        info = files.get(filename)
        if not isinstance(info, dict):
            raise ValueError(f"{FROZEN_MANIFEST} has no entry for {filename}")
        eval_rows = TM1_ROW_LIMIT if panel == "tm1" else int(info["rows"])
        input_rows = load_rows(FROZEN_DIR / filename)[:eval_rows]
        wording_counts = {"new": 0, "repeated": 0}
        strict_rows = 0
        for row in input_rows:
            wording = str(row.get("wording", "unknown"))
            if wording in wording_counts:
                wording_counts[wording] += 1
            if wording == "new" and not bool(row.get("near_duplicate")):
                strict_rows += 1
        contract[panel] = {
            "path": FROZEN_DIR / filename,
            "input_rows": int(info["rows"]),
            "eval_rows": eval_rows,
            "sha256": str(info["sha256"]),
            "max_items": TM1_ROW_LIMIT if panel == "tm1" else None,
            "strict_rows": strict_rows,
            "wording_counts": wording_counts,
        }
    return contract


def discover_panel_summaries(root: Path) -> list[tuple[Path, dict[str, Any]]]:
    if not root.is_dir():
        raise FileNotFoundError(f"summary root does not exist: {root}")
    found = []
    for path in sorted(root.rglob("*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (
            isinstance(value, dict)
            and isinstance(value.get("scores"), dict)
            and value.get("split")
            and "sampler" in value
        ):
            found.append((path, value))
    if not found:
        raise ValueError(f"no evaluation panel summaries found under {root}")
    return found


def require_metric_shape(section: dict[str, Any], context: str) -> None:
    metric = section.get("exact_words@3")
    items = section.get("items")
    if not isinstance(metric, dict) or not isinstance(items, int):
        raise ValueError(f"{context}: missing exact_words@3 or item count")
    hits = metric.get("hits")
    rate = metric.get("rate")
    if not isinstance(hits, int) or hits < 0 or hits > items:
        raise ValueError(f"{context}: invalid exact_words@3 hits {hits!r} for {items} items")
    if not isinstance(rate, int | float):
        raise ValueError(f"{context}: invalid exact_words@3 rate {rate!r}")
    expected = hits / items if items else 0.0
    if abs(float(rate) - expected) > 1e-12:
        raise ValueError(f"{context}: exact_words@3 rate {rate} does not equal hits/items {expected}")


def validate_panel_summary(
    path: Path,
    summary: dict[str, Any],
    contract: dict[str, dict[str, Any]],
    expected_model: str,
    expected_variant: str,
) -> dict[str, Any]:
    panel = str(summary.get("split"))
    if panel not in contract:
        raise ValueError(f"{path}: {panel!r} is not one of the six committed frozen panels")
    expected = contract[panel]
    context = f"{path} ({panel})"
    input_info = summary.get("input", {})
    if input_info.get("sha256") != expected["sha256"]:
        raise ValueError(f"{context}: input hash {input_info.get('sha256')} does not match the committed frozen hash")
    if int(input_info.get("rows", -1)) != expected["eval_rows"]:
        raise ValueError(f"{context}: evaluated rows {input_info.get('rows')} != {expected['eval_rows']}")
    selection = summary.get("selection", {})
    if selection.get("wording") != "all":
        raise ValueError(f"{context}: wording selection is {selection.get('wording')!r}, not all")
    if selection.get("max_items") != expected["max_items"]:
        raise ValueError(f"{context}: max_items {selection.get('max_items')!r} != {expected['max_items']!r}")
    sampler = summary.get("sampler", {})
    seed = summary.get("seed")
    if not isinstance(seed, int) or seed not in REPEAT_SEEDS:
        raise ValueError(f"{context}: seed {seed!r} is not one of {REPEAT_SEEDS}")
    expected_sampler = {"draws": 128, "temperature": 1.0, "top_p": 1.0, "seed": seed}
    for key, wanted in expected_sampler.items():
        if sampler.get(key) != wanted:
            raise ValueError(f"{context}: sampler {key} is {sampler.get(key)!r}, not {wanted!r}")
    if sampler.get("min_p") not in (None, 0, 0.0):
        raise ValueError(f"{context}: min_p is {sampler.get('min_p')!r}, not zero")
    decode = summary.get("decode", {})
    if decode.get("mode") != "filter":
        raise ValueError(f"{context}: decode is {decode.get('mode')!r}, not filter")
    rank = summary.get("rank", {})
    if rank.get("mode") != "seqlogprob" or float(rank.get("mix_weight", -1.0)) != 1.0:
        raise ValueError(f"{context}: rank is {rank!r}, not seqlogprob with mix weight 1")
    if rank.get("score_base") is not False or rank.get("score_candidates") is not False:
        raise ValueError(f"{context}: second-pass scoring flags differ from the public command")
    prompt = summary.get("prompt", {})
    if prompt.get("variant") != expected_variant:
        raise ValueError(f"{context}: prompt variant is {prompt.get('variant')!r}, not {expected_variant!r}")
    if summary.get("model") != expected_model:
        raise ValueError(f"{context}: model is {summary.get('model')!r}, not {expected_model!r}")
    data = summary.get("data", {})
    if data.get("version") != "v3":
        raise ValueError(f"{context}: data version is {data.get('version')!r}, not v3")
    scores = summary.get("scores", {})
    require_metric_shape(scores.get("all", {}), context + " all")
    strict = scores.get("strict")
    if not isinstance(strict, dict) or strict.get("items") != expected["strict_rows"]:
        raise ValueError(
            f"{context}: strict row count {strict.get('items') if isinstance(strict, dict) else strict!r} != {expected['strict_rows']}"
        )
    require_metric_shape(strict, context + " strict")
    by_wording = scores.get("by_wording", {})
    for wording, count in expected["wording_counts"].items():
        section = by_wording.get(wording, {})
        if section.get("items", 0) != count:
            raise ValueError(f"{context}: {wording} row count {section.get('items')!r} != {count}")
        if count or section:
            require_metric_shape(section, f"{context} wording {wording}")
    for wording, section in by_wording.items():
        if isinstance(section, dict) and section.get("items"):
            require_metric_shape(section, f"{context} wording {wording}")
    return {
        "panel": panel,
        "seed": seed,
        "prompt_variant": expected_variant,
        "path": path,
        "summary": summary,
    }


def collect_rows(
    root: Path, model: str, variants: tuple[str, ...], label: str
) -> dict[tuple[str, int, str], dict[str, Any]]:
    contract = frozen_panel_contract()
    rows: dict[tuple[str, int, str], dict[str, Any]] = {}
    for path, summary in discover_panel_summaries(root):
        variant = str((summary.get("prompt") or {}).get("variant"))
        if variant not in variants:
            continue
        try:
            row = validate_panel_summary(path, summary, contract, model, variant)
        except ValueError as error:
            raise ValueError(f"{label}: {error}") from error
        key = (variant, int(row["seed"]), str(row["panel"]))
        if key in rows:
            raise ValueError(f"{label}: duplicate summary for {key}: {path} and {rows[key]['path']}")
        rows[key] = row
    missing = [
        (variant, seed, panel)
        for variant in variants
        for seed in REPEAT_SEEDS
        for panel in PANEL_ORDER
        if (variant, seed, panel) not in rows
    ]
    if missing:
        preview = ", ".join(f"{variant}/seed{seed}/{panel}" for variant, seed, panel in missing[:8])
        raise ValueError(f"{label}: missing {len(missing)} frozen panel rows, including {preview}")
    return rows


def metric_parts(summary: dict[str, Any]) -> tuple[int, int, float]:
    section = summary["scores"]["all"]
    metric = section["exact_words@3"]
    return int(metric["hits"]), int(section["items"]), float(metric["rate"])


def aggregate_rows(rows: dict[tuple[str, int, str], dict[str, Any]]) -> dict[str, dict[int, dict[str, Any]]]:
    variants = sorted({key[0] for key in rows})
    result: dict[str, dict[int, dict[str, Any]]] = {}
    for variant in variants:
        result[variant] = {}
        for seed in REPEAT_SEEDS:
            panels = {}
            total_hits = 0
            total_items = 0
            rates = []
            for panel in PANEL_ORDER:
                row = rows[(variant, seed, panel)]
                hits, items, rate = metric_parts(row["summary"])
                panels[panel] = {"hits": hits, "items": items, "rate": rate}
                total_hits += hits
                total_items += items
                rates.append(rate)
            result[variant][seed] = {
                "panels": panels,
                "totals": {
                    "hits": total_hits,
                    "items": total_items,
                    "micro_rate": total_hits / total_items,
                    "equal_weight_rate": sum(rates) / len(rates),
                },
            }
    return result


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def seed_mean(aggregate: dict[str, dict[int, dict[str, Any]]], variant: str, panel: str | None = None) -> float:
    if panel is None:
        return mean([aggregate[variant][seed]["totals"]["equal_weight_rate"] for seed in REPEAT_SEEDS])
    return mean([aggregate[variant][seed]["panels"][panel]["rate"] for seed in REPEAT_SEEDS])


def seed_micro_mean(aggregate: dict[str, dict[int, dict[str, Any]]], variant: str) -> float:
    return mean([aggregate[variant][seed]["totals"]["micro_rate"] for seed in REPEAT_SEEDS])


def percent(rate: float) -> str:
    return f"{100.0 * rate:.2f}%"


def points(value: float) -> str:
    return f"{100.0 * value:+.2f}"


def comparison_tables(
    tail: dict[str, dict[int, dict[str, Any]]], base: dict[str, dict[int, dict[str, Any]]]
) -> tuple[str, dict[str, Any]]:
    lines = [
        "| panel | plain base | tail | tail minus plain | few-shot base | tail minus few-shot |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    panel_rows = []
    for panel in PANEL_ORDER:
        plain = seed_mean(base, "plain", panel)
        instructed = seed_mean(base, "instructed", panel)
        tail_rate = seed_mean(tail, "plain", panel)
        lines.append(
            f"| {panel} | {percent(plain)} | {percent(tail_rate)} | {points(tail_rate - plain)} pp | "
            f"{percent(instructed)} | {points(tail_rate - instructed)} pp |"
        )
        panel_rows.append(
            {
                "panel": panel,
                "plain_base_rate": plain,
                "tail_rate": tail_rate,
                "tail_minus_plain_points": 100.0 * (tail_rate - plain),
                "instructed_base_rate": instructed,
                "tail_minus_instructed_points": 100.0 * (tail_rate - instructed),
            }
        )
    micro_plain = seed_micro_mean(base, "plain")
    micro_instructed = seed_micro_mean(base, "instructed")
    micro_tail = seed_micro_mean(tail, "plain")
    equal_plain = seed_mean(base, "plain")
    equal_instructed = seed_mean(base, "instructed")
    equal_tail = seed_mean(tail, "plain")
    for label, values in (
        ("ALL-MICRO", (micro_plain, micro_tail, micro_instructed)),
        ("ALL-EQUAL-WEIGHT", (equal_plain, equal_tail, equal_instructed)),
    ):
        plain_value, tail_value, instructed_value = values
        lines.append(
            f"| **{label}** | **{percent(plain_value)}** | **{percent(tail_value)}** | "
            f"**{points(tail_value - plain_value)} pp** | **{percent(instructed_value)}** | "
            f"**{points(tail_value - instructed_value)} pp** |"
        )
    lines.extend(
        [
            "",
            "| seed | plain base equal-weight | tail equal-weight | tail minus plain | few-shot equal-weight | tail minus few-shot |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    seed_rows = []
    for seed in REPEAT_SEEDS:
        plain_seed = base["plain"][seed]["totals"]["equal_weight_rate"]
        instructed_seed = base["instructed"][seed]["totals"]["equal_weight_rate"]
        tail_seed = tail["plain"][seed]["totals"]["equal_weight_rate"]
        lines.append(
            f"| {seed} | {percent(plain_seed)} | {percent(tail_seed)} | {points(tail_seed - plain_seed)} pp | "
            f"{percent(instructed_seed)} | {points(tail_seed - instructed_seed)} pp |"
        )
        seed_rows.append(
            {
                "seed": seed,
                "plain_base_equal_weight_rate": plain_seed,
                "tail_equal_weight_rate": tail_seed,
                "tail_minus_plain_points": 100.0 * (tail_seed - plain_seed),
                "instructed_base_equal_weight_rate": instructed_seed,
                "tail_minus_instructed_points": 100.0 * (tail_seed - instructed_seed),
            }
        )
    data = {
        "panel_rows": panel_rows,
        "seed_rows": seed_rows,
        "means": {
            "all_micro": {
                "plain_base_rate": micro_plain,
                "tail_rate": micro_tail,
                "tail_minus_plain_points": 100.0 * (micro_tail - micro_plain),
                "instructed_base_rate": micro_instructed,
                "tail_minus_instructed_points": 100.0 * (micro_tail - micro_instructed),
            },
            "all_equal_weight": {
                "plain_base_rate": equal_plain,
                "tail_rate": equal_tail,
                "tail_minus_plain_points": 100.0 * (equal_tail - equal_plain),
                "instructed_base_rate": equal_instructed,
                "tail_minus_instructed_points": 100.0 * (equal_tail - equal_instructed),
            },
        },
    }
    return "\n".join(lines) + "\n", data


def scored_items_path(summary_path: Path) -> Path | None:
    candidate = summary_path.parent / "scored-items.jsonl"
    return candidate if candidate.is_file() else None


def recompute_visible_scores(rows: dict[tuple[str, int, str], dict[str, Any]]) -> dict[str, Any]:
    contract = frozen_panel_contract()
    targets: dict[str, dict[str, str]] = {}
    checked_panels = 0
    checked_rows = 0
    mismatches = []
    missing_panels = 0
    for key, row in sorted(rows.items()):
        path = scored_items_path(row["path"])
        if path is None:
            missing_panels += 1
            continue
        panel = key[2]
        if panel not in targets:
            targets[panel] = {item["id"]: item["target"] for item in load_rows(contract[panel]["path"])}
        checked_panels += 1
        for line_number, item in enumerate(read_jsonl(path), 1):
            ranked = visible_ranked_candidates(
                list(item.get("ranked") or []),
                str(item.get("letters", "")),
                str((item.get("decode") or {}).get("mode", "filter")),
            )
            expected = item.get("scores")
            actual = score_item(targets[panel][str(item["id"])], ranked)
            checked_rows += 1
            if actual != expected:
                mismatches.append({"path": str(path), "line": line_number, "id": item.get("id")})
                if len(mismatches) >= 10:
                    break
        if len(mismatches) >= 10:
            break
    if mismatches:
        first = mismatches[0]
        raise ValueError(
            "row-level visible score recheck found "
            f"at least {len(mismatches)} mismatches; first {first['path']}:{first['line']} id {first['id']}"
        )
    return {
        "panels_with_scored_items": checked_panels,
        "panels_without_scored_items": missing_panels,
        "rows_recomputed": checked_rows,
        "mismatches": mismatches,
        "scorer": "score_item after visible_ranked_candidates",
    }


def visible_recheck_markdown(label: str, recheck: dict[str, Any]) -> str:
    return (
        f"{label} recomputed {recheck['rows_recomputed']} rows in {recheck['panels_with_scored_items']} panels; "
        f"{recheck['panels_without_scored_items']} panels had no scored-items.jsonl."
    )


def build_comparison(tail_root: Path, base_root: Path) -> dict[str, Any]:
    tail_rows = collect_rows(tail_root, TAIL_MODEL, ("plain",), "tail")
    base_rows = collect_rows(base_root, BASE_MODEL_NAME, PROMPT_VARIANTS, "base")
    tail_aggregate = aggregate_rows(tail_rows)
    base_aggregate = aggregate_rows(base_rows)
    markdown, table_data = comparison_tables(tail_aggregate, base_aggregate)
    tail_recheck = recompute_visible_scores(tail_rows)
    base_recheck = recompute_visible_scores(base_rows)
    markdown += (
        "\nRow-level visible-score recheck: "
        + visible_recheck_markdown("tail", tail_recheck)
        + " "
        + visible_recheck_markdown("base", base_recheck)
        + "\n"
    )
    return {
        "schema": 1,
        "kind": "frozen-tail-against-base-comparison",
        "metric": "exact_words@3",
        "panel_order": list(PANEL_ORDER),
        "seeds": list(REPEAT_SEEDS),
        "tail": {"root": str(tail_root), "model": TAIL_MODEL, "aggregate": tail_aggregate},
        "base": {"root": str(base_root), "model": BASE_MODEL_NAME, "aggregate": base_aggregate},
        "validation": {
            "frozen_contract": {
                panel: {
                    "sha256": info["sha256"],
                    "input_rows": info["input_rows"],
                    "eval_rows": info["eval_rows"],
                    "max_items": info["max_items"],
                }
                for panel, info in frozen_panel_contract().items()
            },
            "tail_visible_score_recheck": tail_recheck,
            "base_visible_score_recheck": base_recheck,
        },
        "tables": table_data,
        "markdown": markdown,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tail-root", type=Path, required=True)
    parser.add_argument("--base-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    document = build_comparison(args.tail_root, args.base_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "frozen-comparison.json", document)
    (args.output_dir / "frozen-comparison.md").write_text(document["markdown"], encoding="utf-8")
    print(args.output_dir / "frozen-comparison.md")
    print(document["markdown"], end="")


if __name__ == "__main__":
    main()
