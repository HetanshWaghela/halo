"""Static Friday grid checks: parse, resolve paths, verify panel pins and estimate row searches."""

import argparse
import json
from pathlib import Path, PurePosixPath
from typing import Any

from competition.initials.evaluation.jsonl import sha256_file, write_json
from competition.initials.scripts import modal_serve

REPO_ROOT = Path(__file__).resolve().parents[3]
VALIDATION_MANIFEST = REPO_ROOT / "competition/initials/evaluation/validation/validation-panels.manifest.json"
VALIDATION_PANELS = ("gate300", "gate300u", "gate600u", "gate300-aac", "val-long-u", "val-everyday-u", "val-short-u")
TYPING_VALIDATION_PANELS = ("dev", "val-long-u", "val-everyday-u", "val-short-u")
STATIC_PANEL_ROWS = {
    "dev": 500,
    "turk": 253,
    "name-rows": 1_710,
}
GRID_KINDS = ("scale", "beam-smoke", "beam-merged", "beam-lean", "tail-screen", "tail-confirm", "scale-confirm")
MEMORY_CONTROL_STORE = "/workspace/competition/initials/evaluation/memory-control-store.json"


def validation_panel_info() -> dict[str, dict[str, Any]]:
    manifest = json.loads(VALIDATION_MANIFEST.read_text(encoding="utf-8"))
    result = {}
    for panel in VALIDATION_PANELS:
        filename = f"{panel}.jsonl"
        info = dict(manifest["files"][filename])
        path = VALIDATION_MANIFEST.parent / str(info["path"])
        if not path.is_file():
            raise ValueError(f"validation panel is missing: {path}")
        actual = sha256_file(path)
        if actual != info["sha256"]:
            raise ValueError(f"validation panel hash mismatch for {panel}: expected {info['sha256']}, got {actual}")
        result[panel] = {**info, "path": path}
    gate600 = (VALIDATION_MANIFEST.parent / "gate600u.jsonl").read_bytes()
    gate300u = (VALIDATION_MANIFEST.parent / "gate300u.jsonl").read_bytes()
    if not gate600.startswith(gate300u):
        raise ValueError("the first 300 lines of gate600u are not byte-identical to gate300u")
    return result


def volume_relative(value: str) -> str:
    text = value.strip()
    if text.startswith("/mnt/halo/"):
        text = text[len("/mnt/halo/") :]
    path = PurePosixPath(text)
    if path.is_absolute() or not text or ".." in path.parts:
        raise ValueError(f"unsafe Modal volume path in grid: {value!r}")
    if path.parts[0] not in {"checkpoints", "adapters"}:
        raise ValueError(f"grid model paths must stay under checkpoints/ or adapters/ in the volume: {value!r}")
    return str(path)


def check_model_path(value: str) -> dict[str, str]:
    if value == "base":
        return {"model": value, "scope": "base-model"}
    return {"model": value, "scope": "modal-volume", "volume_path": volume_relative(value)}


def check_workspace_path(value: str, field: str) -> dict[str, str] | None:
    if not value:
        return None
    if not value.startswith("/workspace/"):
        raise ValueError(f"{field} must be a /workspace repository path in a Friday grid: {value!r}")
    relative = value[len("/workspace/") :]
    path = REPO_ROOT / relative
    if not path.is_file():
        raise ValueError(f"{field} does not resolve inside the repository: {value}")
    return {"path": value, "repo_path": relative, "sha256": sha256_file(path)}


def panel_rows(panel: str, validation_info: dict[str, dict[str, Any]]) -> int:
    if panel in validation_info:
        return int(validation_info[panel]["rows"])
    if panel in STATIC_PANEL_ROWS:
        return STATIC_PANEL_ROWS[panel]
    raise ValueError(f"no static row count is pinned for panel {panel!r}")


def entry_search_counts(entry: dict[str, Any], validation_info: dict[str, dict[str, Any]]) -> dict[str, Any]:
    options = modal_serve.EvaluationOptions(**entry["options"])
    row_counts = {}
    rows = 0
    for panel in entry["panels"]:
        count = panel_rows(panel, validation_info)
        if options.row_limit is not None:
            count = min(count, options.row_limit)
        row_counts[panel] = count
        rows += count
    searches = rows * (1 + int(options.repair_words))
    if options.correction_sim == "monotone":
        searches += rows * int(options.correction_max_steps)
    if options.repair_sim == "strategy1":
        searches += rows * 2 * int(options.repair_max_steps)
    if options.slip == "on":
        searches += rows
    return {
        "position": entry["position"],
        "tag": entry["output_tag"],
        "rows": rows,
        "panel_rows": row_counts,
        "search_upper_bound": searches,
        "base_prior": float(options.base_prior),
    }


def beam_group(entry: dict[str, Any]) -> str:
    options = modal_serve.EvaluationOptions(**entry["options"])
    panels = list(entry["panels"])
    if panels == ["gate600u", "gate300"]:
        return "exact-gate-artifacts"
    if panels == list(TYPING_VALIDATION_PANELS) and float(options.base_prior) == 0.0:
        return "exact-validation"
    if panels == list(TYPING_VALIDATION_PANELS) and float(options.base_prior) > 0.0:
        return "base-prior-sweep"
    if options.correction_sim != "none" and panels == ["name-rows"]:
        return "correction-name-rows"
    if options.correction_sim != "none":
        return "correction-controls"
    if options.memory_mode != "none":
        return "private-memory"
    if options.slip == "on":
        return "slip-tier"
    return "other"


def expand_checked_grid(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    entries = modal_serve.load_grid(path)
    expanded = modal_serve.expand_grid_entries(entries)
    model_paths = []
    for entry in expanded:
        model_paths.append({**check_model_path(str(entry["model"])), "position": str(entry["position"])})
        memory_store = check_workspace_path(str(entry["options"].get("memory_store") or ""), "memory-store")
        if memory_store is not None:
            entry["memory_store_check"] = memory_store
    return expanded, model_paths


def check_scale_grid(expanded: list[dict[str, Any]]) -> None:
    if len(expanded) != 11:
        raise ValueError(f"scale grid must expand to 11 entries, got {len(expanded)}")
    typing = [entry for entry in expanded if entry["panels"] == ["dev"]]
    instruction = [entry for entry in expanded if entry["general"] and entry["general_input"] == "instruction"]
    pools = [entry for entry in expanded if entry["options"]["draws"] == 128]
    if len(typing) != 5 or len(instruction) != 5 or len(pools) != 1:
        raise ValueError("scale grid must hold five dev screens, five instruction screens and one pool entry")
    if any(entry["options"]["draws"] != 32 for entry in typing):
        raise ValueError("scale dev screens must use 32 draws")
    if any(entry["repeats"] != 1 for entry in typing + instruction):
        raise ValueError("scale screens must use one seed")
    if pools[0]["panels"] != ["gate600u", "gate300-aac"]:
        raise ValueError("the pool entry must write gate600u and gate300-aac artifacts")
    if any(entry["options"]["decode"] == "beam" for entry in expanded):
        raise ValueError("the warm vLLM scale grid must not contain beam entries")


def check_beam_smoke_grid(expanded: list[dict[str, Any]]) -> None:
    modal_serve.validate_beam_smoke_entry(expanded)


def check_beam_merged_grid(expanded: list[dict[str, Any]]) -> None:
    if len(expanded) != 11:
        raise ValueError(f"merged beam grid must expand to 11 entries, got {len(expanded)}")
    expected = [
        "exact-validation",
        "exact-validation",
        "exact-gate-artifacts",
        "base-prior-sweep",
        "base-prior-sweep",
        "correction-controls",
        "correction-name-rows",
        "private-memory",
        "private-memory",
        "private-memory",
        "private-memory",
    ]
    actual = [beam_group(entry) for entry in expanded]
    if actual != expected:
        raise ValueError(f"merged beam grid groups are out of order: {actual}")
    widths = [entry["options"]["beam_width"] for entry in expanded[:2]]
    if widths != [32, 16]:
        raise ValueError("the validation exact-search entries must compare beam 32 then beam 16")
    gate = expanded[2]
    if gate["options"]["beam_width"] != 32 or gate["options"]["row_limit"] is not None:
        raise ValueError("the teacher artifact entry must be full-row beam 32")
    if any(entry["options"]["slip"] != "off" for entry in expanded):
        raise ValueError("the slip tier is Saturday work and must not be in Friday's merged grid")
    bonus = [entry for entry in expanded if entry["options"]["memory_mode"] == "bonus"]
    if len(bonus) != 2 or any(float(entry["options"]["memory_bonus"]) != 2.0 for entry in bonus):
        raise ValueError("both private-memory bonus entries must use bonus 2.0")


def beam_lean_group(entry: dict[str, Any]) -> str:
    options = modal_serve.EvaluationOptions(**entry["options"])
    panels = list(entry["panels"])
    if panels == list(TYPING_VALIDATION_PANELS):
        return "exact-validation"
    if options.correction_sim == "monotone":
        return "correction-controls"
    if panels == ["name-rows"] and options.memory_mode == "none":
        return "memory-name-baseline"
    if panels == ["name-rows"]:
        return "private-memory-name-rows"
    if options.memory_mode != "none":
        return "memory-intrusion-control"
    return "other"


def check_beam_lean_grid(expanded: list[dict[str, Any]]) -> None:
    if len(expanded) != 7:
        raise ValueError(f"lean beam grid must expand to 7 entries, got {len(expanded)}")
    expected_groups = [
        "exact-validation",
        "correction-controls",
        "memory-name-baseline",
        "private-memory-name-rows",
        "private-memory-name-rows",
        "memory-intrusion-control",
        "memory-intrusion-control",
    ]
    actual_groups = [beam_lean_group(entry) for entry in expanded]
    if actual_groups != expected_groups:
        raise ValueError(f"lean beam grid groups are out of order: {actual_groups}")
    expected_shapes = [
        (list(TYPING_VALIDATION_PANELS), 100, "", "none", "none", 0.0, ""),
        (["turk", "dev"], 50, "", "none", "monotone", 0.0, ""),
        (["name-rows"], 100, "new", "none", "none", 0.0, ""),
        (["name-rows"], 100, "new", "prompt", "none", 0.0, ""),
        (["name-rows"], 100, "new", "bonus", "none", 2.0, ""),
        (["turk", "dev"], 25, "", "prompt", "none", 0.0, MEMORY_CONTROL_STORE),
        (["turk", "dev"], 25, "", "bonus", "none", 2.0, MEMORY_CONTROL_STORE),
    ]
    for entry, (panels, row_limit, wording, memory, correction, memory_bonus, store) in zip(
        expanded, expected_shapes, strict=True
    ):
        options = modal_serve.EvaluationOptions(**entry["options"])
        if entry["model"] != "checkpoints/a31c3df9b3e1/initials-v3/checkpoint-13252":
            raise ValueError("every lean beam entry must use the v3 checkpoint-13252 adapter")
        if entry["general"] or entry["repeats"] != 1 or entry["data_version"] != "v3":
            raise ValueError("lean beam entries must be one-repeat v3 typing entries with general=false")
        if options.decode != "beam" or options.rank != "seqlogprob" or options.beam_width != 32:
            raise ValueError("every lean beam entry must use beam 32 with seqlogprob ranking")
        if (
            entry["panels"] != panels
            or options.row_limit != row_limit
            or options.wording != wording
            or options.memory_mode != memory
            or options.correction_sim != correction
            or float(options.memory_bonus) != memory_bonus
            or str(options.memory_store) != store
        ):
            raise ValueError(f"lean beam entry {entry['position']} does not match its required panels and mode")
        if correction == "monotone" and options.correction_max_steps != 2:
            raise ValueError("the lean monotone correction entry must use at most 2 actions")
        if (
            options.repair_words
            or options.repair_sim != "none"
            or options.slip != "off"
            or float(options.base_prior) != 0.0
        ):
            raise ValueError("lean beam entries must not carry repair, slip or base-prior work")


def check_tail_screen_grid(expanded: list[dict[str, Any]]) -> None:
    if len(expanded) != 3:
        raise ValueError(f"tail screen grid must expand to 3 entries, got {len(expanded)}")
    for entry in expanded:
        options = entry["options"]
        if entry["panels"] != ["val-long-u", "val-everyday-u", "val-short-u"]:
            raise ValueError("every tail screen entry must cover the three validation panels in order")
        if not entry["general"] or entry.get("general_input") != "instruction":
            raise ValueError("every tail screen entry must include the instruction screen")
        if (
            options["decode"] != "filter"
            or options["rank"] != "seqlogprob"
            or options["draws"] != 32
            or float(options["temperature"]) != 1.0
            or float(options["top_p"]) != 1.0
            or entry["data_version"] != "v3"
        ):
            raise ValueError("tail screens must be v3 filter screens with 32 draws at temperature/top-p 1.0")
    models = [str(entry["model"]) for entry in expanded]
    if not models[0].endswith("checkpoints/a31c3df9b3e1/initials-v3/checkpoint-13252"):
        raise ValueError("tail screen entry 1 must be the v3-main reference")
    if not models[1].endswith("adapters/round10/friday-instruction-tail/checkpoint-512"):
        raise ValueError("tail screen entry 2 must be the published checkpoint-512 adapter")
    if not models[2].endswith("adapters/round10/friday-instruction-tail/checkpoint-1024"):
        raise ValueError("tail screen entry 3 must be the published checkpoint-1024 adapter")


def check_tail_confirm_grid(expanded: list[dict[str, Any]]) -> None:
    if len(expanded) != 6:
        raise ValueError(f"tail confirmation grid must expand to 6 entries, got {len(expanded)}")
    for entry in expanded:
        options = entry["options"]
        if entry["panels"] != []:
            raise ValueError("tail confirmation entries must not rerun typing panels")
        if not entry["general"] or entry.get("general_input") != "all":
            raise ValueError("tail confirmation entries must run the full general panel")
        if entry["repeats"] != 3:
            raise ValueError("tail confirmation entries must use three repeats")
        if (
            options["decode"] != "filter"
            or options["rank"] != "seqlogprob"
            or options["draws"] != 32
            or float(options["temperature"]) != 1.0
            or float(options["top_p"]) != 1.0
            or entry["data_version"] != "v3"
        ):
            raise ValueError("tail confirmations must use the round-11 v3 evaluation settings")
    seeds = sorted(entry["seed"] for entry in expanded)
    if seeds != [17, 17, 42, 42, 73, 73]:
        raise ValueError(f"tail confirmation must cover seeds 42, 17 and 73 for both models, got {seeds}")
    models = {str(entry["model"]) for entry in expanded}
    if len(models) != 2 or not any(
        model.endswith("checkpoints/a31c3df9b3e1/initials-v3/checkpoint-13252") for model in models
    ):
        raise ValueError("tail confirmation must pair one tail checkpoint with the v3-main reference")
    if not any("friday-instruction-tail/checkpoint-" in model for model in models):
        raise ValueError("tail confirmation must include a published instruction-tail checkpoint")


SCALE_CONFIRM_PANELS = ["val-long-u", "val-everyday-u", "val-short-u"]


def check_scale_confirm_grid(expanded: list[dict[str, Any]]) -> None:
    """Round-13 confirmation of inference-time adapter scaling on parent-unseen panels."""
    typing = [entry for entry in expanded if not entry["general"]]
    general = [entry for entry in expanded if entry["general"]]
    if any(entry["panels"] for entry in general):
        raise ValueError("scale-confirm general entries must not carry typing panels")
    for entry in typing:
        options = entry["options"]
        if entry["panels"][-3:] != SCALE_CONFIRM_PANELS:
            raise ValueError("every scale-confirm typing entry must end with the three parent-unseen panels in order")
        if (
            options["decode"] != "filter"
            or options["rank"] != "seqlogprob"
            or options["draws"] != 32
            or float(options["temperature"]) != 1.0
            or float(options["top_p"]) != 1.0
            or entry["data_version"] != "v3"
            or entry["repeats"] != 1
        ):
            raise ValueError("scale-confirm typing entries must be one-seed v3 filter screens with 32 draws")
    models = sorted({str(entry["model"]) for entry in typing})
    expected = {
        "checkpoints/a31c3df9b3e1/initials-v3/checkpoint-13252",
        "adapters/round10/initials-v3-checkpoint-13252-uniform080",
        "adapters/round10/initials-v3-checkpoint-13252-uniform085",
    }
    if {volume_relative(model) for model in models} != expected:
        raise ValueError("scale-confirm typing must cover the v3 reference and the 0.80 and 0.85 scaled adapters")
    general_models = {volume_relative(str(entry["model"])) for entry in general}
    if general_models != expected - {"checkpoints/a31c3df9b3e1/initials-v3/checkpoint-13252"}:
        raise ValueError("scale-confirm general checks must cover exactly the 0.80 and 0.85 scaled adapters")
    if any(entry["repeats"] != 3 for entry in general):
        raise ValueError("scale-confirm general checks must use three repeats")
    if any(entry["options"]["decode"] == "beam" for entry in expanded):
        raise ValueError("the scale-confirm grid must not contain beam entries")


def check_grid(path: Path, kind: str) -> dict[str, Any]:
    validation_info = validation_panel_info()
    expanded, model_paths = expand_checked_grid(path)
    if kind == "scale":
        check_scale_grid(expanded)
    elif kind == "beam-smoke":
        check_beam_smoke_grid(expanded)
    elif kind == "beam-merged":
        check_beam_merged_grid(expanded)
    elif kind == "beam-lean":
        check_beam_lean_grid(expanded)
    elif kind == "tail-screen":
        check_tail_screen_grid(expanded)
    elif kind == "tail-confirm":
        check_tail_confirm_grid(expanded)
    elif kind == "scale-confirm":
        check_scale_confirm_grid(expanded)
    else:
        raise ValueError(f"unknown grid kind {kind!r}")
    counts = [entry_search_counts(entry, validation_info) for entry in expanded]
    for count, entry in zip(counts, expanded, strict=True):
        if kind == "beam-merged":
            count["group"] = beam_group(entry)
        elif kind == "beam-lean":
            count["group"] = beam_lean_group(entry)
        else:
            count["group"] = "grid"
    capability = [
        count for count in counts if count["group"] not in {"exact-validation", "exact-gate-artifacts", "grid"}
    ]
    return {
        "schema": 1,
        "grid": str(path),
        "kind": kind,
        "valid": True,
        "entries": counts,
        "entry_count": len(expanded),
        "model_paths": model_paths,
        "validation_panels": {
            panel: {"rows": info["rows"], "sha256": info["sha256"]} for panel, info in sorted(validation_info.items())
        },
        "covered_rows": sum(count["rows"] for count in counts),
        "search_upper_bound": (
            sum(count["search_upper_bound"] for count in counts)
            if all(entry["options"]["decode"] == "beam" for entry in expanded)
            else None
        ),
        "capability_search_upper_bound": sum(count["search_upper_bound"] for count in capability),
        "notes": [
            "Modal volume paths are checked for shape and namespace here; their existence is checked by the launch commands and volume prechecks in the runbook.",
            "Base-prior entries rescore returned candidates, so their row-search count omits extra scoring work. The runbook adds the measured planning allowance before launch.",
        ],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--kind", choices=GRID_KINDS, required=True)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = check_grid(args.grid, args.kind)
    if args.json_out:
        write_json(args.json_out, result)
    print(
        f"valid grid={args.grid} kind={args.kind} entries={result['entry_count']} "
        f"covered_rows={result['covered_rows']} search_upper_bound={result['search_upper_bound']}"
    )
    if result["capability_search_upper_bound"]:
        print(f"capability_search_upper_bound={result['capability_search_upper_bound']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
