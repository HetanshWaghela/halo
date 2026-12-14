"""Build and audit the coverage-preserving stage-3 continuation dataset."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from competition.initials.evaluation.decoding import letters_match
from competition.initials.evaluation.jsonl import sha256_file, write_json
from competition.initials.evaluation.text_units import normalize_words

CONTROL_SHA256 = "3c452f1465c157af3e05cd3dfa924e33524f021b7565f9d7b1a7b6ba27666d61"
TAIL_SHA256 = "cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73"
PROPOSED_SHA256 = "75f94646094bb1f2154bf51b1950b1ac2a3448ed17709a76b3f39b2ac4af5436"
PROPOSED_CANONICAL_SHA256 = "1149f8d270677a5a8ec48afcdaa1e6287ef2bc354aa2ce38ca088a340a01f59c"
EXPECTED_ROWS = 16_384
EXPECTED_TYPING_ROWS = 14_336
EXPECTED_REPLAY_ROWS = 2_048
EXPECTED_REPLACEMENT_ROWS = 2_124
DEFAULT_QUOTAS = {"long_service": 1536, "short_service": 332, "aac": 256}
SERVICE_SOURCES = {"star", "taskmaster2", "multiwoz22", "abcd"}
REPLAY_MODULO = 16
REPLAY_TYPING_SLOTS = 14


@dataclass(frozen=True)
class LayoutContract:
    rows: int = EXPECTED_ROWS
    typing_rows: int = EXPECTED_TYPING_ROWS
    replay_rows: int = EXPECTED_REPLAY_ROWS
    modulo: int = REPLAY_MODULO
    typing_slots: int = REPLAY_TYPING_SLOTS


DEFAULT_LAYOUT = LayoutContract()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("rb") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number} is not valid JSONL: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(row)
    return rows


def write_rows(rows: Iterable[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
    temporary.replace(output)


def message_text(row: dict[str, Any]) -> str:
    messages = row.get("messages") or []
    return str(messages[-1].get("content", "")) if messages else ""


def prompt_text(row: dict[str, Any]) -> str:
    messages = row.get("messages") or []
    return str(messages[-2].get("content", "")) if len(messages) >= 2 else ""


def is_typing(row: dict[str, Any]) -> bool:
    return bool((row.get("meta") or {}).get("letters"))


def normalized_target(row: dict[str, Any]) -> str:
    return normalize_words(message_text(row))


def selection_stats(row: dict[str, Any]) -> tuple[str, str, bool, bool]:
    meta = row.get("meta") or {}
    target = message_text(row)
    letters = str(meta.get("letters") or "")
    return (
        str(meta.get("source") or ""),
        str(meta.get("noise") or ""),
        len(normalize_words(target).split()) >= 13,
        letters_match(target, letters),
    )


def replacement_label(row: dict[str, Any]) -> str | None:
    source, noise, is_long, compatible = selection_stats(row)
    if noise != "clean" or not compatible or len(normalize_words(message_text(row)).split()) < 5:
        return None
    if "Conversation so far:" not in prompt_text(row):
        return None
    if source in SERVICE_SOURCES:
        return "long_service" if is_long else "short_service"
    if source.startswith("aac-"):
        return "aac"
    return None


def deterministic_order(row: dict[str, Any], namespace: str) -> str:
    return hashlib.sha256(f"{namespace}|42|{row['id']}".encode()).hexdigest()


def select_replacements(
    tail_rows: list[dict[str, Any]], control_rows: list[dict[str, Any]], quotas: dict[str, int]
) -> list[dict[str, Any]]:
    supply: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in tail_rows:
        if not is_typing(row):
            continue
        label = replacement_label(row)
        if label is not None:
            supply[label].append(row)

    used_groups: set[str] = set()
    used_words = {normalized_target(row) for row in control_rows if is_typing(row) and selection_stats(row)[3]}
    selected = []
    for label, quota in quotas.items():
        if not isinstance(quota, int) or quota < 0:
            raise ValueError(f"replacement quota for {label} must be a non-negative integer, got {quota!r}")
        count = 0
        for row in sorted(supply[label], key=lambda item: deterministic_order(item, "anchor47")):
            group = str((row.get("meta") or {}).get("group") or "")
            words = normalized_target(row)
            if group in used_groups or words in used_words:
                continue
            used_groups.add(group)
            used_words.add(words)
            selected.append(row)
            count += 1
            if count == quota:
                break
        if count != quota:
            raise ValueError(f"replacement supply for {label} has {count} usable rows, required {quota}")
    return sorted(selected, key=lambda item: deterministic_order(item, "shuffle47"))


def build_rows(
    control_rows: list[dict[str, Any]],
    tail_rows: list[dict[str, Any]],
    quotas: dict[str, int],
    contract: LayoutContract = DEFAULT_LAYOUT,
) -> list[dict[str, Any]]:
    replacements = select_replacements(tail_rows, control_rows, quotas)
    output = []
    replacement_index = 0
    for row in control_rows:
        if is_typing(row) and not selection_stats(row)[3]:
            if replacement_index >= len(replacements):
                raise ValueError("replacement selection is smaller than the number of incompatible control rows")
            output.append(replacements[replacement_index])
            replacement_index += 1
        else:
            output.append(row)
    if replacement_index != len(replacements):
        raise ValueError("replacement selection was larger than the number of incompatible control rows")
    validate_built_rows(output, control_rows, tail_rows, contract)
    return output


def validate_built_rows(
    output: list[dict[str, Any]],
    control_rows: list[dict[str, Any]],
    tail_rows: list[dict[str, Any]],
    contract: LayoutContract = DEFAULT_LAYOUT,
) -> None:
    problems = []
    if len(output) != contract.rows:
        problems.append(f"rows {len(output)} != {contract.rows}")
    typing_ids = {str(row.get("id")) for row in output if is_typing(row)}
    if len(typing_ids) != contract.typing_rows:
        problems.append(f"unique typing ids {len(typing_ids)} != {contract.typing_rows}")
    for index, row in enumerate(output):
        if is_typing(row) != (index % contract.modulo < contract.typing_slots):
            problems.append(f"row {index} typing layout mismatch")
            break
        if "weight_spans" in row:
            problems.append(f"row {index} still has weight_spans")
            break
    if any(row != control_rows[index] for index, row in enumerate(output) if not is_typing(row)):
        problems.append("replay rows differ from the control rows at their positions")
    if [row for row in output if not is_typing(row)] != [row for row in tail_rows if not is_typing(row)]:
        problems.append("replay rows differ from the pinned tail replay sequence")
    incompatible = []
    prompt_mismatch = []
    for row in output:
        if not is_typing(row):
            continue
        meta = row.get("meta") or {}
        letters = str(meta.get("letters") or "")
        if not letters_match(message_text(row), letters):
            incompatible.append(str(row.get("id")))
        if not prompt_text(row).endswith(letters):
            prompt_mismatch.append(str(row.get("id")))
    if incompatible:
        problems.append(f"{len(incompatible)} typing targets are letter-incompatible, first {incompatible[:5]}")
    if prompt_mismatch:
        problems.append(f"{len(prompt_mismatch)} typing prompts do not end in their letters, first {prompt_mismatch[:5]}")
    replay_count = sum(not is_typing(row) for row in output)
    if replay_count != contract.replay_rows:
        problems.append(f"replay rows {replay_count} != {contract.replay_rows}")
    if problems:
        raise ValueError("stage-3 dataset contract failed: " + "; ".join(problems))


def read_exclude_dialogues(path: Path) -> set[tuple[str, str]]:
    excluded = set()
    if not path.is_file():
        return excluded
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                excluded.add((parts[0], parts[1]))
    return excluded


def read_exclude_texts(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    with path.open(encoding="utf-8") as handle:
        return {normalize_words(line.rstrip("\n")) for line in handle if line.strip()}


def require_exclude_entries(entries: set[Any], path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} exclude file is missing: {path}")
    if not entries:
        raise ValueError(f"{label} exclude file is empty: {path}")


def validation_panel_paths(validation_dir: Path) -> list[Path]:
    return sorted(validation_dir.glob("val-*.jsonl"))


def audit_contamination(rows: list[dict[str, Any]], validation_dir: Path) -> dict[str, Any]:
    training_words = {normalized_target(row) for row in rows}
    training_groups = {str((row.get("meta") or {}).get("group") or "") for row in rows}
    training_dialogues = {
        (str(meta.get("source") or ""), str(meta.get("dialogue_id") or ""))
        for row in rows
        for meta in [row.get("meta") or {}]
    }
    training_dialogues |= {
        (str(meta.get("source") or ""), str(meta.get("group") or ""))
        for row in rows
        for meta in [row.get("meta") or {}]
    }

    exclude_text_path = validation_dir / "exclude-target-texts-u.txt"
    exclude_dialogue_path = validation_dir / "exclude-dialogue-ids-u.txt"
    excluded_texts = read_exclude_texts(exclude_text_path)
    excluded_dialogues = read_exclude_dialogues(exclude_dialogue_path)
    require_exclude_entries(excluded_texts, exclude_text_path, "target-text contamination")
    require_exclude_entries(excluded_dialogues, exclude_dialogue_path, "dialogue-id contamination")
    text_hits = sorted(training_words & excluded_texts)
    dialogue_hits = sorted(training_dialogues & excluded_dialogues)

    panels = {}
    problems = []
    for path in validation_panel_paths(validation_dir):
        panel_rows = read_jsonl(path)
        wording_hits = []
        group_hits = []
        for row in panel_rows:
            if normalized_target(row) in training_words:
                wording_hits.append(str(row.get("id")))
            if str((row.get("meta") or {}).get("group") or "") in training_groups:
                group_hits.append(str(row.get("id")))
        panels[path.stem] = {
            "rows": len(panel_rows),
            "exact_wording_overlaps": len(wording_hits),
            "dialogue_group_overlaps": len(group_hits),
        }
        if wording_hits:
            problems.append(f"{path.stem} exact wording overlaps: {wording_hits[:5]}")
        if group_hits:
            problems.append(f"{path.stem} dialogue-group overlaps: {group_hits[:5]}")
    if text_hits:
        problems.append(f"exclude-target-texts hits: {text_hits[:5]}")
    if dialogue_hits:
        problems.append(f"exclude-dialogue-ids hits: {dialogue_hits[:5]}")
    report = {
        "validation_dir": str(validation_dir),
        "panels": panels,
        "exclude_target_text_hits": len(text_hits),
        "exclude_dialogue_hits": len(dialogue_hits),
    }
    if problems:
        raise ValueError("stage-3 contamination audit failed: " + "; ".join(problems))
    return report


def summarize(rows: list[dict[str, Any]], control_rows: list[dict[str, Any]]) -> dict[str, Any]:
    typing = [row for row in rows if is_typing(row)]
    stats = [selection_stats(row) for row in typing]
    return {
        "rows": len(rows),
        "typing_rows": len(typing),
        "replay_rows": len(rows) - len(typing),
        "changed_rows": sum(row != control for row, control in zip(rows, control_rows, strict=True)),
        "source_counts": dict(Counter(item[0] for item in stats)),
        "long_rows": sum(item[2] for item in stats),
        "noise_compatibility_counts": {str(key): value for key, value in Counter((item[1], item[3]) for item in stats).items()},
        "letter_incompatible_rows": sum(not item[3] for item in stats),
    }


def verify_hash(path: Path, expected: str, label: str) -> str:
    actual = sha256_file(path)
    if expected and actual != expected.lower():
        raise ValueError(f"{label} sha256 mismatch: expected {expected.lower()}, got {actual}")
    return actual


def parse_quotas(value: str) -> dict[str, int]:
    raw = json.loads(value)
    if not isinstance(raw, dict) or not raw or not all(isinstance(key, str) for key in raw):
        raise ValueError("--quotas-json must be a JSON object mapping labels to integer row counts")
    quotas = {key: int(count) for key, count in raw.items()}
    if any(value < 0 for value in quotas.values()):
        raise ValueError("replacement quotas must not be negative")
    return quotas


def build_and_write(args: argparse.Namespace) -> dict[str, Any]:
    control_sha = verify_hash(args.control, args.expected_control_sha256, "control input")
    tail_sha = verify_hash(args.tail, args.expected_tail_sha256, "tail input")
    control_rows = read_jsonl(args.control)
    tail_rows = read_jsonl(args.tail)
    quotas = parse_quotas(args.quotas_json) if args.quotas_json else dict(DEFAULT_QUOTAS)
    contract = LayoutContract(
        rows=args.rows,
        typing_rows=args.typing_rows,
        replay_rows=args.replay_rows,
        modulo=args.layout_modulo,
        typing_slots=args.layout_typing_slots,
    )
    rows = build_rows(control_rows, tail_rows, quotas, contract)
    write_rows(rows, args.output)
    output_sha = verify_hash(args.output, args.expected_output_sha256, "stage-3 output") if args.expected_output_sha256 else sha256_file(args.output)
    contamination = audit_contamination(rows, args.validation_dir) if not args.skip_contamination_audit else {"skipped": True}
    summary = summarize(rows, control_rows)
    manifest = {
        "schema": 1,
        "kind": "stage3-data-build",
        "inputs": {
            "control": {"path": str(args.control), "sha256": control_sha},
            "tail": {"path": str(args.tail), "sha256": tail_sha},
        },
        "output": {"path": str(args.output), "sha256": output_sha, "bytes": args.output.stat().st_size},
        "replacement_quotas": quotas,
        "summary": summary,
        "contamination": contamination,
    }
    if args.manifest:
        write_json(args.manifest, manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True, help="ordinary completion-only control JSONL")
    parser.add_argument("--tail", type=Path, required=True, help="pinned tail JSONL supplying replacements")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--validation-dir", type=Path, default=Path(__file__).resolve().parents[1] / "evaluation" / "validation")
    parser.add_argument("--expected-control-sha256", default=CONTROL_SHA256)
    parser.add_argument("--expected-tail-sha256", default=TAIL_SHA256)
    parser.add_argument("--expected-output-sha256", default="")
    parser.add_argument("--quotas-json", default="", help="JSON object overriding the replacement quotas")
    parser.add_argument("--rows", type=int, default=EXPECTED_ROWS)
    parser.add_argument("--typing-rows", type=int, default=EXPECTED_TYPING_ROWS)
    parser.add_argument("--replay-rows", type=int, default=EXPECTED_REPLAY_ROWS)
    parser.add_argument("--layout-modulo", type=int, default=REPLAY_MODULO)
    parser.add_argument("--layout-typing-slots", type=int, default=REPLAY_TYPING_SLOTS)
    parser.add_argument("--skip-contamination-audit", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = build_and_write(args)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"stage3_data_error={error}", file=sys.stderr)
        return 1
    print(json.dumps({"output_sha256": manifest["output"]["sha256"], "summary": manifest["summary"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
