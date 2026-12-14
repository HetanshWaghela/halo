"""Build and audit the byte-pinned letter-compatible stage-3 control dataset."""

import argparse
import copy
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from competition.initials.common.letters import letters_for
from competition.initials.evaluation.decoding import letters_match
from competition.initials.evaluation.jsonl import (
    atomic_write_bytes,
    canonical_json,
    canonical_training_hash,
    sha256_bytes,
    sha256_file,
    write_json,
)

CONTROL_INPUT_SHA256 = "3c452f1465c157af3e05cd3dfa924e33524f021b7565f9d7b1a7b6ba27666d61"
CONTROL_OUTPUT_SHA256 = "e5b3de4b134cfb7ac0dbc66b55dd2543cb818cce89598ba60364a0b30d7a40ca"
CONTROL_CANONICAL_SHA256 = "65d3c6e1dad49a81a9e0c0f903d2a893876aa775799cbe45cac25ea468caccd1"
EXPECTED_ROWS = 16_384
EXPECTED_REPAIRED_ROWS = 2_124
REPLAY_MODULO = 16
REPLAY_TYPING_SLOTS = 14


@dataclass(frozen=True)
class ControlLayout:
    rows: int = EXPECTED_ROWS
    repaired_rows: int = EXPECTED_REPAIRED_ROWS
    modulo: int = REPLAY_MODULO
    typing_slots: int = REPLAY_TYPING_SLOTS


DEFAULT_LAYOUT = ControlLayout()


def read_jsonl_lf(path: Path) -> list[dict[str, Any]]:
    rows = []
    text = path.read_bytes().decode("utf-8")
    for line_number, line in enumerate(text.split("\n"), 1):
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


def is_typing(row: dict[str, Any]) -> bool:
    return bool((row.get("meta") or {}).get("letters"))


def repair_control_rows(rows: list[dict[str, Any]], contract: ControlLayout = DEFAULT_LAYOUT) -> list[dict[str, Any]]:
    if len(rows) != contract.rows:
        raise ValueError(f"source row count {len(rows)} != {contract.rows}")
    repaired = []
    changed = 0
    for index, source in enumerate(rows):
        row = copy.deepcopy(source)
        meta = row.get("meta") or {}
        letters = str(meta.get("letters") or "")
        if bool(letters) != (index % contract.modulo < contract.typing_slots):
            raise ValueError(f"unexpected replay position at row {index}")
        if letters:
            messages = row.get("messages") or []
            if len(messages) < 2:
                raise ValueError(f"typing row {index} does not have a prompt and target")
            target = str(messages[-1].get("content") or "")
            prompt_message = messages[-2]
            if not letters_match(target, letters):
                clean_letters = letters_for(target)
                if clean_letters != str(meta.get("clean_letters") or ""):
                    raise ValueError(f"row {index} clean letters do not match its target")
                prompt = str(prompt_message.get("content") or "")
                if not prompt.endswith("Letters: " + letters):
                    raise ValueError(f"row {index} prompt does not end in its recorded letters")
                prompt_message["content"] = prompt[: -len(letters)] + clean_letters
                meta.update(letters=clean_letters, noise="clean")
                changed += 1
            if not letters_match(target, str(meta.get("letters") or "")):
                raise ValueError(f"row {index} remains letter-incompatible after repair")
        if row["messages"][-1] != source["messages"][-1]:
            raise ValueError(f"row {index} target changed")
        repaired.append(row)
    if changed != contract.repaired_rows:
        raise ValueError(f"repaired row count {changed} != {contract.repaired_rows}")
    validate_control_rows(rows, repaired, contract)
    return repaired


def validate_control_rows(
    source_rows: list[dict[str, Any]], output_rows: list[dict[str, Any]], contract: ControlLayout = DEFAULT_LAYOUT
) -> None:
    problems = []
    if [str(row.get("id")) for row in output_rows] != [str(row.get("id")) for row in source_rows]:
        problems.append("IDs or row order changed")
    if [row["messages"][-1] for row in output_rows] != [row["messages"][-1] for row in source_rows]:
        problems.append("target messages changed")
    expected_replay_positions = [
        index for index in range(contract.rows) if index % contract.modulo >= contract.typing_slots
    ]
    output_replay_positions = [index for index, row in enumerate(output_rows) if not is_typing(row)]
    if output_replay_positions != expected_replay_positions:
        problems.append("replay positions changed")
    if any(output_rows[index] != source_rows[index] for index in expected_replay_positions):
        problems.append("replay rows changed")
    for index, (source, row) in enumerate(zip(source_rows, output_rows, strict=True)):
        if row.get("messages", [])[:-2] != source.get("messages", [])[:-2]:
            problems.append(f"row {index} history changed")
            break
    incompatible = [
        str(row.get("id"))
        for row in output_rows
        if is_typing(row)
        and not letters_match(str(row["messages"][-1].get("content") or ""), str(row["meta"].get("letters") or ""))
    ]
    if incompatible:
        problems.append(f"{len(incompatible)} typing targets are letter-incompatible, first {incompatible[:5]}")
    changed = sum(row != source for row, source in zip(output_rows, source_rows, strict=True))
    if changed != contract.repaired_rows:
        problems.append(f"changed row count {changed} != {contract.repaired_rows}")
    if problems:
        raise ValueError("stage-3 control contract failed: " + "; ".join(problems))


def summarize_control(source_rows: list[dict[str, Any]], output_rows: list[dict[str, Any]]) -> dict[str, Any]:
    typing = [row for row in output_rows if is_typing(row)]
    noise_counts = Counter(str((row.get("meta") or {}).get("noise") or "") for row in typing)
    return {
        "rows": len(output_rows),
        "typing_rows": len(typing),
        "replay_rows": len(output_rows) - len(typing),
        "repaired_rows": sum(row != source for row, source in zip(output_rows, source_rows, strict=True)),
        "letter_incompatible_rows": sum(
            not letters_match(str(row["messages"][-1].get("content") or ""), str(row["meta"].get("letters") or ""))
            for row in typing
        ),
        "ids_and_order_unchanged": [str(row.get("id")) for row in output_rows]
        == [str(row.get("id")) for row in source_rows],
        "targets_unchanged": [row["messages"][-1] for row in output_rows]
        == [row["messages"][-1] for row in source_rows],
        "replay_positions": [index for index, row in enumerate(output_rows) if not is_typing(row)],
        "noise_counts": dict(noise_counts),
    }


def verify_expected(actual: str, expected: str, label: str) -> None:
    if expected and actual != expected.lower():
        raise ValueError(f"{label} sha256 mismatch: expected {expected.lower()}, got {actual}")


def build_and_write(args: argparse.Namespace) -> dict[str, Any]:
    control_sha = sha256_file(args.control)
    verify_expected(control_sha, args.expected_control_sha256, "control input")
    source_rows = read_jsonl_lf(args.control)
    output_rows = repair_control_rows(source_rows)
    content_sha = canonical_training_hash(output_rows)
    verify_expected(content_sha, args.expected_content_sha256, "canonical training content")
    payload = "".join(canonical_json(row) + "\n" for row in output_rows).encode("utf-8")
    output_sha = sha256_bytes(payload)
    verify_expected(output_sha, args.expected_output_sha256, "control output")
    atomic_write_bytes(args.output, payload)
    manifest = {
        "schema": 1,
        "kind": "stage3-control-data-build",
        "inputs": {"control": {"path": str(args.control), "sha256": control_sha}},
        "output": {
            "path": str(args.output),
            "sha256": output_sha,
            "canonical_training_sha256": content_sha,
            "bytes": len(payload),
        },
        "summary": summarize_control(source_rows, output_rows),
    }
    if args.manifest:
        write_json(args.manifest, manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True, help="ordinary completion-only control input JSONL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--expected-control-sha256", default=CONTROL_INPUT_SHA256)
    parser.add_argument("--expected-output-sha256", default=CONTROL_OUTPUT_SHA256)
    parser.add_argument("--expected-content-sha256", default=CONTROL_CANONICAL_SHA256)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = build_and_write(args)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"stage3_control_error={error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "output_sha256": manifest["output"]["sha256"],
                "canonical_training_sha256": manifest["output"]["canonical_training_sha256"],
                "summary": {key: value for key, value in manifest["summary"].items() if key != "replay_positions"},
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
