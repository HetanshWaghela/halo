"""Freeze the train and held-out rule-family split for the continuation tail."""

import argparse
from pathlib import Path
from typing import Any

from competition.initials.evaluation.jsonl import iter_jsonl, sha256_text, write_json
from competition.initials.evaluation.rule_verifiers import (
    HELDOUT_FAMILY_TYPES,
    TRAIN_FAMILY_TYPES,
    family_for_check_type,
)

SCHEMA = 1


def item_families(row: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    train = set()
    heldout = set()
    unknown = set()
    check_types = []
    for check in row.get("checks") or []:
        check_type = str(check.get("type"))
        check_types.append(check_type)
        family = family_for_check_type(check_type)
        if family in TRAIN_FAMILY_TYPES:
            train.add(str(family))
        elif family in HELDOUT_FAMILY_TYPES:
            heldout.add(str(family))
        else:
            unknown.add(check_type)
    return sorted(train), sorted(heldout), sorted(set(check_types) | unknown)


def split_general_check(path: Path) -> dict[str, Any]:
    train_touching = []
    heldout_only = []
    unknown = []
    instruction_rows = 0
    for row in iter_jsonl(path):
        if row.get("category") != "instruction":
            continue
        instruction_rows += 1
        train, heldout, check_types = item_families(row)
        entry = {
            "id": str(row["id"]),
            "check_types": check_types,
            "train_families": train,
            "heldout_families": heldout,
            "prompt_sha256": sha256_text(str(row.get("prompt", ""))),
        }
        if train:
            entry["also_touches_heldout"] = bool(heldout)
            train_touching.append(entry)
        elif heldout:
            heldout_only.append(entry)
        else:
            unknown.append(entry)
    return {
        "schema": SCHEMA,
        "split_name": "round9-frozen-rule-family-split",
        "train_families": sorted(TRAIN_FAMILY_TYPES),
        "heldout_families": sorted(HELDOUT_FAMILY_TYPES),
        "train_family_types": {key: list(value) for key, value in sorted(TRAIN_FAMILY_TYPES.items())},
        "heldout_family_types": {key: list(value) for key, value in sorted(HELDOUT_FAMILY_TYPES.items())},
        "counts": {
            "instruction_rows": instruction_rows,
            "train_touching": len(train_touching),
            "heldout_only": len(heldout_only),
            "unknown": len(unknown),
            "train_touching_also_heldout": sum(bool(row["also_touches_heldout"]) for row in train_touching),
        },
        "items": {
            "heldout_only": heldout_only,
            "train_touching": train_touching,
            "unknown": unknown,
        },
    }


def write_family_split(general_check_path: Path, output_path: Path) -> dict[str, Any]:
    document = split_general_check(general_check_path)
    write_json(output_path, document)
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--general-check",
        type=Path,
        default=Path(__file__).with_name("general_prompts.jsonl"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    document = write_family_split(args.general_check, args.output)
    counts = document["counts"]
    print(
        "instruction_rows={instruction_rows} train_touching={train_touching} "
        "heldout_only={heldout_only} unknown={unknown}".format(**counts)
    )


if __name__ == "__main__":
    main()
