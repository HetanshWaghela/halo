"""Validation-holdout exclusion lists shared by the data builders."""

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

DialogueKey = tuple[str, str]


def dialogue_key(source: str, dialogue_id: str) -> DialogueKey:
    return str(source), str(dialogue_id)


def format_dialogue_key(key: DialogueKey) -> str:
    source, dialogue_id = key
    unsafe = (not source, not dialogue_id, "\t" in source, "\t" in dialogue_id, "\n" in source, "\n" in dialogue_id)
    if any(unsafe):
        raise ValueError(f"dialogue exclusion key cannot be represented safely: {key!r}")
    return f"{source}\t{dialogue_id}"


def load_dialogue_exclusions(path: Path) -> set[DialogueKey]:
    exclusions = set()
    with open(path, encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            source, separator, dialogue_id = line.partition("\t")
            if not separator or not source or not dialogue_id or "\t" in dialogue_id:
                raise ValueError(f"{path}:{line_number}: expected 'source<TAB>dialogue_id'")
            exclusions.add((source, dialogue_id))
    return exclusions


def write_dialogue_exclusions(path: Path, keys: Iterable[DialogueKey]) -> None:
    lines = ["# source\tdialogue_id\n"]
    lines.extend(format_dialogue_key(key) + "\n" for key in sorted(set(keys)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def filter_rows_by_dialogue_exclusions(rows: Iterable[Any], exclusions: set[DialogueKey]) -> tuple[list[Any], Counter]:
    kept = []
    counts: Counter = Counter()
    matched_dialogues = set()
    for row in rows:
        key = dialogue_key(row.source, row.dialogue_id)
        if key in exclusions:
            matched_dialogues.add(key)
            counts["rows_dropped"] += 1
            counts[f"rows_dropped:{row.source}"] += 1
            continue
        kept.append(row)
    counts["dialogues_matched"] = len(matched_dialogues)
    return kept, counts


def filter_pools_by_dialogue_exclusions(
    pools: dict[str, list[Any]], exclusions: set[DialogueKey]
) -> tuple[dict[str, list[Any]], dict]:
    filtered = {}
    by_source = {}
    total_rows = 0
    matched_dialogues = set()
    for source, rows in sorted(pools.items()):
        before_dialogues = {dialogue_key(row.source, row.dialogue_id) for row in rows}
        kept, counts = filter_rows_by_dialogue_exclusions(rows, exclusions)
        dropped = int(counts["rows_dropped"])
        matched = before_dialogues & exclusions
        matched_dialogues.update(matched)
        total_rows += dropped
        filtered[source] = kept
        by_source[source] = {
            "rows_dropped": dropped,
            "dialogues_matched": len(matched),
            "rows_before": len(rows),
            "rows_after": len(kept),
        }
    return filtered, {
        "exclusion_keys": len(exclusions),
        "dialogues_matched": len(matched_dialogues),
        "rows_dropped": total_rows,
        "by_source": by_source,
    }


def check_jsonl_dialogue_exclusions(path: Path, exclusions: set[DialogueKey]) -> dict:
    rows = 0
    matching_rows = 0
    dialogues_seen = set()
    matching_dialogues = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            meta = row.get("meta") or {}
            key = dialogue_key(str(meta.get("source", "")), str(meta.get("dialogue_id", "")))
            rows += 1
            dialogues_seen.add(key)
            if key in exclusions:
                matching_rows += 1
                matching_dialogues.add(key)
    return {
        "rows": rows,
        "distinct_dialogues": len(dialogues_seen),
        "matching_rows": matching_rows,
        "matching_dialogues": len(matching_dialogues),
    }
