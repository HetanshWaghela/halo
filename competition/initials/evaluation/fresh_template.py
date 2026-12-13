"""Convert plain-text fresh exchanges into evaluation input files."""

# ruff: noqa: T201
import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from ._compat import letters_for
from .jsonl import sha256_file, write_json, write_jsonl
from .text_units import normalize_words


def _blocks(text: str) -> list[list[str]]:
    blocks = []
    current: list[str] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        if line.startswith("#"):
            continue
        if not line.strip():
            if current:
                blocks.append(current)
                current = []
            continue
        current.append(line)
    if current:
        blocks.append(current)
    return blocks


def parse_fresh_template(text: str) -> list[dict[str, Any]]:
    rows = []
    seen_ids: set[str] = set()
    for block_number, lines in enumerate(_blocks(text), 1):
        row_id = f"fresh-{block_number:03d}"
        pair_id = ""
        history = []
        target = ""
        target_seen = False
        id_seen = False
        pair_seen = False
        for line_number, line in enumerate(lines, 1):
            context = f"block {block_number} line {line_number}"
            if line.startswith("ID:"):
                if id_seen:
                    raise ValueError(f"{context}: duplicate ID")
                if target_seen or history:
                    raise ValueError(f"{context}: ID must come before history and TARGET")
                row_id = line[3:].strip()
                id_seen = True
                if not row_id:
                    raise ValueError(f"{context}: ID is empty")
            elif line.startswith("PAIR:"):
                if pair_seen:
                    raise ValueError(f"{context}: duplicate PAIR")
                if target_seen or history:
                    raise ValueError(f"{context}: PAIR must come before history and TARGET")
                pair_id = line[5:].strip()
                pair_seen = True
                if not pair_id:
                    raise ValueError(f"{context}: PAIR is empty")
            elif line.startswith(("A:", "B:")):
                if target_seen:
                    raise ValueError(f"{context}: history cannot follow TARGET")
                history.append({"speaker": line[:1], "text": line[2:].strip()})
                if not history[-1]["text"]:
                    raise ValueError(f"{context}: history turn is empty")
            elif line.startswith("TARGET:"):
                if target_seen:
                    raise ValueError(f"{context}: duplicate TARGET")
                target = line[7:].strip()
                target_seen = True
                if not target:
                    raise ValueError(f"{context}: TARGET is empty")
            else:
                raise ValueError(f"{context}: expected ID, PAIR, A, B or TARGET")
        if not target_seen:
            raise ValueError(f"block {block_number}: missing TARGET")
        if "<" in target or ">" in target:
            raise ValueError(f"block {block_number}: replace the angle-bracket placeholder before conversion")
        if row_id in seen_ids:
            raise ValueError(f"block {block_number}: duplicate id {row_id!r}")
        seen_ids.add(row_id)
        row: dict[str, Any] = {"id": row_id, "history": history, "sentence": target}
        if pair_id:
            row["pair"] = pair_id
        rows.append(row)
    if not rows:
        raise ValueError("template has no exchange blocks")
    return rows


def _contains_normalized_phrase(text: str, phrase: str) -> bool:
    normalized_text = normalize_words(text)
    normalized_phrase = normalize_words(phrase)
    return bool(normalized_phrase) and f" {normalized_phrase} " in f" {normalized_text} "


def _instructed_answers() -> list[str]:
    path = Path(__file__).with_name("instructed_examples.json")
    examples = json.loads(path.read_text(encoding="utf-8"))
    return [str(example.get("answer", "")) for example in examples]


def validate_no_target_leakage(rows: list[dict[str, Any]]) -> None:
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("pair"):
            by_pair[str(row["pair"])].append(row)
    for row in rows:
        row_id = str(row["id"])
        targets = [(str(row["sentence"]), "target")]
        if row.get("pair"):
            counterparts = [other for other in by_pair[str(row["pair"])] if other is not row]
            targets.extend((str(other["sentence"]), "counterpart target") for other in counterparts)
        for target, label in targets:
            for turn in row["history"]:
                if _contains_normalized_phrase(str(turn["text"]), target):
                    raise ValueError(f"{row_id}: {label} appears in a history turn")
    few_shot_answers = {normalize_words(answer) for answer in _instructed_answers()}
    for row in rows:
        normalized_target = normalize_words(str(row["sentence"]))
        if normalized_target in few_shot_answers:
            raise ValueError(f"{row['id']}: target exactly overlaps a few-shot example answer")


def validate_pair_histories_differ(rows: list[dict[str, Any]]) -> None:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("pair"):
            grouped[str(row["pair"])].append(row)
    for pair_id, pair_rows in grouped.items():
        if len(pair_rows) != 2:
            continue
        histories = [
            [(str(turn["speaker"]), normalize_words(str(turn["text"]))) for turn in row["history"]]
            for row in pair_rows
        ]
        if histories[0] == histories[1]:
            raise ValueError(f"{pair_id}: the two histories must differ")


def validate_context_pairs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    validate_no_target_leakage(rows)
    validate_pair_histories_differ(rows)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("pair"):
            grouped[str(row["pair"])].append(row)
    pairs = []
    for pair_id in sorted(grouped):
        pair_rows = grouped[pair_id]
        if len(pair_rows) != 2:
            raise ValueError(f"{pair_id}: a context pair must have exactly two exchanges, got {len(pair_rows)}")
        initials = [letters_for(str(row["sentence"])) for row in pair_rows]
        if initials[0] != initials[1]:
            raise ValueError(f"{pair_id}: targets do not have the same initials: {initials[0]!r} != {initials[1]!r}")
        if pair_rows[0]["sentence"].strip().lower() == pair_rows[1]["sentence"].strip().lower():
            raise ValueError(f"{pair_id}: the two targets must differ")
        pairs.append({"pair": pair_id, "ids": [str(row["id"]) for row in pair_rows], "letters": initials[0]})
    return pairs


def convert_fresh_template(template_path: Path, output_dir: Path) -> dict[str, Any]:
    rows = parse_fresh_template(template_path.read_text(encoding="utf-8"))
    pairs = validate_context_pairs(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    dialogs_path = output_dir / "dialogs.jsonl"
    diagnostic_path = output_dir / "context-diagnostic.jsonl"
    pairs_path = output_dir / "context-pairs.json"
    write_jsonl(dialogs_path, rows)
    write_jsonl(diagnostic_path, [row for row in rows if row.get("pair")])
    write_json(pairs_path, {"schema": 1, "pairs": pairs, "pair_count": len(pairs), "rows": 2 * len(pairs)})
    manifest = {
        "schema": 1,
        "template": {"path": str(template_path), "sha256": sha256_file(template_path)},
        "rows": len(rows),
        "context_rows": 2 * len(pairs),
        "context_pairs": len(pairs),
        "dialogs": {"path": str(dialogs_path), "sha256": sha256_file(dialogs_path)},
        "context_diagnostic": {"path": str(diagnostic_path), "sha256": sha256_file(diagnostic_path)},
        "context_pairs_file": {"path": str(pairs_path), "sha256": sha256_file(pairs_path)},
    }
    write_json(output_dir / "conversion-manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = convert_fresh_template(args.template, args.output_dir)
    print(f"rows={manifest['rows']}")
    print(f"context_pairs={manifest['context_pairs']}")
    print(f"dialogs_sha256={manifest['dialogs']['sha256']}")
    print(f"context_diagnostic_sha256={manifest['context_diagnostic']['sha256']}")


if __name__ == "__main__":
    main()
