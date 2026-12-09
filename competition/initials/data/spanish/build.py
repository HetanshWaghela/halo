"""Build the originally Spanish transfer test card."""

# ruff: noqa: T201
import argparse
import hashlib
import json
import re
import shutil
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

from competition.initials.common.letters import letters_for
from competition.initials.common.prompt import build_prompt
from competition.initials.data.contamination import (
    training_texts_from_files,
    unique_token_sets,
    wording_label,
)

SEED = 42
TEST_ROWS = 320
MAX_WORDS = 16
MIN_WORDS = 3
MAX_TARGET_CHARS = 120
MAX_HISTORY_CHARS = 1_800
MAX_HISTORY_TURN_CHARS = 600
BAD_LABELS = {
    "spam",
    "lang_mismatch",
    "pii",
    "not_appropriate",
    "hate_speech",
    "sexual_content",
    "toxicity",
    "violence",
}
WORD_RE = re.compile(r"\w+", re.UNICODE)
TERMINAL_RE = re.compile(r"[.!?…]")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    request = urllib.request.Request(url)
    with urllib.request.urlopen(request, timeout=180.0) as response, open(temporary, "wb") as handle:
        shutil.copyfileobj(response, handle, length=1024 * 1024)
    temporary.replace(target)


def load_lock() -> dict[str, Any]:
    path = Path(__file__).with_name("sources.lock")
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_sources(lock: dict[str, Any], source_dir: Path) -> dict[str, Path]:
    paths = {}
    for split, entry in lock["files"].items():
        path = source_dir / entry["path"]
        if not path.is_file():
            download(entry["url"], path)
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            raise ValueError(f"source hash mismatch for {path}: expected {entry['sha256']}, got {actual}")
        if path.stat().st_size != entry["bytes"]:
            raise ValueError(f"source size mismatch for {path}")
        paths[split] = path
    return paths


def load_messages(paths: dict[str, Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split in ("train", "validation"):
        for row in parquet.read_table(paths[split]).to_pylist():
            row["source_split"] = split
            rows.append(row)
    return rows


def clean_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def normalized_key(text: str) -> str:
    chars = []
    for char in text.casefold():
        category = unicodedata.category(char)
        chars.append(" " if category.startswith(("P", "S")) else char)
    return " ".join("".join(chars).split())


def is_single_sentence(text: str) -> bool:
    core = text.strip().strip('"“”')
    without_final = core.rstrip(" .!?…»”\")'")
    return not TERMINAL_RE.search(without_final)


def surface_ok(row: dict[str, Any]) -> bool:
    raw = str(row.get("text") or "")
    text = clean_text(raw)
    if not (
        row.get("lang") == "es"
        and row.get("review_result") is True
        and row.get("deleted") is False
        and row.get("synthetic") is False
    ):
        return False
    if "\n" in raw or "\r" in raw or not text or len(text) > MAX_TARGET_CHARS:
        return False
    lowered = text.casefold()
    if any(marker in lowered for marker in ("http", "www.", "@", "```", "`", "<", ">")):
        return False
    words = WORD_RE.findall(text)
    return MIN_WORDS <= len(words) <= MAX_WORDS and is_single_sentence(text)


def bad_label(row: dict[str, Any]) -> bool:
    labels = row.get("labels") or {}
    names = labels.get("name") or []
    values = labels.get("value") or []
    return any(name in BAD_LABELS and value >= 0.5 for name, value in zip(names, values, strict=False))


def chain_for(row: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]] | None:
    chain = []
    current: dict[str, Any] | None = row
    seen = set()
    while current is not None:
        message_id = str(current.get("message_id"))
        if message_id in seen:
            return None
        seen.add(message_id)
        if not (
            current.get("lang") == "es"
            and current.get("review_result") is True
            and current.get("deleted") is False
            and current.get("synthetic") is False
        ) or bad_label(current):
            return None
        chain.append(current)
        parent_id = current.get("parent_id")
        current = by_id.get(str(parent_id)) if parent_id else None
    return list(reversed(chain))


def history_turn_ok(row: dict[str, Any]) -> bool:
    raw = str(row.get("text") or "")
    text = clean_text(raw)
    lowered = text.casefold()
    return (
        "\n" not in raw
        and "\r" not in raw
        and len(text) <= MAX_HISTORY_TURN_CHARS
        and not any(marker in lowered for marker in ("http", "www.", "@", "```", "`", "<", ">"))
    )


def usable_history(chain: list[dict[str, Any]]) -> bool:
    recent = chain[:-1][-6:]
    if not all(history_turn_ok(row) for row in recent):
        return False
    lengths = [len(clean_text(str(row.get("text") or ""))) for row in recent]
    return sum(lengths) <= MAX_HISTORY_CHARS


def find_candidates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {str(row["message_id"]): row for row in rows}
    candidates = []
    for row in rows:
        if not surface_ok(row) or bad_label(row):
            continue
        chain = chain_for(row, by_id)
        if chain is None or chain[-1] is not row or not usable_history(chain):
            continue
        candidates.append({"row": row, "chain": chain})
    return candidates


def stable_key(message_id: str, seed: int) -> str:
    return sha256_text(f"{seed}:{message_id}")


def select_candidates(candidates: list[dict[str, Any]], rows_wanted: int, seed: int) -> list[dict[str, Any]]:
    ordered = sorted(
        candidates,
        key=lambda item: (
            item["row"]["source_split"] != "validation",
            stable_key(str(item["row"]["message_id"]), seed),
        ),
    )
    selected = []
    seen_targets = set()
    seen_messages = set()
    for item in ordered:
        row = item["row"]
        target = clean_text(str(row["text"]))
        key = normalized_key(target)
        message_id = str(row["message_id"])
        if key in seen_targets or message_id in seen_messages:
            continue
        seen_targets.add(key)
        seen_messages.add(message_id)
        selected.append(item)
        if len(selected) >= rows_wanted:
            break
    return selected


def map_history(chain: list[dict[str, Any]], target_role: str) -> list[tuple[str, str]]:
    history = []
    for row in chain[:-1]:
        speaker = "B" if row.get("role") == target_role else "A"
        history.append((speaker, clean_text(str(row.get("text") or ""))))
    return history


def test_row(index: int, item: dict[str, Any]) -> dict[str, Any]:
    row = item["row"]
    chain = item["chain"]
    target = clean_text(str(row["text"]))
    letters = letters_for(target)
    history = map_history(chain, str(row.get("role")))
    row_id = f"oasst1-es-{index:06d}"
    return {
        "id": row_id,
        "messages": [
            {"role": "user", "content": build_prompt(history, letters)},
            {"role": "assistant", "content": target},
        ],
        "meta": {
            "source": "openassistant-oasst1",
            "license": "Apache-2.0",
            "group": f"oasst1-{row['message_tree_id']}",
            "split": "test",
            "letters": letters,
            "noise": "clean",
            "wording": "new",
            "panel": "spanish-original",
            "origin": "original-spanish",
            "source_revision": LOCK_REVISION,
            "source_split": row["source_split"],
            "source_message_id": str(row["message_id"]),
            "target_role": str(row["role"]),
            "context_turns": len(history),
        },
    }


LOCK = load_lock()
LOCK_REVISION = str(LOCK["revision"])


def baseline_sentences(rows: list[dict[str, Any]], excluded_trees: set[str]) -> list[str]:
    chosen: dict[str, str] = {}
    for row in rows:
        if row["source_split"] != "train" or str(row.get("message_tree_id")) in excluded_trees:
            continue
        if not surface_ok(row) or bad_label(row):
            continue
        text = clean_text(str(row["text"]))
        key = normalized_key(text)
        if key and key not in chosen:
            chosen[key] = text
    return [chosen[key] for key in sorted(chosen)]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for row in rows
    ).encode("utf-8")
    path.write_bytes(payload)
    return {"path": path.name, "rows": len(rows), "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def write_lines(path: Path, lines: list[str]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = ("".join(line + "\n" for line in lines)).encode("utf-8")
    path.write_bytes(payload)
    return {
        "path": path.name,
        "rows": len(lines),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def write_manifest(path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    payload = dict(manifest)
    payload.pop("manifest_sha256", None)
    manifest["manifest_sha256"] = sha256_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
    text = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    return {"path": path.name, "bytes": len(text.encode("utf-8")), "sha256": sha256_text(text)}


def build(cache: Path, rows_wanted: int, seed: int, training_files: list[Path]) -> dict[str, Any]:
    source_dir = cache / "sources" / "openassistant-oasst1" / LOCK_REVISION
    output_dir = cache / "spanish"
    paths = ensure_sources(LOCK, source_dir)
    messages = load_messages(paths)
    candidates = find_candidates(messages)
    selected = select_candidates(candidates, rows_wanted, seed)
    if len(selected) < rows_wanted:
        raise ValueError(f"only {len(selected)} eligible Spanish rows found, expected {rows_wanted}")
    rows = [test_row(index, item) for index, item in enumerate(selected, 1)]
    training_texts = training_texts_from_files(training_files)
    variants, token_index = unique_token_sets(training_texts)
    for row in rows:
        wording, near = wording_label(str(row["messages"][-1]["content"]), training_texts, variants, token_index)
        row["meta"]["wording"] = wording
        row["meta"]["near_duplicate"] = near
    test_trees = {str(item["row"]["message_tree_id"]) for item in selected}
    train_lines = baseline_sentences(messages, test_trees)

    output_dir.mkdir(parents=True, exist_ok=True)
    test_info = write_jsonl(output_dir / "spanish-original-test.jsonl", rows)
    train_info = write_lines(output_dir / "spanish-trigram-train.txt", train_lines)
    split_counts = Counter(row["meta"]["source_split"] for row in rows)
    role_counts = Counter(row["meta"]["target_role"] for row in rows)
    context_count = sum(1 for row in rows if row["meta"]["context_turns"])
    manifest = {
        "schema": 1,
        "seed": seed,
        "source": {
            "dataset": LOCK["dataset"],
            "revision": LOCK_REVISION,
            "license": LOCK["license"],
            "license_url": LOCK["license_url"],
            "files": LOCK["files"],
        },
        "selection": {
            "eligible_candidates": len(candidates),
            "rows": len(rows),
            "with_context": context_count,
            "without_context": len(rows) - context_count,
            "by_source_split": dict(sorted(split_counts.items())),
            "by_target_role": dict(sorted(role_counts.items())),
            "target_words": {"min": MIN_WORDS, "max": MAX_WORDS},
            "bad_label_threshold": 0.5,
            "translated_rows": 0,
            "wording_counts": dict(sorted(Counter(row["meta"]["wording"] for row in rows).items())),
            "near_duplicate_rows": sum(bool(row["meta"]["near_duplicate"]) for row in rows),
            "training_reference_files": [str(path) for path in training_files],
        },
        "baseline": {
            "sentences": len(train_lines),
            "source_split": "train",
            "excluded_test_trees": len(test_trees),
            "note": "plain-text sentences for the letter-constrained trigram reference system only",
        },
        "outputs": {"test": test_info, "trigram_train": train_info},
    }
    manifest_info = write_manifest(output_dir / "manifest.json", manifest)
    manifest["outputs"]["manifest"] = manifest_info
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the originally Spanish transfer test card")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=TEST_ROWS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--training-file", type=Path, action="append", required=True)
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be positive")
    manifest = build(args.cache, args.rows, args.seed, args.training_file)
    selection = manifest["selection"]
    print(
        "rows={rows} with_context={with_context} without_context={without_context} baseline_sentences={sentences}".format(
            rows=selection["rows"],
            with_context=selection["with_context"],
            without_context=selection["without_context"],
            sentences=manifest["baseline"]["sentences"],
        )
    )
    for name, info in manifest["outputs"].items():
        if "rows" in info:
            print(f"{name} rows={info['rows']} sha256={info['sha256']}")
    print(f"manifest_sha256={manifest['manifest_sha256']}")
    print(f"wrote {args.cache / 'spanish'}")


if __name__ == "__main__":
    main()
