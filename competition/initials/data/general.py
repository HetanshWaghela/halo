"""Select English OpenAssistant rows for general-skills training."""

import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

from competition.initials.common.prompt import contains_template_marker
from competition.initials.data.spanish.build import TEST_ROWS as SPANISH_TEST_ROWS
from competition.initials.data.spanish.build import find_candidates as find_spanish_candidates
from competition.initials.data.spanish.build import select_candidates as select_spanish_candidates

OASST_REVISION = "fdf72ae0827c1cda404aff25b6603abec9e3399b"
MAX_REPLY_WORDS = 300
NEAR_DUPLICATE_THRESHOLD = 0.8


def clean_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def normalized_key(text: str) -> str:
    chars = []
    for char in text.casefold():
        category = unicodedata.category(char)
        chars.append(" " if category.startswith(("P", "S")) else char)
    return " ".join("".join(chars).split())


def token_set(text: str) -> frozenset[str]:
    return frozenset(normalized_key(text).split())


def near_duplicate(left: frozenset[str], right: frozenset[str]) -> bool:
    if not left or not right:
        return False
    overlap = len(left & right)
    return overlap / len(left | right) >= NEAR_DUPLICATE_THRESHOLD


def stable_key(message_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:general-order:{message_id}".encode()).hexdigest()


def load_messages(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        split = "validation" if "validation" in path.name else "train"
        for row in parquet.read_table(path).to_pylist():
            row["source_split"] = split
            rows.append(row)
    return rows


def load_heldout_prompts(path: Path) -> list[str]:
    prompts = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                prompts.append(str(json.loads(line)["prompt"]))
    return prompts


def spanish_test_trees(messages: list[dict[str, Any]], seed: int, rows_wanted: int = SPANISH_TEST_ROWS) -> set[str]:
    candidates = find_spanish_candidates(messages)
    selected = select_spanish_candidates(candidates, rows_wanted, seed)
    return {str(item["row"]["message_tree_id"]) for item in selected}


def english_single_turn_candidates(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {str(row["message_id"]): row for row in messages}
    candidates = []
    for row in messages:
        if not (
            row.get("role") == "assistant"
            and row.get("lang") == "en"
            and row.get("review_result") is True
            and row.get("deleted") is False
            and row.get("synthetic") is False
            and row.get("rank") == 0
        ):
            continue
        parent = by_id.get(str(row.get("parent_id")))
        if not (
            parent
            and parent.get("parent_id") is None
            and parent.get("role") == "prompter"
            and parent.get("lang") == "en"
            and parent.get("review_result") is True
            and parent.get("deleted") is False
            and parent.get("synthetic") is False
        ):
            continue
        prompt = clean_text(str(parent.get("text") or ""))
        reply = clean_text(str(row.get("text") or ""))
        if not prompt or not reply or len(reply.split()) > MAX_REPLY_WORDS:
            continue
        if contains_template_marker(prompt) or contains_template_marker(reply):
            continue
        candidates.append(
            {
                "message_id": str(row["message_id"]),
                "tree_id": str(row["message_tree_id"]),
                "source_split": str(row["source_split"]),
                "prompt": prompt,
                "reply": reply,
            }
        )
    return candidates


def select_general_rows(
    candidates: list[dict[str, Any]],
    heldout_prompts: list[str],
    excluded_trees: set[str],
    rows_wanted: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    heldout_exact = {normalized_key(prompt) for prompt in heldout_prompts}
    heldout_tokens = [token_set(prompt) for prompt in heldout_prompts]
    ordered = sorted(candidates, key=lambda row: (stable_key(row["message_id"], seed), row["message_id"]))
    selected = []
    seen_pairs = set()
    stats = {
        "candidates": len(candidates),
        "duplicate_pairs_dropped": 0,
        "heldout_exact_dropped": 0,
        "heldout_near_dropped": 0,
        "spanish_tree_dropped": 0,
    }
    for row in ordered:
        pair = (normalized_key(row["prompt"]), normalized_key(row["reply"]))
        if pair in seen_pairs:
            stats["duplicate_pairs_dropped"] += 1
            continue
        if row["tree_id"] in excluded_trees:
            stats["spanish_tree_dropped"] += 1
            continue
        prompt_key = normalized_key(row["prompt"])
        if prompt_key in heldout_exact:
            stats["heldout_exact_dropped"] += 1
            continue
        prompt_tokens = token_set(row["prompt"])
        if any(near_duplicate(prompt_tokens, heldout) for heldout in heldout_tokens):
            stats["heldout_near_dropped"] += 1
            continue
        seen_pairs.add(pair)
        selected.append(row)
        if len(selected) >= rows_wanted:
            break
    stats["selected"] = len(selected)
    return selected, stats


def general_row(index: int, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": f"oasst1-en-{index:06d}",
        "messages": [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row["reply"]},
        ],
        "meta": {
            "source": "openassistant-oasst1",
            "license": "Apache-2.0",
            "group": f"oasst1-{row['tree_id']}",
            "split": "train",
            "letters": "",
            "noise": "clean",
            "wording": "new",
            "panel": "general",
            "clean_letters": "",
            "dialogue_id": row["message_id"],
            "turn_index": 0,
            "scenario_group": f"oasst1:{OASST_REVISION}:{row['tree_id']}:{row['source_split']}",
            "near_duplicate": False,
        },
    }


def general_rows_for_cache(
    parquet_paths: list[Path],
    heldout_path: Path,
    rows_wanted: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    messages = load_messages(parquet_paths)
    candidates = english_single_turn_candidates(messages)
    selected, stats = select_general_rows(
        candidates,
        load_heldout_prompts(heldout_path),
        spanish_test_trees(messages, seed),
        rows_wanted,
        seed,
    )
    stats["eligible_before_disjointness"] = len(candidates)
    return [general_row(index, row) for index, row in enumerate(selected, 1)], stats
