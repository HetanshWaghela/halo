"""Select English OpenAssistant rows for general-skills training."""

import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Any

import jinja2
import pyarrow.parquet as parquet
from tokenizers import Tokenizer

from competition.initials.common.prompt import contains_template_marker
from competition.initials.data.spanish.build import TEST_ROWS as SPANISH_TEST_ROWS
from competition.initials.data.spanish.build import find_candidates as find_spanish_candidates
from competition.initials.data.spanish.build import select_candidates as select_spanish_candidates

OASST2_REVISION = "179dd21fc55192153d94adb0e0ce8f69e222bf75"
MAX_REPLY_WORDS = 300
MAX_RENDERED_TOKENS = 1024
TOXICITY_THRESHOLD = 0.5
NEAR_DUPLICATE_THRESHOLD = 0.8
TOXICITY_FIELDS = (
    "toxicity",
    "severe_toxicity",
    "obscene",
    "identity_attack",
    "insult",
    "threat",
    "sexual_explicit",
)
MESSAGE_COLUMNS = [
    "message_id",
    "parent_id",
    "text",
    "role",
    "lang",
    "review_result",
    "deleted",
    "rank",
    "synthetic",
    "message_tree_id",
    "detoxify",
]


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
        for row in parquet.read_table(path, columns=MESSAGE_COLUMNS).to_pylist():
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


def quality_ok(row: dict[str, Any] | None) -> bool:
    return bool(
        row
        and row.get("lang") == "en"
        and row.get("review_result") is True
        and row.get("deleted") is False
        and row.get("synthetic") is False
    )


def toxic(row: dict[str, Any]) -> bool:
    scores = row.get("detoxify") or {}
    return any((scores.get(field) or 0.0) >= TOXICITY_THRESHOLD for field in TOXICITY_FIELDS)


class RenderedLength:
    def __init__(self, tokenizer_dir: Path) -> None:
        self.tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
        environment = jinja2.Environment()

        def raise_exception(message: str) -> None:
            raise ValueError(message)

        environment.globals["raise_exception"] = raise_exception
        self.template = environment.from_string((tokenizer_dir / "chat_template.jinja").read_text(encoding="utf-8"))

    def count(self, messages: list[dict[str, str]]) -> int:
        rendered = self.template.render(
            messages=messages,
            tools=None,
            bos_token="<bos>",
            add_generation_prompt=False,
            enable_thinking=False,
            preserve_thinking=False,
            conversational_mode=False,
        )
        return len(self.tokenizer.encode(rendered, add_special_tokens=False).ids)


def chain_for(row: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]] | None:
    chain = []
    current: dict[str, Any] | None = row
    seen = set()
    while current is not None:
        message_id = str(current.get("message_id"))
        if message_id in seen:
            return None
        seen.add(message_id)
        chain.append(current)
        parent_id = current.get("parent_id")
        current = by_id.get(str(parent_id)) if parent_id else None
    chain.reverse()
    if len(chain) < 2 or chain[0].get("role") != "prompter" or chain[-1] is not row:
        return None
    roles = [str(item.get("role")) for item in chain]
    if any(roles[index] == roles[index - 1] for index in range(1, len(roles))):
        return None
    return chain


def tier_for(row: dict[str, Any], depth: int) -> int | None:
    if row.get("rank") == 0 and depth == 1:
        return 1
    if row.get("rank") == 0 and depth == 3:
        return 2
    if row.get("rank") == 1 and depth == 1:
        return 3
    return None


def conversation_candidates(
    messages: list[dict[str, Any]], renderer: RenderedLength
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    by_id = {str(row["message_id"]): row for row in messages}
    candidates = []
    stats = {
        "assistant_rows_in_tiers": 0,
        "quality_dropped": 0,
        "toxic_dropped": 0,
        "surface_dropped": 0,
        "over_max_length_dropped": 0,
    }
    for row in messages:
        if row.get("role") != "assistant":
            continue
        chain = chain_for(row, by_id)
        if chain is None:
            continue
        tier = tier_for(row, len(chain) - 1)
        if tier is None:
            continue
        stats["assistant_rows_in_tiers"] += 1
        if not all(quality_ok(item) for item in chain):
            stats["quality_dropped"] += 1
            continue
        if any(toxic(item) for item in chain):
            stats["toxic_dropped"] += 1
            continue
        texts = [clean_text(str(item.get("text") or "")) for item in chain]
        reply = texts[-1]
        if not all(texts) or not reply or len(reply.split()) > MAX_REPLY_WORDS:
            stats["surface_dropped"] += 1
            continue
        if any(contains_template_marker(text) for text in texts):
            stats["surface_dropped"] += 1
            continue
        chat = [
            {"role": "user" if item.get("role") == "prompter" else "assistant", "content": text}
            for item, text in zip(chain, texts, strict=True)
        ]
        rendered_tokens = renderer.count(chat)
        if rendered_tokens > MAX_RENDERED_TOKENS:
            stats["over_max_length_dropped"] += 1
            continue
        candidates.append(
            {
                "message_id": str(row["message_id"]),
                "tree_id": str(row["message_tree_id"]),
                "source_split": str(row["source_split"]),
                "tier": tier,
                "prompt": texts[-2],
                "reply": reply,
                "messages": chat,
                "rendered_tokens": rendered_tokens,
            }
        )
    stats["candidates_after_source_filters"] = len(candidates)
    return candidates, stats


def english_single_turn_candidates(messages: list[dict[str, Any]], renderer: RenderedLength) -> list[dict[str, Any]]:
    candidates, _ = conversation_candidates(messages, renderer)
    return [row for row in candidates if row["tier"] == 1]


def select_general_rows(
    candidates: list[dict[str, Any]],
    heldout_prompts: list[str],
    excluded_trees: set[str],
    rows_wanted: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    heldout_exact = {normalized_key(prompt) for prompt in heldout_prompts}
    heldout_tokens = [token_set(prompt) for prompt in heldout_prompts]
    ordered = sorted(candidates, key=lambda row: (row["tier"], stable_key(row["message_id"], seed), row["message_id"]))
    selected = []
    seen_pairs = set()
    stats = {
        "candidates": len(candidates),
        "duplicate_pairs_dropped": 0,
        "heldout_exact_dropped": 0,
        "heldout_near_dropped": 0,
        "spanish_tree_dropped": 0,
        "tier1_selected": 0,
        "tier2_selected": 0,
        "tier3_selected": 0,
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
        stats[f"tier{row['tier']}_selected"] += 1
        if len(selected) >= rows_wanted:
            break
    stats["selected"] = len(selected)
    return selected, stats


def general_row(index: int, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": f"oasst2-en-{index:06d}",
        "messages": row["messages"],
        "meta": {
            "source": "openassistant-oasst2",
            "license": "Apache-2.0",
            "group": f"oasst2-{row['tree_id']}",
            "split": "train",
            "letters": "",
            "noise": "clean",
            "wording": "new",
            "panel": "general",
            "clean_letters": "",
            "dialogue_id": row["message_id"],
            "turn_index": len(row["messages"]) // 2,
            "scenario_group": f"oasst2:{OASST2_REVISION}:{row['tree_id']}:{row['source_split']}",
            "near_duplicate": False,
            "tier": row["tier"],
            "rendered_tokens": row["rendered_tokens"],
        },
    }


def general_rows_for_cache(
    parquet_paths: list[Path],
    heldout_path: Path,
    rows_wanted: int,
    seed: int,
    tokenizer_dir: Path,
    spanish_parquet_paths: list[Path],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    messages = load_messages(parquet_paths)
    candidates, candidate_stats = conversation_candidates(messages, RenderedLength(tokenizer_dir))
    spanish_messages = load_messages(spanish_parquet_paths)
    selected, stats = select_general_rows(
        candidates,
        load_heldout_prompts(heldout_path),
        spanish_test_trees(spanish_messages, seed),
        rows_wanted,
        seed,
    )
    stats.update(candidate_stats)
    stats["eligible_before_disjointness"] = len(candidates)
    stats["max_rendered_tokens"] = MAX_RENDERED_TOKENS
    stats["toxicity_threshold"] = TOXICITY_THRESHOLD
    return [general_row(index, row) for index, row in enumerate(selected, 1)], stats
