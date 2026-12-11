"""Assemble the continuation tail with a fixed sequential microbatch layout."""

import argparse
import heapq
import json
import unicodedata
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from competition.initials.data.contamination import normalize_words
from competition.initials.data.noise import stable_int
from competition.initials.data.typing_rows import load_dialogue_exclusions, load_target_texts
from competition.initials.evaluation.jsonl import (
    canonical_json,
    iter_jsonl,
    read_jsonl,
    sha256_file,
    sha256_text,
    write_json,
    write_jsonl,
)
from competition.initials.evaluation.rendering import RenderedLength
from competition.initials.evaluation.rule_verifiers import repeated_ngram, rule_answer_passes, word_tokens

SEED = 42
UPDATES = 1_024
TYPING_PER_UPDATE = 14
REPLAY_PER_UPDATE = 2
MICROBATCH_SIZE = 8
ACCUMULATION_MICROBATCHES = 2
RULE_CAP = 1_300
PLAIN_CAP = 128
LONG_REPLAY_ROWS = 256
LONG_REPLAY_WORDS = 400
MAX_RENDERED_TOKENS = 1_024
JACCARD_LIMIT = 0.5
PLAIN_KINDS = {"letter-list", "acronym", "spelling"}
BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
BASE_REVISION = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"
PINNED_TYPING_SHA256 = "e842424e70adaba81b4aeb2be75be0567729726f2fde941befb0b1cc17a99ee5"
PINNED_EXISTING_REPLAY_SHA256 = "af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232"
INITIALS_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DIALOGUE_EXCLUSIONS = INITIALS_DIR / "evaluation" / "validation" / "exclude-dialogue-ids-u.txt"
DEFAULT_TARGET_EXCLUSIONS = INITIALS_DIR / "evaluation" / "validation" / "exclude-target-texts-u.txt"


def row_id(row: dict[str, Any], source: Path) -> str:
    value = row.get("id")
    if not isinstance(value, str) or not value:
        raise ValueError(f"row without an id in {source}")
    return value


def prompt_row_hash(prompt: dict[str, Any]) -> str:
    return sha256_text(canonical_json(prompt))


def assistant_texts(row: dict[str, Any]) -> list[str]:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return []
    return [
        str(message.get("content") or "")
        for message in messages
        if isinstance(message, dict) and message.get("role") == "assistant"
    ]


def user_texts(row: dict[str, Any]) -> list[str]:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return []
    return [
        str(message.get("content") or "")
        for message in messages
        if isinstance(message, dict) and message.get("role") == "user"
    ]


def final_assistant_text(row: dict[str, Any]) -> str:
    texts = assistant_texts(row)
    return texts[-1] if texts else ""


def normalized_key(text: str) -> str:
    chars = []
    for char in unicodedata.normalize("NFC", text).casefold():
        category = unicodedata.category(char)
        chars.append(" " if category.startswith(("P", "S")) else char)
    return " ".join("".join(chars).split())


def token_set(text: str) -> frozenset[str]:
    return frozenset(normalized_key(text).split())


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def general_prompt_tokens(rows: list[dict[str, Any]]) -> dict[str, frozenset[str]]:
    tokens = {}
    for index, row in enumerate(rows, 1):
        text = row.get("prompt")
        if not isinstance(text, str) or not text:
            messages = row.get("messages")
            if isinstance(messages, list) and messages and isinstance(messages[0], dict):
                text = messages[0].get("content")
        if not isinstance(text, str) or not text:
            raise ValueError(f"general-check row {index} has no prompt text")
        tokens[str(row.get("id") or f"row-{index}")] = token_set(text)
    return tokens


def load_tail_exclusions(
    dialogue_path: Path = DEFAULT_DIALOGUE_EXCLUSIONS, target_path: Path = DEFAULT_TARGET_EXCLUSIONS
) -> tuple[set[tuple[str, str]], set[str]]:
    return load_dialogue_exclusions(dialogue_path), load_target_texts(target_path)


def row_is_excluded(
    row: dict[str, Any], dialogue_exclusions: set[tuple[str, str]], target_exclusions: set[str]
) -> bool:
    meta = row.get("meta") or {}
    key = (str(meta.get("source", "")), str(meta.get("dialogue_id", "")))
    target = normalize_words(final_assistant_text(row))
    return key in dialogue_exclusions or target in target_exclusions


def row_class(row: dict[str, Any]) -> str:
    meta = row.get("meta") or {}
    if (
        meta.get("panel") == "general"
        or meta.get("distilled") is True
        or str(meta.get("source", "")).startswith("instruction-replay")
    ):
        return "replay"
    return "typing"


def rule_binding_state(row: dict[str, Any]) -> bool | None:
    meta = row.get("meta") or {}
    top_level = meta.get("rule_binding")
    top_state = top_level if isinstance(top_level, bool) else None
    verification = meta.get("verification")
    if not isinstance(verification, dict):
        return top_state
    rule_free = verification.get("rule_free")
    if isinstance(rule_free, dict) and rule_free.get("drop_reason") is not None:
        return None
    if "binding" not in verification:
        return top_state
    nested = verification.get("binding")
    nested_state = nested if isinstance(nested, bool) else None
    if nested_state is None or (top_state is not None and top_state != nested_state):
        return None
    return nested_state


def typing_candidate(row: dict[str, Any]) -> bool:
    meta = row.get("meta") or {}
    messages = row.get("messages") or []
    first_user = next((str(message.get("content", "")) for message in messages if message.get("role") == "user"), "")
    return bool(meta.get("split") == "train" and meta.get("letters") and "Letters:" in first_user)


def rendered_length(row: dict[str, Any], renderer: Any, source: Path) -> int:
    try:
        actual = int(renderer.count(row["messages"]))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{source}: cannot render {row_id(row, source)}") from error
    recorded = (row.get("meta") or {}).get("rendered_tokens")
    if isinstance(recorded, int) and not isinstance(recorded, bool) and recorded != actual:
        raise ValueError(
            f"{source}: {row_id(row, source)} records {recorded} rendered tokens but the pinned renderer gives {actual}"
        )
    return actual


def length_filtered(rows: Iterator[dict[str, Any]], renderer: Any, source: Path, stats: Counter, prefix: str):
    for row in rows:
        stats[f"{prefix}_rendered_candidates"] += 1
        try:
            rendered = rendered_length(row, renderer, source)
        except ValueError:
            stats[f"{prefix}_render_errors"] += 1
            raise
        if rendered > MAX_RENDERED_TOKENS:
            stats[f"{prefix}_over1024_dropped"] += 1
            continue
        yield row


def select_deterministic(
    rows: Iterator[dict[str, Any]], count: int, seed: int, kind: str, source: Path
) -> tuple[list[dict[str, Any]], int]:
    if count < 0:
        raise ValueError("count must be non-negative")
    heap: list[tuple[int, str, dict[str, Any]]] = []
    seen = set()
    candidates = 0
    for row in rows:
        candidates += 1
        key_base = row_id(row, source)
        if key_base in seen:
            raise ValueError(f"duplicate row id {key_base!r} in {source}")
        seen.add(key_base)
        key = stable_int(seed, "tail-select", kind, key_base)
        item = (-key, key_base, row)
        if len(heap) < count:
            heapq.heappush(heap, item)
        elif count and key < -heap[0][0]:
            heapq.heapreplace(heap, item)
    if candidates < count:
        raise ValueError(f"{source} has {candidates} {kind} candidates, fewer than the requested {count}")
    ordered = sorted(heap, key=lambda item: (-item[0], item[1]))
    return [row for _key, _row_id, row in ordered], candidates


def typing_rows(
    path: Path,
    count: int,
    seed: int,
    renderer: Any,
    dialogue_exclusions: set[tuple[str, str]] | None = None,
    target_exclusions: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats: Counter = Counter()

    def candidates():
        for row in iter_jsonl(path):
            if not typing_candidate(row):
                continue
            if dialogue_exclusions is not None and row_is_excluded(row, dialogue_exclusions, target_exclusions or set()):
                stats["excluded_rows_dropped"] += 1
                continue
            yield row

    selected, filtered_candidates = select_deterministic(
        length_filtered(candidates(), renderer, path, stats, "typing"), count, seed, "typing", path
    )
    return selected, {
        **dict(sorted(stats.items())),
        "candidates": filtered_candidates,
        "selected": len(selected),
    }


def localized_volume_path(path: Path, volume_input_root: Path | None) -> Path:
    if volume_input_root is None:
        return Path(path)
    path = Path(path)
    try:
        relative = path.relative_to("/mnt/halo")
    except ValueError:
        return path
    return Path(volume_input_root) / relative


def validate_answer_manifest(
    manifest_path: Path,
    answers_path: Path,
    expected_prompt_sha256: str,
    expected_rows: int | None = None,
    expected_answer_sha256: str | None = None,
    volume_input_root: Path | None = None,
) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise ValueError(f"answer manifest does not exist: {manifest_path}")
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    if document.get("schema") != 1:
        raise ValueError("answer manifest schema is not 1")
    if document.get("model") != BASE_MODEL or document.get("model_revision") != BASE_REVISION:
        raise ValueError("answer manifest is not for the pinned base model and revision")
    input_info = document.get("input") or {}
    if input_info.get("sha256") != expected_prompt_sha256:
        raise ValueError(
            f"answer manifest prompt sha256 {input_info.get('sha256')} does not match expected {expected_prompt_sha256}"
        )
    outputs = document.get("outputs") or {}
    answer_info = outputs.get("answers") or {}
    drop_info = outputs.get("dropped") or {}
    answer_hash = sha256_file(answers_path)
    if answer_info.get("sha256") != answer_hash:
        raise ValueError("answer manifest answer sha256 does not match the answer file")
    if expected_answer_sha256 is not None and answer_hash != expected_answer_sha256:
        raise ValueError("answer file sha256 does not match the caller-pinned answer hash")
    drop_path = localized_volume_path(Path(str(drop_info.get("path") or "")), volume_input_root)
    if not drop_path.is_file():
        raise ValueError(f"answer drop file does not exist: {drop_path}")
    drop_hash = sha256_file(drop_path)
    if drop_info.get("sha256") != drop_hash:
        raise ValueError("answer manifest drop sha256 does not match the drop file")
    answers = read_jsonl(answers_path)
    drops = read_jsonl(drop_path)
    if answer_info.get("rows") != len(answers) or drop_info.get("rows") != len(drops):
        raise ValueError("answer manifest row counts do not match its output files")
    input_rows = int(input_info.get("rows") or 0)
    if input_rows != len(answers) + len(drops):
        raise ValueError("answer rows plus drop rows do not equal the prompt row count")
    if expected_rows is not None and input_rows != expected_rows:
        raise ValueError(f"answer manifest covers {input_rows} prompts, expected {expected_rows}")
    prompt_path = localized_volume_path(Path(str(input_info.get("path") or "")), volume_input_root)
    return {
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "answers_sha256": answer_hash,
        "drops_sha256": drop_hash,
        "drops_path": str(drop_path),
        "input_rows": input_rows,
        "answer_rows": len(answers),
        "drop_rows": len(drops),
        "prompt_path": str(prompt_path),
    }


def validate_answer_rows_match_prompts(
    answers: list[dict[str, Any]], drops: list[dict[str, Any]], prompts_path: Path
) -> None:
    prompts = {str(row["id"]): row for row in read_jsonl(prompts_path)}
    for collection, source in ((answers, Path("answers")), (drops, Path("drops"))):
        for index, row in enumerate(collection, 1):
            rid = row_id(row, source)
            prompt = prompts.get(rid)
            if prompt is None:
                raise ValueError(f"{source}:{index}: {rid!r} is absent from the pinned prompt file")
            expected_hash = prompt_row_hash(prompt)
            recorded = str((row.get("meta") or {}).get("prompt_sha256") or row.get("prompt_sha256") or "")
            if recorded != expected_hash:
                raise ValueError(f"{source}:{index}: {rid!r} has a prompt-hash mismatch")
            if str((prompt.get("meta") or {}).get("prompt_kind")) == "rule":
                verification = (row.get("meta") or {}).get("verification") or row.get("verification") or {}
                if not isinstance(verification, dict):
                    raise ValueError(f"{source}:{index}: {rid!r} has malformed rule-binding metadata")
                binding = verification.get("binding")
                if binding is not None and not isinstance(binding, bool):
                    raise ValueError(f"{source}:{index}: {rid!r} has a non-tri-state rule-binding result")
            if source.name == "answers":
                messages = row.get("messages") or []
                if not messages or messages[0].get("content") != prompt["messages"][0]["content"]:
                    raise ValueError(f"{source}:{index}: {rid!r} user text differs from the pinned prompt")


def verified_replay_rows(
    path: Path,
    rule_cap: int,
    plain_cap: int,
    seed: int,
    renderer: Any,
    dialogue_exclusions: set[tuple[str, str]] | None = None,
    target_exclusions: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int | float]]:
    rows = read_jsonl(path)
    rule = []
    plain = []
    stats: Counter = Counter()
    for row in rows:
        stats["input_rows"] += 1
        meta = row.get("meta") or {}
        kind = str(meta.get("prompt_kind", ""))
        answer = final_assistant_text(row)
        if dialogue_exclusions is not None and row_is_excluded(row, dialogue_exclusions, target_exclusions or set()):
            stats["excluded_rows_dropped"] += 1
            continue
        if meta.get("model") != BASE_MODEL or meta.get("model_revision") != BASE_REVISION:
            stats["wrong_base_provenance_dropped"] += 1
            continue
        if not answer:
            stats["missing_answer_dropped"] += 1
            continue
        if repeated_ngram(answer, 8, 3) is not None:
            stats["repeated_8gram_dropped"] += 1
            continue
        rendered = rendered_length(row, renderer, path)
        if rendered > MAX_RENDERED_TOKENS:
            stats["over1024_dropped"] += 1
            continue
        if kind == "rule":
            if rule_binding_state(row) is None:
                stats["unknown_binding_rows"] += 1
            checks = meta.get("checks")
            if not isinstance(checks, list):
                stats["missing_checks_dropped"] += 1
                continue
            try:
                passes = rule_answer_passes(answer, checks)
            except (TypeError, ValueError, KeyError):
                stats["invalid_checks_dropped"] += 1
                continue
            if not passes:
                stats["rule_check_failed_dropped"] += 1
                continue
            rule.append(row)
        elif kind in PLAIN_KINDS:
            plain.append(row)
        else:
            stats["unknown_kind_dropped"] += 1
    binding_rows = [row for row in rule if rule_binding_state(row) is True]
    unknown_rows = [row for row in rule if rule_binding_state(row) is None]
    nonbinding_rows = [row for row in rule if rule_binding_state(row) is False]
    for rows in (binding_rows, unknown_rows, nonbinding_rows):
        rows.sort(key=lambda row: (stable_int(seed, "tail-rule-order", row_id(row, path)), row_id(row, path)))
    ordered_rule = [*binding_rows, *unknown_rows, *nonbinding_rows]
    plain.sort(key=lambda row: (stable_int(seed, "tail-plain-order", row_id(row, path)), row_id(row, path)))
    selected_rule = ordered_rule[:rule_cap]
    selected_plain = plain[:plain_cap]
    binding_selected = sum(rule_binding_state(row) is True for row in selected_rule)
    unknown_selected = sum(rule_binding_state(row) is None for row in selected_rule)
    return [*selected_rule, *selected_plain], {
        **dict(sorted(stats.items())),
        "rule_candidates": len(rule),
        "rule_binding_candidates": len(binding_rows),
        "rule_unknown_binding_candidates": len(unknown_rows),
        "rule_nonbinding_candidates": len(nonbinding_rows),
        "rule_selected": len(selected_rule),
        "rule_binding_selected": binding_selected,
        "rule_unknown_binding_selected": unknown_selected,
        "rule_binding_share": binding_selected / len(selected_rule) if selected_rule else 0.0,
        "plain_candidates": len(plain),
        "plain_selected": len(selected_plain),
    }


def general_overlap_hit(
    row: dict[str, Any], general_tokens: dict[str, frozenset[str]]
) -> tuple[dict[str, Any], float] | tuple[None, float]:
    best = 0.0
    best_hit = None
    rid = str(row.get("id"))
    for turn_index, text in enumerate(user_texts(row)):
        tokens = token_set(text)
        for general_id, general in general_tokens.items():
            score = jaccard(tokens, general)
            if score > best:
                best = score
            if score >= JACCARD_LIMIT and best_hit is None:
                best_hit = {"id": rid, "general_id": general_id, "jaccard": score, "user_turn": turn_index}
    return best_hit, best


def existing_replay_partitions(
    path: Path,
    seed: int,
    general_tokens: dict[str, frozenset[str]],
    renderer: Any,
    dialogue_exclusions: set[tuple[str, str]] | None = None,
    target_exclusions: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, int | float]]:
    long_rows = []
    ordinary_rows = []
    loop_review = []
    overlap_review = []
    stats: Counter = Counter()
    seen = set()
    maximum_jaccard = 0.0
    for row in iter_jsonl(path):
        stats["rows"] += 1
        key_base = row_id(row, path)
        if key_base in seen:
            raise ValueError(f"duplicate row id {key_base!r} in {path}")
        seen.add(key_base)
        meta = row.get("meta") or {}
        answers = assistant_texts(row)
        answer = answers[-1] if answers else ""
        if dialogue_exclusions is not None and row_is_excluded(row, dialogue_exclusions, target_exclusions or set()):
            stats["excluded_rows_dropped"] += 1
            continue
        if not (
            meta.get("split") == "train"
            and meta.get("panel") == "general"
            and meta.get("distilled") is True
            and answer
        ):
            stats["not_general_replay"] += 1
            continue
        looped_positions = [index for index, text in enumerate(answers) if repeated_ngram(text, 8, 3) is not None]
        if looped_positions:
            stats["degenerate_loop_removed"] += 1
            if looped_positions != [len(answers) - 1]:
                stats["nonfinal_loop_rows_removed"] += 1
            final_repeated = repeated_ngram(answers[-1], 8, 3)
            gram, occurrences = final_repeated or ((), 0)
            loop_review.append(
                {
                    "id": key_base,
                    "looped_assistant_turns": looped_positions,
                    "answer_words": len(word_tokens(answer)),
                    "repeated_8gram": " ".join(gram),
                    "occurrences": occurrences,
                    "excerpt": answer[-360:],
                    "reason": "word-level 8-gram repeated at least 3 times in an assistant turn",
                }
            )
            continue
        hit, best = general_overlap_hit(row, general_tokens)
        maximum_jaccard = max(maximum_jaccard, best)
        if hit is not None:
            stats["general_check_overlap_rows_removed"] += 1
            overlap_review.append(hit)
            continue
        rendered = rendered_length(row, renderer, path)
        if rendered > MAX_RENDERED_TOKENS:
            stats["over1024_dropped"] += 1
            continue
        stats["eligible_rows"] += 1
        words = len(word_tokens(answer))
        item = (stable_int(seed, "tail-existing-order", key_base), key_base, row)
        if words >= LONG_REPLAY_WORDS:
            long_rows.append(item)
            stats["long_complete_candidates"] += 1
        else:
            ordinary_rows.append(item)
            stats["ordinary_candidates"] += 1
    long_rows.sort()
    ordinary_rows.sort()
    stats["max_existing_jaccard"] = maximum_jaccard
    stats["overlap_review_rows"] = len(overlap_review)
    return (
        [row for _key, _row_id, row in long_rows],
        [row for _key, _row_id, row in ordinary_rows],
        [*loop_review, *overlap_review],
        dict(stats),
    )


def order_replay_block(
    verified: list[dict[str, Any]],
    existing_long: list[dict[str, Any]],
    existing_ordinary: list[dict[str, Any]],
    seed: int,
) -> list[dict[str, Any]]:
    rows = [*verified, *existing_long, *existing_ordinary]
    rows.sort(
        key=lambda row: (stable_int(seed, "tail-replay-layout", row_id(row, Path("tail"))), row_id(row, Path("tail")))
    )
    return rows


def build_layout(
    typing_rows: list[dict[str, Any]],
    replay_rows: list[dict[str, Any]],
    updates: int,
    typing_per_update: int,
    replay_per_update: int,
    microbatch_size: int,
    accumulation_microbatches: int,
) -> list[dict[str, Any]]:
    rows_per_update = microbatch_size * accumulation_microbatches
    if typing_per_update + replay_per_update != rows_per_update:
        raise ValueError("typing plus replay rows per update must fill the accumulation window")
    if typing_per_update < microbatch_size:
        raise ValueError("the first microbatch must be typing-only")
    if len(typing_rows) != updates * typing_per_update:
        raise ValueError(f"typing row count {len(typing_rows)} does not match the requested layout")
    if len(replay_rows) != updates * replay_per_update:
        raise ValueError(f"replay row count {len(replay_rows)} does not match the requested layout")
    mixed = []
    typing_cursor = 0
    replay_cursor = 0
    for _update in range(updates):
        update_typing = typing_rows[typing_cursor : typing_cursor + typing_per_update]
        update_replay = replay_rows[replay_cursor : replay_cursor + replay_per_update]
        typing_cursor += typing_per_update
        replay_cursor += replay_per_update
        mixed.extend(update_typing[:microbatch_size])
        mixed.extend(update_typing[microbatch_size:])
        mixed.extend(update_replay)
    return mixed


def readback_layout(
    rows: list[dict[str, Any]],
    microbatch_size: int = MICROBATCH_SIZE,
    accumulation_microbatches: int = ACCUMULATION_MICROBATCHES,
) -> list[dict[str, Any]]:
    rows_per_update = microbatch_size * accumulation_microbatches
    if len(rows) % rows_per_update:
        raise ValueError("row count does not fill a whole number of updates")
    updates = []
    for update in range(len(rows) // rows_per_update):
        window = rows[update * rows_per_update : (update + 1) * rows_per_update]
        microbatches = []
        for index in range(accumulation_microbatches):
            batch = window[index * microbatch_size : (index + 1) * microbatch_size]
            classes = [row_class(row) for row in batch]
            microbatches.append(
                {
                    "typing": classes.count("typing"),
                    "replay": classes.count("replay"),
                    "ids": [row_id(row, Path("tail")) for row in batch],
                }
            )
        updates.append({"update": update + 1, "microbatches": microbatches})
    return updates


def validate_layout(
    rows: list[dict[str, Any]],
    microbatch_size: int = MICROBATCH_SIZE,
    accumulation_microbatches: int = ACCUMULATION_MICROBATCHES,
    replay_per_update: int = REPLAY_PER_UPDATE,
) -> dict[str, Any]:
    readback = readback_layout(rows, microbatch_size, accumulation_microbatches)
    expected_typing_first = microbatch_size
    expected_typing_second = microbatch_size - replay_per_update
    failures = []
    for update in readback:
        batches = update["microbatches"]
        if len(batches) != accumulation_microbatches:
            failures.append({"update": update["update"], "reason": "wrong microbatch count"})
            continue
        if batches[0]["typing"] != expected_typing_first or batches[0]["replay"] != 0:
            failures.append({"update": update["update"], "microbatch": 1, "reason": "not typing-only"})
        if batches[-1]["typing"] != expected_typing_second or batches[-1]["replay"] != replay_per_update:
            failures.append({"update": update["update"], "microbatch": 2, "reason": "wrong typing-replay mix"})
    return {
        "updates": len(readback),
        "microbatch_size": microbatch_size,
        "accumulation_microbatches": accumulation_microbatches,
        "first_microbatch": {"typing": expected_typing_first, "replay": 0},
        "second_microbatch": {"typing": expected_typing_second, "replay": replay_per_update},
        "failures": failures,
        "valid": not failures,
        "first_update_ids": [batch["ids"] for batch in readback[0]["microbatches"]] if readback else [],
        "last_update_ids": [batch["ids"] for batch in readback[-1]["microbatches"]] if readback else [],
    }


def require_input_hash(path: Path, expected: str | None, label: str) -> str:
    actual = sha256_file(path)
    if expected is not None and actual != expected:
        raise ValueError(f"{label} sha256 mismatch: expected {expected}, got {actual}")
    return actual


def assemble_tail(
    typing_path: Path,
    verified_path: Path,
    existing_replay_path: Path,
    output_dir: Path,
    seed: int = SEED,
    updates: int = UPDATES,
    typing_per_update: int = TYPING_PER_UPDATE,
    replay_per_update: int = REPLAY_PER_UPDATE,
    microbatch_size: int = MICROBATCH_SIZE,
    accumulation_microbatches: int = ACCUMULATION_MICROBATCHES,
    rule_cap: int = RULE_CAP,
    plain_cap: int = PLAIN_CAP,
    long_replay_rows: int = LONG_REPLAY_ROWS,
    answer_manifest_path: Path | None = None,
    general_check_path: Path | None = None,
    expected_prompt_sha256: str | None = None,
    tokenizer_dir: Path | None = None,
    renderer: Any = None,
    expected_typing_sha256: str | None = None,
    expected_existing_replay_sha256: str | None = None,
    expected_answer_rows: int | None = None,
    expected_answer_sha256: str | None = None,
    dialogue_exclusion_path: Path = DEFAULT_DIALOGUE_EXCLUSIONS,
    target_exclusion_path: Path = DEFAULT_TARGET_EXCLUSIONS,
    volume_input_root: Path | None = None,
) -> dict[str, Any]:
    if answer_manifest_path is None or general_check_path is None or expected_prompt_sha256 is None:
        raise ValueError("answer manifest, general check and expected prompt sha256 are required")
    if renderer is None:
        if tokenizer_dir is None:
            raise ValueError("tokenizer_dir or a renderer is required for the assembler length proof")
        renderer = RenderedLength(tokenizer_dir)
    typing_hash = require_input_hash(typing_path, expected_typing_sha256, "typing input")
    existing_hash = require_input_hash(existing_replay_path, expected_existing_replay_sha256, "existing replay input")
    provenance = validate_answer_manifest(
        answer_manifest_path,
        verified_path,
        expected_prompt_sha256,
        expected_rows=expected_answer_rows,
        expected_answer_sha256=expected_answer_sha256,
        volume_input_root=volume_input_root,
    )
    answers = read_jsonl(verified_path)
    drops = read_jsonl(Path(provenance["drops_path"]))
    validate_answer_rows_match_prompts(answers, drops, Path(provenance["prompt_path"]))

    typing_count = updates * typing_per_update
    replay_count = updates * replay_per_update
    dialogue_exclusions, target_exclusions = load_tail_exclusions(dialogue_exclusion_path, target_exclusion_path)
    typing, typing_stats = typing_rows(
        typing_path, typing_count, seed, renderer, dialogue_exclusions, target_exclusions
    )
    verified, verified_stats = verified_replay_rows(
        verified_path, rule_cap, plain_cap, seed, renderer, dialogue_exclusions, target_exclusions
    )
    general_tokens = general_prompt_tokens(read_jsonl(general_check_path))
    long_candidates, ordinary_candidates, loop_review, existing_stats = existing_replay_partitions(
        existing_replay_path, seed, general_tokens, renderer, dialogue_exclusions, target_exclusions
    )
    long_selected = long_candidates[:long_replay_rows]
    ordinary_needed = replay_count - len(verified) - len(long_selected)
    if ordinary_needed < 0:
        raise ValueError("verified and long replay rows exceed the replay block size")
    if len(ordinary_candidates) < ordinary_needed:
        raise ValueError(
            f"only {len(ordinary_candidates)} ordinary existing replay rows available for {ordinary_needed} slots"
        )
    ordinary_selected = ordinary_candidates[:ordinary_needed]
    replay = order_replay_block(verified, long_selected, ordinary_selected, seed)
    mixed = build_layout(
        typing,
        replay,
        updates,
        typing_per_update,
        replay_per_update,
        microbatch_size,
        accumulation_microbatches,
    )
    mixed_ids = [row_id(row, typing_path) for row in mixed]
    if len(set(mixed_ids)) != len(mixed_ids):
        raise ValueError("tail contains duplicate row ids")
    for row in mixed:
        if rendered_length(row, renderer, Path("selected-tail")) > MAX_RENDERED_TOKENS:
            raise AssertionError("an over-cap row survived deterministic reselection")
    layout = validate_layout(mixed, microbatch_size, accumulation_microbatches, replay_per_update)
    if not layout["valid"]:
        raise RuntimeError(f"tail layout validation failed: {layout['failures'][:3]}")

    output_dir.mkdir(parents=True, exist_ok=True)
    tail_path = output_dir / "tail.jsonl"
    replay_path = output_dir / "tail-replay.jsonl"
    loop_path = output_dir / "tail-loop-review.jsonl"
    write_jsonl(tail_path, mixed)
    write_jsonl(replay_path, replay)
    write_jsonl(loop_path, loop_review)
    counts = {
        "total_rows": len(mixed),
        "typing_rows": len(typing),
        "replay_rows": len(replay),
        "verified_rule_rows": verified_stats["rule_selected"],
        "verified_plain_rows": verified_stats["plain_selected"],
        "verified_binding_rule_rows": verified_stats["rule_binding_selected"],
        "verified_unknown_binding_rule_rows": verified_stats["rule_unknown_binding_selected"],
        "verified_binding_share": verified_stats["rule_binding_share"],
        "existing_long_rows": len(long_selected),
        "existing_ordinary_rows": len(ordinary_selected),
        "degenerate_loop_rows_removed": existing_stats.get("degenerate_loop_removed", 0),
        "general_check_overlap_rows_removed": existing_stats.get("general_check_overlap_rows_removed", 0),
        "over1024": 0,
        **{f"typing_{key}": value for key, value in typing_stats.items()},
        **{f"verified_{key}": value for key, value in verified_stats.items()},
        **{f"existing_{key}": value for key, value in existing_stats.items()},
    }
    manifest = {
        "schema": 1,
        "seed": seed,
        "parameters": {
            "updates": updates,
            "typing_per_update": typing_per_update,
            "replay_per_update": replay_per_update,
            "microbatch_size": microbatch_size,
            "accumulation_microbatches": accumulation_microbatches,
            "rule_cap": rule_cap,
            "plain_cap": plain_cap,
            "long_replay_rows": long_replay_rows,
            "long_replay_words": LONG_REPLAY_WORDS,
            "max_rendered_tokens": MAX_RENDERED_TOKENS,
        },
        "inputs": {
            "typing": {"path": str(typing_path), "sha256": typing_hash},
            "verified_answers": {"path": str(verified_path), "sha256": sha256_file(verified_path)},
            "answer_manifest": {"path": str(answer_manifest_path), "sha256": sha256_file(answer_manifest_path)},
            "existing_replay": {"path": str(existing_replay_path), "sha256": existing_hash},
            "general_check": {"path": str(general_check_path), "sha256": sha256_file(general_check_path)},
            "dialogue_exclusions": {"path": str(dialogue_exclusion_path), "sha256": sha256_file(dialogue_exclusion_path)},
            "target_exclusions": {"path": str(target_exclusion_path), "sha256": sha256_file(target_exclusion_path)},
        },
        "answer_provenance": provenance,
        "counts": counts,
        "layout": layout,
        "outputs": {
            "tail": {"path": str(tail_path), "rows": len(mixed), "sha256": sha256_file(tail_path)},
            "replay": {"path": str(replay_path), "rows": len(replay), "sha256": sha256_file(replay_path)},
            "loop_review": {"path": str(loop_path), "rows": len(loop_review), "sha256": sha256_file(loop_path)},
        },
    }
    manifest_path = output_dir / "tail.manifest.json"
    write_json(manifest_path, manifest)
    manifest["manifest"] = {"path": str(manifest_path), "sha256": sha256_file(manifest_path)}
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--typing", type=Path, required=True)
    parser.add_argument("--verified-answers", type=Path, required=True)
    parser.add_argument("--answer-manifest", type=Path, required=True)
    parser.add_argument("--existing-replay", type=Path, required=True)
    parser.add_argument("--general-check", type=Path, required=True)
    parser.add_argument("--expected-prompt-sha256", required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--expected-typing-sha256")
    parser.add_argument("--expected-existing-replay-sha256")
    parser.add_argument("--expected-answer-sha256")
    parser.add_argument("--expected-answer-rows", type=int)
    parser.add_argument("--volume-input-root", type=Path)
    parser.add_argument("--dialogue-exclusions", type=Path, default=DEFAULT_DIALOGUE_EXCLUSIONS)
    parser.add_argument("--target-exclusions", type=Path, default=DEFAULT_TARGET_EXCLUSIONS)
    args = parser.parse_args()
    manifest = assemble_tail(
        args.typing,
        args.verified_answers,
        args.existing_replay,
        args.output_dir,
        seed=args.seed,
        updates=args.updates,
        answer_manifest_path=args.answer_manifest,
        general_check_path=args.general_check,
        expected_prompt_sha256=args.expected_prompt_sha256,
        tokenizer_dir=args.tokenizer_dir,
        expected_typing_sha256=args.expected_typing_sha256,
        expected_existing_replay_sha256=args.expected_existing_replay_sha256,
        expected_answer_sha256=args.expected_answer_sha256,
        expected_answer_rows=args.expected_answer_rows,
        dialogue_exclusion_path=args.dialogue_exclusions,
        target_exclusion_path=args.target_exclusions,
        volume_input_root=args.volume_input_root,
    )
    counts = manifest["counts"]
    print(
        "rows={total_rows} typing={typing_rows} replay={replay_rows} "
        "rule={verified_rule_rows} plain={verified_plain_rows} long={existing_long_rows} ordinary={existing_ordinary_rows} "
        "binding={verified_binding_rule_rows} over1024={over1024}".format(**counts)
    )
    print(f"layout_valid={manifest['layout']['valid']} tail_sha256={manifest['outputs']['tail']['sha256']}")


if __name__ == "__main__":
    main()
