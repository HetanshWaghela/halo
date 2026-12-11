"""Assemble the continuation tail with a fixed sequential microbatch layout."""

import argparse
import heapq
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from competition.initials.data.noise import stable_int
from competition.initials.evaluation.jsonl import iter_jsonl, read_jsonl, sha256_file, write_json, write_jsonl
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
PLAIN_KINDS = {"letter-list", "acronym", "spelling"}


def row_id(row: dict[str, Any], source: Path) -> str:
    value = row.get("id")
    if not isinstance(value, str) or not value:
        raise ValueError(f"row without an id in {source}")
    return value


def final_assistant_text(row: dict[str, Any]) -> str:
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        return ""
    final = messages[-1]
    if not isinstance(final, dict) or final.get("role") != "assistant":
        return ""
    return str(final.get("content") or "")


def row_class(row: dict[str, Any]) -> str:
    meta = row.get("meta") or {}
    if (
        meta.get("panel") == "general"
        or meta.get("distilled") is True
        or str(meta.get("source", "")).startswith("instruction-replay")
    ):
        return "replay"
    return "typing"


def typing_candidate(row: dict[str, Any]) -> bool:
    meta = row.get("meta") or {}
    messages = row.get("messages") or []
    first_user = next((str(message.get("content", "")) for message in messages if message.get("role") == "user"), "")
    return bool(meta.get("split") == "train" and meta.get("letters") and "Letters:" in first_user)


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


def typing_rows(path: Path, count: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    selected, candidates = select_deterministic(
        (row for row in iter_jsonl(path) if typing_candidate(row)), count, seed, "typing", path
    )
    return selected, {"candidates": candidates, "selected": len(selected)}


def verified_replay_rows(
    path: Path, rule_cap: int, plain_cap: int, seed: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows = read_jsonl(path)
    rule = []
    plain = []
    stats: Counter = Counter()
    for row in rows:
        stats["input_rows"] += 1
        meta = row.get("meta") or {}
        kind = str(meta.get("prompt_kind", ""))
        answer = final_assistant_text(row)
        if not answer:
            stats["missing_answer_dropped"] += 1
            continue
        if repeated_ngram(answer, 8, 3) is not None:
            stats["repeated_8gram_dropped"] += 1
            continue
        rendered_tokens = meta.get("rendered_tokens")
        if isinstance(rendered_tokens, int) and not isinstance(rendered_tokens, bool) and rendered_tokens > 1024:
            stats["over_max_rendered_tokens_dropped"] += 1
            continue
        if kind == "rule":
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
    rule.sort(key=lambda row: (stable_int(seed, "tail-rule-order", row_id(row, path)), row_id(row, path)))
    plain.sort(key=lambda row: (stable_int(seed, "tail-plain-order", row_id(row, path)), row_id(row, path)))
    selected_rule = rule[:rule_cap]
    selected_plain = plain[:plain_cap]
    return [*selected_rule, *selected_plain], {
        **dict(sorted(stats.items())),
        "rule_candidates": len(rule),
        "rule_selected": len(selected_rule),
        "plain_candidates": len(plain),
        "plain_selected": len(selected_plain),
    }


def existing_replay_partitions(
    path: Path, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    long_rows = []
    ordinary_rows = []
    loop_review = []
    stats: Counter = Counter()
    seen = set()
    for row in iter_jsonl(path):
        stats["rows"] += 1
        key_base = row_id(row, path)
        if key_base in seen:
            raise ValueError(f"duplicate row id {key_base!r} in {path}")
        seen.add(key_base)
        meta = row.get("meta") or {}
        answer = final_assistant_text(row)
        if not (
            meta.get("split") == "train"
            and meta.get("panel") == "general"
            and meta.get("distilled") is True
            and answer
        ):
            stats["not_general_replay"] += 1
            continue
        repeated = repeated_ngram(answer, 8, 3)
        if repeated is not None:
            gram, occurrences = repeated
            stats["degenerate_loop_removed"] += 1
            loop_review.append(
                {
                    "id": key_base,
                    "answer_words": len(word_tokens(answer)),
                    "repeated_8gram": " ".join(gram),
                    "occurrences": occurrences,
                    "excerpt": answer[-360:],
                    "reason": "word-level 8-gram repeated at least 3 times",
                }
            )
            continue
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
    return (
        [row for _key, _row_id, row in long_rows],
        [row for _key, _row_id, row in ordinary_rows],
        loop_review,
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
) -> dict[str, Any]:
    typing_count = updates * typing_per_update
    replay_count = updates * replay_per_update
    typing, typing_stats = typing_rows(typing_path, typing_count, seed)
    verified, verified_stats = verified_replay_rows(verified_path, rule_cap, plain_cap, seed)
    long_candidates, ordinary_candidates, loop_review, existing_stats = existing_replay_partitions(
        existing_replay_path, seed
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
        "existing_long_rows": len(long_selected),
        "existing_ordinary_rows": len(ordinary_selected),
        "degenerate_loop_rows_removed": existing_stats.get("degenerate_loop_removed", 0),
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
        },
        "inputs": {
            "typing": {"path": str(typing_path), "sha256": sha256_file(typing_path)},
            "verified_answers": {"path": str(verified_path), "sha256": sha256_file(verified_path)},
            "existing_replay": {"path": str(existing_replay_path), "sha256": sha256_file(existing_replay_path)},
        },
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
    parser.add_argument("--existing-replay", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--updates", type=int, default=UPDATES)
    args = parser.parse_args()
    manifest = assemble_tail(
        args.typing,
        args.verified_answers,
        args.existing_replay,
        args.output_dir,
        seed=args.seed,
        updates=args.updates,
    )
    counts = manifest["counts"]
    print(
        "rows={total_rows} typing={typing_rows} replay={replay_rows} "
        "rule={verified_rule_rows} plain={verified_plain_rows} long={existing_long_rows} ordinary={existing_ordinary_rows}".format(
            **counts
        )
    )
    print(f"layout_valid={manifest['layout']['valid']} tail_sha256={manifest['outputs']['tail']['sha256']}")


if __name__ == "__main__":
    main()
