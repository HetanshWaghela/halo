"""Build the deterministic half-replay, half-typing cooldown mix."""

import argparse
import heapq
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from competition.initials.data.noise import stable_int
from competition.initials.evaluation.jsonl import iter_jsonl, sha256_file, write_json, write_jsonl

SEED = 42
ROWS_PER_CLASS = 2_400


def _row_id(row: dict[str, Any], source: Path) -> str:
    value = row.get("id")
    if not isinstance(value, str) or not value:
        raise ValueError(f"row without an id in {source}")
    return value


def select_deterministic(
    rows: Iterator[dict[str, Any]], count: int, seed: int, kind: str, source: Path
) -> tuple[list[dict[str, Any]], int]:
    """Take the ``count`` smallest stable keys without holding the input in memory."""
    if count <= 0:
        raise ValueError("count must be positive")
    heap: list[tuple[int, str, dict[str, Any]]] = []
    seen = set()
    candidates = 0
    for row in rows:
        candidates += 1
        row_id = _row_id(row, source)
        if row_id in seen:
            raise ValueError(f"duplicate row id {row_id!r} in {source}")
        seen.add(row_id)
        key = stable_int(seed, "cooldown-select", kind, row_id)
        item = (-key, row_id, row)
        if len(heap) < count:
            heapq.heappush(heap, item)
        elif key < -heap[0][0]:
            heapq.heapreplace(heap, item)
    if candidates < count:
        raise ValueError(f"{source} has {candidates} {kind} candidates, fewer than the requested {count}")
    ordered = sorted(heap, key=lambda item: (-item[0], item[1]))
    return [row for _key, _row_id, row in ordered], candidates


def typing_candidates(path: Path) -> Iterator[dict[str, Any]]:
    for row in iter_jsonl(path):
        meta = row.get("meta") or {}
        messages = row.get("messages") or []
        first_user = next(
            (str(message.get("content", "")) for message in messages if message.get("role") == "user"), ""
        )
        if (
            meta.get("split") == "train"
            and meta.get("noise") == "clean"
            and meta.get("letters")
            and "Letters:" in first_user
        ):
            yield row


def replay_candidates(path: Path) -> Iterator[dict[str, Any]]:
    for row in iter_jsonl(path):
        meta = row.get("meta") or {}
        if meta.get("split") == "train" and meta.get("panel") == "general" and meta.get("distilled") is True:
            yield row


def interleave(replay_rows: list[dict[str, Any]], typing_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(replay_rows) != len(typing_rows):
        raise ValueError("replay and typing selections must have the same length")
    mixed = []
    for replay_row, typing_row in zip(replay_rows, typing_rows, strict=True):
        mixed.extend((replay_row, typing_row))
    return mixed


def build_cooldown_mix(train_path: Path, replay_path: Path, output_path: Path, rows_per_class: int, seed: int) -> dict:
    replay, replay_count = select_deterministic(
        replay_candidates(replay_path), rows_per_class, seed, "replay", replay_path
    )
    typing, typing_count = select_deterministic(
        typing_candidates(train_path), rows_per_class, seed, "typing", train_path
    )
    mixed = interleave(replay, typing)
    mixed_ids = [str(row["id"]) for row in mixed]
    if len(set(mixed_ids)) != len(mixed_ids):
        raise ValueError("replay and typing selections share a row id")
    write_jsonl(output_path, mixed)
    manifest = {
        "schema": 1,
        "seed": seed,
        "rows_per_class": rows_per_class,
        "inputs": {
            "train": {"path": str(train_path), "sha256": sha256_file(train_path)},
            "replay": {"path": str(replay_path), "sha256": sha256_file(replay_path)},
        },
        "selection": {
            "interleaving": "replay,typing",
            "replay_candidates": replay_count,
            "typing_candidates": typing_count,
            "replay_rows": len(replay),
            "typing_rows": len(typing),
        },
        "output": {"path": str(output_path), "rows": len(mixed), "sha256": sha256_file(output_path)},
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    write_json(manifest_path, manifest)
    result = dict(manifest)
    result["manifest"] = manifest_path
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="first-letter training rows")
    parser.add_argument("--replay", type=Path, required=True, help="general replay rows")
    parser.add_argument("--output", type=Path, required=True, help="mixed JSONL to write")
    parser.add_argument("--rows-per-class", type=int, default=ROWS_PER_CLASS)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_cooldown_mix(args.train, args.replay, args.output, args.rows_per_class, args.seed)
    selection = result["selection"]
    print(f"replay_candidates={selection['replay_candidates']} typing_candidates={selection['typing_candidates']}")
    print(f"replay_rows={selection['replay_rows']} typing_rows={selection['typing_rows']}")
    print(f"output_rows={result['output']['rows']} output_sha256={result['output']['sha256']}")
    print(f"manifest={result['manifest']}")


if __name__ == "__main__":
    main()
