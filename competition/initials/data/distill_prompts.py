"""Build the deterministic prompt pool for base-model replay rows."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

from competition.initials.data.build import download, sha256_file, write_json_document, write_rows
from competition.initials.data.build_general_prompts import GSM8K_REVISION
from competition.initials.data.general import (
    OASST2_REVISION,
    general_rows_for_cache,
    load_heldout_prompts,
    near_duplicate,
    normalized_key,
    token_set,
)
from competition.initials.data.noise import stable_shuffle

SEED = 42
OASST2_ROWS = 10_516
GSM8K_ROWS_PER_VARIANT = 2_000
NUMERIC_INSTRUCTION = "Answer with only the final number."
SOURCES_NEEDED = ("nemotron-tokenizer", "openassistant-oasst1", "openassistant-oasst2", "general-gsm8k")


def ensure_prompt_sources(lock: dict[str, Any], raw_dir: Path) -> int:
    checked = 0
    for name in SOURCES_NEEDED:
        for entry in lock["sources"][name]["files"]:
            path = raw_dir / entry["path"]
            if not path.is_file():
                download(entry["url"], path)
            actual = sha256_file(path)
            if actual != entry["sha256"]:
                raise ValueError(f"source hash mismatch for {path}: expected {entry['sha256']}, got {actual}")
            if path.stat().st_size != entry["bytes"]:
                raise ValueError(f"source size mismatch for {path}")
            checked += 1
    return checked


class OverlapCheck:
    def __init__(self, heldout_prompts: list[str]) -> None:
        self.exact = {normalized_key(prompt) for prompt in heldout_prompts}
        self.tokens = [token_set(prompt) for prompt in heldout_prompts]

    def one(self, text: str) -> str | None:
        if normalized_key(text) in self.exact:
            return "exact"
        tokens = token_set(text)
        if any(near_duplicate(tokens, heldout) for heldout in self.tokens):
            return "near"
        return None

    def any(self, texts: list[str]) -> str | None:
        outcomes = [self.one(text) for text in texts]
        if "exact" in outcomes:
            return "exact"
        if "near" in outcomes:
            return "near"
        return None


def prompt_texts(messages: list[dict[str, str]]) -> list[str]:
    user_texts = [str(message["content"]) for message in messages if message.get("role") == "user"]
    texts = list(dict.fromkeys(user_texts))
    if len(user_texts) > 1:
        texts.append("\n".join(user_texts))
    return texts


def oasst2_prompt_row(row: dict[str, Any]) -> dict[str, Any]:
    messages = [dict(message) for message in row["messages"][:-1]]
    if not messages or row["messages"][-1].get("role") != "assistant" or messages[-1].get("role") != "user":
        raise ValueError(f"oasst2 row {row.get('id')!r} does not end in a user turn plus a reply")
    meta = row["meta"]
    return {
        "id": str(row["id"]),
        "source": "oasst2",
        "messages": messages,
        "meta": {
            "license": meta["license"],
            "dataset": "openassistant-oasst2",
            "revision": OASST2_REVISION,
            "group": meta["group"],
            "source_item": meta["dialogue_id"],
            "tier": meta["tier"],
        },
    }


def clean_question(text: object) -> str:
    return " ".join(str(text).split())


def select_gsm8k_rows(
    rows: list[tuple[int, dict[str, Any]]],
    overlap: OverlapCheck,
    seed: int,
    rows_per_variant: int,
) -> tuple[list[dict[str, Any]], Counter]:
    selected: dict[str, list[tuple[int, str]]] = {"gsm8k-numeric": [], "gsm8k-free": []}
    stats: Counter = Counter()
    for index, row in stable_shuffle(seed, rows, "gsm8k-train-distill"):
        question = clean_question(row["question"])
        if not question:
            stats["empty_question_dropped"] += 1
            continue
        numeric_prompt = f"{question}\n\n{NUMERIC_INSTRUCTION}"
        reason = overlap.any([question, numeric_prompt])
        if reason:
            stats[f"heldout_{reason}_dropped"] += 1
            continue
        source = "gsm8k-numeric" if len(selected["gsm8k-numeric"]) <= len(selected["gsm8k-free"]) else "gsm8k-free"
        if len(selected[source]) < rows_per_variant:
            selected[source].append((index, question))
        if all(len(values) >= rows_per_variant for values in selected.values()):
            break
    missing = {
        source: rows_per_variant - len(values) for source, values in selected.items() if len(values) < rows_per_variant
    }
    if missing:
        raise RuntimeError(f"not enough usable GSM8K train questions: {missing}")

    output = []
    for source in ("gsm8k-numeric", "gsm8k-free"):
        for position, (index, question) in enumerate(selected[source], 1):
            numeric = source == "gsm8k-numeric"
            prompt = f"{question}\n\n{NUMERIC_INSTRUCTION}" if numeric else question
            output.append(
                {
                    "id": f"{source}-{position:06d}",
                    "source": source,
                    "messages": [{"role": "user", "content": prompt}],
                    "meta": {
                        "license": "MIT",
                        "dataset": "gsm8k",
                        "revision": GSM8K_REVISION,
                        "group": f"gsm8k-train-{index:05d}",
                        "source_item": f"gsm8k-train-{index}",
                        "variant": "numeric-only" if numeric else "free-response",
                    },
                }
            )
    stats["selected"] = len(output)
    return output, stats


def source_facts(lock: dict[str, Any], name: str) -> dict[str, str]:
    source = lock["sources"][name]
    return {"license": str(source["license"]), "revision": str(source["revision"])}


def build_prompt_pool(cache: Path, output_dir: Path, seed: int = SEED) -> dict[str, Any]:
    lock_path = Path(__file__).with_name("sources.lock")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    revisions = {
        "openassistant-oasst2": OASST2_REVISION,
        "general-gsm8k": GSM8K_REVISION,
    }
    for name, revision in revisions.items():
        locked = str(lock["sources"][name]["revision"])
        if locked != revision:
            raise ValueError(f"{name} revision constant {revision} does not match sources.lock {locked}")
    raw_dir = cache / "raw"
    checked = ensure_prompt_sources(lock, raw_dir)
    heldout_path = Path(__file__).with_name("general_prompts.jsonl")
    overlap = OverlapCheck(load_heldout_prompts(heldout_path))

    general_rows, selection_stats = general_rows_for_cache(
        [raw_dir / "general" / "oasst2-train.parquet", raw_dir / "general" / "oasst2-validation.parquet"],
        heldout_path,
        OASST2_ROWS,
        seed,
        raw_dir / "nemotron-tokenizer",
        [raw_dir / "general" / "oasst1-train.parquet", raw_dir / "general" / "oasst1-validation.parquet"],
    )
    rows = []
    overlap_counts: Counter = Counter()
    for row in general_rows:
        prompt_row = oasst2_prompt_row(row)
        reason = overlap.any(prompt_texts(prompt_row["messages"]))
        if reason:
            overlap_counts[f"oasst2_heldout_{reason}_dropped"] += 1
            continue
        rows.append(prompt_row)

    gsm8k_rows = list(
        enumerate(parquet.read_table(raw_dir / "general" / "gsm8k-train.parquet", columns=["question"]).to_pylist())
    )
    gsm8k_prompts, gsm8k_stats = select_gsm8k_rows(gsm8k_rows, overlap, seed, GSM8K_ROWS_PER_VARIANT)
    rows.extend(gsm8k_prompts)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_info = write_rows(output_dir / "distill-prompts.jsonl", rows)
    by_source = Counter(row["source"] for row in rows)
    manifest = {
        "schema": 1,
        "seed": seed,
        "source_files_verified": checked,
        "sources": {
            "oasst2": source_facts(lock, "openassistant-oasst2"),
            "gsm8k": source_facts(lock, "general-gsm8k"),
        },
        "counts": {
            "rows": len(rows),
            "by_source": dict(sorted(by_source.items())),
            "oasst2_rows_requested": OASST2_ROWS,
            "oasst2_rows_selected": len(general_rows),
            "gsm8k_rows_per_variant": GSM8K_ROWS_PER_VARIANT,
            **overlap_counts,
            **{f"gsm8k_{key}": value for key, value in sorted(gsm8k_stats.items())},
        },
        "oasst2_selection": selection_stats,
        "output": output_info,
    }
    manifest_info = write_json_document(output_dir / "distill-prompts.manifest.json", manifest)
    manifest["manifest"] = manifest_info
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the base-model replay prompt pool")
    parser.add_argument("--cache", required=True, type=Path, help="cache directory outside the repository")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    manifest = build_prompt_pool(args.cache, args.output_dir, args.seed)
    for source, count in sorted(manifest["counts"]["by_source"].items()):
        print(f"rows {source} {count}")
    output = manifest["output"]
    print(f"file distill-prompts rows={output['rows']} sha256={output['sha256']}")
    print(f"manifest_sha256 {manifest['manifest']['sha256']}")


if __name__ == "__main__":
    main()
