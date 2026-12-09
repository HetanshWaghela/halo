"""Build unused GSM8K train prompts for verified arithmetic replay."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

from competition.initials.data.build import sha256_file, write_json_document, write_rows
from competition.initials.data.build_general_prompts import GSM8K_REVISION, gold_number
from competition.initials.data.distill_prompts import (
    NUMERIC_INSTRUCTION,
    OverlapCheck,
    build_prompt_pool,
    clean_question,
    ensure_prompt_sources,
    source_facts,
)
from competition.initials.data.general import load_heldout_prompts, normalized_key
from competition.initials.data.noise import stable_shuffle
from competition.initials.evaluation.jsonl import read_jsonl

SEED = 42
GSM8K_SOURCES = ("gsm8k-numeric", "gsm8k-free")


def ensure_distill_prompts(cache: Path, output_dir: Path, path: Path | None, seed: int) -> Path:
    if path is not None:
        if not path.is_file():
            raise FileNotFoundError(f"distill prompt file not found: {path}")
        return path
    default = output_dir / "distill-prompts.jsonl"
    if not default.is_file():
        build_prompt_pool(cache, output_dir, seed)
    return default


def distill_gsm8k_groups(path: Path) -> tuple[set[str], Counter]:
    groups = set()
    counts: Counter = Counter()
    for row in read_jsonl(path):
        source = str(row.get("source"))
        if source not in GSM8K_SOURCES:
            continue
        group = str((row.get("meta") or {}).get("group") or "")
        if not group:
            raise ValueError(f"{path}: GSM8K row {row.get('id')!r} has no group")
        groups.add(group)
        counts[source] += 1
    return groups, counts


def arithmetic_check_rows(path: Path) -> list[dict[str, Any]]:
    return [
        row
        for row in read_jsonl(path)
        if row.get("category") == "arithmetic" and str((row.get("meta") or {}).get("source")) == "gsm8k"
    ]


def bare_question(prompt: str) -> str:
    suffix = "\n\n" + NUMERIC_INSTRUCTION
    if prompt.endswith(suffix):
        return prompt[: -len(suffix)]
    return prompt


def check_values(rows: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    ids = {str((row.get("meta") or {}).get("source_item")) for row in rows}
    texts = {normalized_key(bare_question(str(row["prompt"]))) for row in rows}
    return ids, texts


def select_questions(
    rows: list[tuple[int, dict[str, Any]]],
    used_groups: set[str],
    overlap: OverlapCheck,
    eval_texts: set[str],
    seed: int,
) -> tuple[list[dict[str, Any]], Counter]:
    selected = []
    stats: Counter = Counter()
    for index, row in stable_shuffle(seed, rows, "gsm8k-verified-train"):
        group = f"gsm8k-train-{index:05d}"
        if group in used_groups:
            stats["distill_group_dropped"] += 1
            continue
        question = clean_question(row["question"])
        if not question:
            stats["empty_question_dropped"] += 1
            continue
        numeric_prompt = f"{question}\n\n{NUMERIC_INSTRUCTION}"
        if normalized_key(question) in eval_texts:
            stats["eval_text_dropped"] += 1
            continue
        reason = overlap.any([question, numeric_prompt])
        if reason:
            stats[f"heldout_{reason}_dropped"] += 1
            continue
        selected.append(
            {
                "index": index,
                "group": group,
                "source_item": f"gsm8k-train-{index}",
                "question": question,
                "answer": gold_number(str(row["answer"])),
            }
        )
    stats["questions_selected"] = len(selected)
    return selected, stats


def prompt_rows(questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for position, item in enumerate(questions, 1):
        for numeric in (True, False):
            variant = "numeric-only" if numeric else "free-response"
            source = "gsm8k-numeric" if numeric else "gsm8k-free"
            prompt = item["question"]
            if numeric:
                prompt = f"{prompt}\n\n{NUMERIC_INSTRUCTION}"
            rows.append(
                {
                    "id": f"gsm8k-verified-{'numeric' if numeric else 'free'}-{position:06d}",
                    "source": source,
                    "messages": [{"role": "user", "content": prompt}],
                    "answer": item["answer"],
                    "scoring": "numeric" if numeric else "last_numeric",
                    "meta": {
                        "license": "MIT",
                        "dataset": "gsm8k",
                        "revision": GSM8K_REVISION,
                        "group": item["group"],
                        "source_item": item["source_item"],
                        "variant": variant,
                    },
                }
            )
    return rows


def eval_overlap(rows: list[dict[str, Any]], check_rows: list[dict[str, Any]]) -> dict[str, int]:
    eval_ids, eval_texts = check_values(check_rows)
    row_ids = set()
    row_texts = set()
    for row in rows:
        row_ids.add(str((row.get("meta") or {}).get("source_item")))
        row_texts.add(normalized_key(bare_question(str(row["messages"][-1]["content"]))))
    return {
        "id_overlap": len(row_ids & eval_ids),
        "text_overlap": len(row_texts & eval_texts),
    }


def build_gsm8k_pool(
    cache: Path,
    output_dir: Path,
    seed: int = SEED,
    distill_path: Path | None = None,
) -> dict[str, Any]:
    lock_path = Path(__file__).with_name("sources.lock")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if str(lock["sources"]["general-gsm8k"]["revision"]) != GSM8K_REVISION:
        raise ValueError("general-gsm8k revision constant does not match sources.lock")
    raw_dir = cache / "raw"
    checked = ensure_prompt_sources(lock, raw_dir)
    distill_file = ensure_distill_prompts(cache, output_dir, distill_path, seed)
    used_groups, distill_counts = distill_gsm8k_groups(distill_file)

    heldout_path = Path(__file__).with_name("general_prompts.jsonl")
    check_rows = arithmetic_check_rows(heldout_path)
    if not check_rows:
        raise ValueError(f"{heldout_path} contains no GSM8K arithmetic rows")
    _eval_ids, eval_texts = check_values(check_rows)
    bare_eval_questions = [bare_question(str(row["prompt"])) for row in check_rows]
    overlap = OverlapCheck([*load_heldout_prompts(heldout_path), *bare_eval_questions])

    train_rows = list(
        enumerate(
            parquet.read_table(raw_dir / "general" / "gsm8k-train.parquet", columns=["question", "answer"]).to_pylist()
        )
    )
    questions, selection_stats = select_questions(train_rows, used_groups, overlap, eval_texts, seed)
    rows = prompt_rows(questions)
    disjoint = eval_overlap(rows, check_rows)
    if disjoint["id_overlap"] or disjoint["text_overlap"]:
        raise RuntimeError(f"GSM8K pool overlaps the general check: {disjoint}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_info = write_rows(output_dir / "gsm8k-prompts.jsonl", rows)
    by_source = Counter(row["source"] for row in rows)
    manifest = {
        "schema": 1,
        "seed": seed,
        "source_files_verified": checked,
        "sources": {"gsm8k": source_facts(lock, "general-gsm8k")},
        "distill_prompts": {
            "path": str(distill_file),
            "sha256": sha256_file(distill_file),
            "gsm8k_rows": sum(distill_counts.values()),
            "gsm8k_rows_by_source": dict(sorted(distill_counts.items())),
            "gsm8k_groups": len(used_groups),
        },
        "counts": {
            "train_rows": len(train_rows),
            "questions": len(questions),
            "rows": len(rows),
            "by_source": dict(sorted(by_source.items())),
            "eval_disjoint": disjoint,
            **{f"selection_{key}": value for key, value in sorted(selection_stats.items())},
        },
        "output": output_info,
    }
    manifest_info = write_json_document(output_dir / "gsm8k-prompts.manifest.json", manifest)
    manifest["manifest"] = manifest_info
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unused GSM8K train prompts for verified replay")
    parser.add_argument("--cache", required=True, type=Path, help="cache directory outside the repository")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--distill-prompts", type=Path)
    args = parser.parse_args()
    manifest = build_gsm8k_pool(args.cache, args.output_dir, args.seed, args.distill_prompts)
    print(f"questions {manifest['counts']['questions']}")
    for source, count in sorted(manifest["counts"]["by_source"].items()):
        print(f"rows {source} {count}")
    output = manifest["output"]
    print(f"file gsm8k-prompts rows={output['rows']} sha256={output['sha256']}")
    print(f"manifest_sha256 {manifest['manifest']['sha256']}")


if __name__ == "__main__":
    main()
