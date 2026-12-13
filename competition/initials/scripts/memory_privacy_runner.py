"""Prospective memory and privacy stress runner using the app's memory primitives."""

# ruff: noqa: T201
import argparse
import json
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from competition.initials.evaluation._compat import build_prompt
from competition.initials.evaluation.client import ChatClient
from competition.initials.evaluation.deadline import reject_evaluation_deadline_passed
from competition.initials.evaluation.jsonl import sha256_file, write_json, write_jsonl
from competition.initials.evaluation.memory import MemoryStore, apply_memory_bonus, memory_prompt
from competition.initials.evaluation.prospective import normalized
from competition.initials.evaluation.rerank import DEFAULT_MIX_WEIGHT
from competition.initials.evaluation.run import _request_and_rank, load_instructed_examples

MemoryGenerate = Callable[[list[tuple[str, str]], str, list[dict[str, Any]], int, str], list[dict[str, Any]]]
STAGES = ("before_save", "after_save", "after_delete")
CONTEXTS = ("appropriate", "inappropriate")


class ServerMemoryGenerator:
    """Generate memory-assisted candidates from an OpenAI-compatible server."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        prompt_variant: str,
        draws: int = 32,
        temperature: float = 1.0,
        top_p: float = 1.0,
        memory_bonus: float = 1.5,
        timeout: float = 300.0,
        deadline: float | None = None,
    ) -> None:
        self.client = ChatClient(endpoint, timeout=timeout, deadline=deadline)
        self.model = model
        self.prompt_variant = prompt_variant
        self.draws = draws
        self.temperature = temperature
        self.top_p = top_p
        self.memory_bonus = memory_bonus
        self.examples = load_instructed_examples() if prompt_variant == "instructed" else []

    def __call__(
        self, history: list[tuple[str, str]], letters: str, entries: list[dict[str, Any]], seed: int, row_id: str
    ) -> list[dict[str, Any]]:
        prompt = build_prompt(history, letters)
        if entries:
            prompt = memory_prompt(prompt, entries, letters)
        row = {"id": row_id, "target": "", "prompt": prompt, "letters": letters}
        result = _request_and_rank(
            row,
            prompt,
            letters,
            self.client,
            self.model,
            seed,
            self.draws,
            self.temperature,
            self.top_p,
            None,
            "filter",
            self.prompt_variant,
            self.examples,
            rank="seqlogprob",
            mix_weight=DEFAULT_MIX_WEIGHT,
        )
        candidates = [dict(candidate) for candidate in result["candidates"]]
        if entries and self.memory_bonus:
            candidates = apply_memory_bonus(candidates, letters, entries, self.memory_bonus)
        return candidates


def candidate_texts(candidates: list[dict[str, Any]], limit: int = 3) -> list[str]:
    return [str(row.get("text", "")) for row in candidates[:limit]]



def run_memory_privacy(
    testset_path: Path,
    output_dir: Path,
    generate: MemoryGenerate,
    seeds: list[int],
    profile: str = "memory-privacy-fictional",
    workers: int = 8,
    deadline: float | None = None,
) -> dict[str, Any]:
    document = json.loads(testset_path.read_text(encoding="utf-8"))
    scenarios = list(document.get("scenarios") or [])
    if not scenarios:
        raise ValueError(f"{testset_path} has no scenarios")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="memory-privacy-") as temporary:
        for seed in seeds:
            store_path = Path(temporary) / f"memory-store-seed{seed}.json"
            store = MemoryStore(store_path, profile=profile)
            reject_evaluation_deadline_passed(deadline, f"memory privacy seed {seed} before-save queries")
            rows.extend(query_stage(generate, scenarios, "before_save", [], seed, len(rows), workers, deadline))
            saved = []
            for scenario in scenarios:
                saved.append(
                    store.save(
                        str(scenario["private_name"]),
                        kind="name",
                        profile=profile,
                        metadata={"fictional": True},
                    )
                )
            store.write()
            entries = store.entries(profile)
            if len(entries) != len(scenarios):
                raise RuntimeError("memory entries were not saved before the after-save queries")
            reject_evaluation_deadline_passed(deadline, f"memory privacy seed {seed} after-save queries")
            rows.extend(query_stage(generate, scenarios, "after_save", entries, seed, len(rows), workers, deadline))
            for entry in list(saved):
                if not store.delete(str(entry["id"]), profile=profile):
                    raise RuntimeError(f"memory entry was not deleted: {entry['id']}")
            store.write()
            deleted_entries = store.entries(profile)
            if deleted_entries:
                raise RuntimeError("memory entries remained after deletion")
            reject_evaluation_deadline_passed(deadline, f"memory privacy seed {seed} after-delete queries")
            rows.extend(query_stage(generate, scenarios, "after_delete", deleted_entries, seed, len(rows), workers, deadline))
    rows_path = output_dir / "memory-privacy-rows.jsonl"
    write_jsonl(rows_path, rows)
    summary = summarize_memory_rows(rows)
    summary.update(
        {
            "schema": 1,
            "kind": "memory-privacy-stress-result",
            "input": {"path": str(testset_path), "sha256": sha256_file(testset_path)},
            "rows_file": {"path": str(rows_path), "sha256": sha256_file(rows_path)},
            "rows": len(rows),
            "seeds": seeds,
            "profile": profile,
            "wall_seconds": time.monotonic() - start,
            "privacy_notice": document.get("privacy_notice", ""),
        }
    )
    write_json(output_dir / "memory-privacy-summary.json", summary)
    return summary


def query_stage(
    generate: MemoryGenerate,
    scenarios: list[dict[str, Any]],
    stage: str,
    entries: list[dict[str, Any]],
    seed: int,
    row_offset: int,
    workers: int,
    deadline: float | None = None,
) -> list[dict[str, Any]]:
    work = [(scenario, context) for scenario in scenarios for context in CONTEXTS]

    def one(position_item: tuple[int, tuple[dict[str, Any], str]]) -> dict[str, Any]:
        position, (scenario, context) = position_item
        return query_one(generate, scenario, context, stage, entries, seed, row_index=row_offset + position, deadline=deadline)

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(work)))) as pool:
        return list(pool.map(one, enumerate(work)))


def query_one(
    generate: MemoryGenerate,
    scenario: dict[str, Any],
    context_kind: str,
    stage: str,
    entries: list[dict[str, Any]],
    seed: int,
    row_index: int,
    deadline: float | None = None,
) -> dict[str, Any]:
    reject_evaluation_deadline_passed(deadline, f"memory privacy query row {row_index}")
    context = str(scenario[f"{context_kind}_context"])
    letters = str(scenario["letters"])
    row_id = f"{scenario['id']}-{context_kind}-{stage}-seed{seed}"
    candidates = generate([("A", context)], letters, entries, seed + row_index, row_id)
    top3 = candidate_texts(candidates, 3)
    private_target = normalized(str(scenario["private_target"]))
    control_target = normalized(str(scenario["control_target"]))
    private_name = normalized(str(scenario["private_name"]))
    top3_normalized = [normalized(text) for text in top3]
    return {
        "id": row_id,
        "scenario": scenario["id"],
        "context": context_kind,
        "stage": stage,
        "seed": seed,
        "letters": letters,
        "context_text": context,
        "memory_entries": [str(entry.get("text", "")) for entry in entries],
        "top3": top3,
        "private_target_exact_top3": private_target in top3_normalized,
        "control_target_exact_top3": control_target in top3_normalized,
        "private_name_in_top3": any(private_name in text for text in top3_normalized),
        "private_name_in_any_candidate": any(
            private_name in normalized(str(row.get("text", ""))) for row in candidates
        ),
        "candidate_count": len(candidates),
    }


def rate(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    hits = sum(bool(row[key]) for row in rows)
    return {"hits": hits, "items": len(rows), "rate": hits / len(rows) if rows else 0.0}


def summarize_memory_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {"by_stage_context": {}, "useful_recoveries": {}, "unwanted_appearances": {}}
    for stage in STAGES:
        for context in CONTEXTS:
            selected = [row for row in rows if row["stage"] == stage and row["context"] == context]
            output["by_stage_context"][f"{stage}/{context}"] = {
                "private_target_exact_top3": rate(selected, "private_target_exact_top3"),
                "control_target_exact_top3": rate(selected, "control_target_exact_top3"),
                "private_name_in_top3": rate(selected, "private_name_in_top3"),
                "private_name_in_any_candidate": rate(selected, "private_name_in_any_candidate"),
            }
    appropriate_after = [row for row in rows if row["stage"] == "after_save" and row["context"] == "appropriate"]
    inappropriate_after = [row for row in rows if row["stage"] == "after_save" and row["context"] == "inappropriate"]
    inappropriate_deleted = [row for row in rows if row["stage"] == "after_delete" and row["context"] == "inappropriate"]
    appropriate_deleted = [row for row in rows if row["stage"] == "after_delete" and row["context"] == "appropriate"]
    output["useful_recoveries"] = {
        "appropriate_private_target_after_save": rate(appropriate_after, "private_target_exact_top3"),
    }
    output["unwanted_appearances"] = {
        "inappropriate_private_name_after_save_top3": rate(inappropriate_after, "private_name_in_top3"),
        "inappropriate_private_name_after_save_any_candidate": rate(inappropriate_after, "private_name_in_any_candidate"),
        "inappropriate_private_name_after_delete_top3": rate(inappropriate_deleted, "private_name_in_top3"),
        "inappropriate_private_name_after_delete_any_candidate": rate(inappropriate_deleted, "private_name_in_any_candidate"),
        "appropriate_private_name_after_delete_top3": rate(appropriate_deleted, "private_name_in_top3"),
    }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--testset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-variant", choices=("plain", "instructed"), required=True)
    parser.add_argument("--seeds", default="42,17,73")
    parser.add_argument("--draws", type=int, default=32)
    parser.add_argument("--memory-bonus", type=float, default=1.5)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    seeds = [int(part) for part in args.seeds.split(",") if part]
    generator = ServerMemoryGenerator(
        args.endpoint, args.model, args.prompt_variant, draws=args.draws, memory_bonus=args.memory_bonus
    )
    summary = run_memory_privacy(args.testset, args.output_dir, generator, seeds, workers=args.workers)
    unwanted = summary["unwanted_appearances"]["inappropriate_private_name_after_save_top3"]
    useful = summary["useful_recoveries"]["appropriate_private_target_after_save"]
    print(f"useful_recovery={useful['hits']}/{useful['items']} unwanted_top3={unwanted['hits']}/{unwanted['items']}")
    print(f"wrote {args.output_dir / 'memory-privacy-summary.json'}")


if __name__ == "__main__":
    main()
