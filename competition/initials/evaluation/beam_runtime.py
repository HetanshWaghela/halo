"""In-process exact-beam evaluation used by grid runs."""

import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import torch

from competition.initials.scripts.beam_eval import base_scores, candidate_rows, load_model_and_tokenizer, ranked_rows

from ._compat import replace_prompt_letters
from .beam_search import constrained_beam_search
from .corrections import simulate_monotone_correction, summarize_correction_items
from .decoding import decode_counts, max_tokens_for_letters
from .jsonl import sha256_file, sha256_text, write_json, write_jsonl
from .letter_fsa import LetterFSA
from .memory import MemoryStore, memory_prompt, row_memory_entries, search_word_bonuses, write_memory_evaluation_store
from .panels import relabel_rows, training_texts_from_files
from .repair import (
    exact_alpha_slots,
    first_wrong_alpha_run,
    letters_with_spelled_words,
    simulate_strategy1,
    spelled_word_actions,
)
from .rerank import pool_for_item, pool_summary
from .run import (
    _agreement,
    _messages,
    _sampler,
    agreement_summary,
    load_instructed_examples,
    load_rows,
    repair_summary,
    write_panel_manifest,
)
from .scoring import exact_at_k, score_item, summarize_scores
from .slip import SlipLetterFSA, candidate_confidence, merge_beam_candidates, slip_alignment, slip_supported
from .text_units import normalize_words

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
BASE_REVISION = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"


class EvaluationDeadlineExceeded(RuntimeError):
    """The job-level evaluation deadline fired."""


def reject_evaluation_deadline_passed(deadline: float | None, phase: str) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise EvaluationDeadlineExceeded(f"evaluation hard time cap fired before {phase}")


@dataclass(frozen=True)
class BeamOptions:
    beam_width: int = 32
    base_prior: float = 0.0
    prompt_variant: str = "plain"
    repair_words: int = 0
    repair_sim: str = "none"
    repair_max_steps: int = 0
    correction_sim: str = "none"
    correction_max_steps: int = 3
    memory_mode: str = "none"
    memory_bonus: float = 0.0
    memory_store: str = ""
    slip: str = "off"
    slip_threshold: float = -0.684
    slip_penalty: float = 3.05
    slip_beam_width: int = 16


class BeamSession:
    """A loaded model and tokenizer shared across beam grid entries."""

    def __init__(self, tokenizer: Any, model: Any, device: torch.device, system: str) -> None:
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        self.system = system
        self.fsa = LetterFSA(tokenizer)
        self.slip_fsa = SlipLetterFSA(tokenizer)

    @classmethod
    def load(
        cls,
        adapter: Path | None,
        system: str,
        device: torch.device | str = "cuda",
        base_model: str = BASE_MODEL,
        revision: str = BASE_REVISION,
    ) -> "BeamSession":
        device = torch.device(device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is requested for beam evaluation but is not available")
        tokenizer, model = load_model_and_tokenizer(base_model, revision, adapter, device)
        return cls(tokenizer, model, device, system)

    def close(self) -> None:
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def prompt_ids_for_messages(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(rendered, add_special_tokens=False)


def annotate_slip_candidates(
    candidates: list[dict[str, Any]],
    slip_by_text: dict[str, tuple[int, Any]],
    penalty: float,
) -> list[dict[str, Any]]:
    """Attach tier metadata and subtract the slip penalty once from the final rank score."""
    for candidate in candidates:
        tier, edit = slip_by_text.get(normalize_words(str(candidate["text"])), (0, None))
        candidate["search_tier"] = tier
        if tier == 1:
            candidate["seqlogprob"] = float(candidate["seqlogprob"]) - float(penalty)
            candidate["slip_penalty"] = float(penalty)
        if edit is not None:
            candidate["slip_edit"] = edit.as_dict()
    return sorted(candidates, key=lambda row: (-float(row["seqlogprob"]), int(row["first_draw"]), str(row["text"])))


def beam_prompt_ids(tokenizer: Any, prompt: str, prompt_variant: str, examples: list[dict[str, str]]) -> list[int]:
    return prompt_ids_for_messages(tokenizer, _messages(prompt, prompt_variant, examples))


def beam_request(
    row: dict[str, Any],
    prompt: str,
    constraint_letters: str,
    session: BeamSession,
    options: BeamOptions,
    examples: list[dict[str, str]],
    exact_slots: set[int] | frozenset[int] | None = None,
    banned_texts: set[str] | frozenset[str] | None = None,
    memory_entries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    if memory_entries and options.memory_mode in {"prompt", "both"}:
        prompt = memory_prompt(prompt, memory_entries, constraint_letters)
    ids = beam_prompt_ids(session.tokenizer, prompt, options.prompt_variant, examples)
    max_tokens = max_tokens_for_letters(constraint_letters)
    word_bonuses = ()
    if memory_entries and options.memory_mode in {"bonus", "both"} and options.memory_bonus:
        word_bonuses = search_word_bonuses(constraint_letters, memory_entries, float(options.memory_bonus))
    beam, stats = constrained_beam_search(
        session.model,
        session.tokenizer,
        ids,
        constraint_letters,
        options.beam_width,
        max_tokens,
        fsa=session.fsa,
        device=session.device,
        return_stats=True,
        exact_slots=exact_slots,
        banned_texts=banned_texts,
        word_bonuses=word_bonuses,
    )
    confidence = float("-inf")
    if beam:
        confidence = candidate_confidence(beam[0].logprob, max(1, len(beam[0].token_ids) - 1))
    forgiving: list[Any] = []
    forgiving_stats = {
        "prompt_tokens": 0,
        "forward_tokens": 0,
        "candidate_token_visits": 0,
        "steps": 0,
        "finished": 0,
    }
    slip_triggered = (
        options.slip == "on"
        and slip_supported(constraint_letters, exact_slots)
        and confidence < float(options.slip_threshold)
    )
    if slip_triggered:
        forgiving, forgiving_stats = constrained_beam_search(
            session.model,
            session.tokenizer,
            ids,
            constraint_letters,
            options.slip_beam_width,
            max_tokens + 1,
            fsa=session.slip_fsa,
            device=session.device,
            return_stats=True,
            exact_slots=exact_slots,
            banned_texts=banned_texts,
            word_bonuses=word_bonuses,
        )
    merged = merge_beam_candidates(beam, forgiving, constraint_letters, 0.0)
    beam_rows = [candidate for candidate, _tier in merged]
    slip_by_text = {
        normalize_words(candidate.text): (tier, slip_alignment(constraint_letters, candidate.text))
        for candidate, tier in merged
    }
    base_logprobs = None
    base_info: dict[str, Any] = {"requests": 0, "candidates": 0, "wall_seconds": 0.0}
    if options.base_prior:
        base_logprobs, base_info = base_scores(session.model, session.tokenizer, prompt, beam_rows, session.device)
    candidates = candidate_rows(beam_rows, base_logprobs, options.base_prior)
    candidates = annotate_slip_candidates(candidates, slip_by_text, options.slip_penalty)
    memory_match_count = sum(1 for row in candidates if row.get("memory_matches"))
    ranked = ranked_rows(candidates)
    pool = pool_for_item(candidates, row["target"], [], ranked)
    wall = time.monotonic() - started
    return {
        "draws": [],
        "ranked": ranked,
        "candidates": candidates,
        "target_index": int(pool["target_index"]),
        "pool": pool,
        "scoring": {
            "model": session.system,
            "requests": 0,
            "batches": 0,
            "candidates": len(candidates),
            "prompt_tokens": int(stats["prompt_tokens"]),
            "completion_tokens": int(stats["forward_tokens"]) - int(stats["prompt_tokens"]),
            "total_tokens": int(stats["forward_tokens"]),
            "wall_seconds": wall,
        },
        "base_scoring": base_info,
        "rank": {
            "mode": "seqlogprob",
            "mix_weight": 1.0,
            "fallback_to_freq": False,
            "score_candidates": False,
            "base_prior_weight": options.base_prior,
            "memory_mode": options.memory_mode,
            "memory_bonus": options.memory_bonus,
            "memory_candidates": memory_match_count,
        },
        "decode": {
            "mode": "beam",
            "letter_mismatches": 0,
            "filter_fallback": False,
            "slip": {
                "enabled": options.slip == "on" and slip_supported(constraint_letters, exact_slots),
                "triggered": slip_triggered,
                "strict_confidence": confidence,
                "threshold": float(options.slip_threshold),
                "penalty": float(options.slip_penalty),
                "forgiving_candidates": len(forgiving),
            },
        },
        "request": {
            "requests": 0,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "prompt_tokens_rendered": len(ids),
            "effective_prompt_sha256": sha256_text(prompt),
        },
        "agreement": {"first_votes": 0, "draws": 0, "band": "fewer"},
        "payload_seed": 0,
        "max_tokens": max_tokens,
        "beam": {
            "beam_width": options.beam_width,
            "max_new_tokens": max_tokens,
            "steps": int(stats["steps"]),
            "finished_sequences": int(stats["finished"]),
            "returned_candidates": len(candidates),
            "tokens_processed": int(stats["forward_tokens"]) + int(forgiving_stats["forward_tokens"]),
            "prompt_tokens": int(stats["prompt_tokens"]),
            "candidate_token_visits": int(stats["candidate_token_visits"])
            + int(forgiving_stats["candidate_token_visits"]),
            "wall_seconds": wall,
            "slip": {
                "beam_width": options.slip_beam_width if slip_triggered else 0,
                "steps": int(forgiving_stats["steps"]),
                "finished_sequences": int(forgiving_stats["finished"]),
                "candidate_token_visits": int(forgiving_stats["candidate_token_visits"]),
            },
        },
    }


def add_strategy1_repair_sim(
    item: dict[str, Any],
    row: dict[str, Any],
    initial_ranked: list[dict[str, Any]],
    session: BeamSession,
    options: BeamOptions,
    examples: list[dict[str, str]],
    max_steps: int,
) -> None:
    initial_texts = [str(entry["text"]) for entry in initial_ranked]
    runs = {}
    response_cache: dict[tuple[str, tuple[int, ...]], list[str]] = {}
    cache_stats = {"hits": 0, "misses": 0}
    for k in (3, 5):
        calls = [0]

        def query(
            spelled_letters: str,
            locked_slots: set[int] | None = None,
            k: int = k,
            calls: list[int] = calls,
        ) -> list[str]:
            cache_key = (spelled_letters, tuple(sorted(locked_slots or ())))
            if cache_key in response_cache:
                cache_stats["hits"] += 1
                return list(response_cache[cache_key])
            calls[0] += 1
            cache_stats["misses"] += 1
            repair_prompt = replace_prompt_letters(row["prompt"], spelled_letters)
            exact_slots = exact_alpha_slots(row["letters"], locked_slots)
            response = beam_request(
                row, repair_prompt, spelled_letters, session, options, examples, exact_slots=exact_slots
            )
            ranked_texts = [str(entry["text"]) for entry in response["ranked"]]
            response_cache[cache_key] = ranked_texts
            return list(ranked_texts)

        runs[f"top{k}"] = simulate_strategy1(
            row["target"],
            row["letters"],
            initial_texts,
            query,
            lambda target, candidate: normalize_words(target) == normalize_words(candidate),
            k,
            max_steps,
            exact_slots=True,
        )
    item["repair_sim"] = {
        "strategy": "strategy1",
        "max_steps": max_steps,
        "runs": runs,
        "shared_prompt_cache": cache_stats,
    }


def add_monotone_correction_sim(
    item: dict[str, Any],
    row: dict[str, Any],
    initial_ranked: list[dict[str, Any]],
    session: BeamSession,
    options: BeamOptions,
    examples: list[dict[str, str]],
    max_steps: int,
    memory_entries: list[dict[str, Any]] | None = None,
) -> None:
    initial_texts = [str(entry["text"]) for entry in initial_ranked]
    response_cache: dict[tuple[str, tuple[int, ...], tuple[str, ...]], list[str]] = {}
    cache_stats = {"hits": 0, "misses": 0}

    def query(
        spelled_letters: str,
        exact_alpha: set[int] | None = None,
        rejected: set[str] | None = None,
    ) -> list[str]:
        exact_slots = exact_alpha_slots(row["letters"], exact_alpha)
        banned = tuple(sorted(rejected or ()))
        cache_key = (spelled_letters, tuple(sorted(exact_slots)), banned)
        if cache_key in response_cache:
            cache_stats["hits"] += 1
            return list(response_cache[cache_key])
        cache_stats["misses"] += 1
        repair_prompt = replace_prompt_letters(row["prompt"], spelled_letters)
        response = beam_request(
            row,
            repair_prompt,
            spelled_letters,
            session,
            options,
            examples,
            exact_slots=exact_slots,
            banned_texts=set(rejected or ()),
            memory_entries=memory_entries,
        )
        ranked_texts = [str(entry["text"]) for entry in response["ranked"]]
        response_cache[cache_key] = ranked_texts
        return list(ranked_texts)

    result = simulate_monotone_correction(
        row["target"],
        row["letters"],
        initial_texts,
        query,
        max_steps,
    )
    result["shared_prompt_cache"] = cache_stats
    result["searches"] = cache_stats["misses"]
    item["correction_sim"] = result


def generate_beam_item(
    row: dict[str, Any],
    session: BeamSession,
    seed: int,
    options: BeamOptions,
    examples: list[dict[str, str]],
    memory_entries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    memory_kwargs = {"memory_entries": memory_entries} if memory_entries is not None else {}
    result = beam_request(row, row["prompt"], row["letters"], session, options, examples, **memory_kwargs)
    item: dict[str, Any] = {
        "id": row["id"],
        "system": session.system,
        "seed": seed,
        "group": row["group"],
        "source": row["source"],
        "split": row["split"],
        "noise": row["noise"],
        "wording": row["wording"],
        "near_duplicate": bool(row.get("near_duplicate", False)),
        "letters": row["letters"],
        "prompt_sha256": sha256_text(row["prompt"]),
        "target_sha256": sha256_text(row["target"]),
        "sampler": {
            "draws": 0,
            "beam_width": options.beam_width,
            "exact_constraint": True,
            "probability_renormalised": False,
            "max_tokens_rule": "letter symbols plus extra digit characters plus 16, at least 40",
            "seed": seed,
        },
        "max_tokens": result["max_tokens"],
        "decode": result["decode"],
        "draws": [],
        "ranked": result["ranked"],
        "candidates": result["candidates"],
        "target_index": result["target_index"],
        "pool": result["pool"],
        "scoring": result["scoring"],
        "base_scoring": result["base_scoring"],
        "rank": result["rank"],
        "agreement": result["agreement"],
        "draw_request": result["request"],
        "beam": result["beam"],
    }
    if options.repair_sim == "strategy1":
        add_strategy1_repair_sim(item, row, result["ranked"], session, options, examples, options.repair_max_steps)
    if options.correction_sim == "monotone":
        add_monotone_correction_sim(
            item,
            row,
            result["ranked"],
            session,
            options,
            examples,
            options.correction_max_steps,
            memory_entries=memory_entries,
        )
    if options.repair_words:
        initial_ranked = result["ranked"]
        current_ranked = initial_ranked
        revealed: dict[int, str] = {}
        rounds = []
        repaired = result
        stop_reason = "max_words"
        for step in range(1, options.repair_words + 1):
            if exact_at_k(row["target"], current_ranked, 3):
                stop_reason = "target_in_top3"
                break
            candidate = str(current_ranked[0]["text"]) if current_ranked else ""
            wrong = first_wrong_alpha_run(row["target"], candidate, set(revealed))
            if wrong is None:
                stop_reason = "no_repairable_difference"
                break
            revealed[wrong.index] = wrong.word
            repair_letters = letters_with_spelled_words(row["letters"], revealed)
            repair_prompt = replace_prompt_letters(row["prompt"], repair_letters)
            exact_slots = exact_alpha_slots(row["letters"], set(revealed))
            repaired = beam_request(
                row, repair_prompt, repair_letters, session, options, examples, exact_slots=exact_slots
            )
            current_ranked = repaired["ranked"]
            rounds.append(
                {
                    "step": step,
                    "word_index": wrong.index,
                    "word": wrong.word,
                    "extra_letter_actions": spelled_word_actions(wrong.word),
                    "letters": repair_letters,
                    "constraint_letters": row["letters"],
                    "prompt_sha256": sha256_text(repair_prompt),
                    "draws": [],
                    "ranked": repaired["ranked"],
                    "candidates": repaired["candidates"],
                    "target_index": repaired["target_index"],
                    "pool": repaired["pool"],
                    "agreement": repaired["agreement"],
                    "beam": repaired["beam"],
                }
            )
        if exact_at_k(row["target"], current_ranked, 3):
            stop_reason = "target_in_top3"
        item["repair"] = {
            "requested_words": options.repair_words,
            "rounds": rounds,
            "extra_letter_actions": sum(int(round_["extra_letter_actions"]) for round_ in rounds),
            "initial_ranked": initial_ranked,
            "stop_reason": stop_reason,
        }
        item["ranked"] = current_ranked
        item["candidates"] = repaired["candidates"] if rounds else result["candidates"]
        item["target_index"] = repaired["target_index"] if rounds else result["target_index"]
        item["pool"] = repaired["pool"] if rounds else result["pool"]
        item["agreement"] = _agreement([], current_ranked)
    item["scores"] = score_item(row["target"], item["ranked"])
    return item


def failed_beam_item(
    row: dict[str, Any],
    session: BeamSession,
    seed: int,
    options: BeamOptions,
    error: Exception,
    wall: float,
) -> dict[str, Any]:
    ranked: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    pool = pool_for_item(candidates, row["target"], [], ranked)
    max_tokens = max_tokens_for_letters(row["letters"])
    item = {
        "id": row["id"],
        "system": session.system,
        "seed": seed,
        "group": row["group"],
        "source": row["source"],
        "split": row["split"],
        "noise": row["noise"],
        "wording": row["wording"],
        "near_duplicate": bool(row.get("near_duplicate", False)),
        "letters": row["letters"],
        "prompt_sha256": sha256_text(row["prompt"]),
        "target_sha256": sha256_text(row["target"]),
        "sampler": {
            "draws": 0,
            "beam_width": options.beam_width,
            "exact_constraint": True,
            "probability_renormalised": False,
            "max_tokens_rule": "letter symbols plus extra digit characters plus 16, at least 40",
            "seed": seed,
        },
        "max_tokens": max_tokens,
        "decode": {"mode": "beam", "letter_mismatches": 0, "filter_fallback": False},
        "draws": [],
        "ranked": ranked,
        "candidates": candidates,
        "target_index": -1,
        "pool": pool,
        "scoring": {
            "model": session.system,
            "requests": 0,
            "batches": 0,
            "candidates": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "wall_seconds": wall,
        },
        "base_scoring": {"requests": 0, "candidates": 0, "wall_seconds": 0.0},
        "rank": {
            "mode": "seqlogprob",
            "mix_weight": 1.0,
            "fallback_to_freq": False,
            "score_candidates": False,
            "base_prior_weight": options.base_prior,
            "memory_mode": options.memory_mode,
            "memory_bonus": options.memory_bonus,
            "memory_candidates": 0,
        },
        "agreement": {"first_votes": 0, "draws": 0, "band": "fewer"},
        "draw_request": {
            "requests": 0,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "prompt_tokens_rendered": 0,
        },
        "payload_seed": 0,
        "beam": {
            "beam_width": options.beam_width,
            "max_new_tokens": max_tokens,
            "steps": 0,
            "finished_sequences": 0,
            "returned_candidates": 0,
            "tokens_processed": 0,
            "prompt_tokens": 0,
            "candidate_token_visits": 0,
            "wall_seconds": wall,
        },
        "failed": True,
        "error": repr(error),
    }
    item["scores"] = score_item(row["target"], ranked)
    return item


def write_beam_panel_output(
    rows: list[dict[str, Any]],
    all_rows: list[dict[str, Any]],
    items: list[dict[str, Any]],
    panel: dict[str, Any],
    output_dir: Path,
    session: BeamSession,
    seed: int,
    options: BeamOptions,
    training_files: list[Path],
    training_recipe: str | None,
    data_version: str,
    processed_manifest_sha256: str,
    input_sha256: str,
    input_rows: int,
    row_limit: int | None,
    wording: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    panel_manifest = write_panel_manifest(
        output_dir,
        str(panel["panel"]),
        Path(panel["path"]),
        input_sha256,
        all_rows,
        rows,
        training_files,
        training_recipe,
        data_version,
        processed_manifest_sha256,
    )
    raw_items = []
    for item in items:
        raw_item = dict(item)
        raw_item.pop("scores", None)
        raw_items.append(raw_item)
    raw_path = output_dir / "per-item.jsonl"
    write_jsonl(raw_path, raw_items)
    scored_path = output_dir / "scored-items.jsonl"
    write_jsonl(scored_path, items)
    sampler = _sampler(seed, 0, 1.0, 1.0, None, 0.0)
    sampler.update(
        {
            "beam_width": options.beam_width,
            "exact_constraint": True,
            "probability_renormalised": False,
        }
    )
    token_limits = [int(item["max_tokens"]) for item in items]
    sampler["max_tokens"] = {
        "min": min(token_limits),
        "median": median(token_limits),
        "max": max(token_limits),
    }
    failed_rows = [
        {"position": position, "id": item["id"], "error": str(item["error"])}
        for position, item in enumerate(items, 1)
        if item.get("failed")
    ]
    summary = {
        "schema": 1,
        "split": panel["panel"],
        "model": session.system,
        "seed": seed,
        "input": {"path": str(panel["path"]), "sha256": input_sha256, "rows": len(rows)},
        "selection": {"wording": wording or "all", "max_items": row_limit},
        "training_labels": {
            "recipe": panel_manifest["recipe"],
            "files": panel_manifest["training_files"],
            "label_source": panel_manifest["label_source"],
        },
        "data": panel_manifest["data"],
        "sampler": sampler,
        "prompt": {
            "variant": options.prompt_variant,
            "example_source_ids": [example["source_id"] for example in load_instructed_examples()]
            if options.prompt_variant == "instructed"
            else [],
        },
        "decode": decode_counts(items, "beam"),
        "failed_rows": {"count": len(failed_rows), "rows": failed_rows},
        "rank": {
            "mode": "seqlogprob",
            "mix_weight": 1.0,
            "score_candidates": False,
            "score_base": bool(options.base_prior),
            "base_prior_weight": options.base_prior,
        },
        "pool": pool_summary(items),
        "repair": repair_summary(items, rows, options.repair_words),
        "correction": summarize_correction_items(items),
        "memory": {
            "mode": options.memory_mode,
            "bonus": options.memory_bonus,
            "rows_with_memory_candidates": sum(
                bool(any(candidate.get("memory_matches") for candidate in item.get("candidates", [])))
                for item in items
            ),
            "store_sha256": sha256_file(output_dir / "memory-store.json")
            if (output_dir / "memory-store.json").is_file()
            else (
                sha256_file(Path(options.memory_store))
                if options.memory_store and Path(options.memory_store).is_file()
                else ""
            ),
        },
        "agreement": agreement_summary(items),
        "run": {"batch_size": 1, "workers": 1, "timeout": 0.0},
        "artifacts": {
            "per_item_sha256": sha256_file(raw_path),
            "scored_items_sha256": sha256_file(scored_path),
            "panel_manifest_sha256": sha256_file(output_dir / "panel-manifest.json"),
        },
        "scores": summarize_scores(items),
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def evaluate_beam_panel(
    panel: dict[str, Any],
    output_dir: Path,
    session: BeamSession,
    seed: int,
    options: BeamOptions,
    row_limit: int | None,
    wording: str,
    training_files: list[Path],
    training_recipe: str | None,
    data_version: str,
    processed_manifest_sha256: str,
    deadline: float | None = None,
) -> dict[str, Any]:
    input_sha256 = sha256_file(Path(panel["path"]))
    if input_sha256 != str(panel["sha256"]).lower():
        raise ValueError(f"hash mismatch for {panel['path']}: expected {panel['sha256']}, got {input_sha256}")
    rows = load_rows(Path(panel["path"]))
    if training_files:
        rows = relabel_rows(rows, training_texts_from_files(training_files))
    all_rows = list(rows)
    if wording:
        rows = [row for row in rows if row["wording"] == wording]
    if row_limit is not None:
        rows = rows[:row_limit]
    if not rows:
        raise ValueError(f"no evaluation rows for {panel['panel']}")
    examples = load_instructed_examples() if options.prompt_variant == "instructed" else []
    memory_store = None
    if options.memory_mode != "none":
        output_dir.mkdir(parents=True, exist_ok=True)
        embedded = any(isinstance((row.get("meta") or {}).get("memory"), dict) for row in rows)
        store_path = output_dir / "memory-store.json"
        if embedded:
            write_memory_evaluation_store(rows, store_path)
        elif options.memory_store:
            store_path = Path(options.memory_store)
        else:
            raise ValueError("memory modes require embedded row memory or a memory_store JSON file")
        if not Path(store_path).is_file():
            raise ValueError(f"memory store does not exist: {store_path}")
        memory_store = MemoryStore(Path(store_path))
    items = []
    for position, row in enumerate(rows, 1):
        reject_evaluation_deadline_passed(deadline, f"{panel['panel']} row {position}/{len(rows)}")
        started = time.monotonic()
        try:
            memory_entries = row_memory_entries(memory_store, row) if memory_store is not None else None
            item = generate_beam_item(row, session, seed, options, examples, memory_entries=memory_entries)
            reject_evaluation_deadline_passed(deadline, f"{panel['panel']} row {position}/{len(rows)} completion")
        except EvaluationDeadlineExceeded:
            raise
        except Exception as error:  # noqa: BLE001 - one bad row must not forfeit the rest of a paid panel
            wall = time.monotonic() - started
            traceback.print_exc()
            item = failed_beam_item(row, session, seed, options, error, wall)
            print(
                f"beam_panel_row_failed={panel['panel']} row={position}/{len(rows)} id={row['id']} "
                f"wall_seconds={wall:.3f} error={error!r}",
                flush=True,
            )
        else:
            wall = time.monotonic() - started
            print(
                f"beam_panel={panel['panel']} row={position}/{len(rows)} id={row['id']} wall_seconds={wall:.3f}",
                flush=True,
            )
        items.append(item)
    return write_beam_panel_output(
        rows,
        all_rows,
        items,
        panel,
        output_dir,
        session,
        seed,
        options,
        training_files,
        training_recipe,
        data_version,
        processed_manifest_sha256,
        input_sha256,
        len(all_rows),
        row_limit,
        wording,
    )
