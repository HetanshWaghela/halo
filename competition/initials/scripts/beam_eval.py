"""Evaluate exact-scoring letter-constrained beam search on one panel."""

# ruff: noqa: T201
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

try:
    from competition.initials.evaluation.beam_search import (
        batched_sequence_logprobs,
        combine_base_prior,
        constrained_beam_search,
    )
    from competition.initials.evaluation.decoding import max_tokens_for_letters
    from competition.initials.evaluation.jsonl import sha256_file, sha256_text, write_json
    from competition.initials.evaluation.letter_fsa import LetterFSA
    from competition.initials.evaluation.rerank import target_index
    from competition.initials.evaluation.run import load_rows
    from competition.initials.evaluation.scoring import score_item, summarize_scores
    from competition.initials.evaluation.text_units import word_count
except ImportError:
    from evaluation.beam_search import batched_sequence_logprobs, combine_base_prior, constrained_beam_search
    from evaluation.decoding import max_tokens_for_letters
    from evaluation.jsonl import sha256_file, sha256_text, write_json
    from evaluation.letter_fsa import LetterFSA
    from evaluation.rerank import target_index
    from evaluation.run import load_rows
    from evaluation.scoring import score_item, summarize_scores
    from evaluation.text_units import word_count

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
REVISION = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"
BEAM_WIDTHS = {16, 32, 64}


def parse_beam_widths(text: str) -> list[int]:
    try:
        widths = [int(part.strip()) for part in text.split(",") if part.strip()]
    except ValueError as error:
        raise ValueError("beam widths must be a comma-separated list of integers") from error
    if not widths or any(width not in BEAM_WIDTHS for width in widths):
        raise ValueError("beam widths must be drawn from {16, 32, 64}")
    return sorted(set(widths))


def prompt_ids(tokenizer: Any, prompt: str) -> list[int]:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(rendered, add_special_tokens=False)


def prompt_without_letters(prompt: str) -> str:
    marker = "\nLetters: "
    if marker not in prompt:
        raise ValueError("panel prompt has no Letters line")
    return prompt.rsplit(marker, 1)[0].rstrip()


def select_rows(rows: list[dict[str, Any]], selection: str, limit: int, seed: int) -> list[dict[str, Any]]:
    if selection == "all":
        selected = list(rows)
    elif selection == "tm1-plan":
        new_rows = [row for row in rows if row.get("wording") == "new"]
        short = [row for row in new_rows if word_count(str(row["target"])) <= 8]
        long = [row for row in new_rows if 9 <= word_count(str(row["target"])) <= 20]
        rng = random.Random(seed)
        if len(short) < 100 or len(long) < 100:
            raise ValueError(f"tm1-plan needs at least 100 rows per length bucket, got {len(short)} and {len(long)}")
        selected = sorted(rng.sample(short, 100) + rng.sample(long, 100), key=lambda row: str(row["id"]))
    else:
        raise ValueError("selection must be all or tm1-plan")
    if limit:
        selected = selected[:limit]
    return selected


def load_model_and_tokenizer(
    base_model: str,
    revision: str,
    adapter: str | Path | None,
    device: torch.device | str,
) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(base_model, revision=revision)
    kwargs: dict[str, Any] = {"revision": revision, "dtype": torch.bfloat16}
    device = torch.device(device)
    if torch.cuda.is_available() and device.type == "cuda":
        kwargs["device_map"] = {"": device.index if device.index is not None else 0}
    base = AutoModelForImageTextToText.from_pretrained(base_model, **kwargs)
    if adapter:
        from peft import PeftModel  # noqa: PLC0415 - only needed when an adapter is requested

        model = PeftModel.from_pretrained(base, str(adapter))
    else:
        model = base
    if device.type == "cpu":
        model = model.to(device)
    model.eval()
    return tokenizer, model


def load_peft_model(args: argparse.Namespace) -> tuple[Any, Any]:
    return load_model_and_tokenizer(args.base_model, args.revision, args.adapter, args.device)


def base_completion_ids(tokenizer: Any, text: str) -> list[int]:
    """Tokenize a finished sentence canonically for the no-letters base prior."""
    ids = tokenizer.encode(text + "<turn|>", add_special_tokens=False)
    end_id = tokenizer.convert_tokens_to_ids("<turn|>")
    if not isinstance(end_id, int) or end_id < 0 or not ids or ids[-1] != end_id:
        raise RuntimeError("tokenizer did not encode the base-prior end-of-turn token")
    return [int(token) for token in ids]


def base_scores(
    model: Any,
    tokenizer: Any,
    prompt: str,
    candidates: list[Any],
    device: torch.device,
) -> tuple[list[float], dict[str, Any]]:
    start = time.monotonic()
    ids = prompt_ids(tokenizer, prompt_without_letters(prompt))
    completions = [base_completion_ids(tokenizer, str(candidate.text)) for candidate in candidates]
    disable = getattr(model, "disable_adapter", None)
    if callable(disable):
        with disable():
            scores = batched_sequence_logprobs(model, ids, completions, device=device)
    else:
        scores = batched_sequence_logprobs(model, ids, completions, device=device)
    wall = time.monotonic() - start
    completion = sum(len(token_ids) for token_ids in completions)
    prompt_total = len(ids) * len(candidates)
    return scores, {
        "model": "base-adapter-disabled",
        "prompt": "conversation only; Letters line removed",
        "completion_tokenization": "canonical decoded sentence plus <turn|>",
        "candidates": len(candidates),
        "batches": sum(
            math.ceil(sum(1 for token_ids in completions if len(token_ids) == length) / 8)
            for length in {len(token_ids) for token_ids in completions}
        ),
        "prompt_tokens": prompt_total,
        "completion_tokens": completion,
        "total_tokens": prompt_total + completion,
        "wall_seconds": wall,
    }


def candidate_rows(
    beam_candidates: list[Any],
    base_logprobs: list[float] | None,
    base_prior: float,
) -> list[dict[str, Any]]:
    rows = []
    for index, candidate in enumerate(beam_candidates):
        model_logprob = getattr(candidate, "model_logprob", None)
        adapter_logprob = float(candidate.logprob if model_logprob is None else model_logprob)
        memory_credit = float(getattr(candidate, "memory_credit", 0.0))
        rank_score = adapter_logprob
        row: dict[str, Any] = {
            "text": candidate.text,
            "count": 1,
            "first_draw": index,
            "tokens": 0,
            "logprob": 0.0,
            "seqlogprob": adapter_logprob,
            "sequence_count": 1,
            "beam_tokens": len(candidate.token_ids),
            "beam_token_ids": list(candidate.token_ids),
        }
        if base_logprobs is not None:
            base_logprob = float(base_logprobs[index])
            rank_score = combine_base_prior(adapter_logprob, base_logprob, base_prior)
            row["adapter_seqlogprob"] = adapter_logprob
            row["base_logprob"] = base_logprob
            row["base_prior_weight"] = base_prior
        if memory_credit:
            row["model_seqlogprob"] = adapter_logprob
            row["memory_credit"] = memory_credit
            row["memory_matches"] = list(getattr(candidate, "memory_matches", ()) or ())
            rank_score += memory_credit
        row["seqlogprob"] = rank_score
        rows.append(row)
    rows.sort(key=lambda row: (-float(row["seqlogprob"]), int(row["first_draw"]), str(row["text"])))
    return rows


def ranked_rows(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for candidate in candidates:
        row = {
            "text": str(candidate["text"]),
            "votes": 1,
            "letter_fit": 0,
            "first_draw": int(candidate["first_draw"]),
        }
        for field in ("search_tier", "slip_edit"):
            if field in candidate:
                row[field] = candidate[field]
        rows.append(row)
    return rows


def evaluate_width(
    rows: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    fsa: LetterFSA,
    beam_width: int,
    output_dir: Path,
    system: str,
    base_prior: float,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    scored_path = output_dir / "scored-items.jsonl"
    items = []
    started = time.monotonic()
    with scored_path.open("w", encoding="utf-8") as handle:
        for position, row in enumerate(rows, 1):
            row_started = time.monotonic()
            ids = prompt_ids(tokenizer, str(row["prompt"]))
            max_new_tokens = max_tokens_for_letters(str(row["letters"]))
            beam, stats = constrained_beam_search(
                model,
                tokenizer,
                ids,
                str(row["letters"]),
                beam_width,
                max_new_tokens,
                fsa=fsa,
                device=device,
                return_stats=True,
            )
            base_logprobs = None
            base_info: dict[str, Any] = {
                "model": "base-adapter-disabled",
                "candidates": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "wall_seconds": 0.0,
            }
            if base_prior:
                base_logprobs, base_info = base_scores(model, tokenizer, str(row["prompt"]), beam, device)
            candidates = candidate_rows(beam, base_logprobs, base_prior)
            ranked = ranked_rows(candidates)
            target_position = target_index(candidates, str(row["target"]))
            wall = time.monotonic() - row_started
            search = {
                "beam_width": beam_width,
                "max_new_tokens": max_new_tokens,
                "steps": int(stats["steps"]),
                "finished_sequences": int(stats["finished"]),
                "returned_candidates": len(candidates),
                "tokens_processed": int(stats["forward_tokens"]),
                "prompt_tokens": int(stats["prompt_tokens"]),
                "candidate_token_visits": int(stats["candidate_token_visits"]),
                "wall_seconds": wall,
            }
            item = {
                "id": row["id"],
                "group": row["group"],
                "source": row["source"],
                "split": row["split"],
                "system": system,
                "seed": seed,
                "letters": row["letters"],
                "wording": row["wording"],
                "noise": row["noise"],
                "near_duplicate": row["near_duplicate"],
                "prompt_sha256": sha256_text(str(row["prompt"])),
                "target_sha256": sha256_text(str(row["target"])),
                "draws": [],
                "ranked": ranked,
                "candidates": candidates,
                "target_index": target_position,
                "pool": {
                    "samples": 0,
                    "letter_valid_samples": len(candidates),
                    "letter_mismatch_samples": 0,
                    "unique_candidates": len(candidates),
                    "target_in_pool": target_position >= 0,
                    "target_in_top3": 0 <= target_position < 3,
                    "target_in_pool_not_top3": target_position >= 3,
                    "target_index": target_position,
                },
                "scores": score_item(str(row["target"]), ranked),
                "scoring": {
                    "model": system,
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
                    "base_prior_weight": base_prior,
                },
                "decode": {"mode": "beam", "letter_mismatches": 0, "filter_fallback": False},
                "sampler": {
                    "draws": 0,
                    "beam_width": beam_width,
                    "exact_constraint": True,
                    "probability_renormalised": False,
                    "max_tokens_rule": "letter symbols plus extra digit characters plus 16, at least 40",
                    "seed": seed,
                },
                "agreement": {"first_votes": 0, "draws": 0, "band": "fewer"},
                "max_tokens": max_new_tokens,
                "beam": search,
                "tokens_processed": int(stats["forward_tokens"]),
                "wall_seconds": wall,
            }
            line = json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
            handle.write(line)
            handle.flush()
            items.append(item)
            print(
                f"row={position}/{len(rows)} id={row['id']} beam={beam_width} "
                f"tokens_processed={stats['forward_tokens']} wall_seconds={wall:.3f}",
                flush=True,
            )
    summary = summarize_scores(items)
    summary.update(
        {
            "beam_width": beam_width,
            "rows": len(items),
            "wall_seconds": time.monotonic() - started,
            "tokens_processed": sum(int(item["tokens_processed"]) for item in items),
            "scored_items": str(scored_path),
        }
    )
    write_json(output_dir / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--beam-widths", default="16,32,64")
    parser.add_argument("--rows", type=int, default=0)
    parser.add_argument("--selection", choices=("all", "tm1-plan"), default="all")
    parser.add_argument("--base-prior", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--system", default="")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    try:
        widths = parse_beam_widths(args.beam_widths)
        if args.base_prior < 0.0 or args.base_prior > 1.0 or not math.isfinite(args.base_prior):
            raise ValueError("--base-prior must be in [0, 1]")
        all_rows = load_rows(args.panel)
        rows = select_rows(all_rows, args.selection, args.rows, args.seed)
        if not rows:
            raise ValueError("no rows selected")
        tokenizer, model = load_peft_model(args)
        fsa = LetterFSA(tokenizer)
        device = torch.device(args.device)
        system = args.system or (Path(args.adapter).name if args.adapter else "base")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "panel": str(args.panel),
            "panel_sha256": sha256_file(args.panel),
            "input_rows": len(all_rows),
            "selected_rows": len(rows),
            "selection": args.selection,
            "beam_widths": widths,
            "base_model": args.base_model,
            "revision": args.revision,
            "adapter": str(args.adapter) if args.adapter else None,
            "system": system,
            "base_prior": args.base_prior,
            "seed": args.seed,
        }
        write_json(args.output_dir / "beam-manifest.json", manifest)
        for width in widths:
            evaluate_width(
                rows,
                model,
                tokenizer,
                fsa,
                width,
                args.output_dir / f"beam-{width}",
                system,
                args.base_prior,
                device,
                args.seed,
            )
        return 0
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
