"""Run the locked first-letter evaluation through an OpenAI-compatible server."""

# ruff: noqa: T201
import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from typing import Any

if os.environ.get("INITIALS_OFFLINE") == "1":
    # Only for runs whose model files are already cached; a clean image must be free to download them.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from ._compat import build_instructed_messages, replace_prompt_letters
from .client import ChatClient, completion_choice_text, completion_choices
from .decoding import (
    DECODE_MODES,
    decode_counts,
    draws_for_ranking,
    letters_match,
    letters_regex,
    max_tokens_for_letters,
    visible_ranked_candidates,
)
from .jsonl import read_jsonl, sha256_file, sha256_text, write_json, write_jsonl
from .panels import relabel_rows, training_texts_from_files
from .repair import first_wrong_alpha_run, letters_with_spelled_words, simulate_strategy1, spelled_word_actions
from .rerank import (
    DEFAULT_MIX_WEIGHT,
    RUN_RANK_MODES,
    SECOND_PASS_RANK_MODES,
    SEQLOGPROB_RANK_MODES,
    candidates_from_draws,
    parse_rank_mode,
    pool_for_item,
    pool_summary,
    rank_candidates,
    score_base_candidates,
    validate_rank_decode,
)
from .rerank import (
    score_candidates as score_candidate_pool,
)
from .scoring import exact_at_k, rank_draws, score_item, summarize_scores
from .seqlogprob import candidates_from_sequences, require_raw_logprobs, sampled_sequence
from .server import managed_server
from .text_units import normalize_words

DRAW_COUNT = 8
TEMPERATURE = 0.7
TOP_P = 0.9
MAX_TOKENS = 40
PROMPT_VARIANTS = ("plain", "instructed")
BASE_MODEL_NAME = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
BASE_MODEL_REVISION = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"
INSTRUCTED_EXAMPLES_PATH = Path(__file__).with_name("instructed_examples.json")


def _model_slug(model: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", model.strip("/"))
    return slug.strip("-") or "model"


def _letters_from_prompt(prompt: str) -> str:
    marker = "\nLetters: "
    if marker not in prompt:
        raise ValueError("row meta has no letters field and the prompt has no Letters line")
    return prompt.rsplit(marker, 1)[1].strip()


def load_rows(input_path: Path, answers_path: Path | None = None) -> list[dict[str, Any]]:
    answers: dict[str, str] = {}
    if answers_path:
        for row in read_jsonl(answers_path):
            answer = row.get("answer", row.get("sentence", row.get("target")))
            if row.get("id") and isinstance(answer, str):
                answers[str(row["id"])] = answer
    rows = []
    seen: set[str] = set()
    for index, row in enumerate(read_jsonl(input_path), 1):
        row_id = str(row.get("id", f"row-{index}"))
        if row_id in seen:
            raise ValueError(f"duplicate row id {row_id!r}")
        seen.add(row_id)
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages or messages[0].get("role") != "user":
            raise ValueError(f"{input_path}:{index}: first message must be the user prompt")
        prompt = str(messages[0].get("content", ""))
        target = None
        if len(messages) > 1 and messages[-1].get("role") == "assistant":
            target = str(messages[-1].get("content", ""))
        elif row_id in answers:
            target = answers[row_id]
        if not prompt or not target:
            raise ValueError(f"{input_path}:{index}: prompt or target is missing")
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        letters = str(meta.get("letters") or _letters_from_prompt(prompt))
        rows.append(
            {
                "id": row_id,
                "prompt": prompt,
                "target": target,
                "letters": letters,
                "group": str(meta.get("group", row_id)),
                "pair": str(meta.get("pair", "")),
                "source": str(meta.get("source", "unknown")),
                "split": str(meta.get("split", "unknown")),
                "noise": str(meta.get("noise", "unknown")),
                "wording": str(meta.get("wording", "unknown")),
                "near_duplicate": bool(meta.get("near_duplicate", False)),
                "meta": dict(meta),
            }
        )
    return rows


def load_prepared_input(cache: Path, split: str) -> tuple[Path, str]:
    prepared_path = cache / "prepared.json"
    if not prepared_path.is_file():
        raise FileNotFoundError(f"{prepared_path} does not exist; run python -m evaluation.prepare first")
    prepared = json.loads(prepared_path.read_text(encoding="utf-8"))
    entry = prepared.get("splits", {}).get(split)
    if not isinstance(entry, dict):
        raise ValueError(f"prepared manifest has no split {split!r}")
    path = Path(str(entry["path"]))
    expected = str(entry["sha256"])
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"hash mismatch for {path}: expected {expected}, got {actual}")
    return path, actual


def load_instructed_examples(path: Path = INSTRUCTED_EXAMPLES_PATH) -> list[dict[str, str]]:
    examples = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(examples, list) or len(examples) != 4:
        raise ValueError(f"{path} must contain exactly four worked examples")
    for index, example in enumerate(examples, 1):
        if example.get("split") != "train":
            raise ValueError(f"{path}: example {index} is not from the training split")
        for field in ("source_id", "prompt", "answer"):
            if not isinstance(example.get(field), str) or not example[field]:
                raise ValueError(f"{path}: example {index} has no non-empty {field}")
    return examples


def _label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "rows": len(rows),
        "new": sum(1 for row in rows if row.get("wording") == "new"),
        "repeated": sum(1 for row in rows if row.get("wording") == "repeated"),
        "near_duplicate": sum(1 for row in rows if row.get("near_duplicate")),
        "strict": sum(1 for row in rows if row.get("wording") == "new" and not row.get("near_duplicate")),
    }


def _training_file_info(paths: list[Path]) -> list[dict[str, Any]]:
    info = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"training file not found: {path}")
        info.append({"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size})
    return info


def write_panel_manifest(
    output_dir: Path,
    split: str,
    input_path: Path,
    input_sha256: str,
    all_rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    training_files: list[Path],
    training_recipe: str | None,
    data_version: str = "unknown",
    processed_manifest_sha256: str = "",
) -> dict[str, Any]:
    recipe: dict[str, Any] = (
        {"status": "known", "value": training_recipe}
        if training_recipe
        else {
            "status": "unknown",
            "note": "the evaluated model's recipe is unknown; labels use the training files listed here",
        }
    )
    if training_recipe and Path(training_recipe).is_file():
        recipe["sha256"] = sha256_file(Path(training_recipe))
    manifest = {
        "schema": 1,
        "panel": split,
        "input": {"path": str(input_path), "sha256": input_sha256, "rows": len(all_rows)},
        "selected_rows": len(selected_rows),
        "recipe": recipe,
        "training_files": _training_file_info(training_files),
        "data": {"version": data_version, "manifest_sha256": processed_manifest_sha256},
        "label_source": "training_files" if training_files else "input_rows",
        "label_counts": {"input": _label_counts(all_rows), "selected": _label_counts(selected_rows)},
    }
    write_json(output_dir / "panel-manifest.json", manifest)
    return manifest


def _sampler(
    seed: int, draws: int, temperature: float, top_p: float, top_k: int | None, min_p: float = 0.0
) -> dict[str, Any]:
    sampler = {
        "draws": draws,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "max_tokens_rule": "letter symbols plus extra digit characters plus 16, at least 40",
        "seed": seed,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    if min_p:
        sampler["min_p"] = min_p
    return sampler


def _messages(prompt: str, variant: str, examples: list[dict[str, str]]) -> list[dict[str, str]]:
    if variant == "plain":
        return [{"role": "user", "content": prompt}]
    if variant == "instructed":
        return build_instructed_messages(prompt, examples)
    raise ValueError(f"unknown prompt variant {variant!r}")


def _payload(
    model: str,
    messages: list[dict[str, str]],
    seed: int,
    draws: int,
    temperature: float,
    top_p: float,
    top_k: int | None,
    regex_pattern: str | None = None,
    max_tokens: int = MAX_TOKENS,
    min_p: float = 0.0,
    sequence_logprobs: bool = False,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "n": draws,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
        "return_prompt_text": True,
        "return_token_ids": True,
    }
    if top_k is not None:
        payload["top_k"] = top_k
    if min_p:
        payload["min_p"] = min_p
    if sequence_logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 0
    if regex_pattern is not None:
        payload["structured_outputs"] = {"regex": regex_pattern}
    return payload


def _draw_limit_error(error: RuntimeError) -> bool:
    message = str(error).lower()
    return "n" in message and any(word in message for word in ("max", "exceed", "invalid", "greater"))


def completion_draws(
    client: ChatClient, payload: dict[str, Any], expected: int, strict_single_request: bool = False
) -> tuple[list[str], dict[str, Any]]:
    """Ask for all draws in one response, optionally refusing any short first response."""
    prompt_text = None
    prompt_token_ids = None
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    choice_records: list[Any] = []

    def remember(response: dict[str, Any]) -> None:
        nonlocal prompt_text, prompt_token_ids
        if prompt_text is None and isinstance(response.get("prompt_text"), str):
            prompt_text = response["prompt_text"]
        if prompt_token_ids is None and isinstance(response.get("prompt_token_ids"), list):
            prompt_token_ids = response["prompt_token_ids"]
        response_usage = response.get("usage", {})
        for key in usage:
            usage[key] += int(response_usage.get(key, 0) or 0)

    def request_info(requests: int, batch_size: int) -> dict[str, Any]:
        template_kwargs = payload.get("chat_template_kwargs") if isinstance(payload.get("chat_template_kwargs"), dict) else {}
        return {
            "requests": requests,
            "batched": requests > 1,
            "batch_size": batch_size,
            "seed": int(payload.get("seed", 0) or 0),
            "requested_draws": int(payload.get("n", expected) or expected),
            "temperature": float(payload.get("temperature", 0.0) or 0.0),
            "top_p": float(payload.get("top_p", 0.0) or 0.0),
            "thinking_off": template_kwargs.get("enable_thinking") is False,
            "prompt_text": prompt_text,
            "prompt_token_ids": prompt_token_ids,
            "usage": usage,
            "choice_records": choice_records,
        }

    try:
        response = client.chat_completion(payload)
        remember(response)
        choices = completion_choices(response)
        texts = [completion_choice_text(choice) for choice in choices]
        choice_records.extend(choices)
        requests = 1
    except RuntimeError as error:
        if strict_single_request or expected <= 8 or not _draw_limit_error(error):
            raise
        texts = []
        requests = 0
    if strict_single_request:
        if len(texts) != expected:
            raise RuntimeError(f"server returned {len(texts)} choices in the first response, expected exactly {expected}")
        for position, choice in enumerate(choices):
            if not isinstance(choice, dict) or choice.get("index") != position:
                raise RuntimeError("server choice indexes are not exactly 0 through the final draw in response order")
            if not str(choice.get("finish_reason") or ""):
                raise RuntimeError("server returned a choice without finish metadata")
        return texts, request_info(1, expected)
    if len(texts) > expected:
        raise RuntimeError(f"server returned {len(texts)} draws, expected at most {expected}")
    batch_size = max(1, min(8, len(texts) or 8))
    while len(texts) < expected:
        requests += 1
        if requests > expected + 1:
            raise RuntimeError(f"server kept returning incomplete draw batches after {requests - 1} requests")
        missing = expected - len(texts)
        retry = dict(payload)
        retry["n"] = min(batch_size, missing)
        retry["seed"] = int(payload.get("seed", 0) or 0) + requests
        response = client.chat_completion(retry)
        remember(response)
        choices = completion_choices(response)
        part = [completion_choice_text(choice) for choice in choices]
        if not part:
            raise RuntimeError("server returned an empty draw batch")
        if len(part) > retry["n"]:
            raise RuntimeError(f"server returned {len(part)} draws in a batch of {retry['n']}")
        texts.extend(part)
        choice_records.extend(choices)
    return texts, request_info(requests, batch_size if requests > 1 else expected)


def _agreement(draws: list[str], ranked: list[dict[str, Any]]) -> dict[str, Any]:
    votes = int(ranked[0]["votes"]) if ranked else 0
    if votes and votes == len(draws):
        band = "all"
    elif votes >= 4:
        band = "four_or_more"
    else:
        band = "fewer"
    return {"first_votes": votes, "draws": len(draws), "band": band}


def _request_and_rank(
    row: dict[str, Any],
    prompt: str,
    constraint_letters: str,
    client: ChatClient,
    served_model: str,
    seed: int,
    draws_count: int,
    temperature: float,
    top_p: float,
    top_k: int | None,
    decode: str,
    prompt_variant: str,
    examples: list[dict[str, str]],
    rank: str = "freq",
    mix_weight: float = DEFAULT_MIX_WEIGHT,
    score_base: bool = False,
    base_model: str | None = None,
    score_candidates_requested: bool = False,
    min_p: float = 0.0,
    record_finish_reasons: bool = False,
    strict_single_request: bool = False,
) -> dict[str, Any]:
    pattern = letters_regex(constraint_letters) if decode == "regex" else None
    max_tokens = max_tokens_for_letters(constraint_letters)
    sequence_logprobs = rank in SEQLOGPROB_RANK_MODES
    payload = _payload(
        served_model,
        _messages(prompt, prompt_variant, examples),
        seed,
        draws_count,
        temperature,
        top_p,
        top_k,
        pattern,
        max_tokens,
        min_p,
        sequence_logprobs,
    )
    try:
        draws, request_info = completion_draws(client, payload, draws_count, strict_single_request=strict_single_request)
    except RuntimeError as error:
        raise RuntimeError(f"{row['id']}: {error}") from error
    if len(draws) != draws_count:
        raise RuntimeError(f"{row['id']}: server returned {len(draws)} draws, expected {draws_count}")
    ranked_draws, filter_fallback = draws_for_ranking(draws, constraint_letters, decode)
    decode_info: dict[str, Any] = {
        "mode": decode,
        "letter_mismatches": sum(1 for draw in draws if not letters_match(draw, constraint_letters)),
        "filter_fallback": filter_fallback,
    }
    if pattern is not None:
        decode_info["regex_sha256"] = sha256_text(pattern)
    legacy_ranked = rank_draws(ranked_draws, constraint_letters)
    choice_records = request_info.pop("choice_records", [])
    if sequence_logprobs:
        if len(choice_records) != len(draws):
            raise RuntimeError(f"{row['id']}: server choices do not align with returned draws")
        sequences = [sampled_sequence(choice, index) for index, choice in enumerate(choice_records)]
        candidates = candidates_from_sequences(sequences, constraint_letters)
    else:
        candidates = candidates_from_draws(draws, constraint_letters)
    scoring: dict[str, Any] = {"requests": 0, "candidates": 0, "wall_seconds": 0.0}
    base_scoring: dict[str, Any] = {"requests": 0, "candidates": 0, "wall_seconds": 0.0}
    scoring_enabled = bool(score_candidates_requested or score_base or rank in SECOND_PASS_RANK_MODES)
    if candidates and scoring_enabled:
        prompt_text = request_info.get("prompt_text")
        prompt_token_ids = request_info.get("prompt_token_ids")
        if not isinstance(prompt_text, str) or not isinstance(prompt_token_ids, list):
            raise RuntimeError(f"{row['id']}: server did not return the rendered prompt needed for scoring")
        try:
            scoring = score_candidate_pool(
                client.base_url, served_model, prompt_text, prompt_token_ids, candidates, client.timeout
            )
            scoring.pop("wall_seconds", None)
            if score_base:
                base_name = base_model or BASE_MODEL_NAME
                if base_name == served_model:
                    for candidate in candidates:
                        candidate["base_logprob"] = candidate["logprob"]
                    base_scoring = dict(scoring)
                    base_scoring["model"] = base_name
                    base_scoring["copied_from_tuned"] = True
                else:
                    base_scoring = score_base_candidates(
                        client.base_url, base_name, prompt_text, prompt_token_ids, candidates, client.timeout
                    )
                    base_scoring.pop("wall_seconds", None)
        except RuntimeError as error:
            raise RuntimeError(f"{row['id']}: candidate scoring failed: {error}") from error
    rank_fallback = False
    if rank == "freq":
        ranked = legacy_ranked
    elif candidates:
        ranked = rank_candidates(candidates, rank, mix_weight)
    else:
        ranked = legacy_ranked
        rank_fallback = True
    visible_ranked = visible_ranked_candidates(ranked, constraint_letters, decode)
    if len(visible_ranked) != len(ranked):
        decode_info["display_suppressed_candidates"] = len(ranked) - len(visible_ranked)
    ranked = visible_ranked
    pool = pool_for_item(candidates, row["target"], draws, ranked)
    finish_reasons = [str(choice.get("finish_reason", "")) if isinstance(choice, dict) else "" for choice in choice_records]
    public_request = dict(request_info)
    prompt_text = public_request.pop("prompt_text", None)
    prompt_token_ids = public_request.pop("prompt_token_ids", None)
    if isinstance(prompt_text, str):
        public_request["rendered_prompt_sha256"] = sha256_text(prompt_text)
    if isinstance(prompt_token_ids, list):
        public_request["prompt_tokens_rendered"] = len(prompt_token_ids)
    if record_finish_reasons or strict_single_request:
        public_request["finish_reasons"] = finish_reasons
    return {
        "draws": draws,
        "ranked": ranked,
        "candidates": candidates,
        "target_index": int(pool["target_index"]),
        "pool": pool,
        "scoring": scoring,
        "base_scoring": base_scoring,
        "rank": {
            "mode": rank,
            "mix_weight": mix_weight,
            "fallback_to_freq": rank_fallback,
            "score_candidates": scoring_enabled,
        },
        "decode": decode_info,
        "request": public_request,
        "agreement": _agreement(draws, ranked),
        "payload_seed": seed,
        "max_tokens": max_tokens,
    }


# Strategy 1 repair simulation hook: the rest of generation is unchanged.
def _add_strategy1_repair_sim(
    item: dict[str, Any],
    row: dict[str, Any],
    initial_ranked: list[dict[str, Any]],
    client: ChatClient,
    served_model: str,
    seed: int,
    sampler: dict[str, Any],
    decode: str,
    prompt_variant: str,
    examples: list[dict[str, str]],
    max_steps: int,
) -> None:
    initial_texts = [str(entry["text"]) for entry in initial_ranked]
    runs = {}
    response_cache: dict[str, list[str]] = {}
    cache_stats = {"hits": 0, "misses": 0}
    for k in (3, 5):
        calls = [0]

        def query(spelled_letters: str, k: int = k, calls: list[int] = calls) -> list[str]:
            if spelled_letters in response_cache:
                cache_stats["hits"] += 1
                return list(response_cache[spelled_letters])
            calls[0] += 1
            cache_stats["misses"] += 1
            repair_prompt = replace_prompt_letters(row["prompt"], spelled_letters)
            response = _request_and_rank(
                row,
                repair_prompt,
                spelled_letters,
                client,
                served_model,
                seed + calls[0],
                int(sampler["draws"]),
                float(sampler["temperature"]),
                float(sampler["top_p"]),
                sampler["top_k"],
                decode,
                prompt_variant,
                examples,
                min_p=float(sampler.get("min_p", 0.0)),
            )
            ranked_texts = [str(entry["text"]) for entry in response["ranked"]]
            response_cache[spelled_letters] = ranked_texts
            return list(ranked_texts)

        runs[f"top{k}"] = simulate_strategy1(
            row["target"],
            row["letters"],
            initial_texts,
            query,
            lambda target, candidate: normalize_words(target) == normalize_words(candidate),
            k,
            max_steps,
        )
    item["repair_sim"] = {
        "strategy": "strategy1",
        "max_steps": max_steps,
        "runs": runs,
        "shared_prompt_cache": cache_stats,
    }


def _generate_one(
    row: dict[str, Any],
    client: ChatClient,
    served_model: str,
    model_label: str,
    seed: int,
    decode: str,
    sampler: dict[str, Any],
    prompt_variant: str,
    examples: list[dict[str, str]],
    repair_words: int,
    rank: str = "freq",
    mix_weight: float = DEFAULT_MIX_WEIGHT,
    score_base: bool = False,
    base_model: str | None = None,
    score_candidates_requested: bool = False,
    repair_sim: str = "none",
    repair_max_steps: int = 0,
    record_wall_seconds: bool = False,
    record_finish_reasons: bool = False,
    strict_single_request: bool = False,
) -> dict[str, Any]:
    min_p = float(sampler.get("min_p", 0.0))
    generation_start = time.monotonic()
    result = _request_and_rank(
        row,
        row["prompt"],
        row["letters"],
        client,
        served_model,
        seed,
        int(sampler["draws"]),
        float(sampler["temperature"]),
        float(sampler["top_p"]),
        sampler["top_k"],
        decode,
        prompt_variant,
        examples,
        rank,
        mix_weight,
        score_base,
        base_model,
        score_candidates_requested,
        min_p,
        record_finish_reasons=record_finish_reasons,
        strict_single_request=strict_single_request,
    )
    item: dict[str, Any] = {
        "id": row["id"],
        "system": model_label,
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
        "sampler": dict(sampler),
        "max_tokens": result["max_tokens"],
        "decode": result["decode"],
        "draws": result["draws"],
        "ranked": result["ranked"],
        "candidates": result["candidates"],
        "target_index": result["target_index"],
        "pool": result["pool"],
        "scoring": result["scoring"],
        "base_scoring": result["base_scoring"],
        "rank": result["rank"],
        "agreement": result["agreement"],
        "draw_request": result["request"],
    }
    if row.get("pair"):
        item["pair"] = str(row["pair"])
    if repair_sim == "strategy1":
        _add_strategy1_repair_sim(
            item,
            row,
            result["ranked"],
            client,
            served_model,
            seed,
            sampler,
            decode,
            prompt_variant,
            examples,
            repair_max_steps,
        )
    if repair_words:
        initial_ranked = result["ranked"]
        current_ranked = initial_ranked
        current_draws = result["draws"]
        revealed: dict[int, str] = {}
        rounds = []
        stop_reason = "max_words"
        for step in range(1, repair_words + 1):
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
            repaired = _request_and_rank(
                row,
                repair_prompt,
                repair_letters,
                client,
                served_model,
                seed + step,
                int(sampler["draws"]),
                float(sampler["temperature"]),
                float(sampler["top_p"]),
                sampler["top_k"],
                decode,
                prompt_variant,
                examples,
                rank,
                mix_weight,
                score_base,
                base_model,
                score_candidates_requested,
                min_p,
            )
            current_ranked = repaired["ranked"]
            current_draws = repaired["draws"]
            rounds.append(
                {
                    "step": step,
                    "word_index": wrong.index,
                    "word": wrong.word,
                    "extra_letter_actions": spelled_word_actions(wrong.word),
                    "letters": repair_letters,
                    "constraint_letters": row["letters"],
                    "prompt_sha256": sha256_text(repair_prompt),
                    "draws": repaired["draws"],
                    "ranked": repaired["ranked"],
                    "candidates": repaired["candidates"],
                    "target_index": repaired["target_index"],
                    "pool": repaired["pool"],
                    "agreement": repaired["agreement"],
                }
            )
        if exact_at_k(row["target"], current_ranked, 3):
            stop_reason = "target_in_top3"
        item["repair"] = {
            "requested_words": repair_words,
            "rounds": rounds,
            "extra_letter_actions": sum(int(round_["extra_letter_actions"]) for round_ in rounds),
            "initial_ranked": initial_ranked,
            "stop_reason": stop_reason,
        }
        item["draws"] = current_draws
        item["ranked"] = current_ranked
        item["candidates"] = repaired["candidates"] if rounds else result["candidates"]
        item["target_index"] = repaired["target_index"] if rounds else result["target_index"]
        item["pool"] = repaired["pool"] if rounds else result["pool"]
        item["agreement"] = _agreement(current_draws, current_ranked)
    if record_wall_seconds:
        item["wall_seconds"] = time.monotonic() - generation_start
    return item


def generate_items(
    rows: list[dict[str, Any]],
    client: ChatClient,
    served_model: str,
    model_label: str,
    seed: int,
    batch_size: int,
    workers: int,
    decode: str = "free",
    draws_count: int = DRAW_COUNT,
    temperature: float = TEMPERATURE,
    top_p: float = TOP_P,
    top_k: int | None = None,
    prompt_variant: str = "plain",
    repair_words: int = 0,
    rank: str = "freq",
    mix_weight: float = DEFAULT_MIX_WEIGHT,
    score_base: bool = False,
    base_model: str | None = None,
    score_candidates_requested: bool = False,
    repair_sim: str = "none",
    repair_max_steps: int = 0,
    min_p: float = 0.0,
    server_logprobs_mode: str | None = None,
    record_wall_seconds: bool = False,
    record_finish_reasons: bool = False,
    strict_single_request: bool = False,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    validate_rank_decode(rank, decode)
    if rank in SEQLOGPROB_RANK_MODES:
        require_raw_logprobs(client.base_url, client.timeout, server_logprobs_mode)
    sampler = _sampler(seed, draws_count, temperature, top_p, top_k, min_p)
    examples = load_instructed_examples() if prompt_variant == "instructed" else []
    for batch_start in range(0, len(rows), batch_size):
        batch = rows[batch_start : batch_start + batch_size]

        def generate(row: dict[str, Any]) -> dict[str, Any]:
            return _generate_one(
                row,
                client,
                served_model,
                model_label,
                seed,
                decode,
                sampler,
                prompt_variant,
                examples,
                repair_words,
                rank,
                mix_weight,
                score_base,
                base_model,
                score_candidates_requested,
                repair_sim,
                repair_max_steps,
                record_wall_seconds=record_wall_seconds,
                record_finish_reasons=record_finish_reasons,
                strict_single_request=strict_single_request,
            )

        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(batch)))) as pool:
            output.extend(pool.map(generate, batch))
    return output


def score_generated(items: list[dict[str, Any]], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    targets = {row["id"]: row["target"] for row in rows}
    scored = []
    for item in items:
        scores = score_item(targets[item["id"]], item["ranked"])
        scored.append({**item, "scores": scores})
    return scored


def _ranked_at_stage(item: dict[str, Any], stage: int) -> list[dict[str, Any]]:
    repair = item.get("repair") or {}
    rounds = repair.get("rounds") or []
    if stage == 0:
        return repair.get("initial_ranked") or item.get("ranked", [])
    if len(rounds) >= stage:
        return rounds[stage - 1].get("ranked", [])
    if rounds:
        return rounds[-1].get("ranked", [])
    return repair.get("initial_ranked") or item.get("ranked", [])


def repair_summary(items: list[dict[str, Any]], rows: list[dict[str, Any]], repair_words: int) -> dict[str, Any]:
    targets = {row["id"]: row["target"] for row in rows}
    stages = []
    for stage in range(repair_words + 1):
        hits = sum(1 for item in items if exact_at_k(targets[item["id"]], _ranked_at_stage(item, stage), 3))
        stages.append(
            {
                "spelled_words": stage,
                "exact_words@3": {"hits": hits, "rate": hits / len(items) if items else 0.0},
            }
        )
    return {
        "requested_words": repair_words,
        "stages": stages,
        "items_with_rounds": sum(1 for item in items if (item.get("repair") or {}).get("rounds")),
        "extra_letter_actions": sum(int((item.get("repair") or {}).get("extra_letter_actions", 0)) for item in items),
    }


def agreement_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "definition": "all means every draw agrees; four_or_more means at least four but not all; fewer means fewer than four",
        "bands": {},
    }
    for band in ("all", "four_or_more", "fewer"):
        rows = [item for item in items if (item.get("agreement") or {}).get("band") == band]
        hits = sum(1 for item in rows if item.get("scores", {}).get("exact_words@1", False))
        result["bands"][band] = {
            "items": len(rows),
            "exact_words@1": {"hits": hits, "rate": hits / len(rows) if rows else 0.0},
        }
    return result


def contaminated_fresh_rows(rows: list[dict[str, Any]], split: str, training_files: list[Path]) -> list[dict[str, Any]]:
    if split not in {"fresh-main", "fresh-authorship"}:
        return []
    if not training_files:
        raise ValueError(f"fresh panel {split} requires training files for a freshness check")
    contaminated = []
    for row in rows:
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        wording = str(row.get("wording") or meta.get("wording") or "unknown")
        near_duplicate = bool(row.get("near_duplicate") or meta.get("near_duplicate"))
        if wording != "new" or near_duplicate:
            contaminated.append({"id": str(row["id"]), "wording": wording, "near_duplicate": near_duplicate})
    return contaminated


def reject_contaminated_fresh_rows(
    rows: list[dict[str, Any]], split: str, training_files: list[Path]
) -> None:
    contaminated = contaminated_fresh_rows(rows, split, training_files)
    if contaminated:
        shown = ", ".join(
            f"{row['id']}:{row['wording']}:near_duplicate={row['near_duplicate']}" for row in contaminated[:5]
        )
        raise ValueError(
            f"fresh panel {split} is contaminated before generation: "
            f"{len(contaminated)} rows match training text ({shown})"
        )


def run(args: argparse.Namespace) -> dict[str, Any]:
    draws_count = int(getattr(args, "draws", DRAW_COUNT))
    temperature = float(getattr(args, "temperature", TEMPERATURE))
    top_p = float(getattr(args, "top_p", TOP_P))
    top_k = getattr(args, "top_k", None)
    min_p = float(getattr(args, "min_p", 0.0))
    prompt_variant = str(getattr(args, "prompt_variant", "plain"))
    repair_words = int(getattr(args, "repair_words", 0))
    rank = parse_rank_mode(str(getattr(args, "rank", "freq")))
    validate_rank_decode(rank, str(getattr(args, "decode", "free")))
    mix_weight = float(getattr(args, "mix_weight", DEFAULT_MIX_WEIGHT))
    score_base = bool(getattr(args, "score_base", False))
    if args.input_file:
        input_path = args.input_file
        input_sha256 = sha256_file(input_path)
        if args.input_sha256 and input_sha256 != args.input_sha256.lower():
            raise ValueError(f"hash mismatch for {input_path}: expected {args.input_sha256}, got {input_sha256}")
    else:
        if not args.cache:
            raise ValueError("either --input-file or --cache is required")
        input_path, input_sha256 = load_prepared_input(args.cache, args.split)
    answers_sha256 = ""
    if args.answers:
        if not args.answers.is_file():
            raise FileNotFoundError(f"hidden answers not found: {args.answers}")
        answers_sha256 = sha256_file(args.answers)
        expected_answers_sha256 = str(getattr(args, "answers_sha256", "") or "").lower()
        if expected_answers_sha256 and answers_sha256 != expected_answers_sha256:
            raise ValueError(
                f"hash mismatch for {args.answers}: expected {expected_answers_sha256}, got {answers_sha256}"
            )
    rows = load_rows(input_path, args.answers)
    training_files = [Path(path) for path in (getattr(args, "training_file", None) or [])]
    if training_files:
        rows = relabel_rows(rows, training_texts_from_files(training_files))
    fresh_overlap_policy = str(getattr(args, "fresh_overlap_policy", "abort"))
    if fresh_overlap_policy not in {"abort", "report"}:
        raise ValueError("--fresh-overlap-policy must be abort or report")
    fresh_overlaps = contaminated_fresh_rows(rows, str(args.split), training_files)
    if fresh_overlaps and fresh_overlap_policy == "abort":
        reject_contaminated_fresh_rows(rows, str(args.split), training_files)
    all_rows = list(rows)
    if args.wording:
        rows = [row for row in rows if row["wording"] == args.wording]
    if args.max_items is not None:
        rows = rows[: args.max_items]
    if not rows:
        raise ValueError("no evaluation rows")

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = Path("results") / args.split / _model_slug(args.model) / f"seed-{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    panel_manifest = write_panel_manifest(
        output_dir,
        args.split,
        input_path,
        input_sha256,
        all_rows,
        rows,
        training_files,
        getattr(args, "training_recipe", None),
        str(getattr(args, "data_version", "unknown")),
        str(getattr(args, "processed_manifest_sha256", "")),
    )

    endpoint = args.endpoint or os.environ.get("VLLM_SERVER_URL")
    start = time.monotonic()
    if endpoint:
        url, served_model = endpoint, args.model
        items = _generate_with_endpoint(args, rows, url, served_model)
    else:
        if args.server_command is None and getattr(args, "server_logprobs_mode", None) is None:
            args.server_logprobs_mode = "raw_logprobs"
        with managed_server(args.model, args.base_model, output_dir, args.server_command) as (url, served_model):
            items = _generate_with_endpoint(args, rows, url, served_model)

    raw_path = output_dir / "per-item.jsonl"
    write_jsonl(raw_path, items)
    raw_sha256 = sha256_file(raw_path)

    scored = score_generated(items, rows)
    scored_path = output_dir / "scored-items.jsonl"
    write_jsonl(scored_path, scored)
    scored_sha256 = sha256_file(scored_path)
    sampler = _sampler(args.seed, draws_count, temperature, top_p, top_k, min_p)
    token_limits = [int(item["max_tokens"]) for item in items]
    sampler["max_tokens"] = {
        "min": min(token_limits),
        "median": median(token_limits),
        "max": max(token_limits),
    }
    summary = {
        "schema": 1,
        "split": args.split,
        "model": args.model,
        "seed": args.seed,
        "input": {"path": str(input_path), "sha256": input_sha256, "rows": len(rows)},
        "answers": {"path": str(args.answers) if args.answers else "", "sha256": answers_sha256},
        "selection": {"wording": args.wording or "all", "max_items": args.max_items},
        "training_labels": {
            "recipe": panel_manifest["recipe"],
            "files": panel_manifest["training_files"],
            "label_source": panel_manifest["label_source"],
            "fresh_overlap_policy": fresh_overlap_policy,
            "fresh_overlaps": {
                "count": len(fresh_overlaps),
                "rows": fresh_overlaps,
                "retained": fresh_overlap_policy == "report",
            },
        },
        "data": panel_manifest["data"],
        "sampler": sampler,
        "prompt": {
            "variant": prompt_variant,
            "example_source_ids": [example["source_id"] for example in load_instructed_examples()]
            if prompt_variant == "instructed"
            else [],
        },
        "decode": decode_counts(items, args.decode),
        "rank": {
            "mode": rank,
            "mix_weight": mix_weight,
            "score_candidates": bool(
                getattr(args, "score_candidates", False) or score_base or rank in SECOND_PASS_RANK_MODES
            ),
            "score_base": score_base,
        },
        "pool": pool_summary(scored),
        "repair": repair_summary(scored, rows, repair_words),
        "agreement": agreement_summary(scored),
        "run": {"batch_size": args.batch_size, "workers": args.workers, "timeout": args.timeout},
        "artifacts": {
            "per_item_sha256": raw_sha256,
            "scored_items_sha256": scored_sha256,
            "panel_manifest_sha256": sha256_file(output_dir / "panel-manifest.json"),
        },
        "scores": summarize_scores(scored),
        "base_model": {"model": BASE_MODEL_NAME, "revision": BASE_MODEL_REVISION},
    }
    write_json(output_dir / "summary.json", summary)
    elapsed = time.monotonic() - start
    print(f"items={len(rows)} wall_seconds={elapsed:.3f} seconds_per_item={elapsed / len(rows):.3f}")
    decode_data = summary["decode"]
    print(
        f"decode={args.decode} letter_mismatches={decode_data['letter_mismatches']}/{decode_data['draws']} "
        f"filter_fallbacks={decode_data['filter_fallbacks']}"
    )
    pool_data = summary["pool"]
    print(
        f"pool_pass_at_n={pool_data['pass_at_n']['hits']}/{len(rows)} "
        f"({100.0 * pool_data['pass_at_n']['rate']:.2f}%) "
        f"unique_candidates_mean={pool_data['unique_candidates_per_row']['mean']:.2f} "
        f"target_in_pool_not_top3={pool_data['target_in_pool_not_top3']['hits']}"
    )
    print(
        f"score_requests={pool_data['scoring_cost']['requests']} "
        f"score_total_tokens={pool_data['scoring_cost']['total_tokens']} "
        f"sample_total_tokens={pool_data['sampling_cost']['total_tokens']}"
    )
    for metric in ("exact_words@1", "exact_words@3", "exact_words@5", "exact_punctuation@3"):
        data = summary["scores"]["all"][metric]
        print(f"{metric}={data['hits']}/{len(rows)} ({100.0 * data['rate']:.2f}%)")
    if repair_words:
        for stage in summary["repair"]["stages"]:
            data = stage["exact_words@3"]
            print(
                f"repair_words={stage['spelled_words']} exact_words@3={data['hits']}/{len(rows)} "
                f"({100.0 * data['rate']:.2f}%)"
            )
        print(f"repair_extra_letter_actions={summary['repair']['extra_letter_actions']}")
    print(f"per_item_sha256={raw_sha256}")
    print(f"wrote {output_dir}")
    return summary


def _generate_with_endpoint(args: argparse.Namespace, rows: list[dict[str, Any]], url: str, served_model: str):
    client = ChatClient(url, timeout=args.timeout)
    return generate_items(
        rows,
        client,
        served_model,
        args.model,
        args.seed,
        args.batch_size,
        args.workers,
        args.decode,
        int(getattr(args, "draws", DRAW_COUNT)),
        float(getattr(args, "temperature", TEMPERATURE)),
        float(getattr(args, "top_p", TOP_P)),
        getattr(args, "top_k", None),
        str(getattr(args, "prompt_variant", "plain")),
        int(getattr(args, "repair_words", 0)),
        parse_rank_mode(str(getattr(args, "rank", "freq"))),
        float(getattr(args, "mix_weight", DEFAULT_MIX_WEIGHT)),
        bool(getattr(args, "score_base", False)),
        getattr(args, "base_model", None),
        bool(getattr(args, "score_candidates", False)),
        str(getattr(args, "repair_sim", "none")),
        int(getattr(args, "repair_max_steps", 0)),
        float(getattr(args, "min_p", 0.0)),
        getattr(args, "server_logprobs_mode", None),
        record_wall_seconds=bool(getattr(args, "record_row_times", False)),
        record_finish_reasons=bool(getattr(args, "record_row_times", False)),
        strict_single_request=bool(getattr(args, "strict_single_request", False)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the offline first-letter evaluation")
    parser.add_argument("--model", required=True, help="model or adapter name used in server requests")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--split", default="public-v1")
    parser.add_argument("--cache", type=Path, help="prepared input cache containing prepared.json")
    parser.add_argument("--input-file", type=Path, help="JSONL input, for tests or freshly generated items")
    parser.add_argument("--input-sha256", help="expected lowercase SHA-256 for --input-file")
    parser.add_argument("--answers", type=Path, help="hidden-answer JSONL written by evaluation.fresh")
    parser.add_argument("--answers-sha256", help="expected lowercase SHA-256 for --answers")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--endpoint", help="server base URL; VLLM_SERVER_URL takes the same form")
    parser.add_argument("--server-command", help="server launch template with {model}, {base_model} and {port}")
    parser.add_argument("--base-model", help="base model when --model is an adapter")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--max-items", type=int)
    parser.add_argument(
        "--wording", help="keep only rows whose meta wording has this value before applying --max-items"
    )
    parser.add_argument("--decode", choices=DECODE_MODES, default="free")
    parser.add_argument("--rank", choices=RUN_RANK_MODES, default="freq")
    parser.add_argument("--mix-weight", type=float, default=DEFAULT_MIX_WEIGHT)
    parser.add_argument("--score-candidates", action="store_true")
    parser.add_argument("--score-base", action="store_true")
    parser.add_argument("--training-file", type=Path, action="append", default=[])
    parser.add_argument("--fresh-overlap-policy", choices=("abort", "report"), default="abort")
    parser.add_argument("--training-recipe", help="recipe path or name known to have produced the evaluated model")
    parser.add_argument("--data-version", default="unknown", help="processed training-data version, for provenance")
    parser.add_argument("--processed-manifest-sha256", default="", help="SHA-256 of the processed-data manifest")
    parser.add_argument("--draws", type=int, default=DRAW_COUNT)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=TOP_P)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument(
        "--server-logprobs-mode",
        choices=("raw_logprobs", "processed_logprobs", "raw_logits", "processed_logits"),
        help="authoritative logprobs_mode of an externally launched vLLM server",
    )
    parser.add_argument("--prompt-variant", choices=PROMPT_VARIANTS, default="plain")
    parser.add_argument(
        "--repair-words",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="reveal whole wrong words; words longer than 4 letters are outside the training distribution",
    )
    parser.add_argument("--repair-sim", choices=("none", "strategy1"), default="none")
    parser.add_argument("--repair-max-steps", type=int, default=0)
    parser.add_argument("--record-row-times", action="store_true")
    parser.add_argument("--strict-single-request", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 1:
        parser.error("--batch-size and --workers must be positive")
    if args.max_items is not None and args.max_items < 1:
        parser.error("--max-items must be positive")
    if args.draws < 1:
        parser.error("--draws must be positive")
    if args.temperature < 0:
        parser.error("--temperature must be non-negative")
    if args.top_k is not None and args.top_k < 1:
        parser.error("--top-k must be positive")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be greater than 0 and at most 1")
    if not 0 <= args.min_p <= 1 or args.min_p in (float("inf"), float("-inf")):
        parser.error("--min-p must be between 0 and 1")
    if not args.mix_weight >= 0 or args.mix_weight in (float("inf"), float("-inf")):
        parser.error("--mix-weight must be a finite non-negative number")
    if args.repair_max_steps < 0:
        parser.error("--repair-max-steps must be non-negative")
    run(args)


if __name__ == "__main__":
    main()
