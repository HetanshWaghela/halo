"""Exact-scoring beam search constrained by the first-letter automaton."""

import heapq
import inspect
import math
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

import torch

from .letter_fsa import LetterFSA, LetterState
from .repair import alpha_runs
from .text_units import normalize_words


@dataclass(frozen=True)
class BeamCandidate:
    """One finished constrained completion."""

    text: str
    token_ids: tuple[int, ...]
    logprob: float
    model_logprob: float | None = None
    memory_credit: float = 0.0
    memory_matches: tuple[str, ...] = ()


@dataclass(frozen=True)
class SearchWordBonus:
    """A bonus earned when one exact word span completes during constrained search."""

    alpha_start: int
    alpha_end: int
    words: tuple[str, ...]
    credit: float
    label: str = ""


@dataclass
class _Beam:
    token_ids: tuple[int, ...]
    logprob: float
    state: LetterState
    surface: str = ""
    memory_credit: float = 0.0
    memory_marks: frozenset[int] = frozenset()


@dataclass
class _Expansion:
    parent: int
    token_id: int
    token_ids: tuple[int, ...]
    logprob: float
    state: LetterState
    surface: str = ""
    memory_credit: float = 0.0
    memory_marks: frozenset[int] = frozenset()


def _model_device(model: Any) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration as error:
        raise ValueError("model has no parameters from which to infer its device") from error


def _cache_select(past: Any, indices: torch.Tensor) -> Any:
    if hasattr(past, "batch_select_indices"):
        past.batch_select_indices(indices)
        return past
    if hasattr(past, "reorder_cache"):
        past.reorder_cache(indices)
        return past
    if isinstance(past, tuple):
        selected = []
        for layer in past:
            if not isinstance(layer, tuple) or len(layer) < 2:
                raise TypeError("legacy past_key_values layers must be key/value tuples")
            selected.append((layer[0][indices.to(layer[0].device), ...], layer[1][indices.to(layer[1].device), ...]))
        return tuple(selected)
    raise TypeError(f"unsupported KV cache type {type(past).__name__}")


def _cache_keyword(model: Any) -> str:
    for target in _model_targets(model):
        try:
            parameters = inspect.signature(target.forward).parameters
        except (AttributeError, TypeError, ValueError):
            continue
        if "cache" in parameters:
            return "cache"
        if "past_key_values" in parameters:
            return "past_key_values"
    return "cache"


def _model_targets(model: Any) -> list[Any]:
    targets = [model]
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        with suppress(Exception):
            targets.append(get_base())
    return targets


def _supports_logits_to_keep(model: Any) -> bool:
    for target in _model_targets(model):
        try:
            parameters = inspect.signature(target.forward).parameters
        except (AttributeError, TypeError, ValueError):
            continue
        if "logits_to_keep" in parameters:
            return True
    return False


def _forward_with_cache(
    model: Any,
    cache_keyword: str,
    input_ids: torch.Tensor,
    past: Any = None,
    logits_to_keep: bool = False,
) -> Any:
    kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": True}
    if past is not None:
        kwargs[cache_keyword] = past
    if logits_to_keep:
        kwargs["logits_to_keep"] = 1
    return model(**kwargs)


def _output_cache(outputs: Any) -> Any:
    cache = getattr(outputs, "cache", None)
    if cache is not None:
        return cache
    return getattr(outputs, "past_key_values", None)


def _raw_logprobs(logits: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits.float(), dim=-1)


def _decode_completion(tokenizer: Any, token_ids: tuple[int, ...], end_token_id: int) -> str:
    ids = list(token_ids)
    if ids and ids[-1] == end_token_id:
        ids.pop()
    try:
        text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    except TypeError:
        text = tokenizer.decode(ids)
    return " ".join(str(text).strip().split())


def _finish_candidates(
    finished: list[_Expansion],
    tokenizer: Any,
    end_token_id: int,
    beam_width: int,
    word_bonuses: tuple[SearchWordBonus, ...] = (),
) -> list[BeamCandidate]:
    ordered = sorted(finished, key=lambda row: (-(row.logprob + row.memory_credit), row.token_ids))
    best: dict[str, BeamCandidate] = {}
    for row in ordered:
        text = _decode_completion(tokenizer, row.token_ids, end_token_id)
        if not text:
            continue
        key = normalize_words(text)
        if key in best:
            continue
        matches = tuple(word_bonuses[index].label for index in sorted(row.memory_marks) if word_bonuses[index].label)
        best[key] = BeamCandidate(
            text=text,
            token_ids=row.token_ids,
            logprob=float(row.logprob + row.memory_credit),
            model_logprob=float(row.logprob),
            memory_credit=float(row.memory_credit),
            memory_matches=matches,
        )
        if len(best) >= beam_width:
            break
    return list(best.values())


def _completed_alpha_count(state: LetterState) -> int:
    return sum(1 for index, kind in enumerate(state.program.kinds[: state.index]) if kind == "alpha")


def _memory_update(
    text: str,
    state: LetterState,
    word_bonuses: tuple[SearchWordBonus, ...],
    marks: frozenset[int],
) -> tuple[frozenset[int], float]:
    if not word_bonuses:
        return marks, 0.0
    completed = _completed_alpha_count(state)
    if not any(bonus.alpha_end <= completed for bonus in word_bonuses):
        return marks, 0.0
    runs = alpha_runs(text)
    updated = set(marks)
    occupied = {
        alpha_index
        for marked in updated
        for alpha_index in range(word_bonuses[marked].alpha_start, word_bonuses[marked].alpha_end)
    }
    credit = 0.0
    ordered = sorted(
        enumerate(word_bonuses),
        key=lambda row: (-len(row[1].words), -row[1].credit, row[0]),
    )
    for index, bonus in ordered:
        positions = set(range(bonus.alpha_start, bonus.alpha_end))
        if index in updated or bonus.alpha_end > completed or bonus.alpha_end > len(runs) or positions & occupied:
            continue
        segment = runs[bonus.alpha_start : bonus.alpha_end]
        if [word.casefold() for word in segment] == [word.casefold() for word in bonus.words]:
            updated.add(index)
            occupied.update(positions)
            credit += bonus.credit
    return frozenset(updated), credit


def _token_memory_update(
    beam: _Beam,
    fsa: LetterFSA,
    token_id: int,
    state: LetterState,
    word_bonuses: tuple[SearchWordBonus, ...],
) -> tuple[str, frozenset[int], float]:
    surface = beam.surface + fsa.pieces.texts[token_id]
    if not word_bonuses:
        return surface, beam.memory_marks, 0.0
    marks, gain = _memory_update(surface, state, word_bonuses, beam.memory_marks)
    return surface, marks, gain


def _next_nonfinal_valid(
    active: list[_Beam],
    ids_rows: list[list[int]],
    values_rows: list[list[float]],
    positions: list[int],
    parent: int,
    fsa: LetterFSA,
) -> tuple[tuple[int, float, LetterState] | None, int]:
    scans = 0
    ids = ids_rows[parent]
    values = values_rows[parent]
    while positions[parent] < len(ids):
        position = positions[parent]
        positions[parent] += 1
        scans += 1
        token_id = int(ids[position])
        if token_id == fsa.end_token_id:
            continue
        next_state = fsa.advance(active[parent].state, token_id)
        if next_state is not None:
            return (token_id, float(values[position]), next_state), scans
    return None, scans


def _select_expansions(
    active: list[_Beam],
    logprobs: torch.Tensor,
    fsa: LetterFSA,
    beam_width: int,
    word_bonuses: tuple[SearchWordBonus, ...] = (),
) -> tuple[list[_Expansion], int]:
    """Select the top unfinished expansions by exact model score plus declared memory credit.

    This is a lazy k-way merge over each parent's descending raw-token scores. It avoids
    collecting beam_width tokens from every parent when only a few can enter the global beam.
    End-of-turn expansions are scored separately by the caller because they terminate rather
    than compete for an unfinished beam slot.
    """
    vocab_size = int(logprobs.shape[-1])
    width = min(vocab_size, max(32, beam_width * 2))
    total_scans = 0
    while True:
        top_values, top_ids = torch.topk(logprobs, k=width, dim=-1)
        values_rows = top_values.detach().cpu().tolist()
        ids_rows = top_ids.detach().cpu().tolist()
        positions = [0] * len(active)
        heap: list[tuple[float, int, int, int, LetterState, float, str, frozenset[int], float]] = []
        serial = 0
        incomplete = False

        for parent in range(len(active)):
            row, scans = _next_nonfinal_valid(active, ids_rows, values_rows, positions, parent, fsa)
            total_scans += scans
            if row is None:
                if width < vocab_size:
                    incomplete = True
                    break
                continue
            token_id, value, next_state = row
            beam = active[parent]
            surface, memory_marks, memory_gain = _token_memory_update(beam, fsa, token_id, next_state, word_bonuses)
            score = beam.logprob + beam.memory_credit + memory_gain + value
            heapq.heappush(
                heap,
                (-score, parent, token_id, serial, next_state, value, surface, memory_marks, memory_gain),
            )
            serial += 1
        if incomplete:
            width = min(vocab_size, width * 4)
            continue

        selected: list[_Expansion] = []
        while heap and len(selected) < beam_width:
            (
                _negative_score,
                parent,
                token_id,
                _serial,
                next_state,
                value,
                surface,
                memory_marks,
                memory_gain,
            ) = heapq.heappop(heap)
            beam = active[parent]
            selected.append(
                _Expansion(
                    parent=parent,
                    token_id=token_id,
                    token_ids=(*beam.token_ids, token_id),
                    logprob=beam.logprob + value,
                    state=next_state,
                    surface=surface,
                    memory_credit=beam.memory_credit + memory_gain,
                    memory_marks=memory_marks,
                )
            )
            row, scans = _next_nonfinal_valid(active, ids_rows, values_rows, positions, parent, fsa)
            total_scans += scans
            if row is not None:
                next_token, next_value, following_state = row
                next_surface, next_marks, next_gain = _token_memory_update(
                    beam, fsa, next_token, following_state, word_bonuses
                )
                next_score = beam.logprob + beam.memory_credit + next_gain + next_value
                heapq.heappush(
                    heap,
                    (
                        -next_score,
                        parent,
                        next_token,
                        serial,
                        following_state,
                        next_value,
                        next_surface,
                        next_marks,
                        next_gain,
                    ),
                )
                serial += 1
            elif width < vocab_size and len(selected) < beam_width:
                incomplete = True
                break
        if not incomplete:
            return selected, total_scans
        width = min(vocab_size, width * 4)


def constrained_beam_search(
    model: Any,
    tokenizer: Any,
    prompt_ids: list[int] | tuple[int, ...],
    letters: str,
    beam_width: int,
    max_new_tokens: int,
    fsa: LetterFSA | None = None,
    device: torch.device | str | None = None,
    return_stats: bool = False,
    exact_slots: set[int] | frozenset[int] | None = None,
    banned_texts: set[str] | frozenset[str] | None = None,
    word_bonuses: tuple[SearchWordBonus, ...] = (),
    deadline_check: Any | None = None,
) -> list[BeamCandidate] | tuple[list[BeamCandidate], dict[str, int]]:
    """Search letter-valid completions without renormalizing model probabilities.

    At every expansion the raw full-vocabulary log-softmax is read in descending
    order and non-automaton tokens are skipped. Selection therefore uses the
    model's own distribution while never turning the constraint mask into a new
    distribution. The end-of-turn token is part of each returned sequence score.
    ``word_bonuses`` add declared memory credit to search order; the raw model
    score remains available as ``model_logprob``.

    The search keeps at most ``beam_width`` unfinished prefixes per step and up
    to ``beam_width`` finished, normalized-text-deduplicated completions.
    """
    if beam_width <= 0:
        raise ValueError("beam_width must be positive")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if not prompt_ids:
        raise ValueError("prompt_ids must not be empty")
    fsa = (fsa or LetterFSA(tokenizer)).fork()
    banned = {normalize_words(text) for text in (banned_texts or set())}
    device = torch.device(device) if device is not None else _model_device(model)
    prompt = [int(token) for token in prompt_ids]
    stats = {
        "prompt_tokens": len(prompt),
        "forward_tokens": len(prompt),
        "candidate_token_visits": 0,
        "steps": 0,
        "finished": 0,
    }
    with torch.inference_mode():
        input_ids = torch.tensor([prompt], dtype=torch.long, device=device)
        cache_keyword = _cache_keyword(model)
        keep_last_logit = _supports_logits_to_keep(model)
        outputs = _forward_with_cache(model, cache_keyword, input_ids, logits_to_keep=keep_last_logit)
        past = _output_cache(outputs)
        if past is None:
            raise RuntimeError("model did not return past_key_values; KV cache support is required")
        logprobs = _raw_logprobs(outputs.logits[:, -1, :])
        active = [_Beam(token_ids=(), logprob=0.0, state=fsa.start(letters, exact_slots=exact_slots))]
        finished: list[_Expansion] = []
        finished_best: dict[str, float] = {}

        while active and stats["steps"] < max_new_tokens:
            if deadline_check is not None:
                deadline_check()
            end_values = logprobs[:, fsa.end_token_id].detach().cpu().tolist()
            for parent, beam in enumerate(active):
                end_state = fsa.advance(beam.state, fsa.end_token_id)
                if end_state is not None and fsa.accepting(end_state):
                    token_ids = (*beam.token_ids, fsa.end_token_id)
                    surface = beam.surface
                    memory_marks, memory_gain = _memory_update(surface, end_state, word_bonuses, beam.memory_marks)
                    row = _Expansion(
                        parent=parent,
                        token_id=fsa.end_token_id,
                        token_ids=token_ids,
                        logprob=beam.logprob + float(end_values[parent]),
                        state=end_state,
                        memory_credit=beam.memory_credit + memory_gain,
                        memory_marks=memory_marks,
                    )
                    key = normalize_words(_decode_completion(tokenizer, token_ids, fsa.end_token_id))
                    if key in banned:
                        continue
                    finished.append(row)
                    finished_score = row.logprob + row.memory_credit
                    finished_best[key] = max(finished_score, finished_best.get(key, float("-inf")))

            expansions, scans = _select_expansions(active, logprobs, fsa, beam_width, word_bonuses)
            stats["candidate_token_visits"] += scans
            selected = expansions
            stats["steps"] += 1
            if selected:
                parent_indices = torch.tensor([row.parent for row in selected], dtype=torch.long, device=device)
                past = _cache_select(past, parent_indices)
                next_tokens = torch.tensor([[row.token_id] for row in selected], dtype=torch.long, device=device)
                outputs = _forward_with_cache(model, cache_keyword, next_tokens, past, logits_to_keep=keep_last_logit)
                past = _output_cache(outputs)
                if past is None:
                    raise RuntimeError("model stopped returning past_key_values during search")
                logprobs = _raw_logprobs(outputs.logits[:, -1, :])
                if deadline_check is not None:
                    deadline_check()
                stats["forward_tokens"] += len(selected)
                active = [
                    _Beam(
                        token_ids=row.token_ids,
                        logprob=row.logprob,
                        state=row.state,
                        surface=row.surface,
                        memory_credit=row.memory_credit,
                        memory_marks=row.memory_marks,
                    )
                    for row in selected
                ]
            else:
                active = []

            if len(finished_best) >= beam_width:
                cutoff = sorted(finished_best.values(), reverse=True)[beam_width - 1]
                if not active or max(beam.logprob + beam.memory_credit for beam in active) < cutoff:
                    break

        stats["finished"] = len(finished)
        result = _finish_candidates(finished, tokenizer, fsa.end_token_id, beam_width, word_bonuses)
    if return_stats:
        return result, stats
    return result


def sequence_logprob(
    model: Any,
    prompt_ids: list[int] | tuple[int, ...],
    completion_ids: list[int] | tuple[int, ...],
    device: torch.device | str | None = None,
) -> float:
    """Return the raw sequence log-probability of completion tokens after a prompt."""
    if not prompt_ids or not completion_ids:
        raise ValueError("prompt_ids and completion_ids must not be empty")
    device = torch.device(device) if device is not None else _model_device(model)
    prompt = [int(token) for token in prompt_ids]
    completion = [int(token) for token in completion_ids]
    ids = torch.tensor([prompt + completion], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model(input_ids=ids, use_cache=False).logits.float()
        logprobs = torch.log_softmax(logits[0], dim=-1)
        total = 0.0
        for offset, token_id in enumerate(completion):
            position = len(prompt) + offset - 1
            total += float(logprobs[position, token_id].item())
    if not math.isfinite(total):
        raise RuntimeError("sequence log-probability is not finite")
    return total


def batched_sequence_logprobs(
    model: Any,
    prompt_ids: list[int] | tuple[int, ...],
    completion_ids_list: list[list[int] | tuple[int, ...]],
    device: torch.device | str | None = None,
    batch_size: int = 8,
    deadline_check: Any | None = None,
) -> list[float]:
    """Score same-prompt completions in length-homogeneous batches.

    No padding is used: rows are grouped by completion length, so every batch row has the
    same length and causal positions exactly match independent forward passes.
    """
    if not prompt_ids:
        raise ValueError("prompt_ids must not be empty")
    if not completion_ids_list:
        return []
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    device = torch.device(device) if device is not None else _model_device(model)
    prompt = [int(token) for token in prompt_ids]
    rows = [(index, [int(token) for token in completion]) for index, completion in enumerate(completion_ids_list)]
    if any(not completion for _index, completion in rows):
        raise ValueError("completion ids must not be empty")
    scores = [0.0] * len(rows)
    keep_last_logit = _supports_logits_to_keep(model)
    by_length: dict[int, list[tuple[int, list[int]]]] = {}
    for row in rows:
        by_length.setdefault(len(row[1]), []).append(row)
    for completion_length in sorted(by_length):
        group = by_length[completion_length]
        for offset in range(0, len(group), batch_size):
            if deadline_check is not None:
                deadline_check()
            chunk = group[offset : offset + batch_size]
            input_rows = [prompt + completion for _index, completion in chunk]
            ids = torch.tensor(input_rows, dtype=torch.long, device=device)
            kwargs: dict[str, Any] = {"input_ids": ids, "use_cache": False}
            if keep_last_logit:
                kwargs["logits_to_keep"] = completion_length + 1
            with torch.inference_mode():
                logits = model(**kwargs).logits.float()
                if keep_last_logit:
                    if logits.shape[1] != completion_length + 1:
                        raise RuntimeError("model did not honor logits_to_keep for batched scoring")
                    start = 0
                else:
                    start = len(prompt) - 1
                logprobs = torch.log_softmax(logits, dim=-1)
                for batch_index, (index, completion) in enumerate(chunk):
                    total = 0.0
                    for completion_offset, token_id in enumerate(completion):
                        total += float(logprobs[batch_index, start + completion_offset, token_id].item())
                    if not math.isfinite(total):
                        raise RuntimeError("sequence log-probability is not finite")
                    scores[index] = total
            if deadline_check is not None:
                deadline_check()
    return scores


def combine_base_prior(adapter_logprob: float, base_logprob: float, weight: float) -> float:
    """Mix adapter and base-prior log-probabilities without normalizing either one."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError("base-prior weight must be in [0, 1]")
    return (1.0 - weight) * adapter_logprob + weight * base_logprob
