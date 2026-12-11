"""Resumable bulk teacher generation through the pinned hosted-provider route."""

import json
import math
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Protocol

from competition.initials.evaluation.jsonl import canonical_json, sha256_file, write_json, write_jsonl
from competition.initials.teacher.core import (
    REPLY_PRIOR_SYSTEM,
    REPLY_PRIOR_SYSTEM_REPAIRED,
    TEACHER_MODEL_ID,
    TEACHER_REVISION,
    clean_candidate_text,
    decontamination_reasons,
    reply_prior_messages,
    seed_conversation,
    strip_empty_thought_prefix,
    teacher_reply_problem,
    training_row_for_reply,
    validate_teacher_training_rows,
)
from competition.initials.teacher.hosted_style import (
    HOSTED_INPUT_USD_PER_MTOK,
    HOSTED_MAX_TOKENS,
    HOSTED_OUTPUT_USD_PER_MTOK,
    HOSTED_PROVIDER,
    HOSTED_ROUTE,
    HOSTED_TEMPERATURE,
    HOSTED_TOP_P,
    hosted_content_text,
    hosted_messages_sha256,
    hosted_usage_dict,
)
from competition.initials.teacher.selection import generated_reply_quality_reason

HOSTED_TRANCHE_MAX_COST_USD = 40.0
HOSTED_TRANCHE_WORKERS = 8
HOSTED_TRANCHE_RETRIES = 4
HOSTED_TRANCHE_BACKOFF_SECONDS = 1.0
CONTAMINATION_DROP_REASONS = frozenset(
    {
        "target_exact_panel_overlap",
        "target_near_panel_overlap",
        "history_exact_panel_overlap",
        "empty_normalized_target",
    }
)


class ChatClientLike(Protocol):
    def chat_completion(self, **kwargs: Any) -> Any: ...


class HostedTrancheError(RuntimeError):
    """Base class for hosted-tranche failures."""


class HostedProviderError(HostedTrancheError):
    """Raised when a row cannot be completed by the provider after the retry budget."""


class HostedCostCapExceeded(HostedTrancheError):
    """Raised before any request that could cross the hard HF-credit cap."""


class HostedResumeError(ValueError):
    """Raised when existing output belongs to another prompt or row layout."""


def exception_status_code(error: BaseException) -> int | None:
    """Read an HTTP status from the several exception shapes provider clients use."""
    for owner in (error, getattr(error, "response", None)):
        if owner is None:
            continue
        for name in ("status_code", "status"):
            value = getattr(owner, name, None)
            if isinstance(value, int):
                return value
    return None


def retryable_provider_error(error: BaseException) -> bool:
    status = exception_status_code(error)
    if status is not None:
        return status == 429 or 500 <= status < 600
    transient_names = ("Timeout", "Connection", "ConnectError", "ReadError", "Network")
    return any(name in type(error).__name__ for name in transient_names)


def estimate_text_tokens(text: str) -> int:
    """Fallback token estimate used only when the provider omits usage."""
    return max(1, math.ceil(len(str(text)) / 4))


def estimate_messages_tokens(messages: Sequence[dict[str, str]]) -> int:
    return sum(estimate_text_tokens(str(message.get("content", ""))) + 4 for message in messages)


def conservative_messages_token_upper_bound(messages: Sequence[dict[str, str]]) -> int:
    """A deliberately high prompt-token bound for pre-spend budget admission."""
    return sum(max(1, len(str(message.get("content", "")))) + 16 for message in messages)


def token_cost_usd(prompt_tokens: int, completion_tokens: int, input_price: float, output_price: float) -> float:
    return (prompt_tokens * input_price + completion_tokens * output_price) / 1_000_000


def conservative_row_cost_usd(messages: Sequence[dict[str, str]], input_price: float, output_price: float) -> float:
    return token_cost_usd(
        conservative_messages_token_upper_bound(messages), HOSTED_MAX_TOKENS, input_price, output_price
    )


def build_hosted_tranche_plan(seeds: Sequence[Any], *, prompt_repair: bool = False) -> list[dict[str, Any]]:
    """Build stable row ids, exact chat messages and prompt hashes for every selected seed."""
    system_text = REPLY_PRIOR_SYSTEM_REPAIRED if prompt_repair else REPLY_PRIOR_SYSTEM
    plan = []
    seen_keys = set()
    for position, seed_row in enumerate(seeds, 1):
        key = str(seed_row.key)
        if key in seen_keys:
            raise ValueError(f"duplicate teacher seed key {key!r}")
        seen_keys.add(key)
        messages = reply_prior_messages(seed_conversation(seed_row), system_text)
        plan.append(
            {
                "position": position,
                "row_id": f"teacher-tranche-{position:06d}",
                "key": key,
                "seed": seed_row,
                "messages": messages,
                "prompt_sha256": hosted_messages_sha256(messages),
            }
        )
    return plan


def _canonical_usage(output: Any, messages: list[dict[str, str]], raw_text: str) -> dict[str, Any]:
    usage = hosted_usage_dict(output)
    estimated_fields = []
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    if prompt_tokens <= 0:
        prompt_tokens = estimate_messages_tokens(messages)
        estimated_fields.append("prompt_tokens")
    if completion_tokens <= 0:
        completion_tokens = estimate_text_tokens(raw_text)
        estimated_fields.append("completion_tokens")
    total_tokens = int(usage.get("total_tokens", 0) or 0)
    if total_tokens <= 0:
        total_tokens = prompt_tokens + completion_tokens
        estimated_fields.append("total_tokens")
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "estimated_fields": estimated_fields,
    }


def _call_provider(
    client: ChatClientLike,
    messages: list[dict[str, str]],
    *,
    request_seed: int,
    retries: int,
    backoff_seconds: float,
    sleeper: Callable[[float], None],
) -> Any:
    error: BaseException | None = None
    for attempt in range(1, retries + 1):
        try:
            return client.chat_completion(
                model=TEACHER_MODEL_ID,
                messages=messages,
                max_tokens=HOSTED_MAX_TOKENS,
                temperature=HOSTED_TEMPERATURE,
                top_p=HOSTED_TOP_P,
                seed=request_seed,
                stream=False,
            )
        except Exception as exc:  # noqa: BLE001 - provider exceptions are classified below
            error = exc
            if attempt == retries or not retryable_provider_error(exc):
                status = exception_status_code(exc)
                raise HostedProviderError(
                    f"hosted provider request failed on attempt {attempt}/{retries}"
                    + (f" with HTTP {status}" if status is not None else "")
                    + f": {exc}"
                ) from exc
            sleeper(min(backoff_seconds * (2 ** (attempt - 1)), 30.0))
    raise HostedProviderError(f"hosted provider request produced no response: {error}")


def _complete_plan_row(
    plan_row: dict[str, Any],
    client: ChatClientLike,
    *,
    seed: int,
    retries: int,
    backoff_seconds: float,
    sleeper: Callable[[float], None],
    panel_index: dict[str, Any],
    input_usd_per_mtok: float,
    output_usd_per_mtok: float,
) -> dict[str, Any]:
    seed_row = plan_row["seed"]
    messages = plan_row["messages"]
    request_seed = seed + int(plan_row["position"])
    output = _call_provider(
        client,
        messages,
        request_seed=request_seed,
        retries=retries,
        backoff_seconds=backoff_seconds,
        sleeper=sleeper,
    )
    choices = getattr(output, "choices", None)
    if choices is None and isinstance(output, dict):
        choices = output.get("choices")
    choices = choices or []
    if not choices:
        raise HostedProviderError(f"hosted provider returned no choices for {plan_row['row_id']}")
    choice = choices[0]
    if isinstance(choice, dict):
        message = choice.get("message") or {}
        finish_reason = choice.get("finish_reason")
    else:
        message = getattr(choice, "message", None)
        finish_reason = getattr(choice, "finish_reason", None)
    content = message.get("content", "") if isinstance(message, dict) else getattr(message, "content", "")
    raw_text = hosted_content_text(content)
    generated_text = strip_empty_thought_prefix(raw_text)
    reply = clean_candidate_text(generated_text)
    usage = _canonical_usage(output, messages, raw_text)
    cost_usd = token_cost_usd(
        int(usage["prompt_tokens"]), int(usage["completion_tokens"]), input_usd_per_mtok, output_usd_per_mtok
    )

    problems = []
    format_problem = teacher_reply_problem(generated_text)
    if format_problem:
        problems.append(format_problem)
    elif reply:
        quality_problem = generated_reply_quality_reason(seed_row, reply)
        if quality_problem:
            problems.append(quality_problem)
    contamination = decontamination_reasons(reply, seed_row.history, panel_index) if reply else []
    problems.extend(contamination)
    return {
        "row_id": plan_row["row_id"],
        "key": plan_row["key"],
        "source": seed_row.source,
        "dialogue_id": seed_row.dialogue_id,
        "turn_index": seed_row.turn_index,
        "speaker_role": seed_row.speaker_role,
        "prompt_sha256": plan_row["prompt_sha256"],
        "messages_sha256": plan_row["prompt_sha256"],
        "raw_text": raw_text,
        "reply": reply,
        "finish_reason": finish_reason,
        "completion_tokens": int(usage["completion_tokens"]),
        "accepted": not problems,
        "drop_reasons": problems,
        "decontamination_reasons": list(contamination),
        "route": {
            "kind": HOSTED_ROUTE,
            "provider": HOSTED_PROVIDER,
            "model": TEACHER_MODEL_ID,
            "revision": TEACHER_REVISION,
        },
        "sampling": {
            "seed": request_seed,
            "max_tokens": HOSTED_MAX_TOKENS,
            "temperature": HOSTED_TEMPERATURE,
            "top_p": HOSTED_TOP_P,
            "thinking": False,
        },
        "usage": usage,
        "cost_usd": cost_usd,
    }


def _line_byte_rows(data: bytes) -> list[tuple[bytes, int, int]]:
    rows = []
    offset = 0
    for line in data.splitlines(keepends=True):
        end = offset + len(line)
        rows.append((line, offset, end))
        offset = end
    return rows


def _read_attempt_file_for_resume(path: Path) -> list[dict[str, Any]]:
    """Read attempts, discarding only a trailing partial line left by a crash."""
    if not path.is_file():
        return []
    data = path.read_bytes()
    if not data:
        return []
    rows = []
    truncate_at: int | None = None
    line_rows = _line_byte_rows(data)
    for index, (line, start, _end) in enumerate(line_rows):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            value = json.loads(stripped.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            if index == len(line_rows) - 1 and not data.endswith(b"\n"):
                truncate_at = start
                break
            raise HostedResumeError(f"{path}:{index + 1}: invalid JSON in incremental output") from error
        if not isinstance(value, dict):
            raise HostedResumeError(f"{path}:{index + 1}: each incremental row must be an object")
        rows.append(value)
    if truncate_at is not None:
        path.write_bytes(data[:truncate_at])
        data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        with path.open("ab") as handle:
            handle.write(b"\n")
    return rows


def load_hosted_resume_state(
    attempts_path: Path, plan: list[dict[str, Any]]
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Validate existing incremental rows and index them by the stable plan position."""
    expected_by_key = {str(row["key"]): row for row in plan}
    attempts: dict[int, dict[str, Any]] = {}
    prompt_tokens = 0
    completion_tokens = 0
    estimated_cost = 0.0
    finish_counts: Counter = Counter()
    quality_counts: Counter = Counter()
    contamination_counts: Counter = Counter()
    for line_index, attempt in enumerate(_read_attempt_file_for_resume(attempts_path), 1):
        key = str(attempt.get("key", ""))
        expected = expected_by_key.get(key)
        if expected is None:
            raise HostedResumeError(f"{attempts_path}:{line_index}: row key {key!r} is not in this run's selection")
        position = int(expected["position"])
        if position in attempts:
            raise HostedResumeError(f"{attempts_path}:{line_index}: duplicate row key {key!r}")
        if str(attempt.get("row_id", "")) != str(expected["row_id"]):
            raise HostedResumeError(f"{attempts_path}:{line_index}: row id mismatch for key {key!r}")
        if str(attempt.get("prompt_sha256", "")) != str(expected["prompt_sha256"]):
            raise HostedResumeError(f"{attempts_path}:{line_index}: prompt hash mismatch for key {key!r}")
        usage = attempt.get("usage") if isinstance(attempt.get("usage"), dict) else {}
        attempt_prompt = int(usage.get("prompt_tokens", 0) or 0)
        attempt_completion = int(usage.get("completion_tokens", 0) or 0)
        prompt_tokens += attempt_prompt
        completion_tokens += attempt_completion
        if isinstance(attempt.get("cost_usd"), (int, float)) and not isinstance(attempt.get("cost_usd"), bool):
            estimated_cost += float(attempt["cost_usd"])
        else:
            raise HostedResumeError(f"{attempts_path}:{line_index}: row key {key!r} has no recorded cost estimate")
        finish_counts[str(attempt.get("finish_reason"))] += 1
        for reason in attempt.get("drop_reasons") or []:
            quality_counts[str(reason)] += 1
        for reason in attempt.get("decontamination_reasons") or []:
            contamination_counts[str(reason)] += 1
        attempts[position] = attempt
    state = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "estimated_cost_usd": estimated_cost,
        "finish_counts": finish_counts,
        "quality_counts": quality_counts,
        "contamination_counts": contamination_counts,
        "resumed_attempt_rows": len(attempts),
    }
    return attempts, state


def _training_row_for_attempt(plan_row: dict[str, Any], attempt: dict[str, Any]) -> dict[str, Any] | None:
    if not attempt.get("accepted"):
        return None
    return training_row_for_reply(
        plan_row["seed"],
        str(attempt["reply"]),
        row_index=int(plan_row["position"]),
        model_id=TEACHER_MODEL_ID,
        model_revision=TEACHER_REVISION,
        decontamination=[],
    )


def training_rows_from_attempts(
    plan: list[dict[str, Any]], attempts: dict[int, dict[str, Any]], *, row_target: int
) -> list[dict[str, Any]]:
    rows = []
    by_position = {int(row["position"]): row for row in plan}
    for position in sorted(attempts):
        row = _training_row_for_attempt(by_position[position], attempts[position])
        if row is not None:
            rows.append(row)
        if len(rows) >= row_target:
            break
    return rows


def _write_spend(
    path: Path,
    *,
    prompt_tokens: int,
    completion_tokens: int,
    estimated_cost: float,
    max_cost_usd: float,
    input_usd_per_mtok: float,
    output_usd_per_mtok: float,
    attempts: int,
    accepted_rows: int,
    capped: bool = False,
) -> dict[str, Any]:
    value = {
        "schema": 1,
        "route": {
            "kind": HOSTED_ROUTE,
            "provider": HOSTED_PROVIDER,
            "model": TEACHER_MODEL_ID,
            "revision": TEACHER_REVISION,
        },
        "prices": {
            "input_usd_per_mtok": input_usd_per_mtok,
            "output_usd_per_mtok": output_usd_per_mtok,
        },
        "attempt_rows": attempts,
        "accepted_rows": accepted_rows,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "estimated_cost_usd": estimated_cost,
        "max_cost_usd": max_cost_usd,
        "capped": capped,
        "updated_unix": time.time(),
    }
    write_json(path, value)
    return value


def _append_jsonl_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(canonical_json(row) + "\n")
        handle.flush()


def _append_training_row(path: Path, row: dict[str, Any]) -> None:
    _append_jsonl_row(path, row)


def generate_hosted_tranche(
    seeds: Sequence[Any],
    client: ChatClientLike,
    output_dir: Path,
    *,
    row_target: int,
    panel_index: dict[str, Any],
    excluded_dialogue_ids: set[str] | None = None,
    prompt_repair: bool = False,
    seed: int = 42,
    max_cost_usd: float = HOSTED_TRANCHE_MAX_COST_USD,
    max_workers: int = HOSTED_TRANCHE_WORKERS,
    retries: int = HOSTED_TRANCHE_RETRIES,
    backoff_seconds: float = HOSTED_TRANCHE_BACKOFF_SECONDS,
    input_usd_per_mtok: float = HOSTED_INPUT_USD_PER_MTOK,
    output_usd_per_mtok: float = HOSTED_OUTPUT_USD_PER_MTOK,
    sleeper: Callable[[float], None] = time.sleep,
    deadline_check: Callable[[str], None] | None = None,
    batch_commit_hook: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Generate the bulk tranche incrementally, resuming rows by stable id and prompt hash.

    No request is admitted when its conservative worst-case token charge would cross the
    spend cap. Rows already written to ``generation-attempts.jsonl`` are never requested
    again; a row whose key, row id or prompt hash does not match the current plan aborts
    the resume rather than mixing generations.
    """
    if row_target <= 0:
        raise ValueError("row_target must be positive")
    if max_cost_usd <= 0:
        raise ValueError("max_cost_usd must be positive")
    if max_workers <= 0:
        raise ValueError("max_workers must be positive")
    if retries <= 0:
        raise ValueError("retries must be positive")
    if backoff_seconds < 0:
        raise ValueError("backoff_seconds must be non-negative")
    output_dir.mkdir(parents=True, exist_ok=True)
    attempts_path = output_dir / "generation-attempts.jsonl"
    rows_path = output_dir / "teacher-tranche.jsonl"
    spend_path = output_dir / "hosted-spend.json"
    plan = build_hosted_tranche_plan(seeds, prompt_repair=prompt_repair)
    by_position = {int(row["position"]): row for row in plan}
    attempts, state = load_hosted_resume_state(attempts_path, plan)
    prompt_tokens = int(state["prompt_tokens"])
    completion_tokens = int(state["completion_tokens"])
    estimated_cost = float(state["estimated_cost_usd"])
    finish_counts: Counter = state["finish_counts"]
    quality_counts: Counter = state["quality_counts"]
    contamination_counts: Counter = state["contamination_counts"]

    initial_rows = training_rows_from_attempts(plan, attempts, row_target=row_target)
    # Rebuild the derived training file once at startup. If a crash truncated it,
    # the attempt log is the authoritative resumable record.
    write_jsonl(rows_path, initial_rows)
    accepted_count = len(initial_rows)
    spend = _write_spend(
        spend_path,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        estimated_cost=estimated_cost,
        max_cost_usd=max_cost_usd,
        input_usd_per_mtok=input_usd_per_mtok,
        output_usd_per_mtok=output_usd_per_mtok,
        attempts=len(attempts),
        accepted_rows=accepted_count,
    )

    pending = [position for position in sorted(by_position) if position not in attempts]
    provider_failure: HostedProviderError | None = None
    capped = False
    for offset in range(0, len(pending), max_workers):
        if accepted_count >= row_target:
            break
        if deadline_check is not None:
            deadline_check(f"before hosted batch starting at offset {offset}")
        batch_positions = pending[offset : offset + max_workers]
        admitted_positions = []
        reserved_cost = estimated_cost
        for position in batch_positions:
            row_upper_cost = conservative_row_cost_usd(
                by_position[position]["messages"], input_usd_per_mtok, output_usd_per_mtok
            )
            if reserved_cost + row_upper_cost > max_cost_usd:
                capped = True
                break
            admitted_positions.append(position)
            reserved_cost += row_upper_cost
        if not admitted_positions:
            capped = True
            break
        results: dict[int, dict[str, Any]] = {}
        errors: dict[int, BaseException] = {}
        with ThreadPoolExecutor(max_workers=min(max_workers, len(admitted_positions))) as executor:
            futures = {
                executor.submit(
                    _complete_plan_row,
                    by_position[position],
                    client,
                    seed=seed,
                    retries=retries,
                    backoff_seconds=backoff_seconds,
                    sleeper=sleeper,
                    panel_index=panel_index,
                    input_usd_per_mtok=input_usd_per_mtok,
                    output_usd_per_mtok=output_usd_per_mtok,
                ): position
                for position in admitted_positions
            }
            for future in as_completed(futures):
                position = futures[future]
                try:
                    results[position] = future.result()
                except Exception as exc:  # noqa: BLE001 - write completed rows before failing the run
                    errors[position] = exc

        for position in sorted(results):
            attempt = results[position]
            _append_jsonl_row(attempts_path, attempt)
            attempts[position] = attempt
            usage = attempt["usage"]
            prompt_tokens += int(usage["prompt_tokens"])
            completion_tokens += int(usage["completion_tokens"])
            estimated_cost += float(attempt["cost_usd"])
            finish_counts[str(attempt.get("finish_reason"))] += 1
            for reason in attempt.get("drop_reasons") or []:
                quality_counts[str(reason)] += 1
            for reason in attempt.get("decontamination_reasons") or []:
                contamination_counts[str(reason)] += 1
            training_row = _training_row_for_attempt(by_position[position], attempt)
            if training_row is not None and accepted_count < row_target:
                _append_training_row(rows_path, training_row)
                accepted_count += 1
            spend = _write_spend(
                spend_path,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                estimated_cost=estimated_cost,
                max_cost_usd=max_cost_usd,
                input_usd_per_mtok=input_usd_per_mtok,
                output_usd_per_mtok=output_usd_per_mtok,
                attempts=len(attempts),
                accepted_rows=accepted_count,
            )
        if batch_commit_hook is not None:
            batch_commit_hook()
        if errors:
            position = sorted(errors)[0]
            error = errors[position]
            row = by_position[position]
            if isinstance(error, HostedProviderError):
                provider_failure = error
            else:
                provider_failure = HostedProviderError(
                    f"hosted provider row {row['row_id']} failed unexpectedly: {error}"
                )
            break
        if capped:
            break

    final_rows = training_rows_from_attempts(plan, attempts, row_target=row_target)
    write_jsonl(rows_path, final_rows)
    if final_rows:
        validate_teacher_training_rows(final_rows, excluded_dialogue_ids or set())
    accepted_count = len(final_rows)
    if provider_failure is None and not capped and accepted_count == 0 and pending:
        raise HostedTrancheError("teacher generation produced no acceptable rows")
    if capped:
        spend = _write_spend(
            spend_path,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost=estimated_cost,
            max_cost_usd=max_cost_usd,
            input_usd_per_mtok=input_usd_per_mtok,
            output_usd_per_mtok=output_usd_per_mtok,
            attempts=len(attempts),
            accepted_rows=accepted_count,
            capped=True,
        )
        raise HostedCostCapExceeded(
            f"hosted tranche spend cap reached: running estimate ${estimated_cost:.4f}; "
            f"next conservative row admission would exceed ${max_cost_usd:.4f}"
        )
    if provider_failure is not None:
        raise provider_failure

    generated_tokens = completion_tokens
    return {
        "row_target": row_target,
        "rows_written": accepted_count,
        "attempt_rows": len(attempts),
        "candidate_rows_selected": len(plan),
        "resumed_attempt_rows": int(state["resumed_attempt_rows"]),
        "generated_tokens": generated_tokens,
        "prompt_tokens": prompt_tokens,
        "estimated_cost_usd": estimated_cost,
        "spend": spend,
        "finish_reasons": dict(sorted(finish_counts.items())),
        "drop_reasons": dict(sorted(quality_counts.items())),
        "decontamination_drops": dict(sorted(contamination_counts.items())),
        "sampling": {
            "n": 1,
            "temperature": HOSTED_TEMPERATURE,
            "top_p": HOSTED_TOP_P,
            "max_tokens": HOSTED_MAX_TOKENS,
            "seed": seed,
            "thinking": False,
        },
        "route": {
            "kind": HOSTED_ROUTE,
            "provider": HOSTED_PROVIDER,
            "model": TEACHER_MODEL_ID,
            "revision": TEACHER_REVISION,
        },
        "artifacts": {
            "training_rows_sha256": sha256_file(rows_path),
            "generation_attempts_sha256": sha256_file(attempts_path) if attempts_path.is_file() else "",
        },
    }
