"""Hosted-provider teacher style samples and their strict artifact validation."""

import time
from pathlib import Path
from typing import Any, Protocol

from competition.initials.evaluation.jsonl import canonical_json, read_jsonl, sha256_file, sha256_text, write_json
from competition.initials.teacher.core import (
    HOSTED_STYLE_PROVIDER,
    HOSTED_STYLE_ROUTE,
    REPLY_PRIOR_SYSTEM,
    REPLY_PRIOR_SYSTEM_REPAIRED,
    TEACHER_MODEL_ID,
    TEACHER_REVISION,
    clean_candidate_text,
    conversation_block_from_prompt,
    normalize_panel_rows,
    reply_prior_messages,
    strip_empty_thought_prefix,
)
from competition.initials.teacher.gate import style_sample_indices, validate_unseen_gate_rows, validation_domain

HOSTED_ROUTE = HOSTED_STYLE_ROUTE
HOSTED_PROVIDER = HOSTED_STYLE_PROVIDER
HOSTED_SAMPLE_ROWS = 50
HOSTED_MAX_TOKENS = 80
HOSTED_TEMPERATURE = 0.7
HOSTED_TOP_P = 0.95
HOSTED_SEED = 42
HOSTED_TIMEOUT_SECONDS = 120.0
HOSTED_INPUT_USD_PER_MTOK = 0.07
HOSTED_OUTPUT_USD_PER_MTOK = 0.34


class ChatClientLike(Protocol):
    def chat_completion(self, **kwargs: Any) -> Any: ...


def hosted_style_messages(row: dict[str, Any], prompt_repair: bool = False) -> list[dict[str, str]]:
    system = REPLY_PRIOR_SYSTEM_REPAIRED if prompt_repair else REPLY_PRIOR_SYSTEM
    return reply_prior_messages(conversation_block_from_prompt(row["prompt"]), system)


def hosted_messages_sha256(messages: list[dict[str, str]]) -> str:
    return sha256_text(canonical_json(messages))


def expected_style_ids(rows: list[dict[str, Any]]) -> list[str]:
    return [str(rows[index]["id"]) for index in style_sample_indices(len(rows), HOSTED_SAMPLE_ROWS)]


def validate_router_model_info(document: dict[str, Any], provider: str = HOSTED_PROVIDER) -> None:
    """Validate the router's live provider capabilities before any paid style request."""
    models = document.get("data") if isinstance(document.get("data"), list) else []
    matches = [row for row in models if isinstance(row, dict) and row.get("id") == TEACHER_MODEL_ID]
    if len(matches) != 1:
        raise ValueError(f"the HF router does not list exactly one live model entry for {TEACHER_MODEL_ID}")
    model = matches[0]
    reasoning = model.get("reasoning") if isinstance(model.get("reasoning"), dict) else {}
    if reasoning.get("mandatory") is not False or reasoning.get("default_enabled") is not False:
        raise ValueError(f"the hosted {TEACHER_MODEL_ID} route does not default reasoning to off")
    providers = model.get("providers") if isinstance(model.get("providers"), list) else []
    provider_rows = [row for row in providers if isinstance(row, dict) and row.get("provider") == provider]
    if len(provider_rows) != 1:
        raise ValueError(f"the HF router does not list {provider} for {TEACHER_MODEL_ID}")
    row = provider_rows[0]
    if row.get("status") != "live":
        raise ValueError(f"{provider} is not live for {TEACHER_MODEL_ID}")
    supported = set(row.get("supported_parameters") or [])
    required = {"max_tokens", "temperature", "top_p", "seed"}
    missing = sorted(required - supported)
    if missing:
        raise ValueError(f"{provider} does not expose required sampling parameters: {missing}")


def validate_hosted_provider_info(info: Any, provider: str = HOSTED_PROVIDER) -> None:
    if str(getattr(info, "sha", "")) != TEACHER_REVISION:
        raise ValueError(
            f"hosted teacher revision is {getattr(info, 'sha', '<missing>')}, not approved revision {TEACHER_REVISION}"
        )
    mappings = list(getattr(info, "inference_provider_mapping", None) or [])
    matches = [mapping for mapping in mappings if getattr(mapping, "provider", "") == provider]
    if not matches:
        raise ValueError(f"{provider} does not serve {TEACHER_MODEL_ID} through HF Inference Providers")
    mapping = matches[0]
    if getattr(mapping, "status", "") != "live" or getattr(mapping, "task", "") != "conversational":
        raise ValueError(f"{provider} is not live for conversational inference on {TEACHER_MODEL_ID}")


def validate_hosted_style_rows(
    artifact_rows: list[dict[str, Any]],
    gate_rows: list[dict[str, Any]],
    *,
    prompt_repair: bool = False,
    seed: int = HOSTED_SEED,
) -> dict[str, Any]:
    """Bind a 50-row style artifact to the sealed rows, hosted route and sampling metadata."""
    validate_unseen_gate_rows(gate_rows, 300)
    indices = style_sample_indices(len(gate_rows), HOSTED_SAMPLE_ROWS)
    expected_rows = [gate_rows[index] for index in indices]
    if len(artifact_rows) != HOSTED_SAMPLE_ROWS:
        raise ValueError(
            f"hosted style artifact must contain exactly {HOSTED_SAMPLE_ROWS} rows, got {len(artifact_rows)}"
        )
    total_prompt_tokens = 0
    total_completion_tokens = 0
    for index, (artifact, row) in enumerate(zip(artifact_rows, expected_rows, strict=True), 1):
        row_id = str(row["id"])
        if str(artifact.get("id", "")) != row_id:
            raise ValueError(f"hosted style row {index} has id {artifact.get('id')!r}, expected {row_id!r}")
        messages = hosted_style_messages(row, prompt_repair=prompt_repair)
        if str(artifact.get("messages_sha256", "")) != hosted_messages_sha256(messages):
            raise ValueError(f"hosted style row {row_id} messages do not match the sealed gate prompt")
        route = artifact.get("route") if isinstance(artifact.get("route"), dict) else {}
        expected_route = {
            "kind": HOSTED_ROUTE,
            "provider": HOSTED_PROVIDER,
            "model": TEACHER_MODEL_ID,
            "revision": TEACHER_REVISION,
        }
        for key, expected in expected_route.items():
            if route.get(key) != expected:
                raise ValueError(f"hosted style row {row_id} route {key} is not {expected!r}")
        if artifact.get("prompt_repair") is not prompt_repair:
            raise ValueError(f"hosted style row {row_id} has the wrong prompt_repair flag")
        sampling = artifact.get("sampling") if isinstance(artifact.get("sampling"), dict) else {}
        expected_sampling = {
            "seed": seed + index,
            "max_tokens": HOSTED_MAX_TOKENS,
            "temperature": HOSTED_TEMPERATURE,
            "top_p": HOSTED_TOP_P,
            "thinking": False,
        }
        for key, expected in expected_sampling.items():
            if sampling.get(key) != expected:
                raise ValueError(f"hosted style row {row_id} sampling {key} is not {expected!r}")
        if not isinstance(artifact.get("reply"), str) or not isinstance(artifact.get("raw_text"), str):
            raise ValueError(f"hosted style row {row_id} must contain raw and cleaned reply text")
        usage = artifact.get("usage") if isinstance(artifact.get("usage"), dict) else {}
        total_prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        total_completion_tokens += int(usage.get("completion_tokens", 0) or 0)
    return {
        "rows": len(artifact_rows),
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "total_tokens": total_prompt_tokens + total_completion_tokens,
    }


def hosted_content_text(content: Any) -> str:
    """Extract text from the OpenAI-compatible content shapes returned by hosted providers."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(content or "")


def hosted_usage_dict(output: Any) -> dict[str, int]:
    """Extract token usage from either an object or a mapping-shaped provider response."""
    usage = getattr(output, "usage", None)
    if usage is None and isinstance(output, dict):
        usage = output.get("usage")
    if usage is None:
        return {}
    values = usage if isinstance(usage, dict) else vars(usage)
    return {
        key: int(values.get(key, 0) or 0)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        if values.get(key) is not None
    }


def generate_hosted_style_sample(
    rows: list[dict[str, Any]],
    client: ChatClientLike,
    output_path: Path,
    template_path: Path,
    *,
    prompt_repair: bool = False,
    seed: int = HOSTED_SEED,
    max_cost_usd: float = 0.50,
    input_usd_per_mtok: float = HOSTED_INPUT_USD_PER_MTOK,
    output_usd_per_mtok: float = HOSTED_OUTPUT_USD_PER_MTOK,
    retries: int = 3,
) -> dict[str, Any]:
    """Write the decisional 50-reply style sample through HF Inference Providers."""
    validate_unseen_gate_rows(rows, 300)
    if retries < 1:
        raise ValueError("retries must be positive")
    indices = style_sample_indices(len(rows), HOSTED_SAMPLE_ROWS)
    sample_rows = [rows[index] for index in indices]
    artifact_rows = []
    prompt_tokens = 0
    completion_tokens = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(sample_rows, 1):
            messages = hosted_style_messages(row, prompt_repair=prompt_repair)
            request_seed = seed + index
            error = None
            output = None
            for attempt in range(1, retries + 1):
                try:
                    output = client.chat_completion(
                        model=TEACHER_MODEL_ID,
                        messages=messages,
                        max_tokens=HOSTED_MAX_TOKENS,
                        temperature=HOSTED_TEMPERATURE,
                        top_p=HOSTED_TOP_P,
                        seed=request_seed,
                        stream=False,
                    )
                    break
                except Exception as exc:  # noqa: BLE001 - retry transient provider failures, then fail the sample
                    error = exc
                    if attempt == retries:
                        raise RuntimeError(
                            f"hosted style row {row['id']} failed after {retries} attempts: {exc}"
                        ) from exc
                    time.sleep(min(2**attempt, 8))
            if output is None:
                raise RuntimeError(f"hosted style row {row['id']} produced no response: {error}")
            choices = getattr(output, "choices", None) or []
            if not choices:
                raise RuntimeError(f"hosted style row {row['id']} returned no choices")
            message = getattr(choices[0], "message", None)
            raw_text = hosted_content_text(getattr(message, "content", ""))
            usage = hosted_usage_dict(output)
            prompt_tokens += int(usage.get("prompt_tokens", 0))
            completion_tokens += int(usage.get("completion_tokens", 0))
            estimated_cost = (prompt_tokens * input_usd_per_mtok + completion_tokens * output_usd_per_mtok) / 1_000_000
            if estimated_cost > max_cost_usd:
                raise RuntimeError(f"hosted style sample cost cap exceeded after row {index}: ${estimated_cost:.4f}")
            artifact = {
                "id": row["id"],
                "source": str((row.get("meta") or {}).get("source", "")),
                "validation_domain": validation_domain(row),
                "conversation": conversation_block_from_prompt(row["prompt"]),
                "reply": clean_candidate_text(strip_empty_thought_prefix(raw_text)),
                "raw_text": raw_text,
                "messages_sha256": hosted_messages_sha256(messages),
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
                "prompt_repair": prompt_repair,
                "usage": usage,
                "finish_reason": getattr(choices[0], "finish_reason", None),
            }
            handle.write(canonical_json(artifact) + "\n")
            handle.flush()
            artifact_rows.append(artifact)
    sample_hash = sha256_file(output_path)
    write_json(
        template_path,
        {
            "schema": 1,
            "sample_sha256": sample_hash,
            "bad_count": None,
            "bad_row_ids": [],
            "reviewer": "",
            "notes": "Mark wrong-speaker replies, assistant boilerplate, thought or markup leaks, and unusable text.",
        },
    )
    validate_hosted_style_rows(artifact_rows, rows, prompt_repair=prompt_repair, seed=seed)
    return {
        "rows": len(artifact_rows),
        "sample_sha256": sample_hash,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "estimated_cost_usd": (prompt_tokens * input_usd_per_mtok + completion_tokens * output_usd_per_mtok)
        / 1_000_000,
        "route": {
            "kind": HOSTED_ROUTE,
            "provider": HOSTED_PROVIDER,
            "model": TEACHER_MODEL_ID,
            "revision": TEACHER_REVISION,
        },
        "prompt_repair": prompt_repair,
    }


def load_sealed_gate_rows(path: Path, expected_sha256: str) -> list[dict[str, Any]]:
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"{path} does not match the sealed gate300u sha256")
    rows = normalize_panel_rows(read_jsonl(path), str(path))
    validate_unseen_gate_rows(rows, 300)
    return rows
