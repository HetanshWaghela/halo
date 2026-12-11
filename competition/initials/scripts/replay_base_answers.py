"""Write verified base-model answers for instruction-preserving replay prompts."""

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from competition.initials.evaluation.client import ChatClient, ChatServerError
from competition.initials.evaluation.jsonl import (
    canonical_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    write_json,
    write_jsonl,
)
from competition.initials.evaluation.rendering import RenderedLength
from competition.initials.evaluation.rule_verifiers import (
    has_repeated_ngram,
    train_family_for_check,
    validate_replay_checks,
    verify_rule_answer,
)

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
BASE_REVISION = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"
SEED = 42
MAX_NEW_TOKENS = 1024
MAX_RENDERED_TOKENS = 1024
SAMPLE_TEMPERATURE = 0.7
WORKERS = 64
BATCH_SIZE = 256
THINKING_RE = re.compile(r"<\|think\|>|<\|channel>thought|<channel\|>|</?think>", re.IGNORECASE)
PLAIN_KINDS = {"letter-list", "acronym", "spelling"}


def payload(prompt: dict[str, Any], model: str, seed: int, temperature: float, max_tokens: int) -> dict[str, Any]:
    return {
        "model": model,
        "messages": prompt["messages"],
        "n": 1,
        "temperature": temperature,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def prompt_row_hash(prompt: dict[str, Any]) -> str:
    return sha256_text(canonical_json(prompt))


def rule_free_payload(prompt: dict[str, Any], model: str, seed: int, max_tokens: int) -> dict[str, Any]:
    rule_free = dict(prompt)
    rule_free["messages"] = [{"role": "user", "content": str(prompt["rule_free_task"])}]
    return payload(rule_free, model, seed, 0.0, max_tokens)


def completion_with_retries(client: Any, request: dict[str, Any], max_retries: int = 2) -> dict[str, Any]:
    for attempt in range(max_retries + 1):
        try:
            return client.chat_completion(request)
        except ChatServerError as error:
            if not error.transient or attempt >= max_retries:
                raise
            time.sleep(0.25 * (attempt + 1))
    raise AssertionError("unreachable retry state")


def prompt_requests(
    prompt: dict[str, Any], model: str, seed: int, max_tokens: int
) -> list[tuple[str, dict[str, Any]]]:
    requests = [
        ("temperature-0.0", payload(prompt, model, seed, 0.0, max_tokens)),
        (f"temperature-{SAMPLE_TEMPERATURE}", payload(prompt, model, seed, SAMPLE_TEMPERATURE, max_tokens)),
    ]
    if str((prompt.get("meta") or {}).get("prompt_kind", "")) == "rule":
        requests.append(("rule-free-temperature-0.0", rule_free_payload(prompt, model, seed, max_tokens)))
    return requests


def responses_for_prompt(
    client: Any, prompt: dict[str, Any], model: str, seed: int, max_tokens: int, max_retries: int
) -> list[tuple[str, dict[str, Any]]]:
    return [
        (name, completion_with_retries(client, request, max_retries))
        for name, request in prompt_requests(prompt, model, seed, max_tokens)
    ]


def response_text_and_finish(response: dict[str, Any]) -> tuple[str, str]:
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError("server response does not contain exactly one choice")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise RuntimeError("server response choice is malformed")
    message = choice.get("message", {}) if isinstance(choice.get("message"), dict) else {}
    content = message.get("content", "")
    if isinstance(content, list):
        content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return str(content).strip(), str(choice.get("finish_reason", ""))


def response_completion_tokens(response: dict[str, Any]) -> int | None:
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return None
    value = usage.get("completion_tokens")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def response_hit_cap(response: dict[str, Any], finish_reason: str, max_tokens: int) -> bool:
    completion_tokens = response_completion_tokens(response)
    return finish_reason == "length" or completion_tokens is not None and completion_tokens >= max_tokens


def basic_drop_reason(answer: str, finish_reason: str, cap_hit: bool | None = None) -> str | None:
    if finish_reason == "length" or cap_hit is True:
        return "length_cap"
    if not answer:
        return "empty_answer"
    if THINKING_RE.search(answer):
        return "thinking_tags"
    if has_repeated_ngram(answer, 8, 3):
        return "repeated_8gram"
    return None


def evaluate_candidate(
    prompt: dict[str, Any],
    name: str,
    answer: str,
    finish_reason: str,
    renderer: Any,
    max_rendered_tokens: int,
    render_cache: dict[str, int],
    cap_hit: bool | None = None,
) -> dict[str, Any]:
    reason = basic_drop_reason(answer, finish_reason, cap_hit)
    results = {}
    if reason is None and isinstance(prompt.get("checks"), list):
        results = verify_rule_answer(answer, prompt["checks"])
        if not all(results.values()):
            reason = "rule_check_failed"
    rendered_tokens = 0
    if reason is None:
        if answer not in render_cache:
            messages = [*prompt["messages"], {"role": "assistant", "content": answer}]
            render_cache[answer] = renderer.count(messages)
        rendered_tokens = render_cache[answer]
        if rendered_tokens > max_rendered_tokens:
            reason = "over_max_rendered_tokens"
    return {
        "name": name,
        "answer": answer,
        "finish_reason": finish_reason,
        "drop_reason": reason,
        "constraint_results": results,
        "rendered_tokens": rendered_tokens,
    }


def selectable(candidate: dict[str, Any]) -> bool:
    return candidate["drop_reason"] is None


def validate_prompt_row(row: dict[str, Any], path: Path, index: int) -> None:
    if not row.get("id") or not row.get("source") or not isinstance(row.get("messages"), list):
        raise ValueError(f"{path}:{index}: prompt rows need id, source and messages")
    messages = row["messages"]
    if len(messages) != 1 or messages[0].get("role") != "user" or not isinstance(messages[0].get("content"), str):
        raise ValueError(f"{path}:{index}: replay prompts must be one user turn")
    checks = row.get("checks")
    kind = str((row.get("meta") or {}).get("prompt_kind", ""))
    if checks is None:
        if kind not in PLAIN_KINDS:
            raise ValueError(f"{path}:{index}: rows without checks need a plain prompt kind")
        return
    validate_replay_checks(checks)
    if kind == "rule" and not isinstance(row.get("rule_free_task"), str):
        raise ValueError(f"{path}:{index}: rule rows need rule_free_task text for the binding check")


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab") as handle:
        for row in rows:
            handle.write((canonical_json(row) + "\n").encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())


def existing_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or not path.read_bytes():
        return []
    return read_jsonl(path)


def rows_by_id(
    rows: list[dict[str, Any]], prompt_ids: set[str], path: Path, prompt_hashes: dict[str, str] | None = None
) -> dict[str, dict[str, Any]]:
    by_id = {}
    for index, row in enumerate(rows, 1):
        row_id = str(row.get("id", ""))
        if not row_id or row_id in by_id:
            raise ValueError(f"{path}:{index}: missing or duplicate id")
        if row_id not in prompt_ids:
            raise ValueError(f"{path}:{index}: id {row_id!r} is not in the prompt input")
        if prompt_hashes is not None:
            recorded = str((row.get("meta") or {}).get("prompt_sha256") or row.get("prompt_sha256") or "")
            if recorded != prompt_hashes[row_id]:
                raise ValueError(
                    f"{path}:{index}: id {row_id!r} was written under a different prompt hash; "
                    "use a fresh output directory instead of resuming across a prompt rebuild"
                )
        by_id[row_id] = row
    return by_id


def rule_free_detail(prompt: dict[str, Any], answer: str, finish_reason: str, cap_hit: bool) -> dict[str, Any]:
    checks = prompt.get("checks") if isinstance(prompt.get("checks"), list) else []
    results = verify_rule_answer(answer, checks) if checks else {}
    return {
        "answer": answer,
        "finish_reason": finish_reason,
        "drop_reason": basic_drop_reason(answer, finish_reason, cap_hit),
        "constraints": results,
        "passes_rule_checks": bool(results) and all(results.values()),
    }


def verification_detail(
    prompt: dict[str, Any],
    candidates: list[dict[str, Any]],
    selected: dict[str, Any] | None,
    rule_free: dict[str, Any] | None = None,
) -> dict[str, Any]:
    detail = {
        "prompt_kind": str((prompt.get("meta") or {}).get("prompt_kind", "unknown")),
        "checks": prompt.get("checks") if isinstance(prompt.get("checks"), list) else [],
        "candidates": [
            {
                "name": candidate["name"],
                "drop_reason": candidate["drop_reason"],
                "rendered_tokens": candidate["rendered_tokens"],
                "constraints": candidate["constraint_results"],
                "selected": selected is not None and candidate["name"] == selected["name"],
            }
            for candidate in candidates
        ],
    }
    if rule_free is not None:
        detail["rule_free"] = {
            "drop_reason": rule_free["drop_reason"],
            "finish_reason": rule_free["finish_reason"],
            "constraints": rule_free["constraints"],
            "passes_rule_checks": rule_free["passes_rule_checks"],
        }
    if detail["prompt_kind"] == "rule":
        if rule_free is None or rule_free["drop_reason"] is not None:
            detail["binding"] = None
        else:
            detail["binding"] = not rule_free["passes_rule_checks"]
    return detail


def training_row(
    prompt: dict[str, Any], answer: str, model: str, revision: str, rendered_tokens: int, verification: dict[str, Any]
) -> dict[str, Any]:
    meta = dict(prompt.get("meta") or {})
    group = str(meta.get("group") or prompt["id"])
    row_meta = {
        "source": str(prompt["source"]),
        "license": str(meta.get("license", "unknown")),
        "group": group,
        "split": "train",
        "letters": "",
        "noise": "clean",
        "wording": "new",
        "panel": "general",
        "clean_letters": "",
        "dialogue_id": str(prompt["id"]),
        "turn_index": 1,
        "scenario_group": f"{meta.get('dataset', prompt['source'])}:{meta.get('revision', 'unknown')}:{group}",
        "near_duplicate": False,
        "distilled": True,
        "model": model,
        "model_revision": revision,
        "rendered_tokens": rendered_tokens,
        "prompt_kind": str(meta.get("prompt_kind", "unknown")),
        "prompt_sha256": prompt_row_hash(prompt),
        "verification": verification,
    }
    if verification.get("binding") is not None:
        row_meta["rule_binding"] = bool(verification["binding"])
    for key in (
        "rule_families",
        "topic",
        "letter_set",
        "acronym",
        "spelling_word",
        "rule_placement",
        "verse",
        "base_prompt",
    ):
        if key in meta:
            row_meta[key] = meta[key]
    if isinstance(prompt.get("checks"), list):
        row_meta["checks"] = prompt["checks"]
    return {
        "id": str(prompt["id"]),
        "messages": [*prompt["messages"], {"role": "assistant", "content": answer}],
        "meta": row_meta,
    }


def server_identity(endpoint: str, timeout: float = 30.0) -> dict[str, str]:
    root = endpoint.rstrip("/")
    for suffix in ("/v1/chat/completions", "/chat/completions", "/v1"):
        if root.endswith(suffix):
            root = root[: -len(suffix)]
            break
    for suffix, keys in (("/server_info", ("version", "vllm_version")), ("/version", ("version", "vllm_version"))):
        try:
            with urllib.request.urlopen(root + suffix, timeout=timeout) as response:
                value = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            continue
        if isinstance(value, dict):
            for key in keys:
                if value.get(key):
                    return {"vllm_version": str(value[key])}
            env = value.get("vllm_env") if isinstance(value.get("vllm_env"), dict) else {}
            if env.get("VLLM_HALO_PATCHES"):
                return {"vllm_halo_patches": str(env["VLLM_HALO_PATCHES"])}
    return {"vllm_version": "unknown"}


def ordered_by_input(rows_by_id: dict[str, dict[str, Any]], prompts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [rows_by_id[str(prompt["id"])] for prompt in prompts if str(prompt["id"]) in rows_by_id]


def word_minimum_bin(check: dict[str, Any]) -> str | None:
    if str(check.get("type")) != "length_constraints:number_words" or str(check.get("relation")) != "at least":
        return None
    count = int(check.get("num_words", 0))
    if 30 <= count <= 149:
        return "30-149"
    if 150 <= count <= 299:
        return "150-299"
    if 300 <= count <= 480:
        return "300-480"
    return "outside-30-480"


def accepted_rule_distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    separators: Counter = Counter()
    highlight_styles: Counter = Counter()
    minimum_bins: Counter = Counter()
    binding: Counter = Counter()
    for row in rows:
        meta = row.get("meta") or {}
        if str(meta.get("prompt_kind")) != "rule":
            continue
        binding_value = meta.get("rule_binding")
        binding["binding" if binding_value is True else "non_binding" if binding_value is False else "unknown"] += 1
        for check in meta.get("checks") or []:
            kind = str(check.get("type"))
            if kind == "length_constraints:number_paragraphs":
                separators[str(check.get("separator", "***"))] += 1
            elif kind == "detectable_format:number_highlighted_sections":
                highlight_styles[str(check.get("highlight_style", "generic"))] += 1
            else:
                minimum = word_minimum_bin(check)
                if minimum:
                    minimum_bins[minimum] += 1
    return {
        "paragraph_separators": dict(sorted(separators.items())),
        "highlight_styles": dict(sorted(highlight_styles.items())),
        "requested_word_minimum_bins": dict(sorted(minimum_bins.items())),
        "binding_rows": dict(sorted(binding.items())),
    }


def verification_summary(rows: list[dict[str, Any]], drops: list[dict[str, Any]]) -> dict[str, Any]:
    details = []
    for row in rows:
        detail = (row.get("meta") or {}).get("verification")
        if isinstance(detail, dict):
            details.append((detail, True))
    for row in drops:
        detail = row.get("verification")
        if isinstance(detail, dict):
            details.append((detail, False))
    candidate_drops: Counter = Counter()
    selected_by: Counter = Counter()
    kind_counts: dict[str, Counter] = {}
    family_prompts: Counter = Counter()
    family_passing: Counter = Counter()
    candidates = 0
    passing = 0
    length_cap_by_minimum: dict[str, Counter] = {}
    binding_counts: Counter = Counter()
    for detail, kept in details:
        kind = str(detail.get("prompt_kind", "unknown"))
        counts = kind_counts.setdefault(kind, Counter())
        counts["prompts"] += 1
        counts["rows"] += int(kept)
        checks = detail.get("checks") or []
        family_prompts.update(train_family_for_check(check) for check in checks)
        if kind == "rule":
            binding_value = detail.get("binding")
            binding_counts[
                "binding" if binding_value is True else "non_binding" if binding_value is False else "unknown"
            ] += 1
        minimum_bin = next((word_minimum_bin(check) for check in checks if word_minimum_bin(check)), None)
        for candidate in detail.get("candidates") or []:
            candidates += 1
            counts["candidates"] += 1
            if candidate.get("drop_reason"):
                candidate_drops[str(candidate["drop_reason"])] += 1
                counts[f"drop_{candidate['drop_reason']}"] += 1
                if minimum_bin and candidate.get("drop_reason") == "length_cap":
                    length_cap_by_minimum.setdefault(minimum_bin, Counter())["length_cap_candidates"] += 1
            if minimum_bin:
                length_cap_by_minimum.setdefault(minimum_bin, Counter())["candidates"] += 1
            if not candidate.get("drop_reason") and all((candidate.get("constraints") or {}).values()):
                passing += 1
                counts["passing_candidates"] += 1
                family_passing.update(train_family_for_check(check) for check in checks)
            if candidate.get("selected"):
                selected_by[str(candidate["name"])] += 1
    families = {}
    for family in sorted(family_prompts):
        prompts = family_prompts[family]
        passed = family_passing[family]
        families[family] = {
            "prompt_rule_instances": prompts,
            "passing_candidate_instances": passed,
            "passing_candidate_rate": passed / (2 * prompts) if prompts else 0.0,
        }
    kinds = {}
    for kind, counts in sorted(kind_counts.items()):
        kinds[kind] = {
            "prompts": counts["prompts"],
            "rows": counts["rows"],
            "row_rate": counts["rows"] / counts["prompts"] if counts["prompts"] else 0.0,
            "candidates": counts["candidates"],
            "passing_candidates": counts["passing_candidates"],
        }
    cap_distribution = {}
    for minimum, counts in sorted(length_cap_by_minimum.items()):
        total = counts["candidates"]
        cap_distribution[minimum] = {
            "candidates": total,
            "length_cap_candidates": counts["length_cap_candidates"],
            "length_cap_rate": counts["length_cap_candidates"] / total if total else 0.0,
        }
    return {
        "samples_per_prompt": {"rule": 3, "plain": 2},
        "temperatures": [0.0, SAMPLE_TEMPERATURE],
        "candidates": candidates,
        "passing_candidates": passing,
        "candidate_drops": dict(sorted(candidate_drops.items())),
        "selected_by": dict(sorted(selected_by.items())),
        "by_prompt_kind": kinds,
        "by_rule_family": families,
        "binding_rows": dict(sorted(binding_counts.items())),
        "accepted_rule_distribution": accepted_rule_distribution(rows),
        "length_cap_candidates_by_requested_word_minimum": cap_distribution,
    }


def process_prompt_responses(
    prompt: dict[str, Any],
    responses: list[tuple[str, dict[str, Any]]],
    model: str,
    revision: str,
    renderer: Any,
    max_tokens: int,
    max_rendered_tokens: int,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    response_map = dict(responses)
    render_cache: dict[str, int] = {}
    candidates = []
    for name in ("temperature-0.0", f"temperature-{SAMPLE_TEMPERATURE}"):
        response = response_map[name]
        answer, finish_reason = response_text_and_finish(response)
        candidates.append(
            evaluate_candidate(
                prompt,
                name,
                answer,
                finish_reason,
                renderer,
                max_rendered_tokens,
                render_cache,
                cap_hit=response_hit_cap(response, finish_reason, max_tokens),
            )
        )
    rule_free = None
    if "rule-free-temperature-0.0" in response_map:
        response = response_map["rule-free-temperature-0.0"]
        answer, finish_reason = response_text_and_finish(response)
        rule_free = rule_free_detail(
            prompt,
            answer,
            finish_reason,
            response_hit_cap(response, finish_reason, max_tokens),
        )
    selected = next((candidate for candidate in candidates if selectable(candidate)), None)
    verification = verification_detail(prompt, candidates, selected, rule_free)
    if selected is not None:
        return (
            training_row(prompt, selected["answer"], model, revision, selected["rendered_tokens"], verification),
            None,
        )
    reason = next(
        (str(candidate["drop_reason"]) for candidate in candidates if candidate["drop_reason"]),
        "rule_check_failed",
    )
    return None, {
        "id": str(prompt["id"]),
        "source": str(prompt["source"]),
        "reason": reason,
        "prompt_sha256": prompt_row_hash(prompt),
        "verification": verification,
    }


def generate_answers(
    input_path: Path,
    output_dir: Path,
    endpoint: str,
    model: str,
    revision: str,
    tokenizer_dir: Path | None,
    seed: int = SEED,
    workers: int = WORKERS,
    batch_size: int = BATCH_SIZE,
    timeout: float = 300.0,
    max_tokens: int = MAX_NEW_TOKENS,
    max_rendered_tokens: int = MAX_RENDERED_TOKENS,
    max_items: int | None = None,
    renderer: Any = None,
    client: Any = None,
    expected_input_sha256: str | None = None,
    max_retries: int = 2,
) -> dict[str, Any]:
    input_sha256 = sha256_file(input_path)
    if expected_input_sha256 is not None and input_sha256 != expected_input_sha256:
        raise ValueError(
            f"prompt input sha256 mismatch: expected {expected_input_sha256}, got {input_sha256}; "
            "refusing to start answer generation"
        )
    prompts = read_jsonl(input_path)
    if max_items is not None:
        prompts = prompts[:max_items]
    for index, prompt in enumerate(prompts, 1):
        validate_prompt_row(prompt, input_path, index)
    prompt_ids = [str(prompt["id"]) for prompt in prompts]
    if len(set(prompt_ids)) != len(prompt_ids):
        raise ValueError("prompt input contains duplicate ids")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "instruction-replay-answers.jsonl"
    drops_path = output_dir / "instruction-replay-answers-dropped.jsonl"
    prompt_id_set = set(prompt_ids)
    prompt_hashes = {str(prompt["id"]): prompt_row_hash(prompt) for prompt in prompts}
    output_by_id = rows_by_id(existing_rows(output_path), prompt_id_set, output_path, prompt_hashes)
    drops_by_id = rows_by_id(existing_rows(drops_path), prompt_id_set, drops_path, prompt_hashes)
    completed = set(output_by_id) | set(drops_by_id)
    remaining = [prompt for prompt in prompts if str(prompt["id"]) not in completed]
    if renderer is None:
        if tokenizer_dir is None:
            raise ValueError("tokenizer_dir is required when no renderer is supplied")
        renderer = RenderedLength(tokenizer_dir)
    if client is None:
        client = ChatClient(endpoint, timeout=timeout)
    server = server_identity(endpoint, timeout=min(30.0, timeout))

    completed_in_run = 0
    for start in range(0, len(remaining), batch_size):
        batch = remaining[start : start + batch_size]
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {
                pool.submit(responses_for_prompt, client, prompt, model, seed, max_tokens, max_retries): prompt
                for prompt in batch
            }
            for future in as_completed(futures):
                prompt = futures[future]
                try:
                    responses = future.result()
                except Exception:
                    for pending in futures:
                        pending.cancel()
                    raise
                row, drop = process_prompt_responses(
                    prompt, responses, model, revision, renderer, max_tokens, max_rendered_tokens
                )
                if row is not None:
                    output_by_id[str(prompt["id"])] = row
                    append_jsonl(output_path, [row])
                if drop is not None:
                    drops_by_id[str(prompt["id"])] = drop
                    append_jsonl(drops_path, [drop])
                completed_in_run += 1
                print(f"completed {completed_in_run}/{len(remaining)} remaining prompts", flush=True)

    rows = ordered_by_input(output_by_id, prompts)
    drops = ordered_by_input(drops_by_id, prompts)
    write_jsonl(output_path, rows)
    write_jsonl(drops_path, drops)
    kind_counts = Counter(str((row.get("meta") or {}).get("prompt_kind", "unknown")) for row in rows)
    manifest = {
        "schema": 1,
        "seed": seed,
        "model": model,
        "model_revision": revision,
        "server": server,
        "settings": {
            "temperatures": [0.0, SAMPLE_TEMPERATURE],
            "samples_per_prompt": {"rule": 3, "plain": 2},
            "rule_free_binding_probe": "one temperature-0.0 answer to rule_free_task for every rule prompt",
            "max_retries_per_request": max_retries,
            "top_p": 1.0,
            "max_new_tokens": max_tokens,
            "max_rendered_tokens": max_rendered_tokens,
            "enable_thinking": False,
            "loop_rejection": "word-level 8-gram repeated at least 3 times",
        },
        "input": {"path": str(input_path), "rows": len(prompts), "sha256": input_sha256},
        "counts": {
            "rows": len(rows),
            "dropped": len(drops),
            "row_yield": len(rows) / len(prompts) if prompts else 0.0,
            "kept_by_prompt_kind": dict(sorted(kind_counts.items())),
        },
        "verification": verification_summary(rows, drops),
        "outputs": {
            "answers": {"path": str(output_path), "rows": len(rows), "sha256": sha256_file(output_path)},
            "dropped": {"path": str(drops_path), "rows": len(drops), "sha256": sha256_file(drops_path)},
        },
    }
    manifest_path = output_dir / "instruction-replay-answers.manifest.json"
    write_json(manifest_path, manifest)
    manifest["manifest"] = {"path": str(manifest_path), "sha256": sha256_file(manifest_path)}
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--endpoint", default=os.environ.get("VLLM_SERVER_URL", ""))
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--revision", default=BASE_REVISION)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--expected-input-sha256")
    parser.add_argument("--max-retries", type=int, default=2)
    args = parser.parse_args()
    if not args.endpoint:
        parser.error("set VLLM_SERVER_URL or pass --endpoint")
    manifest = generate_answers(
        args.input,
        args.output_dir,
        args.endpoint,
        args.model,
        args.revision,
        args.tokenizer_dir,
        seed=args.seed,
        workers=args.workers,
        batch_size=args.batch_size,
        timeout=args.timeout,
        max_items=args.max_items,
        expected_input_sha256=args.expected_input_sha256,
        max_retries=args.max_retries,
    )
    print(
        f"rows={manifest['counts']['rows']} dropped={manifest['counts']['dropped']} yield={manifest['counts']['row_yield']:.3f}"
    )
    print(f"answers_sha256={manifest['outputs']['answers']['sha256']}")


if __name__ == "__main__":
    main()
