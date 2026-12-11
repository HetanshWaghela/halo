"""Write deterministic replay answers for the general prompt pool."""

import argparse
import json
import os
import re
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from competition.initials.data.distill_split import SPLIT_SIZES, stratified_split
from competition.initials.evaluation.client import ChatClient
from competition.initials.evaluation.constraints import constraint_results, validate_constraint_check
from competition.initials.evaluation.general import score_answer
from competition.initials.evaluation.jsonl import canonical_json, read_jsonl, sha256_file, write_json, write_jsonl
from competition.initials.evaluation.rendering import RenderedLength

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
BASE_REVISION = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"
SEED = 42
MAX_NEW_TOKENS = 1024
MAX_RENDERED_TOKENS = 1024
WORKERS = 64
BATCH_SIZE = 256
SAMPLES = 0
TEMPERATURE = 0.7
VERIFY = "none"
VERIFY_MODES = {"none", "constraint", "gsm8k", "mixed"}
THINKING_RE = re.compile(r"<\|think\|>|<\|channel>thought|<channel\|>|</?think>", re.IGNORECASE)


def output_stem(verify: str) -> str:
    if verify == "constraint":
        return "general-cf"
    if verify == "gsm8k":
        return "general-math"
    if verify == "mixed":
        return "general-ip"
    return "general-sd"


def validate_prompt(
    row: dict[str, Any], path: Path, index: int, require_checks: bool = False, require_answer: bool = False
) -> None:
    messages = row.get("messages")
    if not row.get("id") or not row.get("source") or not isinstance(messages, list) or not messages:
        raise ValueError(f"{path}:{index}: prompt rows need id, source and messages")
    if messages[-1].get("role") != "user":
        raise ValueError(f"{path}:{index}: the final prompt turn must be a user turn")
    for position, message in enumerate(messages):
        expected = "user" if position % 2 == 0 else "assistant"
        if message.get("role") != expected or not isinstance(message.get("content"), str):
            raise ValueError(f"{path}:{index}: messages must alternate user and assistant text turns")
    if require_answer:
        if not isinstance(row.get("answer"), str) or not str(row["answer"]).strip():
            raise ValueError(f"{path}:{index}: gsm8k verification needs a gold answer")
        if row.get("scoring") not in {"numeric", "last_numeric"}:
            raise ValueError(f"{path}:{index}: gsm8k scoring must be numeric or last_numeric")
    if not require_checks:
        return
    checks = row.get("checks")
    if not isinstance(checks, list) or not checks:
        raise ValueError(f"{path}:{index}: constraint verification needs a non-empty checks list")
    for check in checks:
        if not isinstance(check, dict) or not check.get("type"):
            raise ValueError(f"{path}:{index}: every constraint check needs a type")
        try:
            validate_constraint_check(check)
        except ValueError as error:
            raise ValueError(f"{path}:{index}: {error}") from error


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
    if not path.is_file():
        return []
    payload = path.read_bytes()
    if not payload:
        return []
    if not payload.endswith(b"\n"):
        payload = payload[: payload.rfind(b"\n") + 1]
    return [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]


def check_existing(rows: list[dict[str, Any]], prompt_ids: set[str], path: Path) -> dict[str, dict[str, Any]]:
    by_id = {}
    for index, row in enumerate(rows, 1):
        row_id = str(row.get("id", ""))
        if not row_id or row_id in by_id:
            raise ValueError(f"{path}:{index}: missing or duplicate id")
        if row_id not in prompt_ids:
            raise ValueError(f"{path}:{index}: id {row_id!r} is not in the prompt input")
        by_id[row_id] = row
    return by_id


def response_choice(response: dict[str, Any]) -> tuple[str, str]:
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError("server response does not contain exactly one choice")
    choice = choices[0]
    message = choice.get("message", {}) if isinstance(choice, dict) else {}
    content = message.get("content", "") if isinstance(message, dict) else ""
    if isinstance(content, list):
        content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return str(content).strip(), str(choice.get("finish_reason", ""))


def response_choices(response: dict[str, Any], expected: int) -> list[tuple[int, str, str]]:
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != expected:
        raise RuntimeError(f"server response does not contain exactly {expected} choices")
    parsed = []
    for position, choice in enumerate(choices):
        message = choice.get("message", {}) if isinstance(choice, dict) else {}
        content = message.get("content", "") if isinstance(message, dict) else ""
        if isinstance(content, list):
            content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
        index = int(choice.get("index", position)) if isinstance(choice, dict) else position
        finish = str(choice.get("finish_reason", "")) if isinstance(choice, dict) else ""
        parsed.append((index, str(content).strip(), finish))
    return sorted(parsed, key=lambda item: (item[0], item[1], item[2]))


def response_drop_reason(answer: str, finish_reason: str) -> str | None:
    if finish_reason == "length":
        return "length"
    if not answer:
        return "empty_answer"
    if THINKING_RE.search(answer):
        return "thinking_tags"
    return None


def payload(
    prompt: dict[str, Any],
    model: str,
    seed: int,
    max_tokens: int,
    temperature: float = 0.0,
    count: int = 1,
) -> dict[str, Any]:
    return {
        "model": model,
        "messages": prompt["messages"],
        "n": count,
        "temperature": temperature,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def training_row(
    prompt: dict[str, Any],
    answer: str,
    model: str,
    revision: str,
    rendered_tokens: int,
    verification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    meta = dict(prompt.get("meta") or {})
    source = str(prompt["source"])
    group = str(meta.get("group") or prompt["id"])
    row_meta = {
        "source": source,
        "license": str(meta.get("license", "unknown")),
        "group": group,
        "split": "train",
        "letters": "",
        "noise": "clean",
        "wording": "new",
        "panel": "general",
        "clean_letters": "",
        "dialogue_id": str(prompt["id"]),
        "turn_index": len(prompt["messages"]) // 2 + 1,
        "scenario_group": f"{meta.get('dataset', source)}:{meta.get('revision', 'unknown')}:{group}",
        "near_duplicate": False,
        "distilled": True,
        "model": model,
        "model_revision": revision,
        "rendered_tokens": rendered_tokens,
    }
    for key in ("prompt_kind", "constraint_families", "constraint_count"):
        if key in meta:
            row_meta[key] = meta[key]
    if isinstance(prompt.get("checks"), list):
        row_meta["checks"] = prompt["checks"]
    if verification is not None:
        row_meta["verification"] = verification
    return {
        "id": str(prompt["id"]),
        "messages": [*prompt["messages"], {"role": "assistant", "content": answer}],
        "meta": row_meta,
    }


def file_info(path: Path) -> dict[str, Any]:
    with open(path, "rb") as handle:
        rows = sum(1 for _line in handle)
    return {"path": path.name, "rows": rows, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def server_root(endpoint: str) -> str:
    root = endpoint.rstrip("/")
    for suffix in ("/v1/chat/completions", "/chat/completions", "/v1"):
        if root.endswith(suffix):
            return root[: -len(suffix)]
    return root


def read_server_json(url: str, timeout: float) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def server_identity(endpoint: str, timeout: float = 30.0) -> dict[str, str]:
    root = server_root(endpoint)
    info_url = root + "/server_info"
    try:
        info = read_server_json(info_url, timeout)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        info = None
    if isinstance(info, dict):
        env = info.get("vllm_env") if isinstance(info.get("vllm_env"), dict) else {}
        patch_identity = str(env.get("VLLM_HALO_PATCHES") or "")
        engine_build = patch_identity.partition("|")[0]
        version = info.get("version") or info.get("vllm_version") or engine_build
        if version:
            identity = {"vllm_version": str(version)}
            if patch_identity:
                identity["vllm_halo_patches"] = patch_identity
            return identity
    version_url = root + "/version"
    try:
        value = read_server_json(version_url, timeout)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        raise RuntimeError(f"could not read vLLM version from {info_url} or {version_url}") from error
    if isinstance(value, dict):
        version = value.get("version") or value.get("vllm_version")
        if version:
            return {"vllm_version": str(version)}
    return {"vllm_version": str(value)}


def ordered_by_input(rows_by_id: dict[str, dict[str, Any]], prompts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [rows_by_id[str(prompt["id"])] for prompt in prompts if str(prompt["id"]) in rows_by_id]


def evaluate_candidate(
    prompt: dict[str, Any],
    name: str,
    answer: str,
    finish_reason: str,
    renderer: Any,
    max_rendered_tokens: int,
    render_cache: dict[str, int],
    verify: str,
) -> dict[str, Any]:
    basic_reason = response_drop_reason(answer, finish_reason)
    checks = prompt.get("checks") if isinstance(prompt.get("checks"), list) else []
    results = (
        constraint_results(answer, checks)
        if verify in {"constraint", "mixed"} and checks and basic_reason is None
        else {}
    )
    correct = False
    if verify == "gsm8k" and basic_reason is None:
        correct = score_answer(answer, str(prompt["answer"]), str(prompt["scoring"]), prompt)
    reason = basic_reason
    rendered_tokens = 0
    if reason is None:
        if answer not in render_cache:
            messages = [*prompt["messages"], {"role": "assistant", "content": answer}]
            render_cache[answer] = renderer.count(messages)
        rendered_tokens = render_cache[answer]
        if rendered_tokens > max_rendered_tokens:
            reason = "over_max_rendered_tokens"
    constraints_passed = bool(results) and all(results.values())
    return {
        "name": name,
        "answer": answer,
        "finish_reason": finish_reason,
        "reason": reason,
        "scored": basic_reason is None,
        "rendered_tokens": rendered_tokens,
        "constraint_results": results,
        "constraints_passed": constraints_passed,
        "correct": correct,
    }


def selectable(candidate: dict[str, Any], verify: str) -> bool:
    if candidate["reason"] is not None:
        return False
    if verify == "constraint":
        return bool(candidate["constraints_passed"])
    if verify == "mixed":
        return bool(candidate["constraints_passed"] or not candidate["constraint_results"])
    if verify == "gsm8k":
        return bool(candidate["correct"])
    return True


def verification_detail(
    checks: list[dict[str, Any]], candidates: list[dict[str, Any]], selected: dict[str, Any] | None
) -> dict[str, Any]:
    return {
        "checks": checks,
        "candidates": [
            {
                "name": candidate["name"],
                "drop_reason": candidate["reason"],
                "scored": candidate["scored"],
                "rendered_tokens": candidate["rendered_tokens"],
                "constraints": candidate["constraint_results"],
                "selected": selected is not None and candidate["name"] == selected["name"],
            }
            for candidate in candidates
        ],
    }


def gsm8k_verification_detail(
    prompt: dict[str, Any], candidates: list[dict[str, Any]], selected: dict[str, Any] | None
) -> dict[str, Any]:
    meta = prompt.get("meta") or {}
    return {
        "variant": str(meta.get("variant", "unknown")),
        "scoring": str(prompt["scoring"]),
        "candidates": [
            {
                "name": candidate["name"],
                "drop_reason": candidate["reason"],
                "scored": candidate["scored"],
                "rendered_tokens": candidate["rendered_tokens"],
                "correct": candidate["correct"],
                "selected": selected is not None and candidate["name"] == selected["name"],
            }
            for candidate in candidates
        ],
    }


def unselected_reason(prompt: dict[str, Any], candidates: list[dict[str, Any]], verify: str) -> str:
    reasons = [str(candidate["reason"]) for candidate in candidates if candidate["reason"] is not None]
    if len(reasons) == len(candidates) and reasons:
        return reasons[0]
    if verify == "gsm8k":
        return "incorrect_answer"
    if verify in {"constraint", "mixed"} and isinstance(prompt.get("checks"), list) and prompt["checks"]:
        return "constraint_failed"
    return "empty_answer"


def verification_summary(
    rows: list[dict[str, Any]], drops: list[dict[str, Any]], samples: int, temperature: float, mode: str = "constraint"
) -> dict[str, Any]:
    details = []
    for row in rows:
        detail = (row.get("meta") or {}).get("verification")
        if not isinstance(detail, dict):
            raise ValueError(f"row {row.get('id')!r} has no verification details")
        details.append(detail)
    for drop in drops:
        detail = drop.get("verification")
        if not isinstance(detail, dict):
            raise ValueError(f"dropped row {drop.get('id')!r} has no verification details")
        details.append(detail)

    family_prompts: Counter = Counter()
    family_answers: Counter = Counter()
    family_passing: Counter = Counter()
    candidate_drops: Counter = Counter()
    selected_by: Counter = Counter()
    candidates = 0
    scored = 0
    passing = 0
    checked_candidates = 0
    unchecked_prompts = 0
    for detail in details:
        checks = detail["checks"]
        family_prompts.update(str(check["type"]) for check in checks)
        unchecked_prompts += int(not checks)
        for candidate in detail["candidates"]:
            candidates += 1
            checked_candidates += int(bool(checks))
            if candidate["drop_reason"] is not None:
                candidate_drops[str(candidate["drop_reason"])] += 1
            if candidate["scored"]:
                scored += 1
                for family, passed in candidate["constraints"].items():
                    family_answers[str(family)] += 1
                    family_passing[str(family)] += int(bool(passed))
            constraints_passed = not checks or all(candidate["constraints"].values())
            if candidate["drop_reason"] is None and constraints_passed:
                passing += 1
            if candidate["selected"]:
                selected_by["greedy" if candidate["name"] == "greedy" else "sample"] += 1

    families = {}
    for family in sorted(family_prompts):
        answers = family_answers[family]
        passed = family_passing[family]
        families[family] = {
            "prompts": family_prompts[family],
            "answers": answers,
            "passing": passed,
            "pass_rate": (passed / answers) if answers else 0.0,
        }
    return {
        "mode": mode,
        "samples_per_prompt": samples,
        "sample_temperature": temperature,
        "candidates": candidates,
        "constraint_checked_candidates": checked_candidates,
        "unchecked_prompts": unchecked_prompts,
        "candidates_scored": scored,
        "passing_candidates": passing,
        "candidate_drops": dict(sorted(candidate_drops.items())),
        "selected_by": dict(sorted(selected_by.items())),
        "families": families,
    }


def gsm8k_verification_summary(
    rows: list[dict[str, Any]], drops: list[dict[str, Any]], samples: int, temperature: float
) -> dict[str, Any]:
    details = []
    for row in rows:
        detail = (row.get("meta") or {}).get("verification")
        if not isinstance(detail, dict):
            raise ValueError(f"row {row.get('id')!r} has no verification details")
        details.append((detail, True))
    for drop in drops:
        detail = drop.get("verification")
        if not isinstance(detail, dict):
            raise ValueError(f"dropped row {drop.get('id')!r} has no verification details")
        details.append((detail, False))

    variant_counts: dict[str, Counter] = defaultdict(Counter)
    candidate_drops: Counter = Counter()
    selected_by: Counter = Counter()
    for detail, kept in details:
        variant = str(detail.get("variant") or "unknown")
        counts = variant_counts[variant]
        counts["prompts"] += 1
        counts["rows"] += int(kept)
        for candidate in detail["candidates"]:
            counts["candidates"] += 1
            if candidate["drop_reason"] is not None:
                candidate_drops[str(candidate["drop_reason"])] += 1
            if candidate["correct"]:
                counts["correct_candidates"] += 1
                if candidate["name"] == "greedy":
                    counts["greedy_correct_prompts"] += 1
            if candidate["selected"]:
                selected_by["greedy" if candidate["name"] == "greedy" else "sample"] += 1

    variants = {}
    for variant in sorted(variant_counts):
        counts = variant_counts[variant]
        prompts = counts["prompts"]
        candidates = counts["candidates"]
        variants[variant] = {
            "prompts": prompts,
            "rows": counts["rows"],
            "dropped": prompts - counts["rows"],
            "row_rate": (counts["rows"] / prompts) if prompts else 0.0,
            "candidates": candidates,
            "correct_candidates": counts["correct_candidates"],
            "candidate_correct_rate": (counts["correct_candidates"] / candidates) if candidates else 0.0,
            "greedy_correct_prompts": counts["greedy_correct_prompts"],
            "greedy_correct_rate": (counts["greedy_correct_prompts"] / prompts) if prompts else 0.0,
        }
    return {
        "mode": "gsm8k",
        "samples_per_prompt": samples,
        "sample_temperature": temperature,
        "candidates": sum(counts["candidates"] for counts in variant_counts.values()),
        "correct_candidates": sum(counts["correct_candidates"] for counts in variant_counts.values()),
        "candidate_drops": dict(sorted(candidate_drops.items())),
        "selected_by": dict(sorted(selected_by.items())),
        "variants": variants,
    }


def distill(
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
    split_sizes: dict[str, int] | None = None,
    samples: int = SAMPLES,
    temperature: float = TEMPERATURE,
    verify: str = VERIFY,
    renderer: Any = None,
    client: Any = None,
) -> dict[str, Any]:
    if verify not in VERIFY_MODES:
        raise ValueError("verify must be none, constraint, gsm8k or mixed")
    if samples < 0:
        raise ValueError("samples must be non-negative")
    if samples and verify not in {"constraint", "gsm8k", "mixed"}:
        raise ValueError("samples require constraint, gsm8k or mixed verification")
    if verify == "gsm8k" and not samples:
        raise ValueError("gsm8k verification requires at least one sample")
    prompts = read_jsonl(input_path)
    if max_items is not None:
        prompts = prompts[:max_items]
    for index, prompt in enumerate(prompts, 1):
        validate_prompt(
            prompt,
            input_path,
            index,
            require_checks=verify == "constraint" or (verify == "mixed" and bool(prompt.get("checks"))),
            require_answer=verify == "gsm8k",
        )
    prompt_ids = [str(prompt["id"]) for prompt in prompts]
    if len(set(prompt_ids)) != len(prompt_ids):
        raise ValueError("prompt input contains duplicate ids")

    stem = output_stem(verify)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{stem}.jsonl"
    drops_path = output_dir / f"{stem}-dropped.jsonl"
    output_by_id = check_existing(existing_rows(output_path), set(prompt_ids), output_path)
    drops_by_id = check_existing(existing_rows(drops_path), set(prompt_ids), drops_path)
    completed = set(output_by_id) | set(drops_by_id)
    remaining = [prompt for prompt in prompts if str(prompt["id"]) not in completed]

    if renderer is None:
        if tokenizer_dir is None:
            raise ValueError("tokenizer_dir is required when no renderer is supplied")
        renderer = RenderedLength(tokenizer_dir)
    if client is None:
        client = ChatClient(endpoint, timeout=timeout)
    server = server_identity(endpoint, timeout=min(30.0, timeout))

    for start in range(0, len(remaining), batch_size):
        batch = remaining[start : start + batch_size]
        greedy_payloads = [payload(prompt, model, seed, max_tokens) for prompt in batch]
        sample_payloads = []
        if samples:
            sample_payloads = [
                payload(prompt, model, seed, max_tokens, temperature=temperature, count=samples) for prompt in batch
            ]
        responses = client.chat_batch([*greedy_payloads, *sample_payloads], workers)
        greedy_responses = responses[: len(batch)]
        sample_responses = responses[len(batch) :]
        batch_rows = []
        batch_drops = []
        for position, prompt in enumerate(batch):
            render_cache: dict[str, int] = {}
            answer, finish_reason = response_choice(greedy_responses[position])
            candidates = [
                evaluate_candidate(
                    prompt,
                    "greedy",
                    answer,
                    finish_reason,
                    renderer,
                    max_rendered_tokens,
                    render_cache,
                    verify,
                )
            ]
            if samples:
                for index, sample_answer, sample_finish in response_choices(sample_responses[position], samples):
                    candidates.append(
                        evaluate_candidate(
                            prompt,
                            f"sample-{index}",
                            sample_answer,
                            sample_finish,
                            renderer,
                            max_rendered_tokens,
                            render_cache,
                            verify,
                        )
                    )
            selected = next((candidate for candidate in candidates if selectable(candidate, verify)), None)
            verification = None
            if verify == "constraint":
                verification = verification_detail(prompt["checks"], candidates, selected)
            elif verify == "mixed":
                checks = prompt.get("checks") if isinstance(prompt.get("checks"), list) else []
                verification = verification_detail(checks, candidates, selected)
                verification["prompt_kind"] = str((prompt.get("meta") or {}).get("prompt_kind", "unverified"))
            elif verify == "gsm8k":
                verification = gsm8k_verification_detail(prompt, candidates, selected)
            if selected is not None:
                row = training_row(
                    prompt, selected["answer"], model, revision, selected["rendered_tokens"], verification
                )
                batch_rows.append(row)
                output_by_id[str(prompt["id"])] = row
            else:
                reason = unselected_reason(prompt, candidates, verify)
                drop = {"id": str(prompt["id"]), "source": str(prompt["source"]), "reason": reason}
                if verification is not None:
                    drop["verification"] = verification
                batch_drops.append(drop)
                drops_by_id[str(prompt["id"])] = drop
        append_jsonl(output_path, batch_rows)
        append_jsonl(drops_path, batch_drops)
        print(
            f"completed {min(start + batch_size, len(remaining))}/{len(remaining)} remaining prompts",
            flush=True,
        )

    rows = ordered_by_input(output_by_id, prompts)
    drops = ordered_by_input(drops_by_id, prompts)
    write_jsonl(output_path, rows)
    write_jsonl(drops_path, drops)

    sizes = split_sizes or SPLIT_SIZES
    split_infos = {}
    for name, target in sorted(sizes.items()):
        if max_items is not None or verify != "none":
            target = min(target, len(rows))
        split_rows = stratified_split(rows, seed, target)
        path = output_dir / f"{stem}-{name}.jsonl"
        write_jsonl(path, split_rows)
        split_infos[name] = file_info(path)

    drops_by_source: dict[str, Counter] = defaultdict(Counter)
    for drop in drops:
        drops_by_source[str(drop["source"])][str(drop["reason"])] += 1
    manifest = {
        "schema": 1,
        "seed": seed,
        "model": model,
        "revision": revision,
        "server": server,
        "settings": {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": max_tokens,
            "workers": workers,
            "batch_size": batch_size,
            "max_rendered_tokens": max_rendered_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        "input": {
            "path": str(input_path),
            "sha256": sha256_file(input_path),
            "rows": len(prompts),
            "by_source": dict(sorted(Counter(str(row["source"]) for row in prompts).items())),
        },
        "counts": {
            "written": len(rows),
            "written_by_source": dict(sorted(Counter(str(row["meta"]["source"]) for row in rows).items())),
            "dropped": len(drops),
            "dropped_by_source_reason": {
                source: dict(sorted(counter.items())) for source, counter in sorted(drops_by_source.items())
            },
        },
        "outputs": {
            stem: file_info(output_path),
            "dropped": file_info(drops_path),
            "splits": split_infos,
        },
    }
    if verify in {"constraint", "gsm8k", "mixed"}:
        manifest["output_stem"] = stem
        manifest["settings"]["samples"] = samples
        manifest["settings"]["sample_temperature"] = temperature
        manifest["settings"]["verify"] = verify
        if verify in {"constraint", "mixed"}:
            manifest["verification"] = verification_summary(rows, drops, samples, temperature, mode=verify)
        else:
            manifest["verification"] = gsm8k_verification_summary(rows, drops, samples, temperature)
    write_json(output_dir / f"{stem}.manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Write base-model replay answers for general prompts")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--endpoint", default=os.environ.get("VLLM_SERVER_URL"))
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--revision", default=BASE_REVISION)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--max-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--verify", choices=tuple(sorted(VERIFY_MODES)), default=VERIFY)
    args = parser.parse_args()
    if not args.endpoint:
        parser.error("set VLLM_SERVER_URL or pass --endpoint")
    if args.samples and args.verify not in {"constraint", "gsm8k", "mixed"}:
        parser.error("--samples requires --verify constraint, --verify gsm8k or --verify mixed")
    if args.verify == "gsm8k" and not args.samples:
        parser.error("--verify gsm8k requires --samples")
    manifest = distill(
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
        max_tokens=args.max_tokens,
        max_items=args.max_items,
        samples=args.samples,
        temperature=args.temperature,
        verify=args.verify,
    )
    stem = manifest.get("output_stem", "general-sd")
    for source, count in sorted(manifest["counts"]["written_by_source"].items()):
        print(f"rows {source} {count}")
    drop_totals = Counter()
    for reason_count in manifest["counts"]["dropped_by_source_reason"].values():
        drop_totals.update(reason_count)
    for reason, count in sorted(drop_totals.items()):
        print(f"dropped {reason} {count}")
    output = manifest["outputs"][stem]
    print(f"file {stem} rows={output['rows']} sha256={output['sha256']}")
    for name, info in sorted(manifest["outputs"]["splits"].items()):
        print(f"file {stem}-{name} rows={info['rows']} sha256={info['sha256']}")


if __name__ == "__main__":
    main()
