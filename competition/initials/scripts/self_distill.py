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
from competition.initials.data.general import RenderedLength
from competition.initials.evaluation.client import ChatClient
from competition.initials.evaluation.jsonl import canonical_json, read_jsonl, sha256_file, write_json, write_jsonl

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
BASE_REVISION = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"
SEED = 42
MAX_NEW_TOKENS = 1024
MAX_RENDERED_TOKENS = 1024
WORKERS = 64
BATCH_SIZE = 256
THINKING_RE = re.compile(r"<\|think\|>|<\|channel>thought|<channel\|>|</?think>", re.IGNORECASE)


def validate_prompt(row: dict[str, Any], path: Path, index: int) -> None:
    messages = row.get("messages")
    if not row.get("id") or not row.get("source") or not isinstance(messages, list) or not messages:
        raise ValueError(f"{path}:{index}: prompt rows need id, source and messages")
    if messages[-1].get("role") != "user":
        raise ValueError(f"{path}:{index}: the final prompt turn must be a user turn")
    for position, message in enumerate(messages):
        expected = "user" if position % 2 == 0 else "assistant"
        if message.get("role") != expected or not isinstance(message.get("content"), str):
            raise ValueError(f"{path}:{index}: messages must alternate user and assistant text turns")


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


def response_drop_reason(answer: str, finish_reason: str) -> str | None:
    if finish_reason == "length":
        return "length"
    if not answer:
        return "empty_answer"
    if THINKING_RE.search(answer):
        return "thinking_tags"
    return None


def payload(prompt: dict[str, Any], model: str, seed: int, max_tokens: int) -> dict[str, Any]:
    return {
        "model": model,
        "messages": prompt["messages"],
        "n": 1,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def training_row(
    prompt: dict[str, Any], answer: str, model: str, revision: str, rendered_tokens: int
) -> dict[str, Any]:
    meta = dict(prompt.get("meta") or {})
    source = str(prompt["source"])
    group = str(meta.get("group") or prompt["id"])
    return {
        "id": str(prompt["id"]),
        "messages": [*prompt["messages"], {"role": "assistant", "content": answer}],
        "meta": {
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
        },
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
    renderer: Any = None,
    client: Any = None,
) -> dict[str, Any]:
    prompts = read_jsonl(input_path)
    if max_items is not None:
        prompts = prompts[:max_items]
    for index, prompt in enumerate(prompts, 1):
        validate_prompt(prompt, input_path, index)
    prompt_ids = [str(prompt["id"]) for prompt in prompts]
    if len(set(prompt_ids)) != len(prompt_ids):
        raise ValueError("prompt input contains duplicate ids")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "general-sd.jsonl"
    drops_path = output_dir / "general-sd-dropped.jsonl"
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
        payloads = [payload(prompt, model, seed, max_tokens) for prompt in batch]
        responses = client.chat_batch(payloads, workers)
        batch_rows = []
        batch_drops = []
        for prompt, response in zip(batch, responses, strict=True):
            answer, finish_reason = response_choice(response)
            reason = response_drop_reason(answer, finish_reason)
            rendered_tokens = 0
            if reason is None:
                messages = [*prompt["messages"], {"role": "assistant", "content": answer}]
                rendered_tokens = renderer.count(messages)
                if rendered_tokens > max_rendered_tokens:
                    reason = "over_max_rendered_tokens"
            if reason is None:
                row = training_row(prompt, answer, model, revision, rendered_tokens)
                batch_rows.append(row)
                output_by_id[str(prompt["id"])] = row
            else:
                drop = {"id": str(prompt["id"]), "source": str(prompt["source"]), "reason": reason}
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
        if max_items is not None:
            target = min(target, len(rows))
        split_rows = stratified_split(rows, seed, target)
        path = output_dir / f"general-sd-{name}.jsonl"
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
            "general-sd": file_info(output_path),
            "dropped": file_info(drops_path),
            "splits": split_infos,
        },
    }
    write_json(output_dir / "general-sd.manifest.json", manifest)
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
    args = parser.parse_args()
    if not args.endpoint:
        parser.error("set VLLM_SERVER_URL or pass --endpoint")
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
    )
    for source, count in sorted(manifest["counts"]["written_by_source"].items()):
        print(f"rows {source} {count}")
    drop_totals = Counter()
    for reason_count in manifest["counts"]["dropped_by_source_reason"].values():
        drop_totals.update(reason_count)
    for reason, count in sorted(drop_totals.items()):
        print(f"dropped {reason} {count}")
    output = manifest["outputs"]["general-sd"]
    print(f"file general-sd rows={output['rows']} sha256={output['sha256']}")
    for name, info in sorted(manifest["outputs"]["splits"].items()):
        print(f"file general-sd-{name} rows={info['rows']} sha256={info['sha256']}")


if __name__ == "__main__":
    main()
