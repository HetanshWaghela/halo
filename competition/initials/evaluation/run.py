"""Run the locked first-letter evaluation through an OpenAI-compatible server."""

# ruff: noqa: T201
import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

if os.environ.get("INITIALS_OFFLINE") == "1":
    # Only for runs whose model files are already cached; a clean image must be free to download them.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from .client import ChatClient, completion_texts
from .decoding import DECODE_MODES, decode_counts, draws_for_ranking, letters_match, letters_regex
from .jsonl import read_jsonl, sha256_file, sha256_text, write_json, write_jsonl
from .scoring import rank_draws, score_item, summarize_scores
from .server import managed_server

DRAW_COUNT = 8
TEMPERATURE = 0.7
TOP_P = 0.9
MAX_TOKENS = 40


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
                "source": str(meta.get("source", "unknown")),
                "split": str(meta.get("split", "unknown")),
                "noise": str(meta.get("noise", "unknown")),
                "wording": str(meta.get("wording", "unknown")),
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


def _sampler(seed: int) -> dict[str, Any]:
    return {
        "draws": DRAW_COUNT,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
        "seed": seed,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }


def _payload(model: str, prompt: str, seed: int, regex_pattern: str | None = None) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "n": DRAW_COUNT,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if regex_pattern is not None:
        payload["structured_outputs"] = {"regex": regex_pattern}
    return payload


def generate_items(
    rows: list[dict[str, Any]],
    client: ChatClient,
    served_model: str,
    model_label: str,
    seed: int,
    batch_size: int,
    workers: int,
    decode: str = "free",
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    sampler = _sampler(seed)
    for batch_start in range(0, len(rows), batch_size):
        batch = rows[batch_start : batch_start + batch_size]
        patterns = [letters_regex(row["letters"]) if decode == "regex" else None for row in batch]
        payloads = [
            _payload(served_model, row["prompt"], seed, pattern) for row, pattern in zip(batch, patterns, strict=True)
        ]
        responses = client.chat_batch(payloads, workers)
        for row, response, pattern in zip(batch, responses, patterns, strict=True):
            draws = completion_texts(response)
            if len(draws) != DRAW_COUNT:
                raise RuntimeError(f"{row['id']}: server returned {len(draws)} draws, expected {DRAW_COUNT}")
            ranked_draws, fallback = draws_for_ranking(draws, row["letters"], decode)
            decode_info: dict[str, Any] = {
                "mode": decode,
                "letter_mismatches": sum(1 for draw in draws if not letters_match(draw, row["letters"])),
                "filter_fallback": fallback,
            }
            if pattern is not None:
                decode_info["regex_sha256"] = sha256_text(pattern)
            output.append(
                {
                    "id": row["id"],
                    "system": model_label,
                    "seed": seed,
                    "group": row["group"],
                    "source": row["source"],
                    "split": row["split"],
                    "noise": row["noise"],
                    "wording": row["wording"],
                    "letters": row["letters"],
                    "prompt_sha256": sha256_text(row["prompt"]),
                    "target_sha256": sha256_text(row["target"]),
                    "sampler": sampler,
                    "decode": decode_info,
                    "draws": draws,
                    "ranked": rank_draws(ranked_draws, row["letters"]),
                }
            )
    return output


def score_generated(items: list[dict[str, Any]], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    targets = {row["id"]: row["target"] for row in rows}
    scored = []
    for item in items:
        scores = score_item(targets[item["id"]], item["ranked"])
        scored.append({**item, "scores": scores})
    return scored


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.input_file:
        input_path = args.input_file
        input_sha256 = sha256_file(input_path)
        if args.input_sha256 and input_sha256 != args.input_sha256.lower():
            raise ValueError(f"hash mismatch for {input_path}: expected {args.input_sha256}, got {input_sha256}")
    else:
        if not args.cache:
            raise ValueError("either --input-file or --cache is required")
        input_path, input_sha256 = load_prepared_input(args.cache, args.split)
    rows = load_rows(input_path, args.answers)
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

    endpoint = args.endpoint or os.environ.get("VLLM_SERVER_URL")
    start = time.monotonic()
    if endpoint:
        url, served_model = endpoint, args.model
        items = _generate_with_endpoint(args, rows, url, served_model)
    else:
        with managed_server(args.model, args.base_model, output_dir, args.server_command) as (url, served_model):
            items = _generate_with_endpoint(args, rows, url, served_model)

    raw_path = output_dir / "per-item.jsonl"
    write_jsonl(raw_path, items)
    raw_sha256 = sha256_file(raw_path)

    scored = score_generated(items, rows)
    scored_path = output_dir / "scored-items.jsonl"
    write_jsonl(scored_path, scored)
    scored_sha256 = sha256_file(scored_path)
    summary = {
        "schema": 1,
        "split": args.split,
        "model": args.model,
        "seed": args.seed,
        "input": {"path": str(input_path), "sha256": input_sha256, "rows": len(rows)},
        "selection": {"wording": args.wording or "all", "max_items": args.max_items},
        "sampler": _sampler(args.seed),
        "decode": decode_counts(items, args.decode),
        "artifacts": {"per_item_sha256": raw_sha256, "scored_items_sha256": scored_sha256},
        "scores": summarize_scores(scored),
    }
    write_json(output_dir / "summary.json", summary)
    elapsed = time.monotonic() - start
    print(f"items={len(rows)} wall_seconds={elapsed:.3f} seconds_per_item={elapsed / len(rows):.3f}")
    decode_data = summary["decode"]
    print(
        f"decode={args.decode} letter_mismatches={decode_data['letter_mismatches']}/{decode_data['draws']} "
        f"filter_fallbacks={decode_data['filter_fallbacks']}"
    )
    for metric in ("exact_words@1", "exact_words@3", "exact_words@5", "exact_punctuation@3"):
        data = summary["scores"]["all"][metric]
        print(f"{metric}={data['hits']}/{len(rows)} ({100.0 * data['rate']:.2f}%)")
    print(f"per_item_sha256={raw_sha256}")
    print(f"wrote {output_dir}")
    return summary


def _generate_with_endpoint(args: argparse.Namespace, rows: list[dict[str, Any]], url: str, served_model: str):
    client = ChatClient(url, timeout=args.timeout)
    return generate_items(
        rows, client, served_model, args.model, args.seed, args.batch_size, args.workers, args.decode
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
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 1:
        parser.error("--batch-size and --workers must be positive")
    if args.max_items is not None and args.max_items < 1:
        parser.error("--max-items must be positive")
    run(args)


if __name__ == "__main__":
    main()
