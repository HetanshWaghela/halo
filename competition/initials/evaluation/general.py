"""Compare base and tuned models on held-out general-skills prompts."""

# ruff: noqa: T201
import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

from .client import ChatClient, completion_texts
from .jsonl import read_jsonl, sha256_file, sha256_text, write_json, write_jsonl
from .text_units import normalize_words

_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)")


def _messages(row: dict[str, Any]) -> list[dict[str, str]]:
    value = row.get("messages")
    if isinstance(value, list) and value:
        messages = []
        for message in value:
            if message.get("role") not in {"system", "user"}:
                continue
            messages.append({"role": str(message["role"]), "content": str(message.get("content", ""))})
        if messages:
            return messages
    prompt = row.get("prompt", row.get("question"))
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"general row {row.get('id')!r} needs prompt or messages")
    return [{"role": "user", "content": prompt}]


def _numeric(text: str) -> float | None:
    match = _NUMBER.search(text.replace(",", ""))
    return float(match.group(0)) if match else None


def _json_value(text: str) -> Any:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start >= 0 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON value found")


def score_answer(output: str, expected: str, method: str) -> bool:
    if method == "numeric":
        want = _numeric(expected)
        got = _numeric(output)
        return want is not None and got is not None and abs(got - want) < 1e-9
    if method == "json":
        try:
            return _json_value(output) == _json_value(expected)
        except ValueError:
            return False
    return normalize_words(output) == normalize_words(expected)


def _payload(model: str, messages: list[dict[str, str]], seed: int, max_tokens: int) -> dict[str, Any]:
    return {
        "model": model,
        "messages": messages,
        "n": 1,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def _answer_batch(
    client: ChatClient,
    rows: list[dict[str, Any]],
    model: str,
    seed: int,
    workers: int,
    max_tokens: int,
) -> list[str]:
    payloads = [_payload(model, _messages(row), seed, max_tokens) for row in rows]
    responses = client.chat_batch(payloads, workers)
    output = []
    for row, response in zip(rows, responses, strict=True):
        texts = completion_texts(response)
        if len(texts) != 1:
            raise RuntimeError(f"{row['id']}: server returned {len(texts)} completions, expected 1")
        output.append(texts[0])
    return output


def evaluate_general(args: argparse.Namespace) -> dict[str, Any]:
    rows = read_jsonl(args.input)
    if args.max_items is not None:
        rows = rows[: args.max_items]
    if not rows:
        raise ValueError("no general-skills rows")
    for index, row in enumerate(rows, 1):
        if (
            not row.get("id")
            or not row.get("category")
            or not isinstance(row.get("answer"), str)
            or not row["answer"].strip()
        ):
            raise ValueError(f"{args.input}:{index}: rows need id, category and answer")
        if "scoring" not in row:
            row["scoring"] = {"arithmetic": "numeric", "tool": "json"}.get(str(row["category"]), "exact")
    endpoint = args.endpoint or os.environ.get("VLLM_SERVER_URL")
    if not endpoint:
        raise ValueError("set VLLM_SERVER_URL or pass --endpoint")
    client = ChatClient(endpoint, timeout=args.timeout)
    base_outputs = _answer_batch(client, rows, args.base_model, args.seed, args.workers, args.max_tokens)
    tuned_outputs = _answer_batch(client, rows, args.tuned_model, args.seed, args.workers, args.max_tokens)

    result_rows = []
    for row, base, tuned in zip(rows, base_outputs, tuned_outputs, strict=True):
        method = str(row.get("scoring", "exact"))
        result_rows.append(
            {
                "id": str(row["id"]),
                "category": str(row["category"]),
                "scoring": method,
                "prompt_sha256": sha256_text(json.dumps(_messages(row), sort_keys=True, ensure_ascii=False)),
                "base_model": args.base_model,
                "tuned_model": args.tuned_model,
                "base_output": base,
                "tuned_output": tuned,
                "base_correct": score_answer(base, str(row["answer"]), method),
                "tuned_correct": score_answer(tuned, str(row["answer"]), method),
            }
        )

    categories: dict[str, dict[str, Any]] = {}
    for category in sorted({row["category"] for row in result_rows}):
        subset = [row for row in result_rows if row["category"] == category]
        base_hits = sum(row["base_correct"] for row in subset)
        tuned_hits = sum(row["tuned_correct"] for row in subset)
        base_rate = base_hits / len(subset)
        tuned_rate = tuned_hits / len(subset)
        categories[category] = {
            "items": len(subset),
            "base_hits": base_hits,
            "tuned_hits": tuned_hits,
            "base_rate": base_rate,
            "tuned_rate": tuned_rate,
            "drop_points": 100.0 * (base_rate - tuned_rate),
        }
    max_drop = max((category["drop_points"] for category in categories.values()), default=0.0)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "general-items.jsonl", result_rows)
    summary = {
        "schema": 1,
        "input": str(args.input),
        "input_sha256": sha256_file(args.input),
        "seed": args.seed,
        "base_model": args.base_model,
        "tuned_model": args.tuned_model,
        "categories": categories,
        "max_drop_points": max_drop,
        "passes": max_drop <= 2.0,
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="General-skills check for base and tuned models")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--tuned-model", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--endpoint")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-items", type=int)
    args = parser.parse_args()
    summary = evaluate_general(args)
    for category, data in sorted(summary["categories"].items()):
        print(
            f"{category}: base={data['base_hits']}/{data['items']} tuned={data['tuned_hits']}/{data['items']} "
            f"drop={data['drop_points']:.2f} points"
        )
    print(f"max_drop_points={summary['max_drop_points']:.2f}")
    print("PASS" if summary["passes"] else "FAIL")
    raise SystemExit(0 if summary["passes"] else 1)


if __name__ == "__main__":
    main()
