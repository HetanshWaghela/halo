"""Compare base and tuned models on held-out general-skills checks."""

# ruff: noqa: T201
import argparse
import hashlib
import json
import os
import random
import re
from contextlib import suppress
from pathlib import Path
from typing import Any

from .client import ChatClient, completion_texts
from .constraints import check_constraint as check_constraint
from .constraints import constraints_pass
from .jsonl import read_jsonl, sha256_file, sha256_text, write_json, write_jsonl
from .text_units import normalize_words

_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)")
_CHOICES_BLOCK = re.compile(
    r"(?:^|\n)Choices:\s*(.*?)\n\s*\nAnswer with only the correct choice text\.?\s*$",
    re.DOTALL,
)
_CHOICE_MARKER = re.compile(r"\(([A-Z])\)")
_CHOICE_TOKEN = re.compile(r"^\s*(?:\(\s*([A-Za-z])\s*\)|([A-Za-z])([.)])?)(?=\s|$)")
_SINGLE_LETTER_WORDS = {"A", "I"}
BOOTSTRAP_REPLICATES = 10_000
DEFAULT_MAX_TOKENS = 1024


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


def _numbers(text: str) -> list[float]:
    return [float(match.group(0)) for match in _NUMBER.finditer(text.replace(",", ""))]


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


def _canonical_json(text: str) -> Any:
    return json.loads(json.dumps(_json_value(text), sort_keys=True))


def _prompt_text(row: dict[str, Any]) -> str:
    prompt = row.get("prompt", row.get("question"))
    if isinstance(prompt, str):
        return prompt
    messages = row.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if isinstance(message, dict) and message.get("role") == "user":
                return str(message.get("content", ""))
    return ""


def _choice_map(prompt: str) -> dict[str, str]:
    match = _CHOICES_BLOCK.search(prompt)
    if not match:
        return {}
    text = match.group(1)
    markers = list(_CHOICE_MARKER.finditer(text))
    choices = {}
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        choice = text[marker.end() : end].strip()
        if choice:
            choices[marker.group(1)] = choice
    return choices


def _gold_choice_letter(choices: dict[str, str], expected: str) -> str | None:
    wanted = normalize_words(expected)
    matches = [letter for letter, choice in choices.items() if normalize_words(choice) == wanted]
    return matches[0] if len(matches) == 1 else None


def _choice_token(text: str, valid_letters: set[str], position: int = 0) -> tuple[str, int, bool] | None:
    match = _CHOICE_TOKEN.match(text[position:])
    if not match:
        return None
    letter = (match.group(1) or match.group(2)).upper()
    if letter not in valid_letters:
        return None
    marked = bool(match.group(1) or match.group(3))
    return letter, position + match.end(), marked


def _starts_with_answer(text: str, expected: str) -> bool:
    answer = normalize_words(expected)
    words = normalize_words(text)
    return bool(answer and (words == answer or words.startswith(answer + " ")))


def _choice_letter_score(output: str, expected: str, row: dict[str, Any] | None) -> bool | None:
    if row is None:
        return None
    choices = _choice_map(_prompt_text(row))
    gold = _gold_choice_letter(choices, expected)
    if gold is None:
        return None
    first = _choice_token(output, set(choices))
    if first is None:
        return None
    letter, end, marked = first
    rest = output[end:]
    # A bare leading "a" or "I" is treated as an ordinary word unless it is the gold letter.
    if not marked and rest.strip() and letter in _SINGLE_LETTER_WORDS and letter != gold:
        return None
    if letter != gold:
        return False
    if not rest.strip():
        return True
    second = _choice_token(output, set(choices), end)
    if second is not None and second[2]:
        return False
    if _starts_with_answer(rest, expected):
        return True
    return second is None


def _contains_answer(output: str, expected: str) -> bool:
    answer = normalize_words(expected)
    text = f" {normalize_words(output)} "
    return bool(answer and f" {answer} " in text)


def score_answer(output: str, expected: str, method: str, row: dict[str, Any] | None = None) -> bool:
    if method == "numeric":
        want = _numbers(expected)
        got = _numbers(output)
        return bool(want and got and abs(got[0] - want[0]) < 1e-9)
    if method == "last_numeric":
        want = _numbers(expected)
        got = _numbers(output)
        return bool(want and got and abs(got[-1] - want[-1]) < 1e-9)
    if method == "containment":
        letter_score = _choice_letter_score(output, expected, row)
        if letter_score is not None:
            return letter_score
        return _contains_answer(output, expected)
    if method == "json":
        try:
            return _canonical_json(output) == _canonical_json(expected)
        except ValueError:
            return False
    if method == "tool_call":
        try:
            return _canonical_json(output) == _canonical_json(expected)
        except ValueError:
            return False
    if method == "ifeval":
        checks = (row or {}).get("checks")
        if not isinstance(checks, list):
            return False
        return constraints_pass(output, checks)
    return normalize_words(output) == normalize_words(expected)


def _payload(model: str, row: dict[str, Any], seed: int, max_tokens: int) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": _messages(row),
        "n": 1,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if row.get("tools"):
        payload["tools"] = row["tools"]
    return payload


def _hit_length_cap(response: dict[str, Any], choice: dict[str, Any], max_tokens: int) -> bool:
    finish_reason = choice.get("finish_reason")
    if finish_reason is not None:
        return finish_reason == "length"
    usage = response.get("usage")
    completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    return isinstance(completion_tokens, int) and completion_tokens >= max_tokens


def _response_output(response: dict[str, Any], max_tokens: int) -> tuple[str, bool]:
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError(
            f"server returned {len(choices) if isinstance(choices, list) else 0} completions, expected 1"
        )
    choice = choices[0]
    if not isinstance(choice, dict):
        raise RuntimeError("server returned a malformed completion choice")
    cap_hit = _hit_length_cap(response, choice, max_tokens)
    message = choice.get("message", {})
    tool_calls = message.get("tool_calls") if isinstance(message, dict) else None
    if tool_calls:
        call = tool_calls[0]
        function = call.get("function", {})
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            with suppress(json.JSONDecodeError):
                arguments = json.loads(arguments)
        return json.dumps(
            {"name": function.get("name"), "arguments": arguments},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ), cap_hit
    texts = completion_texts(response)
    if len(texts) != 1:
        raise RuntimeError(f"server returned {len(texts)} completions, expected 1")
    return texts[0], cap_hit


def _answer_batch(
    client: ChatClient,
    rows: list[dict[str, Any]],
    model: str,
    seed: int,
    workers: int,
    max_tokens: int,
) -> list[tuple[str, bool]]:
    payloads = [_payload(model, row, seed, max_tokens) for row in rows]
    responses = client.chat_batch(payloads, workers)
    return [_response_output(response, max_tokens) for response in responses]


def paired_bootstrap_distribution(rows: list[dict[str, Any]], seed: int, category: str) -> list[float]:
    if not rows:
        return []
    key = int.from_bytes(hashlib.sha256(f"{seed}:general-bootstrap:{category}".encode()).digest()[:8], "big")
    rng = random.Random(key)
    differences = []
    count = len(rows)
    for _ in range(BOOTSTRAP_REPLICATES):
        base_hits = 0
        tuned_hits = 0
        for _ in range(count):
            row = rows[rng.randrange(count)]
            base_hits += int(row["base_correct"])
            tuned_hits += int(row["tuned_correct"])
        differences.append(100.0 * (tuned_hits - base_hits) / count)
    differences.sort()
    return differences


def paired_bootstrap_interval(rows: list[dict[str, Any]], seed: int, category: str) -> list[float]:
    differences = paired_bootstrap_distribution(rows, seed, category)
    if not differences:
        return [0.0, 0.0]
    return [differences[(BOOTSTRAP_REPLICATES * 25) // 1000], differences[(BOOTSTRAP_REPLICATES * 975) // 1000 - 1]]


def validate_rows(rows: list[dict[str, Any]], input_path: Path) -> None:
    for index, row in enumerate(rows, 1):
        if (
            not row.get("id")
            or not row.get("category")
            or not isinstance(row.get("answer"), str)
            or not row["answer"].strip()
        ):
            raise ValueError(f"{input_path}:{index}: rows need id, category and answer")
        if not row.get("scoring"):
            raise ValueError(f"{input_path}:{index}: rows need a scoring method")
        if row.get("scoring") == "ifeval" and not isinstance(row.get("checks"), list):
            raise ValueError(f"{input_path}:{index}: ifeval rows need checks")
        if row.get("scoring") == "tool_call" and not isinstance(row.get("tools"), list):
            raise ValueError(f"{input_path}:{index}: tool_call rows need tools")


def summarize_categories(
    result_rows: list[dict[str, Any]], seed: int, fail_drop: float
) -> tuple[dict[str, dict[str, Any]], list[str], float]:
    categories: dict[str, dict[str, Any]] = {}
    failing_categories = []
    for category in sorted({row["category"] for row in result_rows}):
        subset = [row for row in result_rows if row["category"] == category]
        base_hits = sum(row["base_correct"] for row in subset)
        tuned_hits = sum(row["tuned_correct"] for row in subset)
        base_cap_hits = sum(bool(row.get("base_cap_hit")) for row in subset)
        tuned_cap_hits = sum(bool(row.get("tuned_cap_hit")) for row in subset)
        base_cap_hit_records = sum(isinstance(row.get("base_cap_hit"), bool) for row in subset)
        tuned_cap_hit_records = sum(isinstance(row.get("tuned_cap_hit"), bool) for row in subset)
        base_rate = base_hits / len(subset)
        tuned_rate = tuned_hits / len(subset)
        drop = 100.0 * (base_rate - tuned_rate)
        distribution = paired_bootstrap_distribution(subset, seed, category)
        if distribution:
            interval = [
                distribution[(BOOTSTRAP_REPLICATES * 25) // 1000],
                distribution[(BOOTSTRAP_REPLICATES * 975) // 1000 - 1],
            ]
            minimum_detectable = (interval[1] - interval[0]) / 2.0
        else:
            interval = [0.0, 0.0]
            minimum_detectable = 0.0
        categories[category] = {
            "items": len(subset),
            "base_hits": base_hits,
            "tuned_hits": tuned_hits,
            "base_cap_hits": base_cap_hits,
            "tuned_cap_hits": tuned_cap_hits,
            "base_cap_hit_records": base_cap_hit_records,
            "tuned_cap_hit_records": tuned_cap_hit_records,
            "base_rate": base_rate,
            "tuned_rate": tuned_rate,
            "drop_points": drop,
            "tuned_minus_base_points_ci95": interval,
            "minimum_detectable_points_at_95": minimum_detectable,
            "minimum_detectable_method": "half the width of the paired bootstrap 95% interval on this fixed panel",
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        }
        if drop > fail_drop:
            failing_categories.append(category)
    max_drop = max((category["drop_points"] for category in categories.values()), default=0.0)
    return categories, failing_categories, max_drop


def evaluate_general(args: argparse.Namespace) -> dict[str, Any]:
    rows = read_jsonl(args.input)
    if args.max_items is not None:
        rows = rows[: args.max_items]
    if not rows:
        raise ValueError("no general-skills rows")
    validate_rows(rows, args.input)
    endpoint = args.endpoint or os.environ.get("VLLM_SERVER_URL")
    if not endpoint:
        raise ValueError("set VLLM_SERVER_URL or pass --endpoint")
    client = ChatClient(endpoint, timeout=args.timeout)
    base_results = _answer_batch(client, rows, args.base_model, args.seed, args.workers, args.max_tokens)
    tuned_results = _answer_batch(client, rows, args.tuned_model, args.seed, args.workers, args.max_tokens)

    result_rows = []
    for row, (base, base_cap_hit), (tuned, tuned_cap_hit) in zip(rows, base_results, tuned_results, strict=True):
        method = str(row["scoring"])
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
                "base_cap_hit": base_cap_hit,
                "tuned_cap_hit": tuned_cap_hit,
                "base_correct": score_answer(base, str(row["answer"]), method, row),
                "tuned_correct": score_answer(tuned, str(row["answer"]), method, row),
            }
        )

    categories, failing_categories, max_drop = summarize_categories(result_rows, args.seed, args.fail_drop)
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
        "max_tokens": args.max_tokens,
        "cap_hits": {
            "base": sum(bool(row["base_cap_hit"]) for row in result_rows),
            "tuned": sum(bool(row["tuned_cap_hit"]) for row in result_rows),
        },
        "categories": categories,
        "max_drop_points": max_drop,
        "fail_drop_points": args.fail_drop,
        "failing_categories": failing_categories,
        "passes": not failing_categories,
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
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--fail-drop", type=float, default=2.0)
    args = parser.parse_args()
    if args.fail_drop < 0:
        parser.error("--fail-drop must be non-negative")
    summary = evaluate_general(args)
    for category, data in sorted(summary["categories"].items()):
        print(
            f"{category}: base={data['base_hits']}/{data['items']} tuned={data['tuned_hits']}/{data['items']} "
            f"cap_hits base={data['base_cap_hits']} tuned={data['tuned_cap_hits']} "
            f"drop={data['drop_points']:.2f} points ci95={data['tuned_minus_base_points_ci95']} "
            f"minimum_detectable={data['minimum_detectable_points_at_95']:.2f} points"
        )
    print(f"max_drop_points={summary['max_drop_points']:.2f} fail_drop={args.fail_drop:.2f}")
    print("PASS" if summary["passes"] else "FAIL")
    raise SystemExit(0 if summary["passes"] else 1)


if __name__ == "__main__":
    main()
