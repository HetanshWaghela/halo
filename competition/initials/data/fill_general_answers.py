"""Fill general-skills answers from an OpenAI-compatible model endpoint."""

import argparse
import json
import os
import urllib.request
from pathlib import Path


def endpoint_url() -> str:
    base = os.environ.get("VLLM_SERVER_URL", "http://localhost:8000").rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    return base + "/chat/completions"


def ask(url: str, model: str, prompt: str, seed: int, max_tokens: int) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120.0) as response:
        data = json.loads(response.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill general-skills answers from a running endpoint")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    with open(args.input, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    if args.limit is not None:
        rows = rows[: args.limit]
    url = endpoint_url()
    output_rows = []
    for index, row in enumerate(rows, 1):
        if str(row.get("answer", "")).strip():
            raise ValueError("input rows already carry gold answers; refusing to overwrite them")
        filled = dict(row)
        answer = ask(url, args.model, row["prompt"], args.seed + index, args.max_tokens)
        filled["answer"] = answer
        filled["messages"] = [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": answer},
        ]
        filled.setdefault("meta", {})["answer_model"] = args.model
        output_rows.append(filled)
        if index % 25 == 0:
            print(f"filled {index}")
    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for row in output_rows
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    print(f"filled {len(output_rows)} rows")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
