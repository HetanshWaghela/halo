"""Compare greedy answers served from the adapter, merged model and quantized model."""

import argparse
import json
import re
import string
import urllib.request
from pathlib import Path


def normalize(text: str) -> str:
    table = str.maketrans("", "", string.punctuation)
    return " ".join(text.lower().translate(table).split())


def load_rows(path: Path, count: int) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows[:count]


def answer(url: str, model: str, messages: list[dict]) -> str:
    payload = {
        "model": model,
        "messages": messages[:-1],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 40,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        data = json.load(response)
    return data["choices"][0]["message"]["content"]


def collect(name: str, url: str, model: str, rows: list[dict]) -> dict[str, str]:
    out = {}
    for row in rows:
        try:
            out[row["id"]] = answer(url, model, row["messages"])
        except Exception as error:
            out[row["id"]] = f"ERROR:{type(error).__name__}"
        print(f"{name}:{row['id']}", flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--items", type=int, default=100)
    parser.add_argument("--adapter-url", required=True)
    parser.add_argument("--merged-url", required=True)
    parser.add_argument("--gguf-url", required=True)
    parser.add_argument("--adapter-model", default="adapter")
    parser.add_argument("--merged-model", default="merged")
    parser.add_argument("--gguf-model", default="gguf")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = load_rows(args.dev, args.items)
    results = {
        "adapter": collect("adapter", args.adapter_url, args.adapter_model, rows),
        "merged": collect("merged", args.merged_url, args.merged_model, rows),
        "gguf": collect("gguf", args.gguf_url, args.gguf_model, rows),
    }
    comparisons = []
    for row in rows:
        item = {"id": row["id"], "target": row["messages"][-1]["content"]}
        for name in results:
            text = results[name][row["id"]]
            item[name] = text
            item[f"{name}_normalized"] = normalize(re.sub(r"<[^>]+>", "", text))
        item["adapter_eq_merged"] = item["adapter_normalized"] == item["merged_normalized"]
        item["merged_eq_gguf"] = item["merged_normalized"] == item["gguf_normalized"]
        item["target_exact"] = {
            name: item[f"{name}_normalized"] == normalize(row["messages"][-1]["content"]) for name in results
        }
        comparisons.append(item)
    summary = {
        "items": len(comparisons),
        "adapter_eq_merged": sum(item["adapter_eq_merged"] for item in comparisons),
        "merged_eq_gguf": sum(item["merged_eq_gguf"] for item in comparisons),
        "target_exact": {name: sum(item["target_exact"][name] for item in comparisons) for name in results},
    }
    payload = {"summary": summary, "items": comparisons}
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
