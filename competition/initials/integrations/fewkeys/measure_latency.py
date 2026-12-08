"""Measure fewkeys expansion latency through its local HTTP interface."""

# ruff: noqa: T201
import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any

ITEMS = [
    {"letters": "i h t g t t b", "context": ["Them: We are leaving in ten minutes."]},
    {"letters": "c w t a t l", "context": ["Them: We need to decide about the house."]},
    {"letters": "p c t b o m c", "context": ["Them: The chair seems slow today."]},
    {"letters": "i w t s b t w", "context": ["Them: Where would you like to sit?"]},
    {"letters": "c y t v u a l", "context": ["Them: Can you hear the TV okay?"]},
    {"letters": "i w l t g o t", "context": ["Them: It's sunny out. Any plans?"]},
    {"letters": "w t i t a t", "context": ["Them: Don't forget you see Dr. Lee tomorrow."]},
    {"letters": "d y r t f t d", "context": ["Them: I'm back from the store."]},
    {"letters": "p p m g o", "context": ["Them: Here's the newspaper you wanted."]},
    {"letters": "i w t w t n", "context": ["Them: What should we put on TV?"]},
    {"letters": "w w t g l n", "context": ["Them: Your brother was shouting at the TV all evening."]},
    {"letters": "t h i s h", "context": ["Them: I'm going to see Aunt Ruth this afternoon."]},
    {"letters": "m l f i c", "context": ["Them: Are you comfortable?"]},
    {"letters": "i h a g d t", "context": ["Them: How was your day?"]},
]
WARMUP_ITEMS = [
    {"letters": "i w s w", "context": ["Them: What would you like?"]},
    {"letters": "g m a m", "context": ["Them: Are you ready?"]},
]


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def expansion(url: str, item: dict[str, Any], timeout: float) -> tuple[float, dict[str, Any]]:
    payload = {"text": item["letters"], "context": item["context"]}
    start = time.monotonic()
    result = post_json(url.rstrip("/") + "/expand", payload, timeout)
    return time.monotonic() - start, result


def measure(url: str, repetitions: int, warmup: int, timeout: float) -> dict[str, Any]:
    rows = []
    if repetitions > len(ITEMS):
        raise ValueError(f"at most {len(ITEMS)} measured repetitions are unique")
    sequence = [WARMUP_ITEMS[index % len(WARMUP_ITEMS)] for index in range(warmup)]
    sequence.extend(ITEMS[:repetitions])
    for index, item in enumerate(sequence):
        seconds, result = expansion(url, item, timeout)
        row = {
            "repetition": index + 1,
            "warmup": index < warmup,
            "letters": item["letters"],
            "seconds": seconds,
            "suggestions": len(result.get("suggestions", [])),
            "model_error": result.get("model_error"),
        }
        rows.append(row)
    measured = [row["seconds"] for row in rows if not row["warmup"]]
    errors = [row for row in rows if row["model_error"]]
    return {
        "schema": 1,
        "url": url,
        "repetitions": repetitions,
        "warmup": warmup,
        "cpu": cpu_name(),
        "seconds": {
            "median": statistics.median(measured),
            "p95": percentile(measured, 0.95),
            "min": min(measured),
            "max": max(measured),
        },
        "suggestion_counts": sorted({row["suggestions"] for row in rows}),
        "errors": len(errors),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure fewkeys expansion latency")
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--repetitions", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repetitions < 1 or args.warmup < 0:
        parser.error("--repetitions must be positive and --warmup cannot be negative")
    result = measure(args.url, args.repetitions, args.warmup, args.timeout)
    text = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
