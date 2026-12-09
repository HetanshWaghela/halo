"""Compare exact@3 of a merged BF16 model served by vLLM against its quantized GGUF export.

Both systems see the same prompts, the same sampler (draws, temperature, seed) as the locked
evaluation, and draws are ranked with the evaluation's own ranking rule. The GGUF server must
accept n=8 draws per request: llama.cpp caps n at its parallel slot count, so serve with -np 8.
"""

import argparse
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.initials.evaluation.client import ChatClient, completion_texts  # noqa: E402
from competition.initials.evaluation.jsonl import sha256_file, write_json, write_jsonl  # noqa: E402
from competition.initials.evaluation.run import DRAW_COUNT, _payload, load_rows  # noqa: E402
from competition.initials.evaluation.scoring import exact_at_k, rank_draws  # noqa: E402

SEED = 42


def collect(
    rows: list[dict[str, Any]], client: ChatClient, served_model: str, label: str, seed: int, workers: int
) -> list[dict[str, Any]]:
    items = []
    for batch_start in range(0, len(rows), 32):
        batch = rows[batch_start : batch_start + 32]
        payloads = [_payload(served_model, row["prompt"], seed) for row in batch]
        responses = client.chat_batch(payloads, workers)
        for row, response in zip(batch, responses, strict=True):
            draws = completion_texts(response)
            if len(draws) != DRAW_COUNT:
                raise RuntimeError(f"{label} {row['id']}: server returned {len(draws)} draws, expected {DRAW_COUNT}")
            ranked = rank_draws(draws, row["letters"])
            items.append(
                {
                    "id": row["id"],
                    "system": label,
                    "letters": row["letters"],
                    "draws": draws,
                    "ranked": [entry["text"] for entry in ranked],
                    "exact@3": exact_at_k(row["target"], ranked, 3),
                    "target": row["target"],
                }
            )
    return items


def hits(items: list[dict[str, Any]]) -> int:
    return sum(1 for item in items if item["exact@3"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True, help="dev split JSONL in the shared row format")
    parser.add_argument("--items", type=int, default=300)
    parser.add_argument("--merged-url", required=True, help="vLLM endpoint serving the merged BF16 model")
    parser.add_argument("--gguf-url", required=True, help="llama.cpp endpoint serving the Q4_K_M GGUF")
    parser.add_argument("--merged-model", default="merged")
    parser.add_argument("--gguf-model", default="gguf")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.items < 1:
        parser.error("--items must be positive")

    rows = load_rows(args.dev)[: args.items]
    if not rows:
        raise ValueError(f"no evaluation rows in {args.dev}")
    input_sha256 = sha256_file(args.dev)

    systems = {}
    for label, url, model in (
        ("merged", args.merged_url, args.merged_model),
        ("gguf", args.gguf_url, args.gguf_model),
    ):
        client = ChatClient(url)
        print(f"collecting {len(rows)} rows from {label} at {url}", flush=True)
        systems[label] = collect(rows, client, model, label, args.seed, args.workers)

    args.output.mkdir(parents=True, exist_ok=True)
    totals = {label: hits(items) for label, items in systems.items()}
    rates = {label: totals[label] / len(rows) for label in systems}
    summary = {
        "schema": 1,
        "items": len(rows),
        "seed": args.seed,
        "input": {"path": str(args.dev), "sha256": input_sha256},
        "systems": {
            label: {"exact@3_hits": totals[label], "exact@3_rate": rates[label]} for label in ("merged", "gguf")
        },
        "delta_points": 100.0 * (rates["merged"] - rates["gguf"]),
    }
    write_json(args.output / "parity.json", summary)
    write_jsonl(
        args.output / "parity-items.jsonl",
        [
            {
                "id": systems["merged"][index]["id"],
                "target": systems["merged"][index]["target"],
                "merged": systems["merged"][index],
                "gguf": systems["gguf"][index],
            }
            for index in range(len(rows))
        ],
    )
    print("system  exact@3")
    for label in ("merged", "gguf"):
        print(f"{label:<8} {totals[label]}/{len(rows)} ({100.0 * rates[label]:.2f}%)")
    print(f"delta merged-gguf: {summary['delta_points']:.2f} points")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
