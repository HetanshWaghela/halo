"""Measure local quantized-model parity against a stored server top-3 slate."""

# ruff: noqa: T201
import argparse
import contextlib
import json
import math
import os
import platform
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.initials.evaluation.client import (  # noqa: E402
    ChatClient,
    completion_choice_text,
    completion_choices,
    completion_texts,
)
from competition.initials.evaluation.decoding import (  # noqa: E402
    draws_for_ranking,
    letters_match,
    max_tokens_for_letters,
)
from competition.initials.evaluation.jsonl import sha256_file, write_json, write_jsonl  # noqa: E402
from competition.initials.evaluation.letter_gbnf import letters_gbnf  # noqa: E402
from competition.initials.evaluation.run import DRAW_COUNT, load_rows  # noqa: E402
from competition.initials.evaluation.scoring import exact_at_k, rank_draws  # noqa: E402
from competition.initials.evaluation.seqlogprob import logsumexp  # noqa: E402
from competition.initials.evaluation.server import free_port, wait_for_server  # noqa: E402
from competition.initials.evaluation.slip import slip_alignment  # noqa: E402
from competition.initials.evaluation.text_units import normalize_words  # noqa: E402

SEED = 42
NORMAL_95_ONE_SIDED = 1.6448536269514722


def llama_server_command(
    binary: Path, gguf: Path, port: int, parallel: int = DRAW_COUNT, context: int | None = None
) -> list[str]:
    if context is None:
        context = max(8192, 512 * parallel)
    return [
        str(binary),
        "-m",
        str(gguf),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(context),
        "-np",
        str(parallel),
    ]


def loopback_url(url: str) -> str:
    if not (url.startswith("http://127.0.0.1:") or url.startswith("http://localhost:")):
        raise ValueError("parity is intentionally limited to a loopback server")
    return url.rstrip("/")


def laptop_payload(
    row: dict[str, Any],
    model: str,
    seed: int,
    decoder: str,
    draws: int,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": row["prompt"]}],
        "n": draws,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens_for_letters(row["letters"]),
        "seed": seed,
        "logprobs": True,
        "top_logprobs": 1,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if decoder == "sample-grammar":
        payload["grammar"] = letters_gbnf(row["letters"])
    elif decoder == "sample-slip-grammar":
        payload["grammar"] = letters_gbnf(row["letters"], forgiving=True)
    elif decoder != "sample":
        raise ValueError("decoder must be sample, sample-grammar or sample-slip-grammar")
    return payload


def response_sequences(response: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Extract token-aligned sequence logprobs from a llama.cpp chat response."""
    sequences = []
    for choice in completion_choices(response):
        logprobs = choice.get("logprobs") if isinstance(choice, dict) else None
        content = logprobs.get("content") if isinstance(logprobs, dict) else None
        if not isinstance(content, list) or not content:
            return None
        token_ids = []
        total = 0.0
        for entry in content:
            token_id = entry.get("id") if isinstance(entry, dict) else None
            value = entry.get("logprob") if isinstance(entry, dict) else None
            if (
                not isinstance(token_id, int)
                or isinstance(token_id, bool)
                or not isinstance(value, int | float)
                or isinstance(value, bool)
                or not math.isfinite(float(value))
            ):
                return None
            token_ids.append(token_id)
            total += float(value)
        sequences.append({"text": completion_choice_text(choice), "token_ids": tuple(token_ids), "seqlogprob": total})
    return sequences


def rank_laptop_sequences(
    sequences: list[dict[str, Any]],
    letters: str,
    slip_penalty: float | None = None,
) -> list[dict[str, Any]]:
    """Rank sampled surfaces by log-sum-exp sequence probability across tokenizations."""
    groups: dict[str, dict[str, Any]] = {}
    order = []
    for index, sequence in enumerate(sequences):
        text = " ".join(str(sequence["text"]).strip().split())
        if not text:
            continue
        key = normalize_words(text)
        if key not in groups:
            groups[key] = {"text": text, "count": 0, "first_draw": index, "scores": {}}
            order.append(key)
        group = groups[key]
        group["count"] += 1
        group["first_draw"] = min(int(group["first_draw"]), index)
        group["scores"].setdefault(tuple(sequence["token_ids"]), float(sequence["seqlogprob"]))
    ranked = []
    for key in order:
        group = groups[key]
        edit = slip_alignment(letters, str(group["text"]))
        score = logsumexp(list(group["scores"].values()))
        tier = int(edit is not None)
        if tier and slip_penalty is not None:
            score -= float(slip_penalty)
        ranked.append(
            {
                "text": group["text"],
                "votes": group["count"],
                "letter_fit": 0,
                "first_draw": group["first_draw"],
                "seqlogprob": score,
                "search_tier": tier,
            }
        )
    ranked.sort(key=lambda row: (-float(row["seqlogprob"]), int(row["first_draw"]), str(row["text"])))
    return ranked


def rank_laptop_response(
    response: dict[str, Any], letters: str, decoder: str, slip_penalty: float = 3.05
) -> tuple[list[dict[str, Any]], str]:
    sequences = response_sequences(response)
    if sequences is not None:
        if decoder == "sample":
            matched = [sequence for sequence in sequences if letters_match(str(sequence["text"]), letters)]
            if matched:
                sequences = matched
        penalty = float(slip_penalty) if decoder == "sample-slip-grammar" else None
        return rank_laptop_sequences(sequences, letters, penalty), "seqlogprob"
    texts = completion_texts(response)
    if decoder == "sample":
        texts, _fallback = draws_for_ranking(texts, letters, "filter")
    return rank_draws(texts, letters), "frequency"


def collect_laptop(
    rows: list[dict[str, Any]],
    client: Any,
    served_model: str,
    decoder: str,
    seed: int,
    draws: int = DRAW_COUNT,
    temperature: float = 0.7,
    top_p: float = 0.9,
    slip_penalty: float = 3.05,
    probe: Any | None = None,
) -> tuple[list[dict[str, Any]], list[float]]:
    items = []
    latencies = []
    for row in rows:
        started = time.monotonic()
        response = client.chat_completion(laptop_payload(row, served_model, seed, decoder, draws, temperature, top_p))
        elapsed = time.monotonic() - started
        texts = completion_texts(response)
        if len(texts) != draws:
            raise RuntimeError(f"{row['id']}: laptop returned {len(texts)} draws, expected {draws}")
        ranked, ranking = rank_laptop_response(response, row["letters"], decoder, slip_penalty)
        items.append(
            {
                "id": row["id"],
                "draws": texts,
                "ranked": [entry["text"] for entry in ranked[:3]],
                "ranking": ranking,
                "exact@3": exact_at_k(row["target"], ranked, 3),
            }
        )
        latencies.append(elapsed)
        if probe is not None:
            probe()
    return items, latencies


def load_server_top3(path: Path) -> dict[str, list[str]]:
    output = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            ranked = item.get("ranked") or []
            output[str(item["id"])] = [
                str(entry.get("text", entry)) if isinstance(entry, dict) else str(entry) for entry in ranked[:3]
            ]
    if not output:
        raise ValueError(f"no server items in {path}")
    return output


def percentile_nearest(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(quantile * len(ordered)) - 1))]


def paired_bound(laptop_hits: list[int], server_hits: list[int]) -> dict[str, float]:
    if len(laptop_hits) != len(server_hits) or not laptop_hits:
        raise ValueError("paired hit lists must have the same nonzero length")
    differences = [left - right for left, right in zip(laptop_hits, server_hits, strict=True)]
    mean = sum(differences) / len(differences)
    if len(differences) > 1:
        variance = sum((value - mean) ** 2 for value in differences) / (len(differences) - 1)
        standard_error = math.sqrt(variance / len(differences))
    else:
        standard_error = 0.0
    return {
        "rows": len(differences),
        "mean": mean,
        "mean_points": 100.0 * mean,
        "standard_error": standard_error,
        "lower95": mean - NORMAL_95_ONE_SIDED * standard_error,
        "lower95_points": 100.0 * (mean - NORMAL_95_ONE_SIDED * standard_error),
        "laptop_better": sum(1 for value in differences if value > 0),
        "server_better": sum(1 for value in differences if value < 0),
        "ties": sum(1 for value in differences if value == 0),
    }


def rss_bytes(pid: int) -> int | None:
    try:
        output = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(output) * 1024
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


STUB_WORDS = {
    "a": ("apple", "apricot"),
    "b": ("bus", "bike"),
    "c": ("cat", "car"),
    "d": ("dog", "door"),
    "e": ("elephant", "egg"),
    "f": ("forest", "fox"),
    "g": ("garden", "goat"),
    "h": ("house", "hill"),
    "i": ("island", "ink"),
    "j": ("jacket", "jar"),
    "k": ("kite", "key"),
    "l": ("lemon", "lake"),
    "m": ("moon", "map"),
    "n": ("night", "nest"),
    "o": ("orange", "oak"),
    "p": ("paper", "pen"),
    "q": ("queen", "quilt"),
    "r": ("river", "road"),
    "s": ("sun", "star"),
    "t": ("tree", "train"),
    "u": ("umbrella", "unit"),
    "v": ("valley", "vase"),
    "w": ("water", "window"),
    "x": ("xylophone", "xenon"),
    "y": ("yellow", "yard"),
    "z": ("zebra", "zero"),
}


def hardware_info() -> dict[str, Any]:
    ram_bytes = None
    with contextlib.suppress(AttributeError, OSError, ValueError):
        ram_bytes = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "ram_bytes": ram_bytes,
        "python": platform.python_version(),
    }


class StubChatClient:
    """Deterministic letter-constrained stand-in used without model weights."""

    def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = payload["messages"][0]["content"]
        marker = "\nLetters: "
        letters = prompt.rsplit(marker, 1)[-1].strip() if marker in prompt else ""

        def completion(index: int) -> str:
            words = []
            for symbol in letters.split():
                if len(symbol) == 1 and symbol.casefold() in STUB_WORDS:
                    choices = STUB_WORDS[symbol.casefold()]
                    words.append(choices[index % len(choices)])
                elif symbol.isalpha():
                    words.append(symbol.casefold() + "word")
                else:
                    words.append(symbol)
            return " ".join(words) if words else "stub"

        texts = [completion(index) for index in range(int(payload["n"]))]
        return {"choices": [{"message": {"content": text}} for text in texts]}


def run_parity(
    rows: list[dict[str, Any]],
    server_top3: dict[str, list[str]],
    client: Any,
    served_model: str,
    decoder: str,
    seed: int,
    warmup: int,
    process_pid: int | None,
    temperature: float = 0.7,
    top_p: float = 0.9,
    draws: int = DRAW_COUNT,
    slip_penalty: float = 3.05,
) -> dict[str, Any]:
    missing = [row["id"] for row in rows if row["id"] not in server_top3]
    if missing:
        raise ValueError(f"server items are missing {len(missing)} rows, first {missing[:3]}")
    peak_rss = rss_bytes(process_pid) if process_pid else None

    def probe() -> None:
        nonlocal peak_rss
        if process_pid is None:
            return
        current = rss_bytes(process_pid)
        if current is not None:
            peak_rss = current if peak_rss is None else max(peak_rss, current)

    if warmup:
        warm_rows = [rows[index % len(rows)] for index in range(warmup)]
        collect_laptop(
            warm_rows,
            client,
            served_model,
            decoder,
            seed + 10_000,
            draws=draws,
            temperature=temperature,
            top_p=top_p,
            slip_penalty=slip_penalty,
            probe=probe,
        )
    items, latencies = collect_laptop(
        rows,
        client,
        served_model,
        decoder,
        seed,
        draws=draws,
        temperature=temperature,
        top_p=top_p,
        slip_penalty=slip_penalty,
        probe=probe,
    )
    server_items = []
    laptop_hits = []
    server_hits = []
    for row, laptop in zip(rows, items, strict=True):
        top3 = server_top3[row["id"]]
        server_hit = exact_at_k(row["target"], [{"text": text} for text in top3], 3)
        laptop_hit = bool(laptop["exact@3"])
        server_items.append({"id": row["id"], "ranked": top3, "exact@3": server_hit})
        laptop_hits.append(int(laptop_hit))
        server_hits.append(int(server_hit))
    paired = paired_bound(laptop_hits, server_hits)
    return {
        "items": items,
        "summary": {
            "decoder": decoder,
            "paired": paired,
            "latency_seconds": {
                "warmup_requests": warmup,
                "p50": percentile_nearest(latencies, 0.50),
                "p95": percentile_nearest(latencies, 0.95),
            },
            "sampler": {"draws": draws, "temperature": temperature, "top_p": top_p, "slip_penalty": slip_penalty},
            "server": {"top3_hits": sum(server_hits)},
            "laptop": {
                "top3_hits": sum(laptop_hits),
                "peak_rss_bytes": peak_rss,
                "seqlogprob_ranked_rows": sum(item.get("ranking") == "seqlogprob" for item in items),
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True, help="frozen evaluation rows in the shared JSONL format")
    parser.add_argument("--server-items", type=Path, required=True, help="server scored-items.jsonl or per-item.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--items", type=int, default=500)
    parser.add_argument("--draws", type=int, default=DRAW_COUNT, help="draws per row; must match the server artifact")
    parser.add_argument("--context", type=int, help="total llama.cpp context tokens across slots")
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--llama-server", type=Path)
    parser.add_argument("--server-command", help="optional local command template with {gguf} and {port}")
    parser.add_argument("--model", default="gguf")
    parser.add_argument(
        "--decoder", choices=("sample", "sample-grammar", "sample-slip-grammar"), default="sample-grammar"
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--slip-penalty", type=float, default=3.05)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--stub-model", action="store_true", help="exercise the harness without model weights")
    args = parser.parse_args()
    if args.items < 1 or args.warmup < 0 or args.draws < 1 or args.slip_penalty < 0:
        parser.error("--items and --draws must be positive and --warmup and --slip-penalty non-negative")
    if args.context is not None and args.context < 1:
        parser.error("--context must be positive")
    rows = load_rows(args.rows)[: args.items]
    if len(rows) != args.items:
        raise ValueError(f"requested {args.items} rows but {args.rows} has {len(rows)}")
    server_top3 = load_server_top3(args.server_items)
    args.output.mkdir(parents=True, exist_ok=True)

    process: subprocess.Popen[Any] | None = None
    if args.stub_model:
        client = StubChatClient()
        url = "stub://local"
    else:
        if not args.gguf or not args.gguf.is_file():
            parser.error("--gguf is required unless --stub-model is used")
        if args.server_command:
            port = free_port()
            command = [part.format(gguf=str(args.gguf), port=port) for part in shlex.split(args.server_command)]
        else:
            if not args.llama_server or not args.llama_server.is_file():
                parser.error("--llama-server is required unless --server-command or --stub-model is used")
            port = free_port()
            command = llama_server_command(
                args.llama_server, args.gguf, port, parallel=args.draws, context=args.context
            )
        url = loopback_url(f"http://127.0.0.1:{port}")
        env = os.environ.copy()
        env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "NO_PROXY": "*"})
        with (args.output / "laptop-server.log").open("wb") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            wait_for_server(url, process, 120.0)
        except Exception:
            process.terminate()
            raise
        client = ChatClient(url)
    try:
        result = run_parity(
            rows,
            server_top3,
            client,
            args.model,
            args.decoder,
            args.seed,
            args.warmup,
            process.pid if process else None,
            args.temperature,
            args.top_p,
            draws=args.draws,
            slip_penalty=args.slip_penalty,
        )
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=20.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10.0)

    summary = {
        "schema": 1,
        "rows": {"path": str(args.rows), "sha256": sha256_file(args.rows), "items": len(rows)},
        "server_items": {"path": str(args.server_items), "sha256": sha256_file(args.server_items)},
        "gguf": {"path": str(args.gguf), "sha256": sha256_file(args.gguf)}
        if args.gguf and not args.stub_model
        else {"path": "stub", "sha256": "stub"},
        "network": {"mode": "loopback-only", "external_requests": 0, "url": url},
        "hardware": hardware_info(),
        **result["summary"],
    }
    write_json(args.output / "laptop-parity.json", summary)
    write_jsonl(
        args.output / "laptop-parity-items.jsonl",
        [
            {
                "id": row["id"],
                "target": row["target"],
                "server": {"ranked": server_top3[row["id"]], "exact@3": server_hit},
                "laptop": laptop,
                "paired_delta": int(laptop["exact@3"]) - int(server_hit),
            }
            for row, laptop, server_hit in zip(
                rows,
                result["items"],
                [exact_at_k(row["target"], [{"text": text} for text in server_top3[row["id"]]], 3) for row in rows],
                strict=True,
            )
        ],
    )
    print(f"laptop top3 {summary['laptop']['top3_hits']}/{len(rows)}")
    print(f"server top3 {summary['server']['top3_hits']}/{len(rows)}")
    print(f"paired mean {summary['paired']['mean_points']:.2f} points")
    print(f"one-sided 95% lower bound {summary['paired']['lower95_points']:.2f} points")
    print(f"warm p50 {summary['latency_seconds']['p50']:.3f}s p95 {summary['latency_seconds']['p95']:.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
