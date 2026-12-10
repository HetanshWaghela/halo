"""CPU-only preflight checks for exact letter-constrained search."""

import argparse
import json
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from .beam_search import constrained_beam_search
from .jsonl import write_json
from .letter_fsa import LetterFSA
from .run import load_rows
from .tests.test_beam_search import TinyTokenizer, tiny_model

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
BASE_REVISION = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"


def completion_token_ids(tokenizer: Any, prompt: str, target: str) -> tuple[list[int], bool]:
    messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": target}]
    rendered_prompt = tokenizer.apply_chat_template(
        messages[:1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    rendered_full = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    prompt_ids = tokenizer.encode(rendered_prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(rendered_full, add_special_tokens=False)
    boundary = full_ids[: len(prompt_ids)] == prompt_ids
    completion = full_ids[len(prompt_ids) :] if boundary else []
    end_id = tokenizer.convert_tokens_to_ids("<turn|>")
    if end_id in completion:
        completion = completion[: completion.index(end_id) + 1]
    return completion, boundary


def check_gold_rows(tokenizer: Any, fsa: LetterFSA, rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = 0
    accepted = 0
    boundary_mismatches = 0
    rejections = []
    for row in rows:
        if row["noise"] not in {"clean", "unknown"}:
            continue
        total += 1
        completion, boundary = completion_token_ids(tokenizer, row["prompt"], row["target"])
        if not boundary:
            boundary_mismatches += 1
        state = fsa.start(row["letters"])
        for token_id in completion:
            state = fsa.advance(state, token_id)
            if state is None:
                break
        if boundary and fsa.accepting(state):
            accepted += 1
        else:
            rejections.append(
                {
                    "id": row["id"],
                    "letters": row["letters"],
                    "target": row["target"],
                    "boundary": boundary,
                    "completion_tokens": len(completion),
                }
            )
    return {
        "rows": total,
        "accepted": accepted,
        "acceptance_rate": accepted / total if total else 0.0,
        "boundary_mismatches": boundary_mismatches,
        "rejections": rejections,
    }


def determinism_check() -> dict[str, Any]:
    tokenizer = TinyTokenizer()
    model = tiny_model(tokenizer)
    runs = []
    for _ in range(2):
        beam, stats = constrained_beam_search(
            model,
            tokenizer,
            [2],
            "a c",
            4,
            6,
            fsa=LetterFSA(tokenizer),
            return_stats=True,
        )
        runs.append(([(row.text, row.token_ids, round(row.logprob, 12)) for row in beam], stats))
    return {
        "passed": runs[0] == runs[1],
        "candidates": len(runs[0][0]),
        "steps": int(runs[0][1]["steps"]),
    }


def parse_panel(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("panels must use name=path")
    name, path = value.split("=", 1)
    if not name:
        raise argparse.ArgumentTypeError("panel name is empty")
    return name, Path(path)


def run_preflight(args: argparse.Namespace) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision)
    fsa = LetterFSA(tokenizer)
    panels = {}
    failures = []
    for name, path in args.panel:
        rows = load_rows(path)
        result = check_gold_rows(tokenizer, fsa, rows)
        result["path"] = str(path)
        panels[name] = result
        if result["rows"] == 0:
            failures.append(f"{name}: no clean rows")
        elif result["acceptance_rate"] < 0.995:
            failures.append(f"{name}: acceptance {result['acceptance_rate']:.6f} below 0.995")
        if result["rejections"]:
            failures.append(f"{name}: {len(result['rejections'])} clean-target rejections")
    determinism = determinism_check()
    if not determinism["passed"]:
        failures.append("beam determinism check failed")
    document = {
        "schema": 1,
        "tokenizer": args.tokenizer,
        "revision": args.revision,
        "panels": panels,
        "determinism": determinism,
        "passed": not failures,
        "failures": failures,
    }
    if args.output:
        write_json(args.output, document)
    return document


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", action="append", type=parse_panel, required=True, help="panel as name=path")
    parser.add_argument("--tokenizer", default=BASE_MODEL)
    parser.add_argument("--revision", default=BASE_REVISION)
    parser.add_argument("--output", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    document = run_preflight(args)
    print(json.dumps({"passed": document["passed"], "failures": document["failures"]}, indent=2))
    if not document["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
