"""Teacher-forced target scoring for the fresh context-then-override diagnostic."""

# ruff: noqa: T201
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from competition.initials.evaluation._compat import build_instructed_messages, build_prompt
from competition.initials.evaluation.client import ChatClient
from competition.initials.evaluation.deadline import reject_evaluation_deadline_passed, timeout_before_deadline
from competition.initials.evaluation.jsonl import iter_jsonl, sha256_file, write_json, write_jsonl
from competition.initials.evaluation.rerank import score_candidates
from competition.initials.evaluation.run import _payload, load_instructed_examples


def scoring_messages(row: dict[str, Any], prompt_variant: str, examples: list[dict[str, str]]) -> list[dict[str, str]]:
    prompt = build_prompt(row["history"], row["letters"])
    if prompt_variant == "plain":
        return [{"role": "user", "content": prompt}]
    if prompt_variant == "instructed":
        return build_instructed_messages(prompt, examples)
    raise ValueError(f"unknown prompt variant {prompt_variant!r}")


def rendered_prompt(client: ChatClient, model: str, messages: list[dict[str, str]], seed: int) -> tuple[str, list[int], dict[str, Any]]:
    payload = _payload(model, messages, seed, 1, 0.0, 1.0, None, max_tokens=1)
    response = client.chat_completion(payload)
    prompt_text = response.get("prompt_text")
    prompt_token_ids = response.get("prompt_token_ids")
    if not isinstance(prompt_text, str) or not prompt_text:
        raise RuntimeError("server did not return prompt_text")
    if not isinstance(prompt_token_ids, list) or not all(isinstance(token, int) for token in prompt_token_ids):
        raise RuntimeError("server did not return prompt_token_ids")
    return prompt_text, prompt_token_ids, dict(response.get("usage") or {})


def score_authorship_row(
    row: dict[str, Any],
    client: ChatClient,
    model: str,
    prompt_variant: str,
    examples: list[dict[str, str]],
    seed: int,
    deadline: float | None = None,
) -> dict[str, Any]:
    reject_evaluation_deadline_passed(deadline, f"teacher-forced scoring for {row.get('id', 'row')}")
    messages = scoring_messages(row, prompt_variant, examples)
    prompt_text, prompt_token_ids, render_usage = rendered_prompt(client, model, messages, seed)
    candidates = [
        {"text": str(row["target"]), "role": "target"},
        {"text": str(row["counterpart_target"]), "role": "counterpart"},
    ]
    cost = score_candidates(
        client.base_url,
        model,
        prompt_text,
        prompt_token_ids,
        candidates,
        timeout_before_deadline(client.timeout, deadline),
        batch_size=2,
        field="seqlogprob",
    )
    target, counterpart = candidates
    return {
        "id": row["id"],
        "pair": row["pair"],
        "side": row["side"],
        "condition": row["condition"],
        "letters": row["letters"],
        "typed_prefix": row.get("typed_prefix", ""),
        "target": {"text": target["text"], "seqlogprob": target["seqlogprob"], "tokens": target["tokens"]},
        "counterpart": {"text": counterpart["text"], "seqlogprob": counterpart["seqlogprob"], "tokens": counterpart["tokens"]},
        "preference": "target"
        if float(target["seqlogprob"]) > float(counterpart["seqlogprob"])
        else "counterpart"
        if float(counterpart["seqlogprob"]) > float(target["seqlogprob"])
        else "tie",
        "cost": {"render_usage": render_usage, "scoring": cost},
    }


def score_file(
    input_path: Path,
    output_dir: Path,
    endpoint: str,
    model: str,
    prompt_variant: str,
    seed: int,
    workers: int,
    timeout: float,
    deadline: float | None = None,
) -> dict[str, Any]:
    rows = list(iter_jsonl(input_path))
    if not rows:
        raise ValueError(f"{input_path} has no rows")
    client = ChatClient(endpoint, timeout=timeout, deadline=deadline)
    examples = load_instructed_examples() if prompt_variant == "instructed" else []
    start = time.monotonic()

    def score(row: dict[str, Any]) -> dict[str, Any]:
        return score_authorship_row(row, client, model, prompt_variant, examples, seed, deadline=deadline)

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(rows)))) as pool:
        scored = list(pool.map(score, rows))
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / "teacher-forced-scores.jsonl"
    write_jsonl(scores_path, scored)
    document = {
        "schema": 1,
        "kind": "fresh-authorship-teacher-forced-scores",
        "input": {"path": str(input_path), "sha256": sha256_file(input_path), "rows": len(rows)},
        "model": model,
        "prompt_variant": prompt_variant,
        "seed": seed,
        "rows": len(scored),
        "scores": {"path": str(scores_path), "sha256": sha256_file(scores_path)},
        "wall_seconds": time.monotonic() - start,
        "score_requests": sum(int(row["cost"]["scoring"].get("requests", 0)) for row in scored),
        "score_total_tokens": sum(int(row["cost"]["scoring"].get("total_tokens", 0)) for row in scored),
    }
    write_json(output_dir / "teacher-forced-summary.json", document)
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-variant", choices=("plain", "instructed"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()
    document = score_file(
        args.input,
        args.output_dir,
        args.endpoint,
        args.model,
        args.prompt_variant,
        args.seed,
        args.workers,
        args.timeout,
    )
    print(f"rows={document['rows']} score_requests={document['score_requests']}")
    print(f"wrote {args.output_dir / 'teacher-forced-summary.json'}")


if __name__ == "__main__":
    main()
