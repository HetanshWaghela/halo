"""Train and evaluate the letter-constrained trigram reference system."""

# ruff: noqa: T201
import argparse
import multiprocessing
from pathlib import Path
from typing import Any

from .._compat import letters_for
from ..jsonl import read_jsonl, sha256_file, write_json, write_jsonl
from .ngram import beam_search, load_model, save_model, score_ranked_rows, sentences_from_rows, train_from_sentences

_POOL_MODEL: Any = None
_POOL_SETTINGS: tuple[int, int, int] = (32, 8, 1000)


def load_sentences(paths: list[Path]) -> list[str]:
    sentences: list[str] = []
    for path in paths:
        if path.suffix == ".txt":
            sentences.extend(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        else:
            sentences.extend(sentences_from_rows(read_jsonl(path)))
    if not sentences:
        raise ValueError("no training sentences found")
    return sentences


def _init_worker(model_path: str, beam_width: int, max_candidates: int, max_per_symbol: int) -> None:
    global _POOL_MODEL, _POOL_SETTINGS
    _POOL_MODEL = load_model(Path(model_path))
    _POOL_SETTINGS = (beam_width, max_candidates, max_per_symbol)


def _predict_worker(row: dict[str, Any]) -> dict[str, Any]:
    beam_width, max_candidates, max_per_symbol = _POOL_SETTINGS
    return predict_row(_POOL_MODEL, row, beam_width, max_candidates, max_per_symbol)


def predict_row(
    model, row: dict[str, Any], beam_width: int, max_candidates: int, max_per_symbol: int
) -> dict[str, Any]:
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    target = str(row.get("messages", [{}])[-1].get("content", row.get("sentence", row.get("target", ""))))
    letters = str(meta.get("letters") or letters_for(target))
    ranked = beam_search(model, letters, beam_width, max_candidates, max_per_symbol)
    row_id = str(row.get("id", ""))
    return {
        "id": row_id,
        "group": str(meta.get("group", row_id)),
        "source": str(meta.get("source", "unknown")),
        "split": str(meta.get("split", "unknown")),
        "noise": str(meta.get("noise", "unknown")),
        "wording": str(meta.get("wording", "unknown")),
        "letters": letters,
        "predictor": {
            "kind": "smoothed-trigram",
            "beam_width": beam_width,
            "max_candidates": max_candidates,
            "max_per_symbol": max_per_symbol,
        },
        "draws": [entry["text"] for entry in ranked],
        "ranked": ranked,
    }


def predict_rows(
    model_path: Path,
    rows: list[dict[str, Any]],
    workers: int,
    beam_width: int,
    max_candidates: int,
    max_per_symbol: int,
) -> list[dict[str, Any]]:
    if workers == 1 or len(rows) < 2:
        model = load_model(model_path)
        return [predict_row(model, row, beam_width, max_candidates, max_per_symbol) for row in rows]
    workers = max(1, min(workers, len(rows)))
    global _POOL_MODEL, _POOL_SETTINGS
    if multiprocessing.get_start_method() == "fork":
        _POOL_MODEL = load_model(model_path)
        _POOL_SETTINGS = (beam_width, max_candidates, max_per_symbol)
        try:
            with multiprocessing.Pool(processes=workers) as pool:
                return list(pool.imap(_predict_worker, rows, chunksize=8))
        finally:
            _POOL_MODEL = None
    with multiprocessing.Pool(
        processes=workers,
        initializer=_init_worker,
        initargs=(str(model_path), beam_width, max_candidates, max_per_symbol),
    ) as pool:
        return list(pool.imap(_predict_worker, rows, chunksize=8))


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    rows = read_jsonl(args.items)
    if args.max_items is not None:
        rows = rows[: args.max_items]
    targets = {}
    for index, row in enumerate(rows, 1):
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 2 or messages[-1].get("role") != "assistant":
            raise ValueError(f"{args.items}:{index}: evaluation rows must contain target sentences")
        targets[str(row.get("id", f"row-{index}"))] = str(messages[-1].get("content", ""))
    items = predict_rows(args.model, rows, args.workers, args.beam_width, args.max_candidates, args.max_per_symbol)
    for item in items:
        item["system"] = args.label
        item["seed"] = 0
        item["model_sha256"] = sha256_file(args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "per-item.jsonl"
    write_jsonl(raw_path, items)
    scored, summary_scores = score_ranked_rows(items, targets)
    scored_path = args.output_dir / "scored-items.jsonl"
    write_jsonl(scored_path, scored)
    summary = {
        "schema": 1,
        "system": args.label,
        "items": str(args.items),
        "items_sha256": sha256_file(args.items),
        "model": str(args.model),
        "model_sha256": sha256_file(args.model),
        "artifacts": {"per_item_sha256": sha256_file(raw_path), "scored_items_sha256": sha256_file(scored_path)},
        "scores": summary_scores,
    }
    write_json(args.output_dir / "summary.json", summary)
    return summary


def print_summary(summary: dict[str, Any]) -> None:
    rows = summary["scores"]["all"]["items"]
    for metric in ("exact_words@1", "exact_words@3", "exact_words@5", "exact_punctuation@3"):
        data = summary["scores"]["all"][metric]
        print(f"{metric}={data['hits']}/{rows} ({100.0 * data['rate']:.2f}%)")
    print(f"model_sha256={summary['model_sha256']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Trigram reference system")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train a smoothed trigram model")
    train_parser.add_argument(
        "--input", action="append", required=True, type=Path, help="training JSONL or plain-text file"
    )
    train_parser.add_argument("--output", required=True, type=Path)
    train_parser.add_argument("--discount", type=float, default=0.75)

    eval_parser = subparsers.add_parser("evaluate", help="predict and score a JSONL panel")
    eval_parser.add_argument("--model", required=True, type=Path)
    eval_parser.add_argument("--items", required=True, type=Path)
    eval_parser.add_argument("--output-dir", required=True, type=Path)
    eval_parser.add_argument("--label", required=True)
    eval_parser.add_argument("--workers", type=int, default=4)
    eval_parser.add_argument("--beam-width", type=int, default=32)
    eval_parser.add_argument("--max-candidates", type=int, default=8)
    eval_parser.add_argument("--max-per-symbol", type=int, default=1000)
    eval_parser.add_argument("--max-items", type=int)
    args = parser.parse_args()

    if args.command == "train":
        sentences = load_sentences(args.input)
        model = train_from_sentences(sentences)
        model.discount = args.discount
        save_model(model, args.output)
        print(f"sentences={model.sentences} vocabulary={len(model.vocabulary)}")
        print(f"model_sha256={sha256_file(args.output)}")
    else:
        print_summary(evaluate(args))


if __name__ == "__main__":
    main()
