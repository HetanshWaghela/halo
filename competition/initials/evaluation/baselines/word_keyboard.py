"""Word-keyboard simulator with next-word and prefix suggestions."""

# ruff: noqa: T201
import argparse
import multiprocessing
from pathlib import Path
from typing import Any

from ..jsonl import read_jsonl, sha256_file, write_json, write_jsonl
from ..scoring import score_item, summarize_scores
from ..text_units import scan_keyboard_units
from .ngram import END, START, NgramModel, load_model, save_model, train_from_sentences
from .trigram import load_sentences

_POOL_MODEL: NgramModel | None = None
_POOL_VOCABULARY: list[str] = []
_POOL_BY_INITIAL: dict[str, list[str]] = {}

_CONNECTORS = {"-", "/", "@", "_"}
_CLOSE_OR_SENTENCE = {".", ",", ":", ";", "!", "?", "%", ")", "]", "}", "»", "”"}
_OPENING = {"(", "[", "{", "«", "“"}


def _wordlike(unit: str) -> bool:
    return any(char.isalpha() or char.isdigit() for char in unit)


def _separator_needed(previous: str | None, current: str) -> bool:
    if previous is None:
        return False
    if current in _CLOSE_OR_SENTENCE or current in _CONNECTORS:
        return False
    if previous in _OPENING or previous in _CONNECTORS:
        return False
    if previous == "." and current.isdigit():
        return False
    return _wordlike(previous) or previous in {"'", "’"}


def _keyboard_vocabulary(model: NgramModel, limit: int) -> tuple[list[str], dict[str, list[str]]]:
    words = [word for word in model.vocabulary if _wordlike(word)]
    words.sort(key=lambda word: (-model.unigram.get(word, 0), word))
    words = words[:limit]
    by_initial: dict[str, list[str]] = {}
    for word in words:
        by_initial.setdefault(word[:1], []).append(word)
    return words, by_initial


def suggestions(
    model: NgramModel,
    vocabulary: list[str],
    by_initial: dict[str, list[str]],
    context: tuple[str, str],
    prefix: str,
    limit: int = 3,
) -> list[str]:
    candidates = [word for word in by_initial.get(prefix[:1], []) if word.startswith(prefix)] if prefix else vocabulary
    scored = []
    for word in candidates:
        if word in {START, END}:
            continue
        scored.append((model.log_probability(context, word), -model.unigram.get(word, 0), word))
    scored.sort(key=lambda row: (-row[0], row[1], row[2]))
    return [word for _score, _count, word in scored[:limit]]


def simulate_sentence(
    model: NgramModel,
    vocabulary: list[str],
    by_initial: dict[str, list[str]],
    sentence: str,
    suggestion_limit: int = 3,
) -> dict[str, int]:
    units = [unit.lower() for unit in scan_keyboard_units(sentence)]
    actions = 0
    suggestions_read = 0
    selected_words = 0
    manual_words = 0
    context = (START, START)
    previous_unit: str | None = None
    previous_selected = False

    for unit in units:
        if not _wordlike(unit):
            actions += 1
            context = (context[1], unit)
            previous_unit = unit
            previous_selected = False
            continue

        if _separator_needed(previous_unit, unit) and not previous_selected:
            actions += 1

        target = unit
        visible = suggestions(model, vocabulary, by_initial, context, "", suggestion_limit)
        selected = False
        if target in visible:
            actions += 1
            suggestions_read += visible.index(target) + 1
            selected = True
        else:
            suggestions_read += len(visible)
            typed = 0
            while typed < len(target):
                actions += 1
                typed += 1
                if typed == len(target):
                    break
                visible = suggestions(model, vocabulary, by_initial, context, target[:typed], suggestion_limit)
                if target in visible:
                    actions += 1
                    suggestions_read += visible.index(target) + 1
                    selected = True
                    break
                suggestions_read += len(visible)
        if selected:
            selected_words += 1
        else:
            manual_words += 1
        context = (context[1], target)
        previous_unit = unit
        previous_selected = selected

    return {
        "actions": actions,
        "suggestions_read": suggestions_read,
        "selected_words": selected_words,
        "manual_words": manual_words,
        "literal_actions": len(sentence),
    }


def _init_worker(model_path: str, vocabulary_limit: int) -> None:
    global _POOL_MODEL, _POOL_VOCABULARY, _POOL_BY_INITIAL
    _POOL_MODEL = load_model(Path(model_path))
    _POOL_VOCABULARY, _POOL_BY_INITIAL = _keyboard_vocabulary(_POOL_MODEL, vocabulary_limit)


def _simulate_worker(task: tuple[dict[str, Any], int]) -> dict[str, Any]:
    row, suggestion_limit = task
    if _POOL_MODEL is None:
        raise RuntimeError("worker model is not initialized")
    return simulate_row(_POOL_MODEL, _POOL_VOCABULARY, _POOL_BY_INITIAL, row, suggestion_limit)


def simulate_row(
    model: NgramModel,
    vocabulary: list[str],
    by_initial: dict[str, list[str]],
    row: dict[str, Any],
    suggestion_limit: int,
) -> dict[str, Any]:
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    target = str(row.get("messages", [{}])[-1].get("content", row.get("sentence", row.get("target", ""))))
    effort = simulate_sentence(model, vocabulary, by_initial, target, suggestion_limit)
    row_id = str(row.get("id", ""))
    return {
        "id": row_id,
        "group": str(meta.get("group", row_id)),
        "source": str(meta.get("source", "unknown")),
        "split": str(meta.get("split", "unknown")),
        "noise": str(meta.get("noise", "unknown")),
        "wording": str(meta.get("wording", "unknown")),
        "oracle_output": True,
        "predictor": {"kind": "word-keyboard", "suggestion_limit": suggestion_limit},
        "draws": [target],
        "ranked": [{"text": target, "votes": 1, "letter_fit": 0, "first_draw": 0}],
        "effort": effort,
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    rows = read_jsonl(args.items)
    if args.max_items is not None:
        rows = rows[: args.max_items]
    if args.workers == 1 or len(rows) < 2:
        model = load_model(args.model)
        vocabulary, by_initial = _keyboard_vocabulary(model, args.vocabulary_limit)
        items = [simulate_row(model, vocabulary, by_initial, row, args.suggestions) for row in rows]
    else:
        workers = max(1, min(args.workers, len(rows)))
        global _POOL_MODEL, _POOL_VOCABULARY, _POOL_BY_INITIAL
        if multiprocessing.get_start_method() == "fork":
            _POOL_MODEL = load_model(args.model)
            _POOL_VOCABULARY, _POOL_BY_INITIAL = _keyboard_vocabulary(_POOL_MODEL, args.vocabulary_limit)
            try:
                with multiprocessing.Pool(processes=workers) as pool:
                    items = list(pool.imap(_simulate_worker, [(row, args.suggestions) for row in rows], chunksize=8))
            finally:
                _POOL_MODEL = None
                _POOL_VOCABULARY = []
                _POOL_BY_INITIAL = {}
        else:
            with multiprocessing.Pool(
                processes=workers,
                initializer=_init_worker,
                initargs=(str(args.model), args.vocabulary_limit),
            ) as pool:
                items = list(pool.imap(_simulate_worker, [(row, args.suggestions) for row in rows], chunksize=8))
    for item in items:
        item["system"] = args.label
        item["seed"] = 0
        item["scores"] = score_item(str(item["draws"][0]), item["ranked"])
        item["model_sha256"] = sha256_file(args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "per-item.jsonl"
    write_jsonl(raw_path, items)
    scored_path = args.output_dir / "scored-items.jsonl"
    write_jsonl(scored_path, items)
    action_total = sum(item["effort"]["actions"] for item in items)
    read_total = sum(item["effort"]["suggestions_read"] for item in items)
    literal_total = sum(item["effort"]["literal_actions"] for item in items)
    effort_by_wording: dict[str, Any] = {}
    for wording in sorted({str(item.get("wording", "unknown")) for item in items}):
        subset = [item for item in items if str(item.get("wording", "unknown")) == wording]
        actions_subset = sum(item["effort"]["actions"] for item in subset)
        reads_subset = sum(item["effort"]["suggestions_read"] for item in subset)
        literal_subset = sum(item["effort"]["literal_actions"] for item in subset)
        effort_by_wording[wording] = {
            "items": len(subset),
            "actions_per_sentence": actions_subset / len(subset) if subset else 0.0,
            "suggestions_read_per_sentence": reads_subset / len(subset) if subset else 0.0,
            "literal_actions_per_sentence": literal_subset / len(subset) if subset else 0.0,
        }
    summary = {
        "schema": 1,
        "system": args.label,
        "items": str(args.items),
        "items_sha256": sha256_file(args.items),
        "model": str(args.model),
        "model_sha256": sha256_file(args.model),
        "oracle_output": True,
        "artifacts": {"per_item_sha256": sha256_file(raw_path), "scored_items_sha256": sha256_file(scored_path)},
        "scores": summarize_scores(items),
        "effort": {
            "actions": action_total,
            "actions_per_sentence": action_total / len(items) if items else 0.0,
            "suggestions_read": read_total,
            "suggestions_read_per_sentence": read_total / len(items) if items else 0.0,
            "literal_actions": literal_total,
            "literal_actions_per_sentence": literal_total / len(items) if items else 0.0,
            "by_wording": effort_by_wording,
        },
    }
    write_json(args.output_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Word keyboard reference simulator")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train the keyboard's trigram predictor")
    train_parser.add_argument("--input", action="append", required=True, type=Path)
    train_parser.add_argument("--output", required=True, type=Path)

    eval_parser = subparsers.add_parser("evaluate", help="simulate effort on a JSONL panel")
    eval_parser.add_argument("--model", required=True, type=Path)
    eval_parser.add_argument("--items", required=True, type=Path)
    eval_parser.add_argument("--output-dir", required=True, type=Path)
    eval_parser.add_argument("--label", required=True)
    eval_parser.add_argument("--workers", type=int, default=4)
    eval_parser.add_argument("--suggestions", type=int, default=3)
    eval_parser.add_argument("--vocabulary-limit", type=int, default=5000)
    eval_parser.add_argument("--max-items", type=int)
    args = parser.parse_args()

    if args.command == "train":
        sentences = load_sentences(args.input)
        model = train_from_sentences(sentences, keyboard_scanner=scan_keyboard_units)
        save_model(model, args.output)
        print(f"sentences={model.sentences} vocabulary={len(model.vocabulary)}")
        print(f"model_sha256={sha256_file(args.output)}")
    else:
        summary = evaluate(args)
        effort = summary["effort"]
        print(f"items={summary['scores']['all']['items']}")
        print(f"actions_per_sentence={effort['actions_per_sentence']:.3f}")
        print(f"suggestions_read_per_sentence={effort['suggestions_read_per_sentence']:.3f}")
        print(f"literal_actions_per_sentence={effort['literal_actions_per_sentence']:.3f}")
        print(f"model_sha256={summary['model_sha256']}")


if __name__ == "__main__":
    main()
