"""Summarize Strategy 1 repair simulations and a unigram word-keyboard baseline."""

# ruff: noqa: T201
import argparse
import random
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from competition.initials.evaluation.corrections import summarize_correction_items
    from competition.initials.evaluation.jsonl import read_jsonl, sha256_file, write_json, write_jsonl
    from competition.initials.evaluation.repair import FALLBACK_RULE
    from competition.initials.evaluation.text_units import scan_keyboard_units
except ModuleNotFoundError:
    from evaluation.corrections import summarize_correction_items
    from evaluation.jsonl import read_jsonl, sha256_file, write_json, write_jsonl
    from evaluation.repair import FALLBACK_RULE
    from evaluation.text_units import scan_keyboard_units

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


def _row_texts(row: dict[str, Any]) -> list[str]:
    messages = row.get("messages") or []
    texts = []
    if len(messages) > 1:
        texts.append(str(messages[-1].get("content", "")))
    prompt = str(messages[0].get("content", "")) if messages else ""
    lines = prompt.splitlines()
    if lines and lines[0] == "Conversation so far:":
        for line in lines[1:]:
            if not line:
                break
            if len(line) > 3 and line[0] in {"A", "B"} and line[1:3] == ": ":
                texts.append(line[3:])
    return texts


def unigram_counts(train_path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in read_jsonl(train_path):
        for text in _row_texts(row):
            counts.update(unit.lower() for unit in scan_keyboard_units(text) if _wordlike(unit))
    return counts


def unigram_vocabulary(counts: Counter[str]) -> list[str]:
    return sorted(counts, key=lambda word: (-counts[word], word))


def completions(vocabulary: list[str], prefix: str, limit: int = 3) -> list[str]:
    return [word for word in vocabulary if word.startswith(prefix)][:limit]


def simulate_unigram_keyboard(sentence: str, vocabulary: list[str], suggestion_limit: int = 3) -> dict[str, Any]:
    """Simulate typing with only prefix completions; accepting a word costs one tap."""
    units = [unit.lower() for unit in scan_keyboard_units(sentence)]
    actions = 0
    selected_words = 0
    manual_words = 0
    previous_unit: str | None = None
    previous_selected = False
    detail = []
    for unit in units:
        if not _wordlike(unit):
            actions += 1
            detail.append({"unit": unit, "typed": 1, "selected": False})
            previous_unit = unit
            previous_selected = False
            continue
        if _separator_needed(previous_unit, unit) and not previous_selected:
            actions += 1
        typed = 0
        selected = False
        for position in range(1, len(unit) + 1):
            actions += 1
            typed += 1
            if unit in completions(vocabulary, unit[:position], suggestion_limit):
                actions += 1
                selected = True
                break
        selected_words += selected
        manual_words += not selected
        detail.append({"unit": unit, "typed": typed, "selected": selected})
        previous_unit = unit
        previous_selected = selected
    return {
        "actions": actions,
        "selected_words": selected_words,
        "manual_words": manual_words,
        "target_characters": len(sentence),
        "keystroke_saving": 1.0 - actions / len(sentence) if sentence else 0.0,
        "detail": detail,
    }


def bootstrap_mean(values: list[float], seed: int = 42, repetitions: int = 10000) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "items": 0}
    rng = random.Random(seed)
    means = []
    count = len(values)
    for _ in range(repetitions):
        means.append(sum(values[rng.randrange(count)] for _ in range(count)) / count)
    means.sort()
    return {
        "mean": sum(values) / count,
        "ci95_low": means[int(0.025 * repetitions)],
        "ci95_high": means[min(repetitions - 1, int(0.975 * repetitions))],
        "items": count,
    }


def summarize_strategy_run(items: list[dict[str, Any]], key: str) -> dict[str, Any]:
    runs = [((item.get("repair_sim") or {}).get("runs") or {}).get(key, {}) for item in items]
    successful = [run for run in runs if run.get("success")]
    success_savings = [float(run["keystroke_saving"]) for run in successful]
    all_savings = [float(run["keystroke_saving"]) for run in runs if "keystroke_saving" in run]
    dead_ended = [run for run in runs if run.get("stop_reason") == "no-repairable-difference"]
    feature_counts = {"digits": 0, "contractions": 0, "punctuation": 0, "other": 0}
    for run in dead_ended:
        for feature in run.get("dead_end_features") or ["other"]:
            if feature in feature_counts:
                feature_counts[feature] += 1
    return {
        "items": len(runs),
        "successful": len(successful),
        "success_rate": len(successful) / len(runs) if runs else 0.0,
        "success_after_steps": {
            "0": sum(1 for run in successful if run.get("success_step") == 0) / len(runs) if runs else 0.0,
            "1_or_fewer": sum(1 for run in successful if int(run.get("success_step") or 0) <= 1) / len(runs)
            if runs
            else 0.0,
            "2_or_fewer": sum(1 for run in successful if int(run.get("success_step") or 0) <= 2) / len(runs)
            if runs
            else 0.0,
            "more_than_2": sum(1 for run in successful if int(run.get("success_step") or 0) > 2) / len(runs)
            if runs
            else 0.0,
        },
        "mean_keystroke_saving_all_with_manual_fallback": bootstrap_mean(all_savings),
        "mean_keystroke_saving_conditional_on_success": bootstrap_mean(success_savings),
        "no_repairable_difference": {
            "rows": len(dead_ended),
            "feature_counts_overlapping": feature_counts,
        },
        "key_presses": sum(int(run.get("key_presses", 0)) for run in runs),
        "fallback_completion_presses": sum(int(run.get("fallback_completion_presses", 0)) for run in runs),
        "actions": sum(int(run.get("actions", 0)) for run in runs),
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    items = read_jsonl(args.repair_per_item)
    rows = read_jsonl(args.items)
    by_id = {str(row.get("id", "")): row for row in rows}
    items = [item for item in items if str(item.get("id", "")) in by_id]
    counts = unigram_counts(args.train)
    vocabulary = unigram_vocabulary(counts)
    keyboard_items = []
    for item in items:
        row = by_id[str(item["id"])]
        target = str((row.get("messages") or [{}])[-1].get("content", ""))
        effort = simulate_unigram_keyboard(target, vocabulary, args.suggestions)
        keyboard_items.append({"id": item["id"], "target_sha256": item.get("target_sha256"), "effort": effort})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    keyboard_path = args.output_dir / "word-keyboard-per-item.jsonl"
    write_jsonl(keyboard_path, keyboard_items)
    keyboard_savings = [float(item["effort"]["keystroke_saving"]) for item in keyboard_items]
    summary = {
        "schema": 1,
        "inputs": {
            "repair_per_item": {"path": str(args.repair_per_item), "sha256": sha256_file(args.repair_per_item)},
            "items": {"path": str(args.items), "sha256": sha256_file(args.items)},
            "train": {"path": str(args.train), "sha256": sha256_file(args.train)},
        },
        "counting": {
            "target_characters": "Unicode code points in the target sentence, including spaces and punctuation",
            "strategy1": "typed abbreviation characters plus one key press per appended letter; one selection action on a hit",
            "strategy1_fallback": FALLBACK_RULE,
            "monotone_correction": "one action for choosing a working frame, one per typed correction character, one for final selection; a literal one-word edit is one action plus replacement characters after the initial",
            "word_keyboard": "typed letters plus one tap for an accepted completion; a tap inserts the word and following space",
        },
        "strategy1": {key: summarize_strategy_run(items, key) for key in ("top3", "top5")},
        "monotone_correction": summarize_correction_items(items),
        "unigram_word_keyboard": {
            "items": len(keyboard_items),
            "suggestions": args.suggestions,
            "vocabulary_size": len(vocabulary),
            "mean_keystroke_saving": bootstrap_mean(keyboard_savings),
            "actions": sum(int(item["effort"]["actions"]) for item in keyboard_items),
            "target_characters": sum(int(item["effort"]["target_characters"]) for item in keyboard_items),
        },
        "artifacts": {"word_keyboard_per_item_sha256": sha256_file(keyboard_path)},
    }
    write_json(args.output_dir / "keystroke-summary.json", summary)
    print(f"items={len(items)} vocabulary={len(vocabulary)}")
    for key in ("top3", "top5"):
        data = summary["strategy1"][key]
        mean = data["mean_keystroke_saving_conditional_on_success"]
        all_mean = data["mean_keystroke_saving_all_with_manual_fallback"]
        print(
            f"{key} success={data['successful']}/{data['items']} "
            f"ksr_success={mean['mean']:.4f} ci95=[{mean['ci95_low']:.4f},{mean['ci95_high']:.4f}] "
            f"ksr_all_fallback={all_mean['mean']:.4f}"
        )
    correction = summary["monotone_correction"]
    if correction["items"]:
        print(
            f"monotone correction success={correction['successful']}/{correction['items']} "
            f"regression_share={correction['regression_action_share']:.4f}"
        )
    keyboard = summary["unigram_word_keyboard"]["mean_keystroke_saving"]
    print(f"unigram_keyboard ksr={keyboard['mean']:.4f} ci95=[{keyboard['ci95_low']:.4f},{keyboard['ci95_high']:.4f}]")
    print(f"wrote {args.output_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair-per-item", type=Path, required=True)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suggestions", type=int, default=3)
    args = parser.parse_args()
    if args.suggestions < 1:
        parser.error("--suggestions must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
