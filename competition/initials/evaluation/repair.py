"""Spelled-word repair input for missed first-letter expansions."""

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from .text_units import scan_keyboard_units

_ALPHA_RUN_RE = re.compile(r"[^\W\d_ʼ]+")
_APOSTROPHES = {"'", "‘", "’", "ʼ"}

FALLBACK_RULE = (
    "when repair stops without the target in the examined top-k, the writer selects the best remaining "
    "option once, then completes each target unit that differs at the same position; the completion "
    "charge is the number of characters in that unit not already represented by its initial abbreviation "
    "or appended spelling, counting digits, apostrophes and unrepresented punctuation as characters"
)


@dataclass(frozen=True)
class WrongWord:
    index: int
    word: str


def alpha_runs(text: str) -> list[str]:
    return [match.group().lower() for match in _ALPHA_RUN_RE.finditer(text)]


def first_wrong_alpha_run(target: str, candidate: str, skip: set[int] | None = None) -> WrongWord | None:
    """Find the first unrevealed alphabetic run where the candidate differs from the target."""
    skipped = skip or set()
    target_runs = alpha_runs(target)
    candidate_runs = alpha_runs(candidate)
    for index, word in enumerate(target_runs):
        if index in skipped:
            continue
        if index >= len(candidate_runs) or candidate_runs[index] != word:
            return WrongWord(index, word)
    return None


def _alpha_token(token: str) -> bool:
    if not token or not unicodedata.category(token[0]).startswith("L"):
        return False
    return all(char not in _APOSTROPHES and unicodedata.category(char).startswith(("L", "M")) for char in token)


def letters_with_spelled_words(letters: str, spelled: dict[int, str]) -> str:
    """Render revealed word prefixes as single tokens in the training word-slot form."""
    output: list[str] = []
    word_index = 0
    for token in letters.split():
        if _alpha_token(token):
            if word_index in spelled:
                output.append(spelled[word_index].lower())
            else:
                output.append(token)
            word_index += 1
        else:
            output.append(token)
    return " ".join(output)


def alpha_slot_positions(letters: str) -> list[int]:
    """Return raw letter-string token positions that correspond to alphabetic target runs."""
    return [index for index, token in enumerate(letters.split()) if _alpha_token(token)]


def exact_alpha_slots(letters: str, alpha_indices: set[int] | frozenset[int] | None) -> set[int]:
    """Convert alphabetic-run lock positions to the raw token positions used by the automaton."""
    positions = alpha_slot_positions(letters)
    converted = set()
    for index in sorted(alpha_indices or ()):
        if index < 0 or index >= len(positions):
            raise ValueError(f"alphabetic slot index {index} is outside the letter sequence")
        converted.add(positions[index])
    return converted


def spelled_word_actions(word: str) -> int:
    return max(0, len(word) - 1)


def initial_key_presses(letters: str) -> int:
    """Count typed abbreviation characters; spaces are notation, not key presses."""
    return sum(len(token) for token in letters.split())


def target_characters(target: str) -> int:
    """Count the entered phrase's characters, including spaces and punctuation."""
    return len(target)


def _wordlike(unit: str) -> bool:
    return any(char.isalpha() or char.isdigit() for char in unit)


def _alpha_unit_map(units: list[str]) -> list[int]:
    mapping = []
    for unit_index, unit in enumerate(units):
        mapping.extend([unit_index] * len(alpha_runs(unit)))
    return mapping


def _initial_typed_counts(units: list[str]) -> list[int]:
    last_wordlike = max((index for index, unit in enumerate(units) if _wordlike(unit)), default=-1)
    counts = []
    for index, unit in enumerate(units):
        if any(char.isalpha() for char in unit):
            count = len(alpha_runs(unit))
        elif any(char.isdigit() for char in unit) or index < last_wordlike:
            count = len(unit)
        else:
            count = 0
        counts.append(count)
    return counts


def typed_character_counts(target: str, revealed: dict[int, str] | None = None) -> list[int]:
    """Count target characters represented by the initial abbreviation and appended spelling."""
    units = scan_keyboard_units(target)
    counts = _initial_typed_counts(units)
    mapping = _alpha_unit_map(units)
    for run_index, spelled in (revealed or {}).items():
        if 0 <= run_index < len(mapping):
            counts[mapping[run_index]] += max(len(spelled) - 1, 0)
    return counts


def manual_completion(target: str, candidate: str, revealed: dict[int, str] | None = None) -> dict[str, Any]:
    """Charge the fallback completion rule unit by unit."""
    target_units = scan_keyboard_units(target)
    candidate_units = scan_keyboard_units(candidate)
    typed = typed_character_counts(target, revealed)
    details = []
    presses = 0
    for index, unit in enumerate(target_units):
        correct = index < len(candidate_units) and candidate_units[index].casefold() == unit.casefold()
        remaining = 0 if correct else max(len(unit) - typed[index], 0)
        presses += remaining
        details.append({"unit": unit, "correct_in_best": correct, "remaining_presses": remaining})
    return {
        "presses": presses,
        "selection_presses": 1,
        "units": details,
        "incorrect_units": sum(1 for row in details if not row["correct_in_best"]),
    }


def dead_end_features(target: str) -> list[str]:
    features = []
    if any(char.isdigit() for char in target):
        features.append("digits")
    units = scan_keyboard_units(target)
    if any(any(char in _APOSTROPHES for char in unit) for unit in units if _wordlike(unit)):
        features.append("contractions")
    last_wordlike = max((index for index, unit in enumerate(units) if _wordlike(unit)), default=-1)
    if any(
        not _wordlike(unit) and any(unicodedata.category(char).startswith("P") for char in unit)
        for index, unit in enumerate(units)
        if index < last_wordlike
    ):
        features.append("punctuation")
    return features or ["other"]


def simulate_strategy1(
    target: str,
    letters: str,
    initial_ranked: list[str],
    query,
    matches,
    k: int,
    max_steps: int,
    exact_slots: bool = False,
) -> dict:
    """Simulate SpeakFaster Strategy 1 with letter-at-a-time keyword spelling.

    The letters sent to the model use word-slot tokens. The leftmost wrong word
    is kept active until it is fully spelled. A new word is then chosen from the
    newest best option. Fully spelled words are not selected again.
    """
    presses = initial_key_presses(letters)
    steps = []

    def hit(ranked: list[str]) -> bool:
        return any(matches(target, candidate) for candidate in ranked[:k])

    if hit(initial_ranked):
        actions = presses + 1
        return {
            "success": True,
            "success_step": 0,
            "stop_reason": "initial-hit",
            "key_presses": presses,
            "actions": actions,
            "target_characters": target_characters(target),
            "keystroke_saving": 1.0 - actions / target_characters(target),
            "steps": steps,
        }

    ranked = initial_ranked
    revealed: dict[int, str] = {}
    completed: set[int] = set()
    active_index: int | None = None
    active_word = ""
    active_length = 0
    stop_reason = "step-limit"

    for step in range(1, max_steps + 1):
        while active_index is None:
            best = ranked[0] if ranked else ""
            wrong = first_wrong_alpha_run(target, best, completed)
            if wrong is None:
                stop_reason = "no-repairable-difference"
                break
            if len(wrong.word) <= 1:
                completed.add(wrong.index)
                continue
            active_index = wrong.index
            active_word = wrong.word
            active_length = 1
        if active_index is None and stop_reason == "no-repairable-difference":
            break
        active_length += 1
        active_length = min(active_length, len(active_word))
        revealed[active_index] = active_word[:active_length]
        spelled_letters = letters_with_spelled_words(letters, revealed)
        presses += 1
        if exact_slots:
            locked = set(completed)
            if active_length >= len(active_word):
                locked.add(active_index)
            ranked = list(query(spelled_letters, locked) or [])
        else:
            ranked = list(query(spelled_letters) or [])
        found = hit(ranked)
        steps.append(
            {
                "step": step,
                "word_index": active_index,
                "spelled": revealed[active_index],
                "letters": spelled_letters,
                "hit": found,
                "best": ranked[0] if ranked else "",
            }
        )
        if found:
            actions = presses + 1
            return {
                "success": True,
                "success_step": step,
                "stop_reason": "hit",
                "key_presses": presses,
                "actions": actions,
                "target_characters": target_characters(target),
                "keystroke_saving": 1.0 - actions / target_characters(target),
                "steps": steps,
            }
        if active_length >= len(active_word):
            completed.add(active_index)
            active_index = None

    best = ranked[0] if ranked else ""
    completion = manual_completion(target, best, revealed)
    completion_presses = int(completion["presses"])
    actions = presses + completion_presses + 1
    result = {
        "success": False,
        "success_step": None,
        "stop_reason": stop_reason,
        "key_presses": presses + completion_presses,
        "repair_key_presses": presses,
        "fallback_completion_presses": completion_presses,
        "selection_presses": 1,
        "actions": actions,
        "target_characters": target_characters(target),
        "keystroke_saving": 1.0 - actions / target_characters(target),
        "fallback": completion,
        "fallback_rule": FALLBACK_RULE,
        "best": best,
        "steps": steps,
    }
    if stop_reason == "no-repairable-difference":
        result["dead_end_features"] = dead_end_features(target)
    return result
