"""Spelled-word repair input for missed first-letter expansions."""

import re
from dataclasses import dataclass

_ALPHA_RUN_RE = re.compile(r"[^\W\d_]+")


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


def letters_with_spelled_words(letters: str, spelled: dict[int, str]) -> str:
    """Render revealed words in the same form as the training data's spelled-word noise."""
    output: list[str] = []
    word_index = 0
    for token in letters.split():
        if len(token) == 1 and token.isalpha():
            if word_index in spelled:
                output.extend(spelled[word_index].lower())
            else:
                output.append(token)
            word_index += 1
        else:
            output.append(token)
    return " ".join(output)


def spelled_word_actions(word: str) -> int:
    return max(0, len(word) - 1)


def initial_key_presses(letters: str) -> int:
    """Count typed abbreviation characters; spaces are notation, not key presses."""
    return sum(len(token) for token in letters.split())


def target_characters(target: str) -> int:
    """Count the entered phrase's characters, including spaces and punctuation."""
    return len(target)


def simulate_strategy1(
    target: str,
    letters: str,
    initial_ranked: list[str],
    query,
    matches,
    k: int,
    max_steps: int,
) -> dict:
    """Simulate SpeakFaster Strategy 1 with letter-at-a-time keyword spelling.

    The leftmost wrong word is kept active until it is fully spelled. A new word
    is then chosen from the newest best option. Fully spelled words are not
    selected again.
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

    actions = presses
    return {
        "success": False,
        "success_step": None,
        "stop_reason": stop_reason,
        "key_presses": presses,
        "actions": actions,
        "target_characters": target_characters(target),
        "keystroke_saving": 1.0 - actions / target_characters(target),
        "steps": steps,
    }
