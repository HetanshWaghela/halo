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
