"""Word-initial letters for one sentence."""

import unicodedata
from collections.abc import Sequence

_APOSTROPHES = {"'", "\u2018", "\u2019", "\u02bc"}


def _is_digit(char: str) -> bool:
    return unicodedata.category(char) == "Nd"


def _is_letter(char: str) -> bool:
    return unicodedata.category(char).startswith("L")


def _is_mark(char: str) -> bool:
    return unicodedata.category(char).startswith("M")


def _drop_final_punctuation(sentence: str) -> str:
    end = len(sentence.rstrip())
    while end and unicodedata.category(sentence[end - 1]).startswith("P"):
        end -= 1
    return sentence[:end]


def letters_for(sentence: str) -> str:
    """Return the spaced initials used for a target sentence."""
    text = _drop_final_punctuation(sentence)
    tokens: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace() or char in _APOSTROPHES:
            index += 1
            continue
        if _is_digit(char):
            end = index + 1
            while end < len(text) and _is_digit(text[end]):
                end += 1
            tokens.append(text[index:end])
            index = end
            continue
        if _is_letter(char):
            tokens.append(char.lower())
            index += 1
            while (
                index < len(text)
                and text[index] not in _APOSTROPHES
                and (_is_letter(text[index]) or _is_mark(text[index]))
            ):
                index += 1
            continue
        tokens.append(char)
        index += 1
    return " ".join(tokens)


def slot_units(sentence: str) -> list[str]:
    """Return the surface units aligned one-to-one with the letter tokens."""
    text = _drop_final_punctuation(sentence)
    units: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace() or char in _APOSTROPHES:
            index += 1
            continue
        if _is_digit(char):
            end = index + 1
            while end < len(text) and _is_digit(text[end]):
                end += 1
            units.append(text[index:end])
            index = end
            continue
        if _is_letter(char):
            end = index + 1
            while end < len(text) and text[end] not in _APOSTROPHES and (_is_letter(text[end]) or _is_mark(text[end])):
                end += 1
            units.append(text[index:end])
            index = end
            continue
        units.append(char)
        index += 1
    return units


def slots_match(sentence: str, slots: str | Sequence[str]) -> bool:
    """Return whether each typed slot is a prefix of its aligned target unit."""
    parts = slots.split() if isinstance(slots, str) else [str(part) for part in slots]
    units = slot_units(sentence)
    if len(parts) != len(units):
        return False
    for unit, slot in zip(units, parts, strict=True):
        if not slot:
            return False
        first = unit[0]
        if _is_letter(first) or _is_digit(first):
            if not unit.casefold().startswith(slot.casefold()):
                return False
        elif unit != slot:
            return False
    return True
