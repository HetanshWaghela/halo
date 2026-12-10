"""Sentence normalization and token utilities shared by scoring and reference systems."""

import re
import unicodedata

_APOSTROPHES = {"'", "‘", "’", "ʼ"}
_OPENING = {"(", "[", "{", "«", "“"}
_CLOSING = {")", "]", "}", "»", "”"}
_NUMBER = re.compile(r"\d+")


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


def scan_units(sentence: str, keep_final_punctuation: bool = True) -> list[str]:
    """Scan letters, digits and punctuation in the same boundaries used by the letter rule.

    Apostrophes are kept at the front of a following letter run so generated contractions can be
    rendered correctly; they do not contribute a letter themselves.
    """
    text = sentence if keep_final_punctuation else _drop_final_punctuation(sentence)
    units: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
            continue
        if char in _APOSTROPHES:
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
            prefix = text[index - 1] if index > 0 and text[index - 1] in _APOSTROPHES else ""
            units.append(prefix + text[index:end])
            index = end
            continue
        units.append(char)
        index += 1
    return units


def scan_keyboard_units(sentence: str) -> list[str]:
    """Scan orthographic words without splitting contractions."""
    units: list[str] = []
    index = 0
    while index < len(sentence):
        char = sentence[index]
        if char.isspace():
            index += 1
            continue
        if _is_digit(char):
            end = index + 1
            while end < len(sentence) and _is_digit(sentence[end]):
                end += 1
            units.append(sentence[index:end])
            index = end
            continue
        if _is_letter(char):
            end = index + 1
            while end < len(sentence) and (
                _is_letter(sentence[end])
                or _is_mark(sentence[end])
                or (sentence[end] in _APOSTROPHES and end + 1 < len(sentence) and _is_letter(sentence[end + 1]))
            ):
                end += 1
            units.append(sentence[index:end])
            index = end
            continue
        if char in _APOSTROPHES:
            index += 1
            continue
        units.append(char)
        index += 1
    return units


def unit_symbol(unit: str) -> str:
    """Return the letter-rule symbol for one scanned unit."""
    if unit and _is_digit(unit[0]):
        return unit
    for char in unit:
        if _is_letter(char):
            return char.lower()
    return unit[:1]


def symbols_for_units(units: list[str], drop_final_punctuation: bool = True) -> list[str]:
    if drop_final_punctuation:
        while units and all(unicodedata.category(char).startswith("P") for char in units[-1]):
            units = units[:-1]
    return [unit_symbol(unit) for unit in units]


def render_units(units: list[str]) -> str:
    text = ""
    for unit in units:
        if not unit:
            continue
        if not text:
            text = unit
        elif (
            unit.startswith(tuple(_APOSTROPHES))
            or unit in _CLOSING
            or unit in {".", ",", ":", ";", "!", "?", "%"}
            or text[-1] in "".join(_OPENING)
        ):
            text += unit
        else:
            text += " " + unit
    return text


def _punctuation(char: str) -> bool:
    return unicodedata.category(char).startswith("P")


def normalize_words(text: str) -> str:
    """Lower case, replace punctuation with spaces and collapse whitespace."""
    chars = [" " if _punctuation(char) else char.lower() for char in text]
    return " ".join("".join(chars).split())


def normalize_punctuation(text: str) -> str:
    """Canonical punctuation-preserving form; final punctuation is ignored."""
    tokens: list[str] = []
    current: list[str] = []
    for char in text.lower():
        if char.isspace():
            if current:
                tokens.append("".join(current))
                current = []
        elif _punctuation(char):
            if current:
                tokens.append("".join(current))
                current = []
            tokens.append(char)
        else:
            current.append(char)
    if current:
        tokens.append("".join(current))
    while tokens and len(tokens[-1]) == 1 and _punctuation(tokens[-1]):
        tokens.pop()
    return " ".join(tokens)


def letter_distance(typed: str, sentence: str, letters_for) -> int:
    """Levenshtein distance between typed symbols and a candidate's symbols."""
    left = typed.split()
    right = letters_for(sentence).split()
    if left == right:
        return 0
    previous = list(range(len(right) + 1))
    for row, left_symbol in enumerate(left, 1):
        current = [row]
        for column, right_symbol in enumerate(right, 1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (left_symbol != right_symbol),
                )
            )
        previous = current
    return previous[-1]


def word_count(text: str) -> int:
    words = normalize_words(text)
    return len(words.split()) if words else 0
