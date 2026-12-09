"""Abbreviation-aware sentence splitting for dialogue turns."""

import re

_ABBREVIATIONS = {
    "a.m.",
    "p.m.",
    "dr.",
    "mr.",
    "mrs.",
    "ms.",
    "st.",
    "vs.",
    "etc.",
    "e.g.",
    "i.e.",
    "no.",
    "fig.",
    "inc.",
    "ltd.",
    "jr.",
    "sr.",
}
_INITIALISM_RE = re.compile(r"(?:[A-Za-z]\.){2,}$")
_WORD_BEFORE_RE = re.compile(r"[^\s.!?]+(?:\.[^\s.!?]+)*\.?$")


def _token_before(text: str, end: int) -> str:
    prefix = text[:end]
    match = _WORD_BEFORE_RE.search(prefix)
    return match.group().casefold() if match else ""


def _is_abbreviation(text: str, end: int) -> bool:
    token = _token_before(text, end)
    return token in _ABBREVIATIONS or bool(_INITIALISM_RE.search(token))


def split_sentences(text: str) -> list[str]:
    """Split a turn into sentences without treating common abbreviations as boundaries."""
    text = " ".join(str(text).split())
    if not text:
        return []
    parts: list[str] = []
    start = 0
    index = 0
    while index < len(text):
        if text[index] not in ".!?":
            index += 1
            continue
        end = index + 1
        while end < len(text) and text[end] in ".!?":
            end += 1
        closing = end
        while closing < len(text) and text[closing] in "\"'”’)]}":
            closing += 1
        followed_by_space = closing < len(text) and text[closing].isspace()
        if not followed_by_space and closing < len(text):
            index = end
            continue
        next_text = text[closing:].lstrip()
        boundary = not next_text or not next_text[0].islower()
        if text[index] == "." and end == index + 1:
            before_digit = index > 0 and text[index - 1].isdigit()
            after_digit = end < len(text) and text[end].isdigit()
            abbreviation = _is_abbreviation(text, end)
        else:
            before_digit = after_digit = abbreviation = False
        if boundary and not (before_digit and after_digit) and not abbreviation:
            piece = text[start:closing].strip()
            if piece:
                parts.append(piece)
            start = closing
            while start < len(text) and text[start].isspace():
                start += 1
            index = start
        else:
            index = end
    rest = text[start:].strip()
    if rest:
        parts.append(rest)
    return parts or [text]


def first_sentence(text: str) -> str:
    return split_sentences(text)[0]
