"""Word-initial letters for one sentence."""

import unicodedata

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
            while index < len(text) and (_is_letter(text[index]) or _is_mark(text[index])):
                index += 1
            continue
        tokens.append(char)
        index += 1
    return " ".join(tokens)
