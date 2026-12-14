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


def _scan_units(text: str) -> list[str]:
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


def slot_units(sentence: str) -> list[str]:
    """Return the surface units aligned one-to-one with the letter tokens."""
    return _scan_units(_drop_final_punctuation(sentence))


def _slot_unit_prefix_match(unit: str, slot: str, open_unit: bool) -> bool:
    first = unit[0]
    if _is_digit(first):
        if len(unit) >= len(slot):
            return unit == slot
        return open_unit and slot.startswith(unit)
    if _is_letter(first):
        folded_unit = unit.casefold()
        folded_slot = slot.casefold()
        return folded_unit.startswith(folded_slot) or (open_unit and folded_slot.startswith(folded_unit))
    return unit == slot


def slots_prefix_match(text: str, slots: str | Sequence[str]) -> bool:
    """Return whether a possibly truncated surface can be completed to match the typed slots."""
    parts = slots.split() if isinstance(slots, str) else [str(part) for part in slots]
    if not parts or any(not part for part in parts):
        return False
    units = _scan_units(text)
    if len(units) > len(parts):
        extra = units[len(parts) :]
        if any(len(unit) != 1 or not unicodedata.category(unit).startswith("P") for unit in extra):
            return False
        units = units[: len(parts)]
    if not units:
        return True
    final = text[-1] if text else ""
    open_unit = _is_letter(final) or _is_mark(final) or _is_digit(final)
    last = len(units) - 1
    for index, (unit, slot) in enumerate(zip(units, parts, strict=False)):
        if not _slot_unit_prefix_match(unit, slot, open_unit and index == last):
            return False
    return True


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
        if _is_digit(first):
            if unit != slot:
                return False
        elif _is_letter(first):
            if not unit.casefold().startswith(slot.casefold()):
                return False
        elif unit != slot:
            return False
    return True
