"""Letter-matched decoding helpers."""

import unicodedata
from typing import Any

from ._compat import letters_for, slots_match, slots_prefix_match

DECODE_MODES = ("free", "filter", "regex", "beam")
MAX_WORD_CHARS = 32
MIN_SAMPLE_TOKENS = 40
TOKEN_LENGTH_MARGIN = 16

_SEPARATOR_CHARS = "\\s'‘’ʼ"
# XGrammar 0.2.8 has no Unicode property escapes, so the word body is a conservative list of
# letter and mark ranges. Every range in this class is verified in the tests.
_LETTER_CONTINUATION = (
    "A-Za-z"
    "\\u00c0-\\u00d6\\u00d8-\\u00f6\\u00f8-\\u024f"
    "\\u0300-\\u036f"
    "\\u1e00-\\u1eff\\u2c60-\\u2c7f"
    "\\u4e00-\\u9fff\\uac00-\\ud7a3"
)
# Punctuation dropped at the end by the letter rule. These ranges cover ASCII, Latin-1,
# common general punctuation, CJK punctuation and fullwidth forms; symbols are not included.
_FINAL_PUNCTUATION = (
    "\\u0021-\\u0023\\u0025-\\u002a\\u002c-\\u002f\\u003a-\\u003b\\u003f-\\u0040"
    "\\u005b-\\u005d\\u005f\\u007b\\u007d"
    "\\u00a1\\u00a7\\u00ab\\u00b6-\\u00b7\\u00bb\\u00bf"
    "\\u2010-\\u2027\\u2030-\\u2043\\u2045-\\u2051"
    "\\u3001-\\u3003\\u3008-\\u3011\\u3014-\\u301f"
    "\\ufe10-\\ufe19\\ufe30-\\ufe52\\ufe54-\\ufe61\\ufe63\\ufe68\\ufe6a-\\ufe6b"
    "\\uff01-\\uff03\\uff05-\\uff0a\\uff0c-\\uff0f\\uff1a-\\uff1b\\uff1f-\\uff20"
    "\\uff3b-\\uff3d\\uff3f\\uff5b\\uff5d\\uff5f-\\uff65"
)
_REGEX_SPECIAL = set("^$.*+?()[]{}|/\\")
_CLASS_SPECIAL = set("\\]-^")


def max_tokens_for_letters(letters: str, minimum: int = MIN_SAMPLE_TOKENS, margin: int = TOKEN_LENGTH_MARGIN) -> int:
    """Return the generation budget for a letter string.

    Long digit strings are one letter-rule symbol but often several tokenizer tokens, so their
    extra characters are counted separately. The margin covers subword splits in long words.
    """
    symbols = letters.split()
    digit_extra = sum(
        max(0, len(symbol) - 1) for symbol in symbols if symbol and all(_is_digit(char) for char in symbol)
    )
    return max(minimum, len(symbols) + digit_extra + margin)


def parse_decode_mode(value: str) -> str:
    if value not in DECODE_MODES:
        raise ValueError(f"decode must be one of {DECODE_MODES}, got {value!r}")
    return value


def uses_word_slots(letters: str) -> bool:
    return any(len(symbol) > 1 for symbol in letters.split())


def letters_match(text: str, letters: str) -> bool:
    if uses_word_slots(letters):
        return slots_match(text, letters)
    return letters_for(text) == letters


def letters_prefix_match(text: str, letters: str) -> bool:
    """Return whether a possibly truncated surface can be completed to match ``letters``."""
    return slots_prefix_match(text, letters)


def matching_draws(draws: list[str], letters: str) -> list[str]:
    return [draw for draw in draws if letters_match(draw, letters)]


def visible_ranked_candidates(ranked: list[dict[str, Any]], letters: str, decode: str) -> list[dict[str, Any]]:
    """Suppress letter-invalid candidates at the display boundary of constrained decoding."""
    if decode not in {"filter", "regex"}:
        return list(ranked)
    return [row for row in ranked if letters_match(str(row.get("text", "")), letters)]


def draws_for_ranking(draws: list[str], letters: str, decode: str) -> tuple[list[str], bool]:
    """Return the draws to rank and whether filter mode had no matching draw."""
    parse_decode_mode(decode)
    if decode != "filter":
        return list(draws), False
    matched = matching_draws(draws, letters)
    if matched:
        return matched, False
    return list(draws), True


def decode_counts(items: list[dict[str, Any]], decode: str) -> dict[str, Any]:
    return {
        "mode": decode,
        "draws": sum(len(item.get("draws", [])) for item in items),
        "letter_mismatches": sum(int(item.get("decode", {}).get("letter_mismatches", 0)) for item in items),
        "filter_fallbacks": sum(1 for item in items if item.get("decode", {}).get("filter_fallback", False)),
        "display_suppressed_candidates": sum(
            int(item.get("decode", {}).get("display_suppressed_candidates", 0)) for item in items
        ),
    }


def _escape_literal(text: str) -> str:
    return "".join("\\" + char if char in _REGEX_SPECIAL else char for char in text)


def _escape_class_char(char: str) -> str:
    return "\\" + char if char in _CLASS_SPECIAL else char


def _is_digit(char: str) -> bool:
    return unicodedata.category(char) == "Nd"


def _is_letter(char: str) -> bool:
    return unicodedata.category(char).startswith("L")


def _token_kind(symbol: str) -> str:
    if symbol and all(_is_digit(char) for char in symbol):
        return "digit"
    if len(symbol) == 1 and _is_letter(symbol):
        return "letter"
    if (
        len(symbol) > 1
        and _is_letter(symbol[0])
        and all(_is_letter(char) or unicodedata.category(char).startswith("M") for char in symbol)
    ):
        return "letter"
    return "other"


def _initial_class(symbol: str) -> str:
    chars = {symbol}
    upper = symbol.upper()
    if len(upper) == 1 and upper.lower() == symbol:
        chars.add(upper)
    return "[" + "".join(_escape_class_char(char) for char in sorted(chars)) + "]"


def _separator(quantifier: str) -> str:
    return f"[{_SEPARATOR_CHARS}]{quantifier}"


def letters_regex(letters: str) -> str:
    """Build a bounded expression whose matches scan to exactly ``letters``."""
    symbols = letters.split()
    if not symbols:
        raise ValueError("letters must contain at least one symbol")
    parts = [_separator("*")]
    previous_kind = None
    for symbol in symbols:
        kind = _token_kind(symbol)
        if previous_kind is not None:
            required = (previous_kind in {"letter", "digit"} and kind == previous_kind) or (
                previous_kind == "letter" and len(symbol) == 1 and unicodedata.category(symbol).startswith("M")
            )
            parts.append(_separator("+" if required else "*"))
        if kind == "letter":
            prefix = "".join(_initial_class(char) for char in symbol)
            remaining = max(0, MAX_WORD_CHARS - len(symbol))
            parts.append(prefix + f"[{_LETTER_CONTINUATION}]{{0,{remaining}}}")
        elif kind == "digit" or (len(symbol) == 1 and not symbol.isspace() and symbol not in "'‘’ʼ"):
            parts.append(_escape_literal(symbol))
        else:
            raise ValueError(f"letters symbol {symbol!r} is not a word slot, digit run or non-skipped character")
        previous_kind = kind
    parts.append(_separator("*") + f"[{_FINAL_PUNCTUATION}]*")
    return "".join(parts)
