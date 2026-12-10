"""GBNF port of the letter constraint for llama.cpp grammar sampling."""

import unicodedata
from dataclasses import dataclass

try:
    from ..data.noise import NEIGHBOURS as QWERTY_NEIGHBOURS
except (ImportError, ValueError):
    from data.noise import NEIGHBOURS as QWERTY_NEIGHBOURS

# The same conservative Unicode continuation ranges as the server-side regex decoder.
LETTER_CLASS = "A-Za-z\\u00c0-\\u00d6\\u00d8-\\u00f6\\u00f8-\\u024f\\u0300-\\u036f\\u1e00-\\u1eff\\u2c60-\\u2c7f\\u4e00-\\u9fff\\uac00-\\ud7a3"
LETTER_INITIAL_CLASS = (
    "A-Za-z\\u00c0-\\u00d6\\u00d8-\\u00f6\\u00f8-\\u024f\\u1e00-\\u1eff\\u2c60-\\u2c7f\\u4e00-\\u9fff\\uac00-\\ud7a3"
)
FINAL_PUNCT_CLASS = (
    "\\u0021-\\u0023\\u0025-\\u002a\\u002c-\\u002f\\u003a-\\u003b\\u003f-\\u0040"
    "\\u005b-\\u005d\\u005f\\u007b\\u007d"
    "\\u00a1\\u00a7\\u00ab\\u00b6-\\u00b7\\u00bb\\u00bf"
    "\\u2010-\\u2027\\u2030-\\u2043\\u2045-\\u2051"
    "\\u3001-\\u3003\\u3008-\\u3011\\u3014-\\u301f"
    "\\ufe10-\\ufe19\\ufe30-\\ufe52\\ufe54-\\ufe61\\ufe63\\ufe68\\ufe6a-\\ufe6b"
    "\\uff01-\\uff03\\uff05-\\uff0a\\uff0c-\\uff0f\\uff1a-\\uff1b\\uff1f-\\uff20"
    "\\uff3b-\\uff3d\\uff3f\\uff5b\\uff5d\\uff5f-\\uff65"
)
MAX_WORD_CHARS = 32


@dataclass(frozen=True)
class _Symbol:
    kind: str
    value: str = ""


def _is_digit(char: str) -> bool:
    return unicodedata.category(char) == "Nd"


def _is_letter(char: str) -> bool:
    return unicodedata.category(char).startswith("L")


def _is_mark(char: str) -> bool:
    return unicodedata.category(char).startswith("M")


def _symbol(symbol: str) -> _Symbol:
    if symbol and all(_is_digit(char) for char in symbol):
        return _Symbol("digit", symbol)
    if symbol and _is_letter(symbol[0]) and all(_is_letter(char) or _is_mark(char) for char in symbol):
        return _Symbol("alpha", symbol)
    if len(symbol) == 1 and not symbol.isspace() and not _is_letter(symbol) and not _is_digit(symbol):
        return _Symbol("other", symbol)
    raise ValueError(f"letters symbol {symbol!r} is not a word slot, digit run or non-skipped character")


def _literal(text: str) -> str:
    return (
        '"'
        + "".join({"\\": "\\\\", '"': '\\"', "\n": "\\n", "\r": "\\r", "\t": "\\t"}.get(char, char) for char in text)
        + '"'
    )


def _class_chars(chars: str) -> str:
    output = []
    for char in chars:
        if char in "\\]-^":
            output.append("\\" + char)
        else:
            output.append(char)
    return "[" + "".join(output) + "]"


def _letter_class(symbol: str) -> str:
    chars = {symbol}
    for changed in (symbol.lower(), symbol.upper()):
        if len(changed) == 1 and _is_letter(changed):
            chars.add(changed)
    return _class_chars("".join(sorted(chars)))


def _neighbour_letters(symbol: str) -> set[str]:
    folded = symbol.casefold()
    output = set(QWERTY_NEIGHBOURS.get(folded, ""))
    output.update(key for key, neighbours in QWERTY_NEIGHBOURS.items() if folded in neighbours)
    return output


def _unit(symbol: _Symbol) -> str:
    if symbol.kind == "any-alpha":
        return f"[{LETTER_INITIAL_CLASS}][{LETTER_CLASS}]{{0,{MAX_WORD_CHARS - 1}}}"
    if symbol.kind == "alpha":
        prefix = "".join(_letter_class(char) for char in symbol.value)
        return prefix + f"[{LETTER_CLASS}]{{0,{MAX_WORD_CHARS - len(symbol.value)}}}"
    return _literal(symbol.value)


def _sentence(symbols: list[_Symbol]) -> str:
    parts = ["sep*"]
    previous_kind = None
    for symbol in symbols:
        if previous_kind is not None:
            alpha_pair = {previous_kind, symbol.kind} <= {"alpha", "any-alpha"}
            digit_pair = previous_kind == symbol.kind == "digit"
            parts.append("sep+" if alpha_pair or digit_pair else "sep*")
        parts.append(_unit(symbol))
        previous_kind = symbol.kind
    parts.append("sep* final-punct*")
    return " ".join(parts)


def _variants(symbols: list[str]) -> list[list[_Symbol]]:
    parsed = [_symbol(symbol) for symbol in symbols]
    variants: list[list[_Symbol]] = []
    for index, symbol in enumerate(parsed):
        if symbol.kind != "alpha" or len(symbol.value) != 1:
            continue
        for neighbour in sorted(_neighbour_letters(symbol.value)):
            changed = list(parsed)
            changed[index] = _Symbol("alpha", neighbour)
            variants.append(changed)
        if index + 1 < len(parsed):
            following = parsed[index + 1]
            if following.kind == "alpha" and following.value == symbol.value:
                variants.append(parsed[:index] + parsed[index + 1 :])
    for index in range(len(parsed) + 1):
        variants.append(parsed[:index] + [_Symbol("any-alpha")] + parsed[index:])
    return variants


def letters_gbnf(letters: str, forgiving: bool = False) -> str:
    """Return a GBNF grammar for strict or one-slip letter-constrained sampling.

    The grammar is the tokenization-independent analogue of ``letters_regex``: it
    constrains surface characters, while llama.cpp maps it onto model tokens. The
    forgiving form is a union of the exact sentence and every one-edit form.
    """
    symbols = letters.split()
    if not symbols:
        raise ValueError("letters must contain at least one symbol")
    sentences = [_sentence([_symbol(symbol) for symbol in symbols])]
    if forgiving:
        sentences.extend(_sentence(variant) for variant in _variants(symbols))
    rules = ["root ::= " + " | ".join(f"sentence{index}" for index in range(len(sentences)))]
    rules.extend(f"sentence{index} ::= {sentence}" for index, sentence in enumerate(sentences))
    rules.append("sep ::= [ \\t\\n\\r'‘’ʼ]")
    rules.append(f"final-punct ::= [{FINAL_PUNCT_CLASS}]")
    return "\n".join(rules) + "\n"
