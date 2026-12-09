"""Deterministic typing noise for spaced letter input."""

import hashlib
import random
import re

NEIGHBOURS = {
    "q": "wa",
    "w": "qeas",
    "e": "wrds",
    "r": "etdf",
    "t": "ryfg",
    "y": "tugh",
    "u": "yihj",
    "i": "uojk",
    "o": "ipkl",
    "p": "ol",
    "a": "qwsz",
    "s": "awedzx",
    "d": "serfcx",
    "f": "drtgvc",
    "g": "ftyhvb",
    "h": "gyujnb",
    "j": "huiknm",
    "k": "jiolm",
    "l": "kop",
    "z": "asx",
    "x": "zsdc",
    "c": "xdfv",
    "v": "cfgb",
    "b": "vghn",
    "n": "bhjm",
    "m": "njk",
}
NOISE_KINDS = ("clean", "neighbour", "skipped", "doubled", "extra", "spelled")
WORD_RE = re.compile(r"[^\W\d_]{3,12}")
LETTER_RUN_RE = re.compile(r"[^\W\d_]+")


def stable_int(seed: int, *parts: object) -> int:
    text = "\x1f".join([str(seed), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def stable_rng(seed: int, *parts: object) -> random.Random:
    return random.Random(stable_int(seed, *parts))


def stable_shuffle(seed: int, values: list, *parts: object) -> list:
    ordered = list(values)
    stable_rng(seed, "shuffle", *parts).shuffle(ordered)
    return ordered


def _letter_positions(tokens: list[str]) -> list[int]:
    return [index for index, token in enumerate(tokens) if len(token) == 1 and token.isalpha()]


def _neighbour(letter: str, rng: random.Random) -> str:
    choices = NEIGHBOURS.get(letter.lower())
    if not choices:
        return letter
    return rng.choice(choices)


def apply_noise(letters: str, sentence: str, kind: str, rng: random.Random) -> str:
    if kind not in NOISE_KINDS:
        raise ValueError(f"unknown noise kind {kind!r}")
    tokens = letters.split()
    positions = _letter_positions(tokens)
    if kind == "clean" or not tokens:
        return letters
    if not positions:
        return letters

    if kind == "neighbour":
        index = rng.choice(positions)
        tokens[index] = _neighbour(tokens[index], rng)
    elif kind == "skipped":
        if len(positions) == 1:
            index = rng.choice(positions)
            tokens.insert(index + 1, tokens[index])
        else:
            index = rng.choice(positions)
            del tokens[index]
    elif kind == "doubled":
        index = rng.choice(positions)
        tokens.insert(index + 1, tokens[index])
    elif kind == "extra":
        index = rng.randrange(len(tokens) + 1)
        tokens.insert(index, rng.choice("abcdefghijklmnopqrstuvwxyz"))
    elif kind == "spelled":
        matches = list(WORD_RE.finditer(sentence))
        if not matches:
            return apply_noise(letters, sentence, "extra", rng)
        match = rng.choice(matches)
        word = match.group().lower()
        spelled = list(word[1:])
        ordinal = len(LETTER_RUN_RE.findall(sentence[: match.start()]))
        if ordinal >= len(positions):
            return apply_noise(letters, sentence, "extra", rng)
        insert_at = positions[ordinal] + 1
        tokens[insert_at:insert_at] = spelled
    return " ".join(tokens)


def apply_error_rate(letters: str, rate: float, rng: random.Random) -> str:
    output: list[str] = []
    for token in letters.split():
        if len(token) != 1 or not token.isalpha() or rng.random() >= rate:
            output.append(token)
            continue
        action = rng.choice(("neighbour", "skipped", "doubled"))
        if action == "neighbour":
            output.append(_neighbour(token, rng))
        elif action == "doubled":
            output.extend((token, token))
    return " ".join(output)


KEYBOARD_ROWS = ("qwertyuiop", "asdfghjkl!", "zxcvbnm,.?")
KEYBOARD_CENTERS = {
    key: (column + 0.5, row + 0.5) for row, keys in enumerate(KEYBOARD_ROWS) for column, key in enumerate(keys)
}


def keyboard_key(key: str, rng: random.Random, sigma: float = 0.3) -> str:
    """Sample one keypress on the published 30-key rectangular grid."""
    center = KEYBOARD_CENTERS.get(key)
    if center is None:
        return key
    x = rng.gauss(center[0], sigma)
    y = rng.gauss(center[1], sigma)
    return min(
        KEYBOARD_CENTERS,
        key=lambda candidate: (KEYBOARD_CENTERS[candidate][0] - x) ** 2 + (KEYBOARD_CENTERS[candidate][1] - y) ** 2,
    )


def apply_keyboard_noise(letters: str, rng: random.Random, sigma: float = 0.3) -> str:
    return " ".join(keyboard_key(token, rng, sigma) if len(token) == 1 else token for token in letters.split())


def apply_count_noise(letters: str, kind: str, rng: random.Random) -> str:
    tokens = letters.split()
    positions = _letter_positions(tokens)
    if not positions:
        return letters
    index = rng.choice(positions)
    if kind == "skipped":
        del tokens[index]
    elif kind == "doubled":
        tokens.insert(index + 1, tokens[index])
    else:
        raise ValueError(f"unknown count noise kind {kind!r}")
    return " ".join(tokens)
