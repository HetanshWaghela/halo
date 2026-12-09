"""Eye-gaze typing noise from Cai et al. 2022, section 3.1."""

import math
import random
from typing import Any

from ._compat import replace_prompt_letters
from .panels import stable_row_seed

KEY_ROWS = ("qwertyuiop", "asdfghjkl!", "zxcvbnm,.?")
KEY_POSITIONS = {key: (column, row) for row, keys in enumerate(KEY_ROWS) for column, key in enumerate(keys)}
DEFAULT_SIGMA = 0.3
PAPER_CHARACTER_ERROR_RATE = 0.13


def key_at_point(x: float, y: float) -> str:
    """Return the nearest key centre; inside the board this is the containing unit square."""
    column = min(9, max(0, math.floor(x)))
    row = min(2, max(0, math.floor(y)))
    return KEY_ROWS[row][column]


def _unit_normal_pair(rng: random.Random) -> tuple[float, float]:
    first = 1.0 - rng.random()
    second = rng.random()
    radius = math.sqrt(-2.0 * math.log(first))
    angle = 2.0 * math.pi * second
    return radius * math.cos(angle), radius * math.sin(angle)


def noisy_character(character: str, rng: random.Random, sigma: float = DEFAULT_SIGMA) -> str:
    if character not in KEY_POSITIONS or sigma == 0.0:
        return character
    column, row = KEY_POSITIONS[character]
    noise_x, noise_y = _unit_normal_pair(rng)
    return key_at_point(column + 0.5 + sigma * noise_x, row + 0.5 + sigma * noise_y)


def noisy_letters(letters: str, seed: int, sigma: float = DEFAULT_SIGMA) -> str:
    rng = random.Random(seed)
    output = []
    for token in letters.split():
        output.append("".join(noisy_character(character, rng, sigma) for character in token))
    return " ".join(output)


def apply_paper_noise(
    rows: list[dict[str, Any]],
    seed: int = 42,
    sigma: float = DEFAULT_SIGMA,
    panel_suffix: str = "-noise",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output = []
    changed_rows = 0
    typeable_symbols = 0
    substituted_symbols = 0
    for row in rows:
        meta = dict(row.get("meta") or {})
        clean = str(meta.get("letters") or meta.get("clean_letters") or "")
        noisy = noisy_letters(clean, stable_row_seed(seed, str(row.get("id", "")), "paper-noise"), sigma)
        messages = [dict(message) for message in row.get("messages", [])]
        messages[0]["content"] = replace_prompt_letters(str(messages[0].get("content", "")), noisy)
        clean_panel = str(meta.get("panel", "panel"))
        meta.update(
            {
                "letters": noisy,
                "clean_letters": clean,
                "noise": f"paper-sigma-{sigma:g}",
                "noise_rate": sigma,
                "panel": clean_panel + panel_suffix,
                "paper_noise": "cai-2022-qwerty-grid-3x10-unit-keys-independent-2d-normal",
            }
        )
        changed_rows += noisy != clean
        for before, after in zip(clean.split(), noisy.split(), strict=True):
            for left, right in zip(before, after, strict=True):
                if left in KEY_POSITIONS:
                    typeable_symbols += 1
                    substituted_symbols += left != right
        output.append({"id": str(row.get("id", "")) + "-n03", "messages": messages, "meta": meta})
    stats = {
        "rows": len(rows),
        "changed_rows": changed_rows,
        "changed_row_rate": changed_rows / len(rows) if rows else 0.0,
        "typeable_symbols": typeable_symbols,
        "substituted_symbols": substituted_symbols,
        "character_error_rate": substituted_symbols / typeable_symbols if typeable_symbols else 0.0,
        "paper_character_error_rate": PAPER_CHARACTER_ERROR_RATE,
        "seed": seed,
        "sigma": sigma,
    }
    return output, stats
