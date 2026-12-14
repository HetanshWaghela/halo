"""Normalised text overlap checks for training and evaluation rows."""

import json
import unicodedata
from collections import defaultdict
from pathlib import Path

PINNED_ROUND10_TRAINING_STAGE_SHA256 = {
    "parent": "58db44304b5758eddb76caff94508bac88ba1c521ab8b00b39b0f230985f7438",
    "replay": "af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232",
    "tail": "cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73",
}


def normalize_words(text: str) -> str:
    chars = []
    for char in text.lower():
        category = unicodedata.category(char)
        chars.append(" " if category.startswith(("P", "S")) else char)
    return " ".join("".join(chars).split())


def unique_token_sets(texts: set[str]) -> tuple[list[frozenset[str]], dict[str, list[int]]]:
    variants: list[frozenset[str]] = []
    seen: set[frozenset[str]] = set()
    for text in sorted(texts):
        tokens = frozenset(text.split())
        if tokens and tokens not in seen:
            seen.add(tokens)
            variants.append(tokens)
    index: dict[str, list[int]] = defaultdict(list)
    for row_id, tokens in enumerate(variants):
        for token in tokens:
            index[token].append(row_id)
    return variants, dict(index)


def wording_label(
    text: str,
    training_texts: set[str],
    variants: list[frozenset[str]],
    index: dict[str, list[int]],
) -> tuple[str, bool]:
    normalized = normalize_words(text)
    exact = normalized in training_texts
    tokens = frozenset(normalized.split())
    near = exact
    if tokens and not near:
        size = len(tokens)
        shortest = (4 * size + 4) // 5
        longest = (5 * size) // 4
        minimum_overlap = (4 * (size + shortest) + 8) // 9
        missing_limit = size - minimum_overlap
        frequencies = {token: len(index.get(token, ())) for token in tokens}
        absent = sum(1 for token in tokens if frequencies[token] == 0)
        candidates: set[int] = set()
        if absent <= missing_limit:
            probe_count = missing_limit - absent + 1
            present = sorted(
                (token for token in tokens if frequencies[token]),
                key=lambda token: (frequencies[token], token),
            )
            for token in present[:probe_count]:
                candidates.update(index[token])
        for candidate in candidates:
            other = variants[candidate]
            other_size = len(other)
            if other_size < shortest or other_size > longest:
                continue
            overlap = len(tokens & other)
            union = size + other_size - overlap
            if union and 5 * overlap >= 4 * union:
                near = True
                break
    return ("repeated" if exact else "new"), near


def training_texts_from_files(paths: list[Path]) -> set[str]:
    texts = set()
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                messages = row.get("messages") or []
                meta = row.get("meta") or {}
                if meta.get("letters") and len(messages) >= 2:
                    texts.add(normalize_words(str(messages[-1].get("content", ""))))
                    prompt = str(messages[0].get("content", ""))
                    context = prompt.split("\n\nLetters:", 1)[0].splitlines()[1:]
                    for context_line in context:
                        if len(context_line) > 3 and context_line[0] in "AB" and context_line[1:3] == ": ":
                            texts.add(normalize_words(context_line[3:]))
                else:
                    for message in messages:
                        texts.add(normalize_words(str(message.get("content", ""))))
    texts.discard("")
    return texts
