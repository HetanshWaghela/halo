"""Smoothed trigram model and letter-constrained beam search."""

import gzip
import json
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..jsonl import canonical_json
from ..scoring import score_item, summarize_scores
from ..text_units import normalize_words, render_units, scan_units, unit_symbol

START = "\x00start"
END = "\x00end"
FINAL_PUNCTUATION = (".", "!", "?")


@dataclass
class BeamState:
    tokens: tuple[str, ...]
    score: float

    @property
    def context(self) -> tuple[str, str]:
        if len(self.tokens) >= 2:
            return self.tokens[-2], self.tokens[-1]
        return START, self.tokens[-1] if self.tokens else START


class NgramModel:
    def __init__(self, discount: float = 0.75) -> None:
        self.discount = discount
        self.unigram: Counter[str] = Counter()
        self.bigram: Counter[tuple[str, str]] = Counter()
        self.trigram: Counter[tuple[str, str, str]] = Counter()
        self.sentences = 0
        self.followers2: dict[tuple[str], set[str]] = {}
        self.followers3: dict[tuple[str, str], set[str]] = {}
        self.left_contexts: dict[str, set[str]] = {}
        self.bigram_types = 1
        self._logprob_cache: dict[tuple[str, str, str], float] = {}

    @classmethod
    def train(cls, tokenized_sentences: list[list[str]], discount: float = 0.75) -> "NgramModel":
        model = cls(discount)
        for units in tokenized_sentences:
            if not units:
                continue
            model.sentences += 1
            model.unigram[START] += 1
            padded = [START, START, *units, END]
            for index in range(2, len(padded)):
                word = padded[index]
                prev1 = padded[index - 1]
                prev2 = padded[index - 2]
                model.unigram[word] += 1
                model.bigram[(prev1, word)] += 1
                model.trigram[(prev2, prev1, word)] += 1
        model._finish()
        return model

    def _finish(self) -> None:
        self.followers2 = {}
        self.followers3 = {}
        self.left_contexts = {}
        for (previous, word), _count in self.bigram.items():
            self.followers2.setdefault((previous,), set()).add(word)
            self.left_contexts.setdefault(word, set()).add(previous)
        for (first, second, word), _count in self.trigram.items():
            self.followers3.setdefault((first, second), set()).add(word)
        self.bigram_types = max(1, len(self.bigram))
        self._logprob_cache = {}

    @property
    def vocabulary(self) -> set[str]:
        return {word for word in self.unigram if word not in {START, END}}

    def _continuation_probability(self, word: str) -> float:
        return len(self.left_contexts.get(word, ())) / self.bigram_types

    def _bigram_probability(self, context: str, word: str) -> float:
        total = self.unigram.get(context, 0)
        continuation = self._continuation_probability(word)
        if not total:
            return continuation
        count = self.bigram.get((context, word), 0)
        followers = len(self.followers2.get((context,), ()))
        probability = max(count - self.discount, 0.0) / total
        probability += self.discount * followers / total * continuation
        return probability

    def probability(self, first: str, second: str, word: str) -> float:
        total = self.sentences if first == START and second == START else self.bigram.get((first, second), 0)
        if not total:
            return self._bigram_probability(second, word)
        count = self.trigram.get((first, second, word), 0)
        followers = len(self.followers3.get((first, second), ()))
        probability = max(count - self.discount, 0.0) / total
        probability += self.discount * followers / total * self._bigram_probability(second, word)
        return max(probability, 1e-15)

    def log_probability(self, context: tuple[str, str], word: str) -> float:
        first, second = context
        key = (first, second, word)
        cached = self._logprob_cache.get(key)
        if cached is None:
            if len(self._logprob_cache) >= 200_000:
                self._logprob_cache.clear()
            cached = math.log(max(self.probability(first, second, word), 1e-15))
            self._logprob_cache[key] = cached
        return cached

    def to_document(self) -> dict[str, Any]:
        return {
            "schema": 1,
            "order": 3,
            "smoothing": "interpolated-kneser-ney",
            "discount": self.discount,
            "sentences": self.sentences,
            "unigram": sorted(self.unigram.items()),
            "bigram": sorted([first, second, count] for (first, second), count in self.bigram.items()),
            "trigram": sorted([first, second, word, count] for (first, second, word), count in self.trigram.items()),
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> "NgramModel":
        if document.get("schema") != 1 or document.get("order") != 3:
            raise ValueError("unsupported trigram model document")
        model = cls(float(document.get("discount", 0.75)))
        model.sentences = int(document.get("sentences", 0))
        model.unigram = Counter({str(word): int(count) for word, count in document.get("unigram", [])})
        model.bigram = Counter(
            {(str(first), str(second)): int(count) for first, second, count in document.get("bigram", [])}
        )
        model.trigram = Counter(
            {
                (str(first), str(second), str(word)): int(count)
                for first, second, word, count in document.get("trigram", [])
            }
        )
        model._finish()
        return model


def save_model(model: NgramModel, path: Path) -> None:
    data = (canonical_json(model.to_document()) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(data, compresslevel=9, mtime=0))


def load_model(path: Path) -> NgramModel:
    try:
        document = json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read trigram model {path}: {error}") from error
    return NgramModel.from_document(document)


def tokenize_for_trigram(sentence: str) -> list[str]:
    return [unit.lower() for unit in scan_units(sentence, keep_final_punctuation=True)]


def tokenize_for_keyboard(sentence: str, scanner: Callable[[str], list[str]]) -> list[str]:
    return [unit.lower() for unit in scanner(sentence)]


def build_symbol_index(model: NgramModel, max_per_symbol: int | None = None) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for word in model.vocabulary:
        symbol = unit_symbol(word)
        if symbol:
            grouped.setdefault(symbol, []).append(word)
    for symbol, words in grouped.items():
        words.sort(key=lambda word: (-model.unigram.get(word, 0), word))
        if max_per_symbol is not None:
            grouped[symbol] = words[:max_per_symbol]
    return grouped


def _candidate_scores(
    model: NgramModel,
    index: dict[str, list[str]],
    context: tuple[str, str],
    symbol: str,
    cache: dict[tuple[tuple[str, str], str], list[tuple[str, float]]],
    width: int,
) -> list[tuple[str, float]]:
    key = (context, symbol)
    cached = cache.get(key)
    if cached is not None:
        return cached
    if len(cache) >= 100_000:
        cache.clear()
    # Continuations observed under the current contexts are the useful search frontier.
    # Frequency-indexed words are a bounded backoff for rare or unseen contexts.
    ordered: list[str] = []
    seen: set[str] = set()

    def add(word: str) -> None:
        if word not in seen and unit_symbol(word) == symbol:
            seen.add(word)
            ordered.append(word)

    trigram_followers = model.followers3.get(context, ())
    for word in sorted(trigram_followers, key=lambda item: (-model.unigram.get(item, 0), item)):
        add(word)
    for word in index.get(symbol, [])[: max(width * 4, 32)]:
        add(word)
    if not ordered and symbol:
        ordered.append(symbol)
    scored = [(word, model.log_probability(context, word)) for word in ordered]
    scored.sort(key=lambda row: (-row[1], row[0]))
    result = scored[: max(width * 2, 8)]
    cache[key] = result
    return result


def _finish_state(model: NgramModel, state: BeamState) -> list[tuple[float, tuple[str, ...]]]:
    endings: list[tuple[float, tuple[str, ...]]] = []
    for punctuation in (None, *FINAL_PUNCTUATION):
        tokens = state.tokens
        score = state.score
        context = state.context
        if punctuation is not None:
            score += model.log_probability(context, punctuation)
            tokens = (*tokens, punctuation)
            context = (tokens[-2], tokens[-1])
        score += model.log_probability(context, END)
        endings.append((score, tokens))
    return endings


def beam_search(
    model: NgramModel,
    letters: str,
    beam_width: int = 32,
    max_candidates: int = 8,
    max_per_symbol: int = 1000,
) -> list[dict[str, Any]]:
    """Generate letter-constrained sentences in descending model probability."""
    symbols = letters.split()
    index = build_symbol_index(model, max_per_symbol)
    states = [BeamState((START, START), 0.0)]
    cache: dict[tuple[tuple[str, str], str], list[tuple[str, float]]] = {}
    for symbol in symbols:
        best: dict[tuple[str, str], BeamState] = {}
        for state in states:
            context = state.context
            for word, log_probability in _candidate_scores(model, index, context, symbol, cache, beam_width):
                tokens = (*state.tokens, word)
                future_key = (tokens[-2], tokens[-1])
                candidate = BeamState(tokens, state.score + log_probability)
                if future_key not in best or candidate.score > best[future_key].score:
                    best[future_key] = candidate
        states = sorted(best.values(), key=lambda state: (-state.score, state.tokens))[:beam_width]
        if not states:
            return []
    finals: list[tuple[float, tuple[str, ...]]] = []
    for state in states:
        finals.extend(_finish_state(model, state))
    finals.sort(key=lambda row: (-row[0], row[1]))
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for score, tokens in finals:
        visible = [token for token in tokens if token not in {START, END}]
        text = render_units(visible)
        key = normalize_words(text)
        if not text or key in seen:
            continue
        seen.add(key)
        output.append({"text": text, "score": score, "votes": 1, "letter_fit": 0, "first_draw": len(output)})
        if len(output) >= max_candidates:
            break
    return output


def train_from_sentences(
    sentences: list[str], keyboard_scanner: Callable[[str], list[str]] | None = None
) -> NgramModel:
    if keyboard_scanner is None:
        tokenized = [tokenize_for_trigram(sentence) for sentence in sentences]
    else:
        tokenized = [tokenize_for_keyboard(sentence, keyboard_scanner) for sentence in sentences]
    return NgramModel.train(tokenized)


def sentences_from_rows(rows: list[dict[str, Any]]) -> list[str]:
    sentences = []
    for row in rows:
        messages = row.get("messages")
        if isinstance(messages, list) and len(messages) > 1 and messages[-1].get("role") == "assistant":
            sentences.append(str(messages[-1].get("content", "")))
        elif isinstance(row.get("sentence"), str):
            sentences.append(row["sentence"])
        elif isinstance(row.get("text"), str):
            sentences.append(row["text"])
    return [sentence for sentence in sentences if sentence.strip()]


def score_ranked_rows(
    items: list[dict[str, Any]], targets: dict[str, str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    scored = []
    for item in items:
        scores = score_item(targets[item["id"]], item["ranked"])
        scored.append({**item, "scores": scores})
    return scored, summarize_scores(scored)
