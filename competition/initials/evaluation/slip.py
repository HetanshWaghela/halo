"""One-edit letter-input recovery for the exact constrained search."""

import unicodedata
from dataclasses import dataclass, is_dataclass, replace
from functools import cache
from typing import Any

from ._compat import letters_for
from .letter_fsa import ALPHA, BOUNDARY, LetterFSA, LetterState
from .text_units import normalize_words

try:
    from ..data.noise import NEIGHBOURS as QWERTY_NEIGHBOURS
except (ImportError, ValueError):
    from data.noise import NEIGHBOURS as QWERTY_NEIGHBOURS


@dataclass(frozen=True)
class SlipEdit:
    """The single input/output-letter difference used by a forgiving completion."""

    kind: str
    typed_index: int
    output_index: int
    typed_letter: str | None
    output_letter: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "typed_index": self.typed_index,
            "output_index": self.output_index,
            "typed_letter": self.typed_letter,
            "output_letter": self.output_letter,
        }


@dataclass(frozen=True)
class _Hypothesis:
    state: LetterState
    edit: SlipEdit | None = None


@dataclass(frozen=True)
class SlipState:
    """A nondeterministic set of strict automaton hypotheses."""

    owner: "SlipLetterFSA"
    hypotheses: frozenset[_Hypothesis]


def _is_letter(char: str) -> bool:
    return bool(char) and unicodedata.category(char).startswith("L")


def _is_mark(char: str) -> bool:
    return bool(char) and unicodedata.category(char).startswith("M")


def _spelled_alpha_slot(symbol: str) -> bool:
    if len(symbol) == 1 or not _is_letter(symbol[0]) or not all(_is_letter(char) or _is_mark(char) for char in symbol):
        return False
    return sum(1 for char in symbol if _is_letter(char)) > 1


def _single_letter(symbol: str) -> bool:
    return (
        bool(symbol)
        and _is_letter(symbol[0])
        and all(_is_letter(char) or _is_mark(char) for char in symbol)
        and sum(1 for char in symbol if _is_letter(char)) == 1
    )


def _fold_one(char: str) -> str | None:
    folded = char.casefold()
    return folded if len(folded) == 1 and _is_letter(folded) else None


def neighbouring_keys(typed: str, output: str) -> bool:
    """Return whether two ASCII keyboard letters are adjacent on the project layout."""
    if not (_single_letter(typed) and _single_letter(output)):
        return False
    left = typed.casefold()
    right = output.casefold()
    return right in QWERTY_NEIGHBOURS.get(left, "") or left in QWERTY_NEIGHBOURS.get(right, "")


def slip_supported(letters: str, exact_slots: set[int] | frozenset[int] | None = None) -> bool:
    """Only plain initial inputs use tier 1; spelled and locked slots stay strict."""
    if exact_slots:
        return False
    symbols = letters.split()
    return bool(symbols) and not any(_spelled_alpha_slot(symbol) for symbol in symbols)


def slip_alignment(typed_letters: str, text: str) -> SlipEdit | None:
    """Align typed symbols to a sentence's letter symbols with at most one edit.

    The accepted edit is a neighbouring-key substitution, one inserted output
    letter (the letter the user dropped), or one deleted adjacent duplicate from
    the input (the user's doubled letter). Exact matches return ``None``.
    """
    typed = typed_letters.split()
    output = letters_for(text).split()
    if typed == output:
        return None

    @cache
    def visit(typed_index: int, output_index: int) -> tuple[int, SlipEdit | None]:
        if typed_index == len(typed) and output_index == len(output):
            return 0, None
        best_cost = 99
        best_edit: SlipEdit | None = None
        if typed_index < len(typed) and output_index < len(output) and typed[typed_index] == output[output_index]:
            cost, edit = visit(typed_index + 1, output_index + 1)
            best_cost, best_edit = cost, edit
        if (
            typed_index < len(typed)
            and output_index < len(output)
            and neighbouring_keys(typed[typed_index], output[output_index])
        ):
            cost, edit = visit(typed_index + 1, output_index + 1)
            if cost + 1 < best_cost:
                best_cost = cost + 1
                best_edit = edit or SlipEdit(
                    "neighbour", typed_index, output_index, typed[typed_index], output[output_index]
                )
        if (
            typed_index + 1 < len(typed)
            and _single_letter(typed[typed_index])
            and typed[typed_index] == typed[typed_index + 1]
        ):
            cost, edit = visit(typed_index + 1, output_index)
            if cost + 1 < best_cost:
                best_cost = cost + 1
                best_edit = edit or SlipEdit("doubled", typed_index, output_index, typed[typed_index], None)
        if output_index < len(output) and _single_letter(output[output_index]):
            cost, edit = visit(typed_index, output_index + 1)
            if cost + 1 < best_cost:
                best_cost = cost + 1
                best_edit = edit or SlipEdit("dropped", typed_index, output_index, None, output[output_index])
        return best_cost, best_edit

    cost, edit = visit(0, 0)
    return edit if cost == 1 else None


class SlipLetterFSA:
    """Nondeterministic one-edit companion to ``LetterFSA``.

    Hypotheses are created lazily at a word boundary, so the common strict path
    does not enumerate every possible edited input up front. Once a hypothesis
    spends its edit it returns to ordinary strict transitions.
    """

    def __init__(self, tokenizer: Any, end_token_id: int | None = None) -> None:
        self.engine = LetterFSA(tokenizer, end_token_id)
        self.tokenizer = tokenizer
        self.end_token_id = self.engine.end_token_id
        self._programs: dict[tuple[str, ...], Any] = {}
        self._transitions: dict[tuple[SlipState, int], SlipState | None] = {}
        self._allowed: dict[SlipState, tuple[int, ...]] = {}

    def fork(self) -> "SlipLetterFSA":
        forked = object.__new__(type(self))
        forked.engine = self.engine
        forked.tokenizer = self.tokenizer
        forked.end_token_id = self.end_token_id
        forked._programs = self._programs
        forked._transitions = {}
        forked._allowed = {}
        return forked

    def start(self, letters: str, exact_slots: set[int] | frozenset[int] | None = None) -> SlipState:
        state = self.engine.start(letters, exact_slots=exact_slots)
        return SlipState(self, frozenset({_Hypothesis(state)}))

    def accepting(self, state: SlipState | None) -> bool:
        if state is None:
            return False
        return any(
            hypothesis.edit is not None and self.engine.accepting(hypothesis.state) for hypothesis in state.hypotheses
        )

    def advance(self, state: SlipState, token_id: int) -> SlipState | None:
        self._check_state(state)
        key = (state, int(token_id))
        if key in self._transitions:
            return self._transitions[key]
        next_hypotheses: set[_Hypothesis] = set()
        for hypothesis in state.hypotheses:
            strict = self.engine.advance(hypothesis.state, int(token_id))
            if strict is not None:
                next_hypotheses.add(_Hypothesis(strict, hypothesis.edit))
            if hypothesis.edit is None:
                next_hypotheses.update(self._edited_hypotheses(hypothesis.state, int(token_id)))
        result = SlipState(self, frozenset(next_hypotheses)) if next_hypotheses else None
        self._transitions[key] = result
        return result

    def allowed(self, state: SlipState) -> tuple[int, ...]:
        self._check_state(state)
        if state not in self._allowed:
            ids = []
            if any(
                self.engine.advance(hypothesis.state, self.end_token_id) is not None for hypothesis in state.hypotheses
            ):
                ids.append(self.end_token_id)
            for token_id in range(self.engine.pieces.size):
                if token_id == self.end_token_id or not self.engine.pieces.textual[token_id]:
                    continue
                if self.advance(state, token_id) is not None:
                    ids.append(token_id)
            self._allowed[state] = tuple(ids)
        return self._allowed[state]

    def _check_state(self, state: SlipState) -> None:
        if not isinstance(state, SlipState) or state.owner is not self:
            raise ValueError("state was not created by this SlipLetterFSA")

    def _program(self, symbols: list[str]) -> Any:
        key = tuple(symbols)
        if key not in self._programs:
            self._programs[key] = self.engine.start(" ".join(symbols)).program
        return self._programs[key]

    def _retry_text(self, state: LetterState, symbols: list[str], text: str, edit: SlipEdit) -> _Hypothesis | None:
        variant = replace(state, program=self._program(symbols))
        next_state = self.engine._advance_text(variant, text)
        if next_state is None:
            return None
        return _Hypothesis(next_state, edit)

    def _edited_hypotheses(self, state: LetterState, token_id: int) -> set[_Hypothesis]:
        if self.engine.pieces.byte_values[token_id] is not None:
            return set()
        text = self.engine.pieces.texts[token_id]
        if not any(_is_letter(char) for char in text):
            return set()
        flushed = self.engine._flush_bytes(state)
        if flushed is None:
            return set()
        symbols = list(state.program.symbols)
        output: set[_Hypothesis] = set()
        prefix_state = flushed
        for position, char in enumerate(text):
            if prefix_state is None:
                break
            if _is_letter(char):
                closed = self.engine._close_open_unit(prefix_state)
                index = closed.index if closed is not None else None
                output_letter = _fold_one(char)
                if (
                    closed is not None
                    and closed.tail == 0
                    and index is not None
                    and index <= len(symbols)
                    and closed.phase == BOUNDARY
                    and prefix_state.phase != ALPHA
                    and output_letter is not None
                ):
                    suffix = text[position:]
                    if (
                        index < len(symbols)
                        and _single_letter(symbols[index])
                        and neighbouring_keys(symbols[index], output_letter)
                    ):
                        changed = list(symbols)
                        changed[index] = output_letter
                        hypothesis = self._retry_text(
                            closed,
                            changed,
                            suffix,
                            SlipEdit("neighbour", index, index, symbols[index], output_letter),
                        )
                        if hypothesis is not None:
                            output.add(hypothesis)
                    if (
                        index + 1 < len(symbols)
                        and _single_letter(symbols[index])
                        and symbols[index] == symbols[index + 1]
                    ):
                        changed = list(symbols)
                        typed = changed.pop(index)
                        hypothesis = self._retry_text(
                            closed,
                            changed,
                            suffix,
                            SlipEdit("doubled", index, index, typed, None),
                        )
                        if hypothesis is not None:
                            output.add(hypothesis)
                    changed = list(symbols)
                    changed.insert(index, output_letter)
                    hypothesis = self._retry_text(
                        closed,
                        changed,
                        suffix,
                        SlipEdit("dropped", index, index, None, output_letter),
                    )
                    if hypothesis is not None:
                        output.add(hypothesis)
            prefix_state = self.engine._advance_text(prefix_state, char)
        return output


def candidate_confidence(logprob: float, token_count: int) -> float:
    """Length-normalized confidence used by the tier-0 to tier-1 gate."""
    return float(logprob) / max(1, int(token_count))


def merge_beam_candidates(
    strict: list[Any],
    forgiving: list[Any],
    letters: str,
    penalty: float,
) -> list[tuple[Any, int]]:
    """Merge tier-0 and edited candidates, deduplicating by normalized words."""
    merged: dict[str, tuple[Any, int]] = {}
    for tier, rows in ((0, strict), (1, forgiving)):
        for row in rows:
            text = " ".join(str(row.text).strip().split())
            if not text:
                continue
            key = normalize_words(text)
            edit = slip_alignment(letters, text)
            if tier == 1 and edit is None:
                continue
            logprob = float(row.logprob) - (float(penalty) if tier == 1 else 0.0)
            if is_dataclass(row):
                candidate = replace(row, text=text, token_ids=row.token_ids, logprob=logprob)
            else:
                candidate = type(row)(text=text, token_ids=row.token_ids, logprob=logprob)
            previous = merged.get(key)
            if previous is None or candidate.logprob > previous[0].logprob:
                merged[key] = (candidate, tier)
    return sorted(merged.values(), key=lambda pair: (-float(pair[0].logprob), pair[0].token_ids))
