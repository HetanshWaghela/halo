"""Token-level finite-state constraints for first-letter typing."""

import re
import unicodedata
from dataclasses import dataclass, field, replace
from typing import Any

BOUNDARY = 0
ALPHA = 1
DIGIT = 2
FINISHED = 3

PIECE_MIXED = 0
PIECE_ALPHA = 1
PIECE_SPACE_ALPHA = 2
PIECE_DIGIT = 3
PIECE_SPACE_DIGIT = 4

_APOSTROPHES = {"'", "‘", "’", "ʼ"}
_BYTE_TOKEN = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def _is_digit(char: str) -> bool:
    return unicodedata.category(char) == "Nd"


def _is_letter(char: str) -> bool:
    return unicodedata.category(char).startswith("L")


def _is_mark(char: str) -> bool:
    return unicodedata.category(char).startswith("M")


def _is_punctuation(char: str) -> bool:
    return unicodedata.category(char).startswith("P")


def _is_skipped(char: str) -> bool:
    return char.isspace() or char in _APOSTROPHES


def _symbol_kind(symbol: str) -> str:
    if symbol and all(_is_digit(char) for char in symbol):
        return "digit"
    if (
        symbol
        and symbol[0] not in _APOSTROPHES
        and _is_letter(symbol[0])
        and all(char not in _APOSTROPHES and (_is_letter(char) or _is_mark(char)) for char in symbol)
    ):
        return "alpha"
    if len(symbol) == 1 and not _is_skipped(symbol) and not _is_letter(symbol) and not _is_digit(symbol):
        return "other"
    raise ValueError(f"letters symbol {symbol!r} is not a letter slot, digit run or non-skipped character")


class _LetterProgram:
    """The immutable letter sequence against which states are interpreted."""

    def __init__(self, letters: str, owner: "LetterFSA", exact_slots: set[int] | None = None) -> None:
        symbols = letters.split()
        if not symbols:
            raise ValueError("letters must contain at least one symbol")
        self.letters = letters
        self.symbols = tuple(symbols)
        self.kinds = tuple(_symbol_kind(symbol) for symbol in symbols)
        self.slots_mode = any(
            len(symbol) > 1 and kind == "alpha" for symbol, kind in zip(symbols, self.kinds, strict=True)
        )
        self.alpha_keys = tuple(symbol.casefold() if self.slots_mode else symbol for symbol in symbols)
        self.exact_slots = frozenset(exact_slots or ())
        unknown = sorted(index for index in self.exact_slots if index < 0 or index >= len(symbols))
        if unknown:
            raise ValueError(f"exact slot indices out of range: {unknown}")
        nonalpha = sorted(index for index in self.exact_slots if self.kinds[index] != "alpha")
        if nonalpha:
            raise ValueError(f"exact slot indices must be alphabetic word slots: {nonalpha}")
        self.owner = owner


@dataclass(frozen=True)
class LetterState:
    """A cursor into the letter sequence plus the open surface unit.

    ``index`` is the letter token being consumed. ``phase`` records whether a
    letter run or digit run is open. ``progress`` is the matched prefix length
    for a letter slot, or the digit count for a digit run. ``tail`` records the
    exact trailing-punctuation discipline after the last letter token: 0 means
    no unterminated punctuation block with ordinary punctuation, 1 means such a
    block is open, and 2 means whitespace followed it. Apostrophes do not count
    as ordinary punctuation here because the letter rule skips them even when
    they survive final-punctuation trimming.
    """

    program: _LetterProgram = field(repr=False)
    index: int = 0
    phase: int = BOUNDARY
    progress: int = 0
    tail: int = 0
    pending_bytes: tuple[int, ...] = field(default_factory=tuple, repr=False)


class _PieceTable:
    """Vocabulary token text and structural classes decoded once for one tokenizer."""

    def __init__(self, tokenizer: Any, end_token_id: int) -> None:
        self.tokenizer = tokenizer
        self.end_token_id = end_token_id
        size = len(tokenizer)
        texts: list[str] = []
        textual: list[bool] = []
        kinds: list[int] = []
        bodies: list[str] = []
        special = set(getattr(tokenizer, "all_special_ids", []) or [])
        for token_id in range(size):
            token = tokenizer.convert_ids_to_tokens([token_id])[0]
            if token.startswith("<0x") and len(token) == 6:
                # Byte fallback pieces are not used by the pinned training data. Their isolated
                # decode is a replacement character for continuation bytes, which is still a
                # deterministic conservative surface for constraint filtering.
                text = tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
            else:
                text = token.replace("▁", " ")
            kind, body = self._classify(text)
            texts.append(text)
            bodies.append(body)
            kinds.append(kind)
            textual.append(token_id not in special or token_id == end_token_id)
        self.texts = tuple(texts)
        self.textual = tuple(textual)
        self.kinds = tuple(kinds)
        self.bodies = tuple(bodies)
        self.byte_values = tuple(
            self._byte_value(tokenizer.convert_ids_to_tokens([token_id])[0]) for token_id in range(size)
        )
        self.size = size

    @staticmethod
    def _byte_value(token: str) -> int | None:
        match = _BYTE_TOKEN.match(token)
        return int(match.group(1), 16) if match else None

    @staticmethod
    def _letters_marks(text: str) -> bool:
        return (
            bool(text)
            and text[0] not in _APOSTROPHES
            and _is_letter(text[0])
            and all(char not in _APOSTROPHES and (_is_letter(char) or _is_mark(char)) for char in text)
        )

    @staticmethod
    def _digits(text: str) -> bool:
        return bool(text) and all(_is_digit(char) for char in text)

    @classmethod
    def _classify(cls, text: str) -> tuple[int, str]:
        if cls._letters_marks(text):
            return PIECE_ALPHA, text
        if cls._digits(text):
            return PIECE_DIGIT, text
        if text and text[0].isspace():
            body = text.lstrip()
            if body and not any(char.isspace() for char in body):
                if cls._letters_marks(body):
                    return PIECE_SPACE_ALPHA, body
                if cls._digits(body):
                    return PIECE_SPACE_DIGIT, body
        return PIECE_MIXED, text


class LetterFSA:
    """A reusable token-transition automaton for one Hugging Face tokenizer."""

    def __init__(self, tokenizer: Any, end_token_id: int | None = None) -> None:
        if end_token_id is None:
            end_token_id = tokenizer.convert_tokens_to_ids("<turn|>")
            if not isinstance(end_token_id, int) or end_token_id < 0:
                end_token_id = tokenizer.eos_token_id
        if not isinstance(end_token_id, int) or end_token_id < 0:
            raise ValueError("an end-of-turn token id is required")
        self.tokenizer = tokenizer
        self.end_token_id = end_token_id
        self.pieces = _PieceTable(tokenizer, end_token_id)
        self._transitions: dict[tuple[LetterState, int], LetterState | None] = {}
        self._allowed: dict[LetterState, tuple[int, ...]] = {}

    def fork(self) -> "LetterFSA":
        """Return a lightweight search workspace sharing this tokenizer's precomputed tables."""
        forked = object.__new__(type(self))
        forked.tokenizer = self.tokenizer
        forked.end_token_id = self.end_token_id
        forked.pieces = self.pieces
        forked._transitions = {}
        forked._allowed = {}
        return forked

    def start(self, letters: str, exact_slots: set[int] | frozenset[int] | None = None) -> LetterState:
        """Return the initial state for one spaced letter string."""
        return LetterState(program=_LetterProgram(letters, self, set(exact_slots or ())), index=0)

    def accepting(self, state: LetterState | None) -> bool:
        """Return whether the end-of-turn token has completed a valid sentence."""
        return state is not None and state.phase == FINISHED

    def advance(self, state: LetterState, token_id: int) -> LetterState | None:
        """Advance by one vocabulary token, returning ``None`` when it is not letter-valid."""
        self._check_state(state)
        if state.phase == FINISHED:
            return None
        key = (state, int(token_id))
        if key in self._transitions:
            return self._transitions[key]
        if int(token_id) == self.end_token_id:
            result = self._finish(state)
        elif not self.pieces.textual[token_id]:
            result = None
        else:
            result = self._advance_piece(state, token_id)
        self._transitions[key] = result
        return result

    def allowed(self, state: LetterState) -> tuple[int, ...]:
        """Return every vocabulary token id that can legally follow ``state``.

        Token text is decoded once in ``pieces``. The per-state result is memoized, so
        repeated beams in the same automaton state do not rescan the vocabulary.
        """
        self._check_state(state)
        if state in self._allowed:
            return self._allowed[state]
        if state.phase == FINISHED:
            result: tuple[int, ...] = ()
        else:
            ids = []
            if self._finish(state) is not None:
                ids.append(self.end_token_id)
            for token_id in range(self.pieces.size):
                if token_id == self.end_token_id or not self.pieces.textual[token_id]:
                    continue
                if self.advance(state, token_id) is not None:
                    ids.append(token_id)
            result = tuple(ids)
        self._allowed[state] = result
        return result

    def _check_state(self, state: LetterState) -> None:
        if not isinstance(state, LetterState) or state.program.owner is not self:
            raise ValueError("state was not created by this LetterFSA")

    def _finish(self, state: LetterState) -> LetterState | None:
        flushed = self._flush_bytes(state)
        if flushed is None:
            return None
        closed = self._close_open_unit(flushed)
        if closed is None or closed.index != len(state.program.symbols):
            return None
        return replace(closed, phase=FINISHED, progress=0)

    def _close_open_unit(self, state: LetterState) -> LetterState | None:
        if state.phase == BOUNDARY:
            return state
        program = state.program
        if state.index >= len(program.symbols):
            return None
        symbol = program.symbols[state.index]
        if state.phase == ALPHA:
            if state.progress < len(program.alpha_keys[state.index]):
                return None
            return replace(state, index=state.index + 1, phase=BOUNDARY, progress=0, tail=0)
        if state.phase == DIGIT:
            if state.progress != len(symbol):
                return None
            return replace(state, index=state.index + 1, phase=BOUNDARY, progress=0, tail=0)
        return None

    def _flush_bytes(self, state: LetterState) -> LetterState | None:
        if not state.pending_bytes:
            return state
        data = bytes(state.pending_bytes)
        try:
            text = data.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            text = "\ufffd" * len(data)
        cleared = replace(state, pending_bytes=())
        return self._advance_text(cleared, text)

    def _advance_piece(self, state: LetterState, token_id: int) -> LetterState | None:
        byte = self.pieces.byte_values[token_id]
        if byte is not None:
            return replace(state, pending_bytes=(*state.pending_bytes, byte))
        state = self._flush_bytes(state)
        if state is None:
            return None
        kind = self.pieces.kinds[token_id]
        if kind == PIECE_MIXED:
            return self._advance_text(state, self.pieces.texts[token_id])
        body = self.pieces.bodies[token_id]
        if kind in {PIECE_ALPHA, PIECE_SPACE_ALPHA}:
            return self._advance_alpha_piece(state, body, leading_space=kind == PIECE_SPACE_ALPHA)
        return self._advance_digit_piece(state, body, leading_space=kind == PIECE_SPACE_DIGIT)

    def _advance_alpha_piece(self, state: LetterState, text: str, leading_space: bool) -> LetterState | None:
        if not leading_space and state.phase == ALPHA:
            key = state.program.alpha_keys[state.index]
            exact = state.index in state.program.exact_slots
            progress = state.progress
            if progress >= len(key):
                return None if exact else state
            for char in text:
                if exact and progress >= len(key):
                    return None
                progress = self._alpha_progress(state.program, state.index, char, progress)
                if progress is None:
                    return None
                if progress >= len(key) and not exact:
                    break
            return replace(state, progress=progress)

        current = self._close_open_unit(state)
        if current is None or current.index >= len(current.program.symbols):
            return None
        if current.program.kinds[current.index] != "alpha":
            return None
        progress = 0
        key = current.program.alpha_keys[current.index]
        exact = current.index in current.program.exact_slots
        for char in text:
            if exact and progress >= len(key):
                return None
            progress = self._alpha_progress(current.program, current.index, char, progress)
            if progress is None:
                return None
            if progress >= len(key) and not exact:
                break
        return replace(current, phase=ALPHA, progress=progress)

    def _advance_digit_piece(self, state: LetterState, text: str, leading_space: bool) -> LetterState | None:
        if not leading_space and state.phase == DIGIT:
            symbol = state.program.symbols[state.index]
            progress = state.progress
            for char in text:
                if progress >= len(symbol) or char != symbol[progress]:
                    return None
                progress += 1
            return replace(state, progress=progress)

        current = self._close_open_unit(state)
        if current is None or current.index >= len(current.program.symbols):
            return None
        if current.program.kinds[current.index] != "digit":
            return None
        symbol = current.program.symbols[current.index]
        progress = 0
        for char in text:
            if progress >= len(symbol) or char != symbol[progress]:
                return None
            progress += 1
        return replace(current, phase=DIGIT, progress=progress)

    def _advance_text(self, state: LetterState, text: str) -> LetterState | None:
        current: LetterState | None = state
        for char in text:
            if current is None:
                return None
            current = self._advance_char(current, char)
        return current

    def _advance_char(self, state: LetterState, char: str) -> LetterState | None:
        if state.phase == ALPHA and char not in _APOSTROPHES and (_is_letter(char) or _is_mark(char)):
            return self._continue_alpha(state, char)
        if state.phase == DIGIT and _is_digit(char):
            return self._continue_digit(state, char)

        current = self._close_open_unit(state)
        if current is None:
            return None
        return self._advance_boundary(current, char)

    def _advance_boundary(self, state: LetterState, char: str) -> LetterState | None:
        program = state.program
        count = len(program.symbols)
        if state.index == count:
            return self._advance_tail(state, char)
        if char.isspace() or char in _APOSTROPHES:
            return state

        kind = program.kinds[state.index]
        if _is_digit(char):
            if kind != "digit":
                return None
            symbol = program.symbols[state.index]
            if char != symbol[0]:
                return None
            return replace(state, phase=DIGIT, progress=1)
        if _is_letter(char):
            if kind != "alpha":
                return None
            progress = self._alpha_progress(program, state.index, char, 0)
            if progress is None:
                return None
            return replace(state, phase=ALPHA, progress=progress)
        if kind != "other" or char != program.symbols[state.index]:
            return None
        return replace(state, index=state.index + 1, progress=0, tail=0)

    def _advance_tail(self, state: LetterState, char: str) -> LetterState | None:
        if char.isspace():
            tail = 2 if state.tail == 1 else state.tail
            return replace(state, tail=tail)
        if char in _APOSTROPHES:
            if state.tail == 2:
                return None
            return state
        if _is_punctuation(char):
            if state.tail == 2:
                return None
            return replace(state, tail=1)
        return None

    def _continue_alpha(self, state: LetterState, char: str) -> LetterState | None:
        program = state.program
        key = program.alpha_keys[state.index]
        if state.progress >= len(key):
            return None if state.index in program.exact_slots else state
        progress = self._alpha_progress(program, state.index, char, state.progress)
        if progress is None:
            return None
        return replace(state, progress=progress)

    def _alpha_progress(self, program: _LetterProgram, index: int, char: str, progress: int) -> int | None:
        if not program.slots_mode:
            return progress + 1 if char.lower() == program.alpha_keys[index] else None
        key = program.alpha_keys[index]
        folded = char.casefold()
        for folded_char in folded:
            if progress >= len(key):
                break
            if folded_char != key[progress]:
                return None
            progress += 1
        if progress < len(key) and not folded:
            return None
        return progress

    def _continue_digit(self, state: LetterState, char: str) -> LetterState | None:
        symbol = state.program.symbols[state.index]
        if state.progress >= len(symbol) or char != symbol[state.progress]:
            return None
        return replace(state, progress=state.progress + 1)


def start(letters: str, tokenizer: Any, end_token_id: int | None = None) -> LetterState:
    """Convenience function mirroring ``LetterFSA(tokenizer).start``."""
    return LetterFSA(tokenizer, end_token_id).start(letters)


def advance(state: LetterState, token_id: int) -> LetterState | None:
    """Advance through the automaton that created ``state``."""
    return state.program.owner.advance(state, token_id)


def allowed(state: LetterState) -> tuple[int, ...]:
    """Return the tokens allowed by the automaton that created ``state``."""
    return state.program.owner.allowed(state)


def accepting(state: LetterState | None) -> bool:
    """Return whether ``state`` is accepting, mirroring the method API."""
    return state is not None and state.program.owner.accepting(state)
