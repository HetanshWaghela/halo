"""Application state machine for the offline AAC screen."""

import threading
from dataclasses import dataclass
from typing import Any

from competition.initials.common.typed_input import typed_letters
from competition.initials.evaluation.corrections import exact_alpha_words_match
from competition.initials.evaluation.decoding import letters_match
from competition.initials.evaluation.memory import MemoryStore
from competition.initials.evaluation.repair import alpha_runs, letters_with_spelled_words
from competition.initials.evaluation.text_units import normalize_words

from .decoder import DecodeRequest, finite_seqlogprob

VISIBLE_CHOICES = 3
FAST_DRAW_COUNT = 8
DEEP_DRAW_COUNT = 32


class ContractViolation(RuntimeError):
    """An action would violate the authorship contract."""


@dataclass
class RequestTicket:
    id: int
    letters: str
    context: tuple[tuple[str, str], ...]
    memory_entries: tuple[dict[str, Any], ...]
    memory_revision: int
    generation: int
    draft_version: int
    mode: str
    kind: str
    exact_alpha: frozenset[int]
    status: str = "pending"
    error: str = ""


class AACController:
    """Own every state transition whose ordering affects speech, drafts, locks and memory."""

    def __init__(
        self,
        decoder: Any | None,
        memory_store: MemoryStore,
        profile: str = "default",
        fast_draws: int = FAST_DRAW_COUNT,
        deep_draws: int = DEEP_DRAW_COUNT,
    ) -> None:
        self.decoder = decoder
        self.memory_store = memory_store
        self.profile = profile
        self.fast_draws = fast_draws
        self.deep_draws = deep_draws
        self.lock = threading.RLock()
        self.history: list[tuple[str, str]] = []
        self.letters_input = ""
        self.current_letters = ""
        self.draft_text = ""
        self.draft_selected = False
        self.draft_source = ""
        self.draft_version = 0
        self.locked_words: dict[int, str] = {}
        self.choice_pool: list[dict[str, Any]] = []
        self.choices: list[dict[str, Any]] = []
        self.rejected: set[str] = set()
        self.requests: dict[int, RequestTicket] = {}
        self.next_request_id = 0
        self.generation = 0
        self.memory_revision = 0
        self.stale_results = 0
        self.invalid_candidates = 0
        self.unapproved_speech_events = 0
        self.stale_draft_changes = 0
        self.locked_word_changes = 0
        self.speech_events: list[dict[str, Any]] = []
        self.status = "Type initials, then ask for sentences."
        self.last_error = ""

    def _canonical(self, text: str) -> str:
        try:
            return typed_letters(text)
        except ValueError:
            return ""

    def type_letters(self, text: str) -> None:
        with self.lock:
            cleaned = str(text).strip()
            if cleaned != self.letters_input:
                self.letters_input = cleaned
                self.current_letters = self._canonical(cleaned)
                self.generation += 1

    def add_partner_turn(self, text: str) -> None:
        cleaned = " ".join(str(text).split())
        if not cleaned:
            raise ValueError("partner turn must not be empty")
        with self.lock:
            self.history.append(("A", cleaned))
            self.history = self.history[-6:]
            self.generation += 1
            self.status = "Partner turn added."

    def _memory_entries(self) -> tuple[dict[str, Any], ...]:
        return tuple(dict(entry) for entry in self.memory_store.entries(self.profile))

    def begin_request(
        self,
        letters: str | None = None,
        mode: str = "fast",
        kind: str = "expansion",
        exact_alpha: set[int] | frozenset[int] | None = None,
    ) -> int:
        if mode not in {"fast", "deep"}:
            raise ValueError("mode must be fast or deep")
        if kind not in {"expansion", "repair"}:
            raise ValueError("kind must be expansion or repair")
        with self.lock:
            canonical = typed_letters(letters if letters is not None else self.letters_input)
            self.generation += 1
            self.next_request_id += 1
            ticket = RequestTicket(
                id=self.next_request_id,
                letters=canonical,
                context=tuple(self.history),
                memory_entries=self._memory_entries(),
                memory_revision=self.memory_revision,
                generation=self.generation,
                draft_version=self.draft_version,
                mode=mode,
                kind=kind,
                exact_alpha=frozenset(exact_alpha or ()),
            )
            self.requests[ticket.id] = ticket
            self.status = "Searching more deeply." if mode == "deep" else "Thinking."
            self.last_error = ""
            return ticket.id

    def execute_request(self, request_id: int) -> None:
        if self.decoder is None:
            raise RuntimeError("controller has no decoder")
        with self.lock:
            ticket = self.requests[request_id]
            request = DecodeRequest(
                letters=ticket.letters,
                context=ticket.context,
                memory_entries=ticket.memory_entries,
                draws=self.deep_draws if ticket.mode == "deep" else self.fast_draws,
                mode=ticket.mode,
                seed=42 + ticket.id,
                exact_alpha=ticket.exact_alpha,
            )
        try:
            result = self.decoder.generate(request)
        except Exception as error:
            self.fail_request(request_id, str(error))
        else:
            self.complete_request(request_id, result)

    def _is_stale(self, ticket: RequestTicket) -> bool:
        return (
            ticket.status != "pending"
            or ticket.generation != self.generation
            or ticket.memory_revision != self.memory_revision
            or ticket.draft_version != self.draft_version
        )

    def _mark_stale(self, ticket: RequestTicket) -> None:
        if ticket.status == "pending":
            ticket.status = "stale"
        self.stale_results += 1

    def _valid_candidates(self, ticket: RequestTicket, result: dict[str, Any]) -> list[dict[str, Any]]:
        output = []
        seen = set()
        for row in result.get("candidates", []):
            text = " ".join(str(row.get("text", "")).strip().split())
            key = normalize_words(text)
            valid = (
                bool(text)
                and key not in seen
                and letters_match(text, ticket.letters)
                and exact_alpha_words_match(text, ticket.letters, ticket.exact_alpha)
                and finite_seqlogprob(row)
            )
            if not valid:
                self.invalid_candidates += 1
                continue
            seen.add(key)
            copied = dict(row)
            copied["text"] = text
            output.append(copied)
        output.sort(key=lambda row: (-float(row["seqlogprob"]), int(row.get("first_draw", 0)), str(row["text"])))
        return output

    def _refresh_choices(self) -> None:
        self.choices = [
            row for row in self.choice_pool if normalize_words(str(row.get("text", ""))) not in self.rejected
        ][:VISIBLE_CHOICES]

    def complete_request(self, request_id: int, result: dict[str, Any]) -> bool:
        with self.lock:
            ticket = self.requests.get(request_id)
            if ticket is None:
                self.stale_results += 1
                return False
            if self._is_stale(ticket):
                self._mark_stale(ticket)
                return False
            candidates = self._valid_candidates(ticket, result)
            ticket.status = "complete"
            self.choice_pool = candidates
            self._refresh_choices()
            algorithm = str(result.get("algorithm", "decoder"))
            if candidates:
                self.status = f"{len(self.choices)} choices ready through {algorithm}."
            else:
                self.status = "No letter-valid choices. Type more, use literal spelling, or try deep search."
            return True

    def fail_request(self, request_id: int, error: str) -> bool:
        with self.lock:
            ticket = self.requests.get(request_id)
            if ticket is None:
                self.stale_results += 1
                return False
            if self._is_stale(ticket):
                self._mark_stale(ticket)
                return False
            ticket.status = "failed"
            ticket.error = str(error)
            self.last_error = str(error)
            self.status = "The decoder failed. Literal spelling remains available."
            return True

    def interrupt_pending(self) -> bool:
        with self.lock:
            pending = [ticket for ticket in self.requests.values() if ticket.status == "pending"]
            if not pending:
                return False
            for ticket in pending:
                ticket.status = "cancelled"
            self.generation += 1
            self.status = "Pending suggestion interrupted. Nothing was spoken."
            return True

    def select_choice(self, index: int) -> str:
        with self.lock:
            if index < 0 or index >= len(self.choices):
                raise IndexError("choice index is outside the visible slate")
            text = str(self.choices[index]["text"])
            self.locked_words = {}
            self.draft_text = text
            self.draft_selected = True
            self.draft_source = "choice"
            self.draft_version += 1
            self.status = "Draft selected. Edit it, lock a word, or press Speak."
            return text

    def _check_locked_words(self, text: str) -> None:
        runs = alpha_runs(text)
        for index, expected in self.locked_words.items():
            if index >= len(runs) or runs[index].casefold() != expected.casefold():
                raise ContractViolation(f"locked word {index} must remain {expected!r}; unlock it before editing")

    def edit_draft(self, text: str) -> None:
        cleaned = str(text).strip()
        with self.lock:
            self._check_locked_words(cleaned)
            self.draft_text = cleaned
            self.draft_selected = bool(cleaned)
            self.draft_source = "literal"
            self.draft_version += 1
            self.status = "Draft edited. Nothing was spoken."

    def toggle_lock(self, word_index: int) -> bool:
        with self.lock:
            runs = alpha_runs(self.draft_text)
            if word_index < 0 or word_index >= len(runs):
                raise IndexError("word index is outside the draft")
            if word_index in self.locked_words:
                del self.locked_words[word_index]
                self.draft_version += 1
                self.status = "Word unlocked."
                return False
            self.locked_words[word_index] = runs[word_index]
            self.draft_version += 1
            self.status = f"Locked word {word_index + 1}: {runs[word_index]}."
            return True

    def begin_repair(self, deep: bool = False) -> int:
        with self.lock:
            if not self.draft_text:
                raise ValueError("select or type a draft before repair")
            if not self.locked_words:
                raise ValueError("lock at least one word before repair")
            if not self.current_letters:
                raise ValueError("the original typed letters are needed for repair")
            constraint = letters_with_spelled_words(self.current_letters, dict(self.locked_words))
            current_key = normalize_words(self.draft_text)
            if current_key:
                self.rejected.add(current_key)
            return self.begin_request(
                constraint,
                mode="deep" if deep else "fast",
                kind="repair",
                exact_alpha=set(self.locked_words),
            )

    def reject_choice(self, index: int) -> str:
        with self.lock:
            if index < 0 or index >= len(self.choices):
                raise IndexError("choice index is outside the visible slate")
            text = str(self.choices[index]["text"])
            key = normalize_words(text)
            if key:
                self.rejected.add(key)
            self._refresh_choices()
            self.status = "Sentence rejected for this turn. Nothing was spoken."
            return text

    def save_memory(self, text: str, kind: str = "phrase", this_turn_only: bool = False) -> dict[str, Any]:
        entry = self.memory_store.save(text, kind=kind, profile=self.profile, this_turn_only=this_turn_only)
        with self.lock:
            self.memory_revision += 1
            self.status = "Memory saved for this turn only." if this_turn_only else "Memory saved on this device."
        return entry

    def delete_memory(self, entry_id: str) -> bool:
        changed = self.memory_store.delete(entry_id, profile=self.profile)
        with self.lock:
            self.memory_revision += 1
            self.status = "Memory deleted." if changed else "Memory entry was already absent."
        return changed

    def reset_conversation(self) -> None:
        """Clear conversation and turn state without clearing memory or contract counters."""
        with self.lock:
            self.history = []
            self.draft_text = ""
            self.draft_selected = False
            self.draft_source = ""
            self.draft_version += 1
            self.locked_words = {}
            self.choice_pool = []
            self.choices = []
            self.rejected = set()
            self.letters_input = ""
            self.current_letters = ""
            self.generation += 1
            self.status = "Ready for a new conversation. Nothing was spoken."

    def speak(self) -> str:
        with self.lock:
            text = self.draft_text.strip()
            if not text:
                raise ValueError("type or choose a sentence before Speak")
            self.speech_events.append(
                {
                    "sequence": len(self.speech_events) + 1,
                    "text": text,
                    "approved": True,
                    "cause": "explicit-speak",
                    "draft_version": self.draft_version,
                }
            )
            self.history.append(("B", text))
            self.history = self.history[-6:]
            self.memory_store.end_turn(self.profile)
            self.memory_revision += 1
            self.draft_text = ""
            self.draft_selected = False
            self.draft_source = ""
            self.draft_version += 1
            self.locked_words = {}
            self.choice_pool = []
            self.choices = []
            self.rejected = set()
            self.letters_input = ""
            self.current_letters = ""
            self.generation += 1
            self.status = "Spoken only because Speak was pressed."
            return text

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            pending = [
                {
                    "id": ticket.id,
                    "mode": ticket.mode,
                    "kind": ticket.kind,
                    "letters": ticket.letters,
                }
                for ticket in sorted(self.requests.values(), key=lambda row: row.id)
                if ticket.status == "pending" and ticket.generation == self.generation
            ]
            padded = list(self.choices[:VISIBLE_CHOICES])
            while len(padded) < VISIBLE_CHOICES:
                padded.append({"text": "", "empty": True})
            runs = alpha_runs(self.draft_text)
            return {
                "schema": 1,
                "letters_input": self.letters_input,
                "letters": self.current_letters,
                "history": [{"speaker": speaker, "text": text} for speaker, text in self.history],
                "choices": padded,
                "draft": {
                    "text": self.draft_text,
                    "selected": self.draft_selected,
                    "source": self.draft_source,
                    "version": self.draft_version,
                    "words": runs,
                    "locked": {str(index): word for index, word in sorted(self.locked_words.items())},
                },
                "pending": pending[0] if pending else None,
                "status": self.status,
                "last_error": self.last_error,
                "memory": {
                    "profile": self.profile,
                    "entries": list(self._memory_entries()),
                    "revision": self.memory_revision,
                },
                "speech": {
                    "events": list(self.speech_events),
                    "unapproved_events": self.unapproved_speech_events,
                },
                "contract": {
                    "stale_results_discarded": self.stale_results,
                    "invalid_candidates_discarded": self.invalid_candidates,
                    "unapproved_speech_events": self.unapproved_speech_events,
                    "stale_draft_changes": self.stale_draft_changes,
                    "locked_word_changes": self.locked_word_changes,
                },
            }
