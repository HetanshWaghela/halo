"""Local private name and phrase memory for first-letter expansion."""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
from typing import Any

from ._compat import clean_prompt_field, letters_for
from .beam_search import SearchWordBonus
from .jsonl import write_json
from .repair import alpha_runs

MEMORY_MODES = ("none", "prompt", "bonus", "both")
CAPWORD = r"[A-Z][\w'’-]*"
SEQUENCE_RE = re.compile(rf"\b{CAPWORD}(?: +{CAPWORD})*\b")
WORD_RE = re.compile(r"\b[\w'’-]+\b", re.UNICODE)


def _norm(word: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", word.lower())


_COMMON = {
    _norm(word)
    for word in """
    a an the and or but if then than so because as at by for from in into of on onto to too with without within
    i me my we our you your he him his she her they them their it its this that these those there here
    what who whom whose when where why how can could will would shall should may might must do does did done
    have has had am is are was were be been being yes no yeah okay ok hi hello hey oh well thank thanks please
    now just all right not nope sure great good perfect awesome sounds wonderful let possible first last next
    wow everything interesting really very much more most some any every each arriving departing cool excellent
    tv assistant wifi wi fi free balcony today tonight tomorrow yesterday
    i'm i'd i'll i've that's who's it'll you're you've you'll you'd we're we've we'll we'd they're they've they'll they'd
    """.split()
}
_DAYS = set(
    "monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september october november december".split()
)


def _clean_entry_text(text: str) -> str:
    return clean_prompt_field(text)


def _entry_id(profile: str, text: str, ordinal: int) -> str:
    digest = sha256(f"{profile}\0{text}\0{ordinal}".encode()).hexdigest()
    return digest[:16]


@dataclass(frozen=True)
class MemoryMatch:
    entry: dict[str, Any]
    start: int
    end: int
    alpha_start: int
    alpha_end: int


class MemoryStore:
    """A small JSON-file store with profiles, deletion and one-turn entries."""

    def __init__(self, path: Path, profile: str = "default") -> None:
        self.path = Path(path)
        self.profile = profile
        self._transient: dict[str, list[dict[str, Any]]] = {}
        self.document = self._read()

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"schema": 1, "profiles": {}}
        text = self.path.read_text(encoding="utf-8")
        if not text.strip():
            return {"schema": 1, "profiles": {}}
        document = json.loads(text)
        if (
            not isinstance(document, dict)
            or document.get("schema") != 1
            or not isinstance(document.get("profiles"), dict)
        ):
            raise ValueError(f"memory store has schema other than the supported local schema: {self.path}")
        return document

    def write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_json(self.path, self.document)

    def _profile_entries(self, profile: str) -> list[dict[str, Any]]:
        profiles = self.document.setdefault("profiles", {})
        row = profiles.setdefault(profile, {"entries": []})
        return row.setdefault("entries", [])

    def entries(self, profile: str | None = None, include_transient: bool = True) -> list[dict[str, Any]]:
        selected = profile or self.profile
        output = [dict(entry) for entry in self._profile_entries(selected)]
        if include_transient:
            output.extend(dict(entry) for entry in self._transient.get(selected, []))
        return output

    def save(
        self,
        text: str,
        kind: str = "phrase",
        profile: str | None = None,
        this_turn_only: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        selected = profile or self.profile
        cleaned = _clean_entry_text(text)
        if not cleaned:
            raise ValueError("memory entries must not be empty")
        if kind not in {"name", "phrase"}:
            raise ValueError("memory entry kind must be name or phrase")
        existing = self.entries(selected, include_transient=True)
        entry = {
            "id": _entry_id(selected, cleaned, len(existing)),
            "text": cleaned,
            "kind": kind,
            **(dict(metadata or {})),
        }
        if this_turn_only:
            self._transient.setdefault(selected, []).append(entry)
        else:
            self._profile_entries(selected).append(entry)
            self.write()
        return dict(entry)

    def use_this_turn(self, text: str, kind: str = "phrase", profile: str | None = None) -> dict[str, Any]:
        return self.save(text, kind=kind, profile=profile, this_turn_only=True)

    def end_turn(self, profile: str | None = None) -> None:
        if profile is None:
            self._transient.clear()
        else:
            self._transient.pop(profile, None)

    def delete(self, entry_id: str, profile: str | None = None) -> bool:
        selected = profile or self.profile
        entries = self._profile_entries(selected)
        before = len(entries)
        entries[:] = [entry for entry in entries if str(entry.get("id")) != entry_id]
        transient = self._transient.get(selected, [])
        transient_before = len(transient)
        transient[:] = [entry for entry in transient if str(entry.get("id")) != entry_id]
        changed = len(entries) != before or len(transient) != transient_before
        if changed:
            self.write()
        return changed


def entry_letters(text: str) -> str:
    return letters_for(text)


def _alpha_ordinal_positions(symbols: list[str]) -> list[int]:
    return [index for index, symbol in enumerate(symbols) if symbol.isalpha()]


def matching_memory_entries(entries: list[dict[str, Any]], letters: str) -> list[MemoryMatch]:
    typed = letters.split()
    if not typed:
        return []
    alpha_positions = _alpha_ordinal_positions(typed)
    alpha_order = {symbol_index: ordinal for ordinal, symbol_index in enumerate(alpha_positions)}
    matches = []
    for entry in entries:
        text = _clean_entry_text(str(entry.get("text", "")))
        if not text:
            continue
        symbols = entry_letters(text).split()
        if not symbols or len(symbols) > len(typed):
            continue
        for start in range(0, len(typed) - len(symbols) + 1):
            if [symbol.casefold() for symbol in typed[start : start + len(symbols)]] != [
                symbol.casefold() for symbol in symbols
            ]:
                continue
            end = start + len(symbols)
            span_alpha = [index for index in range(start, end) if index in alpha_order]
            if not span_alpha:
                continue
            matches.append(
                MemoryMatch(
                    entry=dict(entry),
                    start=start,
                    end=end,
                    alpha_start=alpha_order[span_alpha[0]],
                    alpha_end=alpha_order[span_alpha[-1]] + 1,
                )
            )
            break
    return matches


def search_word_bonuses(letters: str, entries: list[dict[str, Any]], bonus: float) -> tuple[SearchWordBonus, ...]:
    if not entries or not bonus:
        return ()
    output = []
    for match in matching_memory_entries(entries, letters):
        words = tuple(alpha_runs(str(match.entry.get("text", ""))))
        if not words:
            continue
        output.append(
            SearchWordBonus(
                alpha_start=match.alpha_start,
                alpha_end=match.alpha_start + len(words),
                words=words,
                credit=float(bonus) * len(words),
                label=_clean_entry_text(str(match.entry.get("text", ""))),
            )
        )
    return tuple(output)


def memory_prompt(prompt: str, entries: list[dict[str, Any]], letters: str, limit: int = 5) -> str:
    matches = matching_memory_entries(entries, letters)
    if not matches:
        return prompt
    marker = "\nLetters: "
    if marker not in prompt:
        raise ValueError("prompt has no Letters line")
    prefix, typed = prompt.rsplit(marker, 1)
    lines = ["Device memory entries matching the typed letters:"]
    seen = set()
    for match in matches[:limit]:
        text = _clean_entry_text(str(match.entry.get("text", "")))
        if text and text not in seen:
            seen.add(text)
            lines.append(f"- {text}")
    if len(lines) == 1:
        return prompt
    return prefix.rstrip() + "\n" + "\n".join(lines) + "\n" + marker + typed


def memory_word_matches_in_text(match: MemoryMatch, text: str) -> int:
    expected = alpha_runs(str(match.entry.get("text", "")))
    if not expected:
        return 0
    runs = alpha_runs(text)
    segment = runs[match.alpha_start : match.alpha_start + len(expected)]
    if len(segment) != len(expected):
        return 0
    if [word.casefold() for word in segment] != [word.casefold() for word in expected]:
        return 0
    return len(expected)


def apply_memory_bonus(
    candidates: list[dict[str, Any]],
    letters: str,
    entries: list[dict[str, Any]],
    bonus: float,
) -> list[dict[str, Any]]:
    if not candidates or not entries or not bonus:
        return candidates
    matches = matching_memory_entries(entries, letters)
    if not matches:
        return candidates
    for row in candidates:
        matched_words = 0
        matched_entries = []
        for match in matches:
            count = memory_word_matches_in_text(match, str(row.get("text", "")))
            if count:
                matched_words += count
                matched_entries.append(str(match.entry.get("text", "")))
        if not matched_words:
            continue
        if "seqlogprob_before_memory" not in row:
            row["seqlogprob_before_memory"] = float(row.get("seqlogprob", 0.0))
        row["memory_matches"] = sorted(set(matched_entries))
        row["memory_matched_words"] = matched_words
        row["memory_bonus"] = float(bonus) * matched_words
        row["seqlogprob"] = float(row.get("seqlogprob", 0.0)) + float(row["memory_bonus"])
    candidates.sort(
        key=lambda row: (-float(row.get("seqlogprob", 0.0)), int(row.get("first_draw", 0)), str(row.get("text", "")))
    )
    return candidates


def _sentence_start(text: str, start: int) -> bool:
    before = text[:start].rstrip()
    return not before or before[-1] in ".!?"


def absent_capitalised_sequences(target: str, context: str) -> list[str]:
    context_words = {_norm(word) for word in WORD_RE.findall(context)}
    hits = []
    for match in SEQUENCE_RE.finditer(target):
        sequence = match.group(0).split()
        if len(sequence) == 1 and _sentence_start(target, match.start()):
            continue
        kept = []
        for word in sequence:
            base = _norm(word)
            singular = base.removesuffix("s") if base.endswith("s") else base
            if base in _COMMON or singular in _COMMON or base in _DAYS:
                continue
            kept.append(word)
        if kept and all(_norm(word) not in context_words for word in kept):
            text = " ".join(kept)
            if text not in hits:
                hits.append(text)
    return hits


def _context_and_target(row: dict[str, Any]) -> tuple[str, str]:
    messages = row.get("messages") or []
    prompt = str(messages[0].get("content", "")) if messages else ""
    target = str(messages[-1].get("content", "")) if messages else ""
    return prompt.split("Letters:")[0], target


def _name_tokens(text: str) -> list[str]:
    tokens = []
    for word in WORD_RE.findall(text):
        base = _norm(word)
        if base.endswith("s") and len(base) > 1:
            base = base.removesuffix("s")
        if base:
            tokens.append(base)
    return tokens


def _name_prefix_overlap(left: str, right: str) -> bool:
    left_tokens = _name_tokens(left)
    right_tokens = _name_tokens(right)
    length = min(len(left_tokens), len(right_tokens))
    return bool(length) and left_tokens[:length] == right_tokens[:length]


def build_name_rows(
    dev_rows: list[dict[str, Any]],
    taskmaster_rows: list[dict[str, Any]],
    distractor_count: int = 20,
) -> list[dict[str, Any]]:
    positive = []
    for source_panel, rows in (("dev", dev_rows), ("tm1", taskmaster_rows)):
        for row in rows:
            meta = row.get("meta") or {}
            if meta.get("wording") != "new":
                continue
            context, target = _context_and_target(row)
            names = absent_capitalised_sequences(target, context)
            if not names:
                continue
            positive.append((source_panel, row, names))
    all_names = sorted({name for _panel, _row, names in positive for name in names})
    by_panel = {"dev": [], "tm1": []}
    for source_panel, row, names in positive:
        by_panel[source_panel].append((source_panel, row, names))
    ordered_positive = []
    for dev_row, tm1_row in zip_longest(by_panel["dev"], by_panel["tm1"]):
        for item in (dev_row, tm1_row):
            if item is not None:
                ordered_positive.append(item)
    output = []
    for source_panel, row, names in ordered_positive:
        copied = json.loads(json.dumps(row))
        row_id = str(copied.get("id", ""))
        distractors = []
        if len(all_names) > len(names):
            seed = int(sha256(f"name-rows:{row_id}".encode()).hexdigest()[:8], 16)
            available = []
            for name in all_names:
                if name in names:
                    continue
                if not any(_name_prefix_overlap(name, target) for target in names):
                    available.append(name)
            for offset in range(len(available)):
                candidate = available[(seed + offset) % len(available)]
                if candidate not in distractors:
                    distractors.append(candidate)
                if len(distractors) >= distractor_count:
                    break
        entries = [{"text": name, "kind": "name", "role": "target"} for name in names] + [
            {"text": name, "kind": "name", "role": "distractor"} for name in distractors
        ]
        meta = copied.setdefault("meta", {})
        meta["source_panel"] = source_panel
        meta["panel"] = "name-rows"
        meta["memory"] = {"profile": row_id, "entries": entries, "target_names": names}
        copied["id"] = row_id
        output.append(copied)
    return output


def write_memory_evaluation_store(rows: list[dict[str, Any]], path: Path) -> dict[str, Any]:
    profiles: dict[str, Any] = {}
    count = 0
    for row in rows:
        meta = row.get("meta") or {}
        memory = meta.get("memory") or {}
        profile = str(memory.get("profile") or row.get("id", ""))
        entries = []
        for ordinal, source in enumerate(memory.get("entries") or []):
            text = _clean_entry_text(str(source.get("text", "")))
            if not text:
                continue
            entry = {
                "id": _entry_id(profile, text, ordinal),
                "text": text,
                "kind": str(source.get("kind", "name")),
            }
            if "role" in source:
                entry["role"] = str(source["role"])
            entries.append(entry)
            count += 1
        if entries:
            profiles[profile] = {"entries": entries}
    document = {"schema": 1, "profiles": profiles}
    write_json(path, document)
    return {"path": str(path), "profiles": len(profiles), "entries": count}


def row_memory_entries(store: MemoryStore, row: dict[str, Any]) -> list[dict[str, Any]]:
    meta = row.get("meta") or {}
    memory = meta.get("memory") or {}
    profile = str(memory.get("profile") or store.profile)
    return store.entries(profile)
