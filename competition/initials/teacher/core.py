"""Prompt, scoring, cap and decontamination helpers for teacher runs."""

import json
import math
import re
import time
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from competition.initials.common.letters import letters_for, slots_match
from competition.initials.common.prompt import build_prompt
from competition.initials.data.contamination import normalize_words, unique_token_sets, wording_label
from competition.initials.evaluation.jsonl import canonical_json, read_jsonl, sha256_file, sha256_text
from competition.initials.evaluation.scoring import exact_at_k, rank_draws

H100_HOUR_USD = 4.29
TEACHER_MODEL_ID = "google/gemma-4-26B-A4B-it"
TEACHER_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
HOSTED_STYLE_ROUTE = "hf-inference-providers"
HOSTED_STYLE_PROVIDER = "deepinfra"
REPLY_PRIOR_SYSTEM = (
    "You are completing a dialogue. Write the next reply as the person labeled B. "
    "Write one natural reply of at most 25 words and nothing else."
)
REPLY_PRIOR_SYSTEM_REPAIRED = (
    "You are completing a dialogue. Write the next reply as the person labeled B, in B's own voice. "
    "Write one natural conversational reply of at most 25 words and nothing else: no speaker label, "
    "no bullets, no markdown, no explanation, no mention of being an assistant, and no hidden notes."
)
TEMPLATE_MARKUP_RE = re.compile(r"<\|[^>]*\|>|<turn\|>|<\|turn>|\[\/?INST\]|<\/?s>")
SPEAKER_LABEL_RE = re.compile(r"^\s*[AB]\s*:\s+")
AI_BOILERPLATE_RE = re.compile(r"\b(?:as an ai|i(?:'m| am) an ai|as a language model)\b", re.IGNORECASE)


class CapExceeded(RuntimeError):
    """Raised when a run reaches its hard time or cost ceiling."""


@dataclass(frozen=True)
class ReplySeed:
    """One training-side dialogue position, before the teacher writes its reply."""

    source: str
    license_name: str
    group: str
    dialogue_id: str
    turn_index: int
    scenario_group: str
    speaker_role: str
    history: tuple[tuple[str, str], ...]
    original_target: str
    key: str


@dataclass
class CostCap:
    """Hard runtime ceiling measured from remote-function start."""

    max_seconds: float
    max_cost_usd: float
    gpu_hour_usd: float = H100_HOUR_USD
    elapsed_offset: float = 0.0
    started: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        if self.max_seconds <= 0:
            raise ValueError("max_seconds must be positive")
        if self.max_cost_usd <= 0:
            raise ValueError("max_cost_usd must be positive")
        if self.gpu_hour_usd <= 0:
            raise ValueError("gpu_hour_usd must be positive")
        if self.elapsed_offset < 0:
            raise ValueError("elapsed_offset must be non-negative")

    @property
    def cost_cap_seconds(self) -> float:
        return self.max_cost_usd * 3600.0 / self.gpu_hour_usd

    @property
    def hard_seconds(self) -> float:
        return min(self.max_seconds, self.cost_cap_seconds)

    def elapsed(self) -> float:
        return self.elapsed_offset + time.monotonic() - self.started

    def cost(self) -> float:
        return estimate_h100_cost(self.elapsed(), self.gpu_hour_usd)

    def remaining(self) -> float:
        return self.hard_seconds - self.elapsed()

    def check(self, stage: str) -> None:
        if self.remaining() <= 0:
            raise CapExceeded(f"hard cap exceeded at {stage}: {self.elapsed():.1f}s of {self.hard_seconds:.1f}s")

    def snapshot(self) -> dict[str, float]:
        elapsed = self.elapsed()
        return {
            "elapsed_seconds": elapsed,
            "elapsed_offset_seconds": self.elapsed_offset,
            "hard_seconds": self.hard_seconds,
            "remaining_seconds": self.remaining(),
            "estimated_cost_usd": estimate_h100_cost(elapsed, self.gpu_hour_usd),
            "max_cost_usd": self.max_cost_usd,
            "max_seconds": self.max_seconds,
            "gpu_hour_usd": self.gpu_hour_usd,
        }


def estimate_h100_cost(seconds: float, gpu_hour_usd: float = H100_HOUR_USD) -> float:
    return max(0.0, seconds) * gpu_hour_usd / 3600.0


def estimate_hf_provider_cost(
    rows: int,
    input_tokens_per_row: float,
    output_tokens_per_row: float,
    input_usd_per_mtok: float,
    output_usd_per_mtok: float,
) -> dict[str, float]:
    if rows < 0 or input_tokens_per_row < 0 or output_tokens_per_row < 0:
        raise ValueError("rows and token counts must be non-negative")
    input_tokens = rows * input_tokens_per_row
    output_tokens = rows * output_tokens_per_row
    input_cost = input_tokens * input_usd_per_mtok / 1_000_000
    output_cost = output_tokens * output_usd_per_mtok / 1_000_000
    return {
        "rows": float(rows),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "input_cost_usd": input_cost,
        "output_cost_usd": output_cost,
        "total_cost_usd": input_cost + output_cost,
    }


def _letters_from_prompt(prompt: str) -> str:
    marker = "\nLetters: "
    if marker not in prompt:
        raise ValueError("row meta has no letters field and the prompt has no Letters line")
    return prompt.rsplit(marker, 1)[1].strip()


def load_panel_rows(path: str | Path) -> list[dict[str, Any]]:
    """Load evaluation-panel rows into the small normalized shape used by the gate."""
    rows = []
    seen: set[str] = set()
    for index, row in enumerate(read_jsonl(path), 1):
        row_id = str(row.get("id", f"row-{index}"))
        if row_id in seen:
            raise ValueError(f"duplicate row id {row_id!r}")
        seen.add(row_id)
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages or messages[0].get("role") != "user":
            raise ValueError(f"{path}:{index}: first message must be the user prompt")
        prompt = str(messages[0].get("content", ""))
        if len(messages) < 2 or messages[-1].get("role") != "assistant":
            raise ValueError(f"{path}:{index}: row must end in an assistant target")
        target = str(messages[-1].get("content", ""))
        if not prompt or not target:
            raise ValueError(f"{path}:{index}: prompt or target is missing")
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        letters = str(meta.get("letters") or _letters_from_prompt(prompt))
        rows.append({"id": row_id, "prompt": prompt, "target": target, "letters": letters, "meta": dict(meta)})
    return rows


def rows_to_jsonl_text(rows: Iterable[dict[str, Any]]) -> str:
    return "".join(canonical_json(row) + "\n" for row in rows)


def load_panel_rows_text(text: str, name: str = "inline rows") -> list[dict[str, Any]]:
    rows = []
    for index, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{name}:{index}: each line must be a JSON object")
        rows.append(value)
    if not rows:
        raise ValueError(f"{name}: no rows")
    return rows


def jsonl_objects_text(text: str, name: str = "inline rows") -> list[dict[str, Any]]:
    rows = []
    for index, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{name}:{index}: each line must be a JSON object")
        rows.append(value)
    return rows


def normalize_panel_rows(rows: list[dict[str, Any]], name: str = "rows") -> list[dict[str, Any]]:
    """Normalize already-decoded panel rows, using the same validation as file input."""
    output = []
    seen: set[str] = set()
    for index, row in enumerate(rows, 1):
        row_id = str(row.get("id", f"row-{index}"))
        if row_id in seen:
            raise ValueError(f"{name}:{index}: duplicate row id {row_id!r}")
        seen.add(row_id)
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages or messages[0].get("role") != "user":
            raise ValueError(f"{name}:{index}: first message must be the user prompt")
        prompt = str(messages[0].get("content", ""))
        if len(messages) < 2 or messages[-1].get("role") != "assistant":
            raise ValueError(f"{name}:{index}: row must end in an assistant target")
        target = str(messages[-1].get("content", ""))
        if not prompt or not target:
            raise ValueError(f"{name}:{index}: prompt or target is missing")
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        letters = str(meta.get("letters") or _letters_from_prompt(prompt))
        output.append({"id": row_id, "prompt": prompt, "target": target, "letters": letters, "meta": dict(meta)})
    return output


def conversation_block_from_prompt(prompt: str) -> str:
    """Remove the Letters line while preserving the student's cleaned conversation rendering."""
    for marker in ("\n\nLetters:", "\nLetters:"):
        if marker in prompt:
            return prompt.split(marker, 1)[0].rstrip()
    raise ValueError("prompt has no Letters line")


def conversation_block(history: Sequence[tuple[str, str]]) -> str:
    """Render the conversation exactly as the student prompt does, then remove the empty Letters line."""
    return conversation_block_from_prompt(build_prompt(history, ""))


def reply_prior_messages(conversation: str, system_text: str = REPLY_PRIOR_SYSTEM) -> list[dict[str, str]]:
    if not conversation.startswith("Conversation so far:"):
        raise ValueError("conversation must start with the student prompt header")
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": conversation},
    ]


def render_chat_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool = True,
    template_kwargs: dict[str, Any] | None = None,
) -> str:
    kwargs = {"enable_thinking": False}
    kwargs.update(template_kwargs or {})
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        **kwargs,
    )
    if not isinstance(rendered, str) or not rendered:
        raise ValueError("chat template did not render a non-empty string")
    return rendered


def encode_rendered_prompt(tokenizer: Any, rendered: str) -> list[int]:
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    if not ids:
        raise ValueError("rendered prompt tokenized to zero tokens")
    return [int(token) for token in ids]


def end_turn_token_id(tokenizer: Any) -> int:
    token_id = tokenizer.convert_tokens_to_ids("<turn|>")
    if not isinstance(token_id, int) or token_id < 0:
        token_id = tokenizer.eos_token_id
    if not isinstance(token_id, int) or token_id < 0:
        raise ValueError("no end-of-turn token id")
    return int(token_id)


def teacher_stop_token_ids(tokenizer: Any) -> list[int]:
    """Stop at the answer boundary and at control tokens the teacher's generation config treats as terminal."""
    ids = {end_turn_token_id(tokenizer)}
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int) and eos >= 0:
        ids.add(int(eos))
    tool_response = tokenizer.convert_tokens_to_ids("<|tool_response>")
    if isinstance(tool_response, int) and tool_response >= 0:
        ids.add(int(tool_response))
    return sorted(ids)


def _is_letter(char: str) -> bool:
    return unicodedata.category(char).startswith("L")


def _is_mark(char: str) -> bool:
    return unicodedata.category(char).startswith("M")


def _alpha_slot(symbol: str) -> bool:
    return len(symbol) > 1 and _is_letter(symbol[0]) and all(_is_letter(char) or _is_mark(char) for char in symbol)


def strict_letters_match(text: str, letters: str) -> bool:
    """Exact letter validation, with prefix slots only for multi-letter alphabetic slots."""
    if any(_alpha_slot(symbol) for symbol in letters.split()):
        return slots_match(text, letters)
    return letters_for(text) == letters


def clean_candidate_text(text: str) -> str:
    return " ".join(str(text).strip().split())


def strip_empty_thought_prefix(text: str) -> str:
    prefix = "<|channel>thought\n<channel|>"
    return text[len(prefix) :].lstrip() if text.startswith(prefix) else text


def exact_beam_ranked(candidates: Iterable[Any]) -> list[dict[str, Any]]:
    ranked = []
    for index, candidate in enumerate(candidates):
        ranked.append(
            {
                "text": str(candidate.text),
                "votes": 1,
                "letter_fit": 0,
                "first_draw": index,
                "logprob": float(candidate.logprob),
                "token_ids": [int(token) for token in candidate.token_ids],
            }
        )
    return ranked


def hit_exact_words_at_3(target: str, ranked: list[dict[str, Any]]) -> bool:
    return exact_at_k(target, ranked, 3)


def ranked_from_prediction(row: dict[str, Any], letters: str) -> list[dict[str, Any]]:
    ranked = row.get("ranked")
    if isinstance(ranked, list):
        return [entry for entry in ranked if isinstance(entry, dict) and isinstance(entry.get("text"), str)]
    draws = row.get("draws")
    if isinstance(draws, list):
        return rank_draws([str(draw) for draw in draws], letters)
    candidates = row.get("candidates")
    if isinstance(candidates, list):
        texts = [str(entry.get("text", "")) if isinstance(entry, dict) else str(entry) for entry in candidates]
        return rank_draws(texts, letters)
    return []


def prediction_hit(target: str, letters: str, row: dict[str, Any] | None) -> bool:
    if row is None:
        return False
    return hit_exact_words_at_3(target, ranked_from_prediction(row, letters))


def mcnemar_exact_two_sided(teacher_only: int, winner_only: int) -> float:
    """Exact two-sided McNemar p-value under the null binomial(teacher_only + winner_only, 0.5)."""
    if teacher_only < 0 or winner_only < 0:
        raise ValueError("discordant counts must be non-negative")
    discordant = teacher_only + winner_only
    if discordant == 0:
        return 1.0
    smaller = min(teacher_only, winner_only)
    tail = sum(math.comb(discordant, k) for k in range(smaller + 1)) / (2**discordant)
    return min(1.0, 2.0 * tail)


def panel_row_target(row: dict[str, Any]) -> str:
    """Extract an evaluation row's target from either compact or full panel schema."""
    target = row.get("target")
    if target is None:
        messages = row.get("messages") or []
        target = messages[-1].get("content", "") if messages else ""
    return str(target)


def panel_target_index(panel_rows_by_name: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Build exact and near duplicate indexes over evaluation-panel targets with contamination helpers."""
    texts_by_panel: dict[str, set[str]] = {}
    all_texts: set[str] = set()
    for panel, rows in sorted(panel_rows_by_name.items()):
        texts = set()
        for row in rows:
            target = panel_row_target(row)
            normalized = normalize_words(target)
            if normalized:
                texts.add(normalized)
        texts_by_panel[panel] = texts
        all_texts.update(texts)
    variants, token_index = unique_token_sets(all_texts)
    return {
        "texts": all_texts,
        "texts_by_panel": texts_by_panel,
        "variants": variants,
        "token_index": token_index,
    }


def decontamination_reasons(
    target: str,
    history: Sequence[tuple[str, str]],
    panel_index: dict[str, Any],
) -> list[str]:
    """Return exact or near evaluation-panel overlap reasons for one generated reply."""
    reasons = []
    normalized = normalize_words(target)
    if not normalized:
        return ["empty_normalized_target"]
    wording, near = wording_label(target, panel_index["texts"], panel_index["variants"], panel_index["token_index"])
    if wording == "repeated":
        reasons.append("target_exact_panel_overlap")
    elif near:
        reasons.append("target_near_panel_overlap")
    exact_history = [text for _, text in history if normalize_words(text) in panel_index["texts"]]
    if exact_history:
        reasons.append("history_exact_panel_overlap")
    return reasons


def load_excluded_dialogue_ids(text: str) -> set[str]:
    """Load validation dialogue exclusions, including the valsets source<TAB>dialogue_id form."""
    excluded = set()
    for line in text.splitlines():
        value = line.split("#", 1)[0].strip()
        if not value:
            continue
        if "\t" in value:
            parts = re.split(r"\t+", value)
            if len(parts) != 2 or not all(parts):
                raise ValueError(f"malformed dialogue exclusion line: {value!r}")
            source, dialogue_id = parts
            excluded.add(f"{source}:{dialogue_id}")
        else:
            excluded.add(value)
    return excluded


def dialogue_is_excluded(seed: ReplySeed, excluded: set[str]) -> bool:
    keys = {
        seed.dialogue_id,
        f"{seed.source}:{seed.dialogue_id}",
        f"{seed.scenario_group}:{seed.dialogue_id}",
        seed.group,
    }
    return bool(keys & excluded)


def seed_conversation(seed: ReplySeed) -> str:
    return conversation_block(seed.history)


def teacher_reply_problem(reply: str) -> str | None:
    text = clean_candidate_text(reply)
    if not text:
        return "empty"
    if TEMPLATE_MARKUP_RE.search(reply):
        return "template_markup"
    if SPEAKER_LABEL_RE.search(reply):
        return "speaker_label"
    if AI_BOILERPLATE_RE.search(reply):
        return "assistant_boilerplate"
    if "\n" in reply.strip():
        return "multiple_lines"
    letters = letters_for(text)
    if not any(part.isalnum() for part in letters.split()):
        return "no_letter_symbols"
    if len(normalize_words(text).split()) > 25:
        return "over_25_words"
    return None


def training_row_for_reply(
    seed: ReplySeed,
    reply: str,
    *,
    row_index: int,
    model_id: str,
    model_revision: str,
    decontamination: list[str] | None = None,
) -> dict[str, Any]:
    text = clean_candidate_text(reply)
    letters = letters_for(text)
    prompt = build_prompt(seed.history, letters)
    meta = {
        "source": seed.source,
        "license": seed.license_name,
        "group": seed.group,
        "split": "train",
        "letters": letters,
        "noise": "clean",
        "wording": "new",
        "panel": "train",
        "tranche": "teacher-written",
        "clean_letters": letters,
        "dialogue_id": seed.dialogue_id,
        "turn_index": seed.turn_index,
        "scenario_group": seed.scenario_group,
        "near_duplicate": False,
        "speaker_role": seed.speaker_role,
        "target_form": "teacher_reply",
        "teacher_written": True,
        "teacher_model": model_id,
        "teacher_revision": model_revision,
        "original_target_sha256": sha256_text(seed.original_target),
        "decontamination": list(decontamination or []),
    }
    return {
        "id": f"teacher-tranche-{row_index:06d}",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": text},
        ],
        "meta": meta,
    }


def validate_teacher_training_rows(rows: list[dict[str, Any]], excluded: set[str] | None = None) -> dict[str, Any]:
    """Validate the emitted training schema and the dialogue-exclusion invariant."""
    if not rows:
        raise ValueError("teacher training rows are empty")
    seen: set[str] = set()
    sources: Counter = Counter()
    excluded = excluded or set()
    for index, row in enumerate(rows, 1):
        row_id = str(row.get("id", ""))
        if not row_id or row_id in seen:
            raise ValueError(f"training row {index} has a missing or duplicate id")
        seen.add(row_id)
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) != 2:
            raise ValueError(f"{row_id}: training rows must have exactly one user and one assistant message")
        if messages[0].get("role") != "user" or messages[1].get("role") != "assistant":
            raise ValueError(f"{row_id}: message roles must be user then assistant")
        prompt = str(messages[0].get("content", ""))
        target = str(messages[1].get("content", ""))
        if not prompt.startswith("Conversation so far:") or "\nLetters: " not in prompt or not target.strip():
            raise ValueError(f"{row_id}: malformed prompt or target")
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        if meta.get("split") != "train" or not meta.get("source") or not meta.get("letters"):
            raise ValueError(f"{row_id}: meta needs source, split=train and letters")
        if letters_for(target) != str(meta["letters"]):
            raise ValueError(f"{row_id}: meta letters do not match the assistant target")
        if "\nLetters: " + str(meta["letters"]) not in prompt:
            raise ValueError(f"{row_id}: prompt letters do not match meta letters")
        seed = ReplySeed(
            source=str(meta.get("source", "")),
            license_name=str(meta.get("license", "")),
            group=str(meta.get("group", "")),
            dialogue_id=str(meta.get("dialogue_id", "")),
            turn_index=int(meta.get("turn_index", -1)),
            scenario_group=str(meta.get("scenario_group", "")),
            speaker_role=str(meta.get("speaker_role", "")),
            history=(),
            original_target="",
            key=row_id,
        )
        if dialogue_is_excluded(seed, excluded):
            raise ValueError(f"{row_id}: row comes from an excluded dialogue")
        sources[str(meta["source"])] += 1
    return {"rows": len(rows), "sources": counter_dict(sources)}


def file_info(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    rows = 0
    if target.suffix == ".jsonl":
        with open(target, "rb") as handle:
            rows = sum(1 for line in handle if line.strip())
    return {"path": target.name, "rows": rows, "bytes": target.stat().st_size, "sha256": sha256_file(target)}


def counter_dict(counter: Counter) -> dict[str, int]:
    return {str(key): int(counter[key]) for key in sorted(counter)}
