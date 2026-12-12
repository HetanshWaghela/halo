"""Decoder backends for the local AAC application."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from competition.initials.common.letters import letters_for
from competition.initials.common.prompt import build_prompt
from competition.initials.evaluation.client import ChatClient
from competition.initials.evaluation.decoding import letters_match, max_tokens_for_letters
from competition.initials.evaluation.letter_fsa import LetterFSA
from competition.initials.evaluation.llama_sampling import laptop_payload, rank_laptop_response
from competition.initials.evaluation.memory import apply_memory_bonus, memory_prompt, search_word_bonuses
from competition.initials.evaluation.repair import exact_alpha_slots

FAST_DRAWS = 8
DEEP_DRAWS = 32
DEEP_BEAM_WIDTH = 32


class DeepSearchUnavailable(RuntimeError):
    """No local exact-search backend was configured."""


@dataclass(frozen=True)
class DecodeRequest:
    letters: str
    context: tuple[tuple[str, str], ...]
    memory_entries: tuple[dict[str, Any], ...]
    draws: int
    mode: str
    seed: int
    exact_alpha: frozenset[int] = frozenset()


class LlamaCppDecoder:
    """Constrained batched sampling through a loopback llama.cpp server."""

    def __init__(
        self,
        base_url: str,
        model: str = "gguf",
        fast_draws: int = FAST_DRAWS,
        deep_draws: int = DEEP_DRAWS,
        temperature: float = 0.7,
        top_p: float = 0.9,
        memory_bonus: float = 2.0,
        timeout: float = 180.0,
    ) -> None:
        self.client = ChatClient(base_url, timeout=timeout)
        self.model = model
        self.fast_draws = fast_draws
        self.deep_draws = deep_draws
        self.temperature = temperature
        self.top_p = top_p
        self.memory_bonus = memory_bonus

    def generate(self, request: DecodeRequest) -> dict[str, Any]:
        prompt = build_prompt(list(request.context), request.letters)
        entries = list(request.memory_entries)
        if entries:
            prompt = memory_prompt(prompt, entries, request.letters)
        draws = self.deep_draws if request.mode == "deep" else self.fast_draws
        row = {"prompt": prompt, "letters": request.letters}
        payload = laptop_payload(row, self.model, request.seed, "sample-grammar", draws, self.temperature, self.top_p)
        response = self.client.chat_completion(payload)
        ranked, ranking = rank_laptop_response(response, request.letters, "sample-grammar")
        if ranking != "seqlogprob":
            raise RuntimeError("llama.cpp did not return token-aligned sequence logprobs")
        candidates = [dict(row) for row in ranked if letters_match(str(row.get("text", "")), request.letters)]
        if entries and self.memory_bonus:
            candidates = apply_memory_bonus(candidates, request.letters, entries, self.memory_bonus)
        return {
            "candidates": candidates,
            "algorithm": "sampled-grammar-deep" if request.mode == "deep" else "sampled-grammar-fast",
            "ranking": ranking,
            "draws": draws,
        }


class ExactBeamDecoder:
    """Optional exact constrained search over a local merged checkpoint directory."""

    def __init__(self, model_dir: Path, device: str = "cpu", beam_width: int = DEEP_BEAM_WIDTH) -> None:
        self.model_dir = Path(model_dir)
        self.device = device
        self.beam_width = beam_width
        self._loaded: tuple[Any, Any, Any] | None = None

    def _load(self) -> tuple[Any, Any, Any]:
        if self._loaded is not None:
            return self._loaded
        if not self.model_dir.is_dir():
            raise DeepSearchUnavailable(f"exact-search model directory does not exist: {self.model_dir}")
        try:
            import torch  # noqa: PLC0415 - optional local backend dependency
            from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415
        except ImportError as error:
            raise DeepSearchUnavailable("exact search needs local torch and transformers installations") from error
        tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
        try:
            model = AutoModelForImageTextToText.from_pretrained(
                self.model_dir,
                local_files_only=True,
                dtype=torch.bfloat16 if self.device == "cpu" else None,
            )
        except Exception:
            from transformers import AutoModelForCausalLM  # noqa: PLC0415 - model-class fallback

            model = AutoModelForCausalLM.from_pretrained(self.model_dir, local_files_only=True)
        model = model.to(self.device)
        model.eval()
        fsa = LetterFSA(tokenizer)
        self._loaded = (tokenizer, model, fsa)
        return self._loaded

    def generate(self, request: DecodeRequest) -> dict[str, Any]:
        try:
            tokenizer, model, fsa = self._load()
        except Exception as error:
            if isinstance(error, DeepSearchUnavailable):
                raise
            raise DeepSearchUnavailable(f"exact-search backend failed to load: {error}") from error
        prompt = build_prompt(list(request.context), request.letters)
        entries = list(request.memory_entries)
        if entries:
            prompt = memory_prompt(prompt, entries, request.letters)
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = tokenizer.encode(rendered, add_special_tokens=False)
        try:
            from competition.initials.evaluation.beam_search import constrained_beam_search  # noqa: PLC0415
        except ImportError as error:
            raise DeepSearchUnavailable("exact search needs the local torch-backed search module") from error
        exact_slots = exact_alpha_slots(request.letters, set(request.exact_alpha))
        bonuses = search_word_bonuses(request.letters, entries, 2.0) if entries else ()
        candidates, stats = constrained_beam_search(
            model,
            tokenizer,
            prompt_ids,
            request.letters,
            self.beam_width,
            max_tokens_for_letters(request.letters),
            fsa=fsa,
            device=self.device,
            return_stats=True,
            exact_slots=exact_slots,
            word_bonuses=bonuses,
        )
        rows = [
            {
                "text": candidate.text,
                "votes": 1,
                "letter_fit": 0,
                "first_draw": index,
                "seqlogprob": float(candidate.logprob),
                "model_logprob": float(
                    candidate.model_logprob if candidate.model_logprob is not None else candidate.logprob
                ),
                "memory_matches": list(candidate.memory_matches),
            }
            for index, candidate in enumerate(candidates)
        ]
        return {
            "candidates": rows,
            "algorithm": "exact-beam",
            "ranking": "seqlogprob",
            "draws": 0,
            "beam": {"beam_width": self.beam_width, **stats},
        }


class HybridDecoder:
    """Use exact search for deep requests when configured, otherwise high-draw constrained sampling."""

    def __init__(self, sampled: Any, exact: Any | None = None) -> None:
        self.sampled = sampled
        self.exact = exact

    def generate(self, request: DecodeRequest) -> dict[str, Any]:
        if request.mode == "deep" and self.exact is not None:
            try:
                return self.exact.generate(request)
            except DeepSearchUnavailable:
                pass
        result = self.sampled.generate(request)
        if request.mode == "deep" and self.exact is None:
            result["exact_backend"] = "not-configured"
        return result


_WORD_CHOICES = {
    "a": ("ask", "answer", "add"),
    "b": ("be", "bring", "borrow"),
    "c": ("can", "come", "check"),
    "d": ("do", "drink", "drive"),
    "e": ("eat", "email", "enter"),
    "f": ("feel", "find", "finish"),
    "g": ("give", "get", "go"),
    "h": ("have", "help", "hold"),
    "i": ("I", "imagine", "indeed"),
    "j": ("just", "join", "jump"),
    "k": ("keep", "know", "kindly"),
    "l": ("like", "let", "look"),
    "m": ("me", "make", "move"),
    "n": ("need", "now", "note"),
    "o": ("okay", "open", "offer"),
    "p": ("please", "put", "phone"),
    "q": ("quickly", "quietly", "question"),
    "r": ("really", "remember", "ring"),
    "s": ("some", "see", "speak"),
    "t": ("the", "take", "tell"),
    "u": ("understand", "use", "undo"),
    "v": ("very", "visit", "verify"),
    "w": ("water", "want", "wait"),
    "x": ("xray", "xerox", "xenon"),
    "y": ("you", "yes", "yet"),
    "z": ("zero", "zip", "zoom"),
}


def _alpha_symbol(symbol: str) -> bool:
    return bool(symbol) and symbol[0].isalpha()


def _stub_word(symbol: str, variant: int, exact: bool) -> str:
    if not _alpha_symbol(symbol):
        return symbol
    if len(symbol) > 1:
        if exact:
            return symbol
        stems = (symbol, symbol + "llo" if symbol == "he" else symbol + "en", symbol + "ing")
        return stems[variant % len(stems)]
    choices = _WORD_CHOICES.get(symbol.casefold())
    if choices is None:
        return symbol.casefold() + ("one", "two", "three")[variant % 3]
    return choices[variant % len(choices)]


def _join_tokens(tokens: list[str]) -> str:
    text = " ".join(tokens)
    for mark in (".", ",", "?", "!", ":", ";"):
        text = text.replace(" " + mark, mark)
    return text


_CANNED_DEMONSTRATIONS = {
    "i w s w": ("I want some water", "I want sparkling water", "I will sip water"),
    "i w w": ("I want water", "I will wait", "I want water"),
    "p h m": ("Please help me", "Please hold on", "Please hear me"),
}


class StubDecoder:
    """Deterministic letter-valid backend used in tests, demos and offline harness checks."""

    def generate(self, request: DecodeRequest) -> dict[str, Any]:
        remembered = ""
        for entry in request.memory_entries:
            text = str(entry.get("text", "")).strip()
            if text and request.letters == letters_for(text):
                remembered = text
                break
        candidates = []
        symbols = request.letters.split()
        for variant in range(6):
            words = []
            alpha_ordinal = -1
            for symbol in symbols:
                if _alpha_symbol(symbol):
                    alpha_ordinal += 1
                    exact = alpha_ordinal in request.exact_alpha
                else:
                    exact = False
                words.append(_stub_word(symbol, variant, exact))
            text = _join_tokens(words)
            canned = _CANNED_DEMONSTRATIONS.get(request.letters, ())
            if variant < len(canned):
                text = canned[variant]
            if variant == 0 and remembered:
                text = remembered
            candidates.append(
                {
                    "text": text,
                    "votes": max(1, 6 - variant),
                    "letter_fit": 0,
                    "first_draw": variant,
                    "seqlogprob": -0.05 * (variant + 1),
                }
            )
        unique = []
        seen = set()
        for row in candidates:
            key = row["text"].casefold()
            if key not in seen and letters_match(str(row["text"]), request.letters):
                seen.add(key)
                unique.append(row)
        return {
            "candidates": unique,
            "algorithm": "stub-deep" if request.mode == "deep" else "stub-fast",
            "ranking": "seqlogprob",
            "draws": request.draws,
        }


def finite_seqlogprob(row: dict[str, Any]) -> bool:
    value = row.get("seqlogprob")
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(float(value))
