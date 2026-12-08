"""OpenAI-compatible client helpers for the fewkeys integration."""

import json
import urllib.error
import urllib.request
from typing import Any

try:
    from ...common.letters import letters_for
    from ...common.prompt import build_prompt
    from ...evaluation.scoring import rank_draws
    from ...evaluation.text_units import normalize_words
except (ImportError, ValueError):
    from common.letters import letters_for
    from common.prompt import build_prompt
    from evaluation.scoring import rank_draws
    from evaluation.text_units import normalize_words

DRAW_COUNT = 4
TEMPERATURE = 0.7
TOP_P = 0.9
MAX_TOKENS = 40
SEED = 42
APOSTROPHE_CHARS = {"'", "\u2018", "\u2019", "\u02bc"}


def typed_letters(text: str) -> str:
    """Convert fewkeys input to the spaced letter line used in training rows."""
    head = (text or "").split("/", 1)[0].strip().lower()
    if not head:
        raise ValueError("type at least one letter")
    if any(char.isspace() for char in head):
        tokens = [token for token in head.split() if token not in APOSTROPHE_CHARS]
    else:
        tokens = []
        digits = []
        for char in head:
            if char.isdecimal():
                digits.append(char)
                continue
            if digits:
                tokens.append("".join(digits))
                digits = []
            if not char.isspace() and char not in APOSTROPHE_CHARS:
                tokens.append(char)
        if digits:
            tokens.append("".join(digits))
    if not tokens:
        raise ValueError("type at least one letter")
    return " ".join(tokens)


def history_from_context(context: list[str]) -> list[tuple[str, str]]:
    """Map fewkeys turn labels to the fixed writer labels used in training rows."""
    history: list[tuple[str, str]] = []
    for item in context:
        speaker, separator, text = str(item).partition(":")
        if not separator:
            continue
        label = speaker.strip().lower()
        if label in {"them", "a"}:
            mapped = "A"
        elif label in {"me", "b"}:
            mapped = "B"
        else:
            continue
        text = text.strip()
        if text:
            history.append((mapped, text))
    return history


def exact_prompt(typed_input: str, context: list[str]) -> str:
    return build_prompt(history_from_context(context), typed_letters(typed_input))


def _completion_texts(response: dict[str, Any]) -> list[str]:
    choices = response.get("choices")
    if not isinstance(choices, list):
        raise RuntimeError("server response has no choices list")
    texts = []
    for choice in choices:
        message = choice.get("message", {}) if isinstance(choice, dict) else {}
        texts.append(str(message.get("content", "")).strip())
    return texts


class InitialsClient:
    """Minimal chat-completions client with the integration's fixed sampling settings."""

    openai_compatible = True

    def __init__(
        self,
        base_url: str,
        model: str,
        draws: int = DRAW_COUNT,
        timeout: float = 180.0,
        seed: int = SEED,
    ) -> None:
        if not model or model == "auto":
            raise ValueError("--model must name the model served by llama-server")
        if draws < 1:
            raise ValueError("--draws must be positive")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.draws = draws
        self.timeout = timeout
        self.seed = seed
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @property
    def completions_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return self.base_url + "/chat/completions"
        return self.base_url + "/v1/chat/completions"

    def prepare_prompt(self, typed_input: str, context: list[str], **_kwargs: Any) -> str:
        return exact_prompt(str(typed_input), list(context))

    def matches_letters(self, candidate: str, typed_input: str, keywords: list[str]) -> bool:
        if letters_for(candidate) != typed_letters(typed_input):
            return False
        words = normalize_words(candidate).split()
        return all(any(word.startswith(keyword) for word in words) for keyword in keywords)

    def generate(self, prompt: str, temperature: float = TEMPERATURE, schema: Any = None) -> str:
        letters = prompt.rsplit("\nLetters: ", 1)[-1].strip()
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "n": self.draws,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_tokens": MAX_TOKENS,
            "seed": self.seed,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.completions_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                document = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"server returned HTTP {error.code}: {body[:500]}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"server request failed: {error.reason}") from error
        ranked = rank_draws(_completion_texts(document), letters)
        return "\n".join(row["text"] for row in ranked)
