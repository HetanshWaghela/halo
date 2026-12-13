"""Small OpenAI-compatible chat client using only the standard library."""

import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .deadline import reject_evaluation_deadline_passed, timeout_before_deadline


class ChatServerError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None, transient: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.transient = transient


class ChatClient:
    def __init__(self, base_url: str, timeout: float = 300.0, deadline: float | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.deadline = deadline
        if self.base_url.endswith("/chat/completions"):
            self.completions_url = self.base_url
        elif self.base_url.endswith("/v1"):
            self.completions_url = self.base_url + "/chat/completions"
        else:
            self.completions_url = self.base_url + "/v1/chat/completions"

    def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.completions_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            reject_evaluation_deadline_passed(self.deadline, "server request")
            request_timeout = timeout_before_deadline(self.timeout, self.deadline)
            with urllib.request.urlopen(request, timeout=request_timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            transient = error.code in {408, 425, 429, 500, 502, 503, 504}
            raise ChatServerError(
                f"server returned HTTP {error.code}: {body[:1000]}", status=error.code, transient=transient
            ) from error
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            reason = getattr(error, "reason", error)
            raise ChatServerError(f"server request failed: {reason}", transient=True) from error

    def chat_batch(self, payloads: list[dict[str, Any]], workers: int) -> list[dict[str, Any]]:
        if not payloads:
            return []
        workers = max(1, min(workers, len(payloads)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self.chat_completion, payloads))


def completion_choices(response: dict[str, Any]) -> list[Any]:
    choices = response.get("choices")
    if not isinstance(choices, list):
        raise RuntimeError("server response has no choices list")
    return choices


def completion_choice_text(choice: Any) -> str:
    message = choice.get("message", {}) if isinstance(choice, dict) else {}
    content = message.get("content", "")
    if isinstance(content, list):
        content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return str(content).strip()


def completion_texts(response: dict[str, Any]) -> list[str]:
    return [completion_choice_text(choice) for choice in completion_choices(response)]


def server_root(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1/chat/completions"):
        return base[: -len("/v1/chat/completions")]
    if base.endswith("/chat/completions"):
        return base[: -len("/chat/completions")]
    if base.endswith("/v1"):
        return base[: -len("/v1")]
    return base


def models_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return base + "/models"
    if base.endswith("/chat/completions"):
        return base[: -len("/chat/completions")] + "/models"
    return base + "/v1/models"
