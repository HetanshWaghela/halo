"""Deterministic stand-in server for tests of the evaluation path."""

# ruff: noqa: T201
import argparse
import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

_WORDS = {
    "a": ["answer", "ask", "am"],
    "b": ["bathroom", "bring", "be"],
    "c": ["can", "come", "call"],
    "d": ["do", "drink", "don't"],
    "e": ["eat", "everything", "enough"],
    "f": ["find", "feel", "for"],
    "g": ["go", "get", "good"],
    "h": ["have", "help", "home"],
    "i": ["I", "need", "is"],
    "j": ["just", "join", "jump"],
    "k": ["keep", "know", "kind"],
    "l": ["like", "look", "later"],
    "m": ["me", "more", "my"],
    "n": ["need", "now", "not"],
    "o": ["okay", "open", "on"],
    "p": ["please", "put", "phone"],
    "q": ["quickly", "quiet", "question"],
    "r": ["ready", "rest", "right"],
    "s": ["some", "see", "store"],
    "t": ["to", "the", "that"],
    "u": ["use", "up", "understand"],
    "v": ["very", "visit", "voice"],
    "w": ["water", "we", "with"],
    "x": ["exactly", "extra", "exit"],
    "y": ["you", "yes", "your"],
    "z": ["zero", "zip", "zoom"],
}

_FIXTURES = {
    "i h t g t t b": [
        "I have to go to the bathroom.",
        "I have to go to the store.",
        "I have to get to the bathroom.",
        "I have to go to the bathroom.",
        "I have to go to the bank.",
        "I have to go to the bathroom.",
        "I have to go to the store.",
        "I have to go to the bathroom.",
    ],
    "i h t g t t z": [
        "I have to go to the zoo.",
        "I have to go to the zoo.",
        "I have to go to the zoo.",
        "I have to go to the zoo.",
        "I have to go to the zoo.",
        "I have to go to the zoo.",
        "I have to go to the zoo.",
        "I have to go to the zoo.",
    ],
    "i h t g t t v": [
        "I have to go to the vest.",
        "i have to go to the vest?",
        "I have to go to the valley.",
        "I have to go to the valley.",
        "I have to go to the vest.",
        "I have to go to the valley.",
        "I have to go to the valley.",
        "I have to go to the valley.",
    ],
    "c i h s w": [
        "Can I have some water?",
        "Can I have some water?",
        "Can I have some soup?",
        "Can I have some water?",
        "Can I have some water?",
        "I can have some water.",
        "Can I have some water?",
        "Can I have some soup?",
    ],
}

_FIXED_TOTAL_LOGPROBS = {
    "I have to go to the bathroom.": -2.0,
    "I have to get to the bathroom.": -1.4,
    "I have to go to the bank.": -1.9,
    "Can I have some water?": -1.1,
    "Can I have some soup?": -1.8,
    "I can have some water.": -2.3,
}

END_OF_TURN_TOKEN = 256
END_OF_TURN_LOGPROB = -0.25
_FIXED_SAMPLE_TOTAL_LOGPROBS = {
    **{text: value + END_OF_TURN_LOGPROB for text, value in _FIXED_TOTAL_LOGPROBS.items()},
    "I have to go to the vest.": -3.0,
    "i have to go to the vest?": -2.8,
    "I have to go to the valley.": -3.2,
}


def _tokenize(text: str) -> list[int]:
    return [ord(char) for char in text]


def _render_prompt(messages: list[dict[str, Any]]) -> str:
    rendered = "".join(f"<{message.get('role', 'user')}>\n{message.get('content', '')}\n" for message in messages)
    return rendered + "<assistant>\n"


def _candidate_suffix(prompt: str) -> str:
    matches = [text for text in _FIXED_TOTAL_LOGPROBS if prompt.endswith(text)]
    if matches:
        return max(matches, key=len)
    return prompt


def _position_logprob(token_id: int, value: float) -> dict[str, dict[str, float]]:
    return {str(token_id): {"logprob": value, "rank": 1, "decoded_token": chr(token_id)}}


def _chat_token_ids(text: str) -> list[int]:
    return [*_tokenize(text), END_OF_TURN_TOKEN]


def _chat_logprobs(text: str) -> dict[str, Any]:
    token_ids = _chat_token_ids(text)
    total = _FIXED_SAMPLE_TOTAL_LOGPROBS.get(text, -0.08 * len(token_ids))
    content_tokens = token_ids[:-1]
    content_value = (total - END_OF_TURN_LOGPROB) / len(content_tokens)
    values = [content_value] * len(content_tokens) + [END_OF_TURN_LOGPROB]
    content = []
    for token_id, value in zip(token_ids, values, strict=True):
        end_of_turn = token_id == END_OF_TURN_TOKEN
        content.append(
            {
                "token": "<turn|>" if end_of_turn else chr(token_id),
                "logprob": value,
                "bytes": [] if end_of_turn else list(chr(token_id).encode("utf-8")),
                "top_logprobs": [],
            }
        )
    return {"content": content}


def _completion_choice(prompt: str, index: int) -> dict[str, Any]:
    ids = _tokenize(prompt)
    suffix = _candidate_suffix(prompt)
    suffix_ids = _tokenize(suffix)
    desired = _FIXED_TOTAL_LOGPROBS.get(suffix, -0.1 * len(suffix_ids))
    positions: list[Any] = [None]
    first_suffix = len(ids) - len(suffix_ids)
    for position, token_id in enumerate(ids[1:], 1):
        value = -0.1
        if position == first_suffix:
            value = desired + 0.1 * (len(suffix_ids) - 1)
        elif position > first_suffix:
            value = -0.1
        positions.append(_position_logprob(token_id, value))
    return {
        "index": index,
        "text": ".",
        "finish_reason": "length",
        "prompt_token_ids": ids,
        "prompt_logprobs": positions,
        "token_ids": [46],
    }


def _chat_choice(index: int, text: str, payload: dict[str, Any]) -> dict[str, Any]:
    choice: dict[str, Any] = {
        "index": index,
        "message": {"role": "assistant", "content": text},
        "finish_reason": "stop",
    }
    if payload.get("return_token_ids"):
        choice["token_ids"] = _chat_token_ids(text)
    if payload.get("logprobs"):
        choice["logprobs"] = _chat_logprobs(text)
    return choice


def _letters_from_payload(payload: dict[str, Any]) -> str:
    try:
        content = payload["messages"][-1]["content"]
    except (KeyError, IndexError, TypeError):
        return ""
    marker = "\nLetters: "
    return str(content).rsplit(marker, 1)[1].strip() if marker in str(content) else ""


def _synthetic_sentence(letters: str, draw: int, seed: int, constrained: bool = False) -> str:
    words = []
    for position, symbol in enumerate(letters.split()):
        choices = _WORDS.get(symbol.lower())
        if constrained:
            choices = [
                choice for choice in choices or [] if "'" not in choice and choice[:1].lower() == symbol.lower()
            ]
        if choices:
            digest = hashlib.sha256(f"{seed}:{position}:{draw}:{symbol}".encode()).digest()
            words.append(choices[0] if constrained else choices[digest[0] % len(choices)])
        else:
            words.append(symbol)
    text = " ".join(words)
    return text[:1].upper() + text[1:] + "." if text else "No answer."


def draw_texts(payload: dict[str, Any]) -> list[str]:
    count = int(payload.get("n", 1) or 1)
    seed = int(payload.get("seed", 0) or 0)
    letters = _letters_from_payload(payload)
    if payload.get("structured_outputs", {}).get("regex"):
        return [_synthetic_sentence(letters, index, seed, constrained=True) for index in range(count)]
    fixture = _FIXTURES.get(letters)
    if fixture:
        return [fixture[index % len(fixture)] for index in range(count)]
    return [_synthetic_sentence(letters, index, seed) for index in range(count)]


class MockState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []
        self.completion_requests: list[dict[str, Any]] = []
        self.logprobs_mode = "raw_logprobs"


class Handler(BaseHTTPRequestHandler):
    state = MockState()

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send(self, status: int, value: dict[str, Any]) -> None:
        data = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path.endswith("/v1/models") or self.path == "/v1/models":
            self._send(200, {"object": "list", "data": [{"id": "mock", "object": "model"}]})
        elif self.path.startswith("/server_info"):
            self._send(
                200,
                {
                    "version": "0.0-test",
                    "vllm_env": {"VLLM_HALO_PATCHES": "0.0-test|mock"},
                    "vllm_config": {"model_config": {"logprobs_mode": self.state.logprobs_mode}},
                },
            )
        elif self.path == "/version":
            self._send(200, {"version": "0.0-test"})
        elif self.path == "/debug/requests":
            with self.state.lock:
                self._send(200, {"requests": self.state.requests})
        else:
            self._send(404, {"error": "not found"})

    def _payload(self) -> dict[str, Any] | None:
        length = int(self.headers.get("Content-Length", "0"))
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except json.JSONDecodeError:
            self._send(400, {"error": "invalid JSON"})
            return None

    def _completion_response(self, payload: dict[str, Any]) -> None:
        prompts = payload.get("prompt", [])
        if isinstance(prompts, str):
            prompts = [prompts]
        choices = [_completion_choice(str(prompt), index) for index, prompt in enumerate(prompts)]
        prompt_tokens = sum(len(choice["prompt_token_ids"]) for choice in choices)
        response = {
            "id": "cmpl-mock",
            "object": "text_completion",
            "created": 0,
            "model": str(payload.get("model", "mock")),
            "choices": choices,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": len(choices),
                "total_tokens": prompt_tokens + len(choices),
            },
        }
        self._send(200, response)

    def do_POST(self) -> None:
        payload = self._payload()
        if payload is None:
            return
        if self.path.endswith("/completions") and not self.path.endswith("/chat/completions"):
            with self.state.lock:
                self.state.completion_requests.append(payload)
            self._completion_response(payload)
            return
        if not self.path.endswith("/chat/completions"):
            self._send(404, {"error": "not found"})
            return
        with self.state.lock:
            self.state.requests.append(payload)
        if payload.get("tools"):
            function = payload["tools"][0].get("function", {}) if payload.get("tools") else {}
            arguments = json.dumps({}, separators=(",", ":"))
            response = {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": 0,
                "model": str(payload.get("model", "mock")),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call-mock",
                                    "type": "function",
                                    "function": {"name": function.get("name", ""), "arguments": arguments},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
            self._send(200, response)
            return
        texts = draw_texts(payload)
        prompt_text = _render_prompt(payload.get("messages", []))
        prompt_count = len(_tokenize(prompt_text))
        completion_count = sum(len(_tokenize(text)) for text in texts)
        response = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": 0,
            "model": str(payload.get("model", "mock")),
            "choices": [_chat_choice(index, text, payload) for index, text in enumerate(texts)],
            "usage": {
                "prompt_tokens": prompt_count,
                "completion_tokens": completion_count,
                "total_tokens": prompt_count + completion_count,
            },
            "prompt_text": prompt_text,
            "prompt_token_ids": _tokenize(prompt_text),
        }
        self._send(200, response)


def serve(host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), Handler)
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic stand-in model server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = serve(args.host, args.port)
    print(f"listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
