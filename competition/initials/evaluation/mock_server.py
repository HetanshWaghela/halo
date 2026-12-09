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
        elif self.path == "/server_info":
            self._send(200, {"version": "0.0-test", "vllm_env": {"VLLM_HALO_PATCHES": "0.0-test|mock"}})
        elif self.path == "/version":
            self._send(200, {"version": "0.0-test"})
        elif self.path == "/debug/requests":
            with self.state.lock:
                self._send(200, {"requests": self.state.requests})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except json.JSONDecodeError:
            self._send(400, {"error": "invalid JSON"})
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
        response = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": 0,
            "model": str(payload.get("model", "mock")),
            "choices": [
                {
                    "index": index,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
                for index, text in enumerate(texts)
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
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
