"""Loopback HTTP server for the offline AAC screen."""

# ruff: noqa: T201
import argparse
import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from competition.initials.evaluation.memory import MemoryStore

from .controller import AACController, ContractViolation
from .decoder import ExactBeamDecoder, HybridDecoder, LlamaCppDecoder, StubDecoder

STATIC_DIR = Path(__file__).parent / "static"


class AACHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        controller: AACController,
        system_say: bool = False,
        inference_label: str = "live local inference",
    ) -> None:
        self.controller = controller
        self.system_say = system_say
        self.inference_label = inference_label
        self.timing_events: list[dict[str, Any]] = []
        self.timing_lock = threading.Lock()
        self.workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="aac-decode")
        super().__init__(address, AACRequestHandler)

    def timing_reset(self) -> None:
        with self.timing_lock:
            self.timing_events = []

    def timing_event(self, body: dict[str, Any]) -> dict[str, Any]:
        event = {
            "kind": str(body.get("kind", "")),
            "details": body.get("details") if isinstance(body.get("details"), dict) else {},
            "client_time": float(body.get("client_time", 0.0) or 0.0),
            "server_time": time.time(),
            "server_monotonic": time.monotonic(),
        }
        if not event["kind"]:
            raise ValueError("timing event kind is empty")
        with self.timing_lock:
            self.timing_events.append(event)
            event["sequence"] = len(self.timing_events)
        return dict(event)

    def timing_snapshot(self) -> dict[str, Any]:
        with self.timing_lock:
            return {"events": [dict(event) for event in self.timing_events], "server_monotonic": time.monotonic()}

    def server_close(self) -> None:
        self.workers.shutdown(wait=False, cancel_futures=True)
        super().server_close()


def _json_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    try:
        length = int(handler.headers.get("Content-Length", "0"))
    except ValueError as error:
        raise ValueError("Content-Length must be an integer") from error
    if length > 64_000:
        raise ValueError("request body is too large")
    raw = handler.rfile.read(length)
    if not raw:
        return {}
    try:
        value = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError("request body must be JSON") from error
    if not isinstance(value, dict):
        raise ValueError("request body must be a JSON object")
    return value


class AACRequestHandler(BaseHTTPRequestHandler):
    server: AACHTTPServer

    def log_message(self, *_args: Any) -> None:
        pass

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, document: dict[str, Any], status: int = 200) -> None:
        self._send(status, json.dumps(document, ensure_ascii=False).encode("utf-8"), "application/json")

    def _snapshot(self) -> dict[str, Any]:
        state = self.server.controller.snapshot()
        state["speech"]["backend"] = "system-say" if self.server.system_say else "browser"
        state["runtime"] = {"inference": self.server.inference_label, "network": "loopback only"}
        return state

    def _finish_action(self, action: Any) -> None:
        try:
            result = action()
        except (ValueError, IndexError, ContractViolation) as error:
            self._send_json({"ok": False, "error": str(error), "state": self._snapshot()}, status=400)
            return
        document = {"ok": True, "state": self._snapshot()}
        if result is not None:
            document["result"] = result
        self._send_json(document)

    def do_GET(self) -> None:
        if self.path in {"/", "/index.html"}:
            self._send(200, (STATIC_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if self.path == "/aac.js":
            self._send(200, (STATIC_DIR / "aac.js").read_bytes(), "text/javascript; charset=utf-8")
            return
        if self.path == "/aac.css":
            self._send(200, (STATIC_DIR / "aac.css").read_bytes(), "text/css; charset=utf-8")
            return
        if self.path == "/api/state":
            self._send_json({"ok": True, "state": self._snapshot()})
            return
        if self.path == "/api/timing":
            self._send_json({"ok": True, "timing": self.server.timing_snapshot()})
            return
        self._send_json({"ok": False, "error": "not found"}, status=404)

    def do_POST(self) -> None:
        try:
            body = _json_body(self)
        except ValueError as error:
            self._send_json({"ok": False, "error": str(error)}, status=400)
            return
        controller = self.server.controller
        if self.path == "/api/letters":
            self._finish_action(lambda: controller.type_letters(str(body.get("text", ""))))
        elif self.path == "/api/partner":
            self._finish_action(lambda: controller.add_partner_turn(str(body.get("text", ""))))
        elif self.path in {"/api/expand", "/api/deep"}:
            deep = self.path == "/api/deep" or bool(body.get("deep"))
            self._finish_action(lambda: self._start_decode(controller, deep))
        elif self.path == "/api/repair":
            self._finish_action(lambda: self._start_repair(controller, bool(body.get("deep"))))
        elif self.path == "/api/interrupt":
            self._finish_action(lambda: controller.interrupt_pending())
        elif self.path == "/api/reset":
            self._finish_action(lambda: controller.reset_conversation())
        elif self.path == "/api/select":
            self._finish_action(lambda: controller.select_choice(int(body.get("index", -1))))
        elif self.path == "/api/reject":
            self._finish_action(lambda: controller.reject_choice(int(body.get("index", -1))))
        elif self.path == "/api/draft":
            self._finish_action(lambda: controller.edit_draft(str(body.get("text", ""))))
        elif self.path == "/api/lock":
            self._finish_action(lambda: controller.toggle_lock(int(body.get("index", -1))))
        elif self.path == "/api/speak":
            self._finish_action(lambda: self._speak(controller))
        elif self.path == "/api/memory/save":
            self._finish_action(
                lambda: controller.save_memory(
                    str(body.get("text", "")),
                    kind=str(body.get("kind", "phrase")),
                    this_turn_only=bool(body.get("this_turn_only")),
                )
            )
        elif self.path == "/api/memory/delete":
            self._finish_action(lambda: controller.delete_memory(str(body.get("id", ""))))
        elif self.path == "/api/timing/reset":
            self.server.timing_reset()
            self._send_json({"ok": True})
        elif self.path == "/api/timing/event":
            try:
                event = self.server.timing_event(body)
            except ValueError as error:
                self._send_json({"ok": False, "error": str(error)}, status=400)
            else:
                self._send_json({"ok": True, "event": event})
        else:
            self._send_json({"ok": False, "error": "not found"}, status=404)

    def _start_decode(self, controller: AACController, deep: bool) -> int:
        request_id = controller.begin_request(mode="deep" if deep else "fast")
        self.server.workers.submit(controller.execute_request, request_id)
        return request_id

    def _start_repair(self, controller: AACController, deep: bool) -> int:
        request_id = controller.begin_repair(deep=deep)
        self.server.workers.submit(controller.execute_request, request_id)
        return request_id

    def _speak(self, controller: AACController) -> str:
        text = controller.speak()
        if self.server.system_say:
            subprocess.Popen(["say", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return text


def build_controller(
    model_url: str,
    model: str,
    memory_file: Path,
    profile: str,
    stub: bool = False,
    exact_model_dir: Path | None = None,
) -> AACController:
    sampled = StubDecoder() if stub else LlamaCppDecoder(model_url, model)
    exact = ExactBeamDecoder(exact_model_dir) if exact_model_dir is not None else None
    decoder = sampled if exact is None else HybridDecoder(sampled, exact)
    return AACController(decoder, MemoryStore(memory_file), profile=profile)


def make_server(
    host: str,
    port: int,
    controller: AACController,
    system_say: bool = False,
    inference_label: str = "live local inference",
) -> AACHTTPServer:
    return AACHTTPServer((host, port), controller, system_say=system_say, inference_label=inference_label)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the offline first-letter AAC screen")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model-url", default="http://127.0.0.1:8899")
    parser.add_argument("--model", default="gguf")
    parser.add_argument("--memory-file", type=Path, default=Path(".aac-memory.json"))
    parser.add_argument("--profile", default="default")
    parser.add_argument("--stub-demo", action="store_true", help="use deterministic recorded-style outputs")
    parser.add_argument("--exact-model-dir", type=Path, help="optional local merged checkpoint for exact deep search")
    parser.add_argument(
        "--system-say", action="store_true", help="speak through the host say command instead of browser speech"
    )
    args = parser.parse_args()
    controller = build_controller(
        args.model_url,
        args.model,
        args.memory_file,
        args.profile,
        stub=args.stub_demo,
        exact_model_dir=args.exact_model_dir,
    )
    inference_label = (
        "RECORDED OUTPUTS - deterministic demonstration, not live inference"
        if args.stub_demo
        else "live local inference"
    )
    server = make_server(args.host, args.port, controller, system_say=args.system_say, inference_label=inference_label)
    host, port = server.server_address[:2]
    print(f"AAC app listening on http://{host}:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
