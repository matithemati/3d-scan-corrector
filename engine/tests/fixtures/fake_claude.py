"""A stand-in for the Anthropic API, so that the real SDK can be tested without a key, a bill or a network.

`replies` are used up one by one. Each is a function of the request, or one of the ready-made ones below.
Run as a program it prints its address and answers the way a helpful Claude would, for the app's tests.
"""

import json
import sys
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

GOOD_KEY = "sk-ant-test-0123456789-good"
Reply = Callable[[dict[str, Any]], tuple[int, dict[str, Any]]]


def message(body: Any, stop: str = "end_turn", model: str | None = None, iterations: Any = None) -> Reply:
    def reply(request: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        data = body(request) if callable(body) else body
        text = data if isinstance(data, str) else json.dumps(data)
        return 200, {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": model or request["model"],
            "content": [{"type": "text", "text": text}] if text else [],
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {"input_tokens": 10_000, "output_tokens": 1_000, "iterations": iterations},
        }

    return reply


def error(status: int, kind: str, text: str = "no") -> Reply:
    return lambda _: (status, {"type": "error", "error": {"type": kind, "message": text}})


def fix(region: str, change: str, mm: float = 2.0, view: int = 1, **more: Any) -> dict[str, Any]:
    usual = {"side": "both", "reach": "normal", "confidence": "high", "spot": None}
    return (
        usual
        | {
            "region": region,
            "change": change,
            "mm": mm,
            "view": view,
            "reason": f"The {region} looks different.",
        }
        | more
    )


def plan(*fixes: dict[str, Any]) -> Reply:
    return message({"scores": [{"region": "nose", "score": 6, "note": "too short"}], "fixes": list(fixes)})


def marked_fix(change: str, mm: float = 3.0, view: int = 1, **more: Any) -> dict[str, Any]:
    usual = {"where": "whole", "reach": "normal", "confidence": "high", "spot": None}
    return usual | {"change": change, "mm": mm, "view": view, "reason": "This place looks different."} | more


def marked_plan(*fixes: dict[str, Any]) -> Reply:
    return message({"score": 4, "note": "too flat", "fixes": list(fixes)})


def pictures(request: dict[str, Any]) -> list[str]:
    blocks = request["messages"][0]["content"]
    return [b["source"]["data"] for b in blocks if b["type"] == "image"]


class FakeClaude:
    def __init__(self) -> None:
        self.replies: list[Reply] = []
        self.requests: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self.scan = ""  # what the scan looked like in the first view of the last plan
        self.always: Reply | None = None
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def _send(self, status: int, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.send_header("retry-after", "0")
                self.end_headers()
                self.wfile.write(data)

            def _allowed(self) -> bool:
                fake.headers.append({k.lower(): v for k, v in self.headers.items()})
                if self.headers.get("authorization") == f"Bearer {GOOD_KEY}":
                    return True
                self._send(*error(401, "authentication_error", "invalid key")({}))
                return False

            def do_GET(self) -> None:
                if self._allowed():
                    name = self.path.split("?")[0].removeprefix("/v1/models/")
                    known = {"type": "model", "id": name, "display_name": name}
                    self._send(200, known | {"created_at": "2026-01-01T00:00:00Z"})

            def do_POST(self) -> None:
                request = json.loads(self.rfile.read(int(self.headers["content-length"])))
                if not self._allowed():
                    return
                fake.requests.append(request)
                if '"fixes"' in json.dumps(request["output_config"]):
                    fake.scan = "".join(pictures(request)[1:2])
                reply = fake.replies.pop(0) if fake.replies else fake.always
                assert reply is not None, "one request more than expected"
                self._send(*reply(request))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def prefers(self, which: str) -> Reply:
        """Compares like someone who knows the answer: the version that looks like the plan's is "before"."""

        def verdict(request: dict[str, Any]) -> dict[str, str]:
            _, a, _ = pictures(request)[:3]
            letter = {True: {"before": "A", "after": "B"}, False: {"before": "B", "after": "A"}}
            closer = letter[a == self.scan].get(which, "same")
            return {"closer": closer, "reason": f"Version {closer} has the better nose."}

        return message(verdict)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


if __name__ == "__main__":
    fake = FakeClaude()

    def helpful(request: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        form = json.dumps(request["output_config"])
        if '"fixes"' not in form:
            return fake.prefers("after")(request)
        if '"scores"' not in form:
            return marked_plan(marked_fix("fuller"))(request)
        if "Tried before" in json.dumps(request["messages"]):
            return plan()(request)
        return plan(fix("jaw", "apart", 2.0), fix("chin", "apart"))(request)

    fake.always = helpful
    print(fake.url, flush=True)
    sys.stdin.read()  # until the test ends
