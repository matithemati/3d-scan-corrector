"""A pretend Meshy on this computer. Keeps what it was asked and answers like the real service."""

from __future__ import annotations

import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np

GOOD_KEY = "msy_stand_in_key_for_tests"


def glb(vertices: Any, faces: Any) -> bytes:
    import trimesh

    out = trimesh.Trimesh(np.asarray(vertices), np.asarray(faces), process=False).export(file_type="glb")
    assert isinstance(out, bytes)
    return out


class FakeMeshy:
    def __init__(self) -> None:
        self.models: list[bytes] = []  # handed out one after the other; the last one stays
        self.created: list[tuple[str, dict[str, Any]]] = []
        self.deleted: list[str] = []
        self.problems: list[tuple[int, str]] = []  # answered first, as status and code
        self.outcome = "SUCCEEDED"
        self.file_url: str | None = None
        self.keys_at_files: list[str | None] = []
        self.credits = 100
        self.asked: dict[str, int] = {}
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def _send(self, status: int, body: bytes, kind: str = "application/json") -> None:
                self.send_response(status)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(body)))
                self.send_header("retry-after", "0")
                self.end_headers()
                self.wfile.write(body)

            def _say(self, status: int, body: Any) -> None:
                self._send(status, json.dumps(body).encode())

            def _refused(self) -> bool:
                if self.headers.get("authorization") != f"Bearer {GOOD_KEY}":
                    self._say(
                        401, {"type": "authentication_error", "code": "api_key_invalid", "message": "no"}
                    )
                elif fake.problems:
                    status, code = fake.problems.pop(0)
                    self._say(status, {"type": "error", "code": code, "message": "no"})
                else:
                    return False
                return True

            def do_GET(self) -> None:
                if self.path.startswith("/files/"):
                    fake.keys_at_files.append(self.headers.get("authorization"))
                    self._send(
                        200, fake.models[min(int(self.path[7:]), len(fake.models) - 1)], "model/gltf-binary"
                    )
                elif self._refused():
                    pass
                elif self.path == "/openapi/v2/balance":
                    self._say(200, {"balance": fake.credits})
                else:
                    self._say(200, fake.task(self.path.rsplit("/", 1)[1]))

            def do_POST(self) -> None:
                request = json.loads(self.rfile.read(int(self.headers["content-length"])))
                if not self._refused():
                    fake.created.append((self.path.rsplit("/", 1)[1], request))
                    self._say(202, fake.task(f"task-{len(fake.created) - 1}"))

            def do_DELETE(self) -> None:
                if not self._refused():
                    fake.deleted.append(self.path.rsplit("/", 1)[1])
                    self._send(204, b"")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def task(self, name: str) -> dict[str, Any]:
        """Waiting when created, half done the first time someone asks, then finished."""
        times = self.asked[name] = self.asked.get(name, -1) + 1
        out: dict[str, Any] = {"id": name, "status": "PENDING", "progress": 0, "output": None}
        if times == 1:
            out |= {"status": "IN_PROGRESS", "progress": 50}
        elif times > 1 and self.outcome == "SUCCEEDED":
            number = name.split("-")[1]
            url = self.file_url or f"{self.url}/files/{number}"
            out |= {"status": "SUCCEEDED", "progress": 100, "consumed_credits": 20}
            out["output"] = {"model_urls": {"glb": url}}
        elif times > 1:
            out |= {"status": "FAILED", "task_error": {"type": "task_error", "code": self.outcome}}
        return out

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def picture(request: dict[str, Any], number: int = 0) -> np.ndarray:
    """What was sent."""
    import base64

    from PIL import Image

    url = request["image_url"] if "image_url" in request else request["image_urls"][number]
    head, data = url.split(",", 1)
    assert head == "data:image/png;base64"
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(data))))


if __name__ == "__main__":
    fake = FakeMeshy()
    print(fake.url, flush=True)
    sys.stdin.read()  # until the test ends
