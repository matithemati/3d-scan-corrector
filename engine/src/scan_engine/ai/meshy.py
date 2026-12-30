"""Lets Meshy, a paid service, make a 3D model from pictures.

Every finished model is kept in the project under a name made from the pictures, and a task that was started
is written down at once. The same pictures are therefore never paid for twice, even after a cancelled job.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import numpy as np
from numpy.typing import NDArray

from ..geometry.mesh import Mesh
from .keys import meshy_stand_in, testing

API = "https://api.meshy.ai"
MODEL = "meshy-7.5"
CREDITS = 20  # for one shape without colours
MOST_PICTURES = 4
PATIENCE_S = 900.0
MOST_BYTES = 200_000_000
SETTINGS = {
    "ai_model": MODEL,
    "should_texture": False,
    "should_remesh": True,
    "target_polycount": 200_000,
    "target_formats": ["glb"],
}
log = logging.getLogger(__name__)


class MeshyError(Exception):
    """Meshy couldn't help. The message is shown to the user."""


_BY_CODE = {
    "plan_upgrade_required": "Meshy only lets paid plans use its API. Check your plan on meshy.ai.",
    "insufficient_credits": "There are not enough credits on your Meshy account.",
    "credit_limit_reached": "The credit limit set for this Meshy key is used up.",
    "scope_not_granted": "This Meshy key isn't allowed to make 3D models. Create a new one.",
}


def _explain(status: int, code: str) -> MeshyError:
    if code in _BY_CODE:
        return MeshyError(_BY_CODE[code])
    if status == 401:
        return MeshyError("Meshy didn't accept the API key. Check it in the settings.")
    if status == 402:
        return MeshyError("There are not enough credits on your Meshy account.")
    if status == 403:
        return MeshyError("Meshy declined these pictures.")
    if status == 429:
        return MeshyError("Meshy is busy with your other tasks. Try again in a few minutes.")
    if status >= 500:
        return MeshyError("Meshy has a problem at the moment. Try again later.")
    return MeshyError("Meshy didn't accept the request. Details are in the log.")


class Meshy:
    def __init__(self, key: str, folder: Path | None = None) -> None:
        base = meshy_stand_in()
        if base is None and testing():
            raise MeshyError("Meshy can't be reached. Check the internet connection.")
        self.folder = folder
        self.credits = 0  # spent by this object
        self._local = base
        self._http = httpx.Client(
            base_url=base or API,
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx.Timeout(60, connect=15),
        )

    def balance(self) -> int:
        """Credits left. Asking is free."""
        return int(self._ask("GET", "/openapi/v2/balance").get("balance", 0))

    def make(
        self, pictures: list[NDArray[np.uint8]], progress: Callable[[float], None] = lambda _p: None
    ) -> Mesh:
        """A model of what the pictures show: the front, then up to three other sides."""
        assert self.folder is not None and 0 < len(pictures) <= MOST_PICTURES
        files = [_png(p) for p in pictures]
        wish = json.dumps(SETTINGS, sort_keys=True).encode()
        name = hashlib.sha256(wish + b"".join(files)).hexdigest()[:24]
        self.folder.mkdir(exist_ok=True)
        model, note = self.folder / f"{name}.glb", self.folder / f"{name}.json"
        if model.exists():
            return read_glb(model.read_bytes())
        task = self._resume(note)
        if task is None:
            task = self._start(files)
            note.write_text(json.dumps({"id": task["id"]}), encoding="utf-8")
        try:
            task = self._wait(task, progress)
        except _Failed as e:
            note.unlink(missing_ok=True)  # not charged, so the next try may start afresh
            raise MeshyError(str(e)) from None
        data = self._download(str(task["output"]["model_urls"]["glb"]))
        mesh = read_glb(data)
        unfinished = model.with_suffix(".part")
        unfinished.write_bytes(data)
        unfinished.replace(model)
        note.unlink(missing_ok=True)
        self._forget(str(task["id"]))
        return mesh

    # ---- one task

    def _start(self, files: list[bytes]) -> dict[str, Any]:
        urls = [f"data:image/png;base64,{base64.b64encode(f).decode()}" for f in files]
        if len(urls) == 1:
            return self._ask("POST", "/openapi/v2/image-to-3d", SETTINGS | {"image_url": urls[0]})
        return self._ask("POST", "/openapi/v2/multi-image-to-3d", SETTINGS | {"image_urls": urls})

    def _resume(self, note: Path) -> dict[str, Any] | None:
        """The task that an interrupted job had started, if Meshy still has it."""
        try:
            task = str(json.loads(note.read_text(encoding="utf-8"))["id"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
        try:
            found = self._ask("GET", _task(task))
        except _Gone:
            return None
        return found if found.get("status") in ("PENDING", "IN_PROGRESS", "SUCCEEDED") else None

    def _wait(self, task: dict[str, Any], progress: Callable[[float], None]) -> dict[str, Any]:
        end = time.monotonic() + PATIENCE_S
        while True:
            status = task.get("status")
            if status == "SUCCEEDED":
                self.credits += int(task.get("consumed_credits") or 0)
                return task
            if status not in ("PENDING", "IN_PROGRESS"):
                error = task.get("task_error") or {}
                log.warning("Meshy task ended as %s (%s)", status, error.get("code"))
                refused = "moderation" in f"{error.get('type')} {error.get('code')}"
                if refused:
                    raise _Failed("Meshy declined these pictures.")
                raise _Failed("Meshy couldn't make a model of the pictures.")
            if time.monotonic() > end:
                raise MeshyError("Meshy is taking very long. Try again later; the task goes on and is kept.")
            progress(min(float(task.get("progress") or 0) / 100, 1.0))
            time.sleep(0.02 if self._local else 5)
            task = self._ask("GET", _task(str(task["id"])))

    def _forget(self, task: str) -> None:
        """Asks Meshy to delete its copy. The model is already here, so a failure changes nothing."""
        try:
            self._ask("DELETE", _task(task))
        except MeshyError:
            log.warning("Meshy didn't delete a finished task")

    # ---- the wire

    def _ask(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        for attempt in range(5):
            wait = 2.0**attempt
            try:
                answer = self._http.request(method, path, json=body)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                failure: MeshyError = MeshyError("Meshy can't be reached. Check the internet connection.")
            except httpx.HTTPError:
                failure = MeshyError("The connection to Meshy broke off. Try again.")
                if method == "POST":
                    break  # it may have arrived, and a second one would be paid for again
            else:
                if answer.is_success:
                    found = answer.json() if answer.content else {}
                    return found if isinstance(found, dict) else {}
                code = _code(answer)
                log.warning("Meshy answered %d (%s) to %s %s", answer.status_code, code, method, path)
                if answer.status_code == 404:
                    raise _Gone("Meshy no longer has this task.")
                failure = _explain(answer.status_code, code)
                again = answer.status_code == 429 or (answer.status_code >= 500 and method != "POST")
                if not again:
                    break
                wait = _seconds(answer.headers.get("Retry-After"), wait)
            if attempt < 4:
                time.sleep(min(wait, 0.02 if self._local else 60))
        raise failure

    def _download(self, url: str) -> bytes:
        """The file lies on another server, which must not get the key."""
        parts = urlsplit(url)
        host = parts.hostname or ""
        if self._local:
            good = url.startswith(self._local + "/")
        else:
            good = parts.scheme == "https" and (host == "meshy.ai" or host.endswith(".meshy.ai"))
        if not good:
            log.warning("Meshy pointed to an unexpected server")
            raise MeshyError("The model from Meshy could not be downloaded. Try again.")
        for attempt in range(4):
            try:
                with httpx.stream("GET", url, timeout=60) as answer:
                    answer.raise_for_status()
                    out = bytearray()
                    for piece in answer.iter_bytes():
                        out += piece
                        if len(out) > MOST_BYTES:
                            raise MeshyError("The model from Meshy is too large.")
                    return bytes(out)
            except httpx.HTTPError as e:
                log.warning("Download from Meshy failed: %s", type(e).__name__)
                time.sleep(0.02 if self._local else 2.0**attempt)
        raise MeshyError("The model from Meshy could not be downloaded. Try again.")


class _Gone(MeshyError):
    pass


class _Failed(Exception):
    pass


def _task(task: str) -> str:
    if not task.replace("-", "").replace("_", "").isalnum():
        raise _Gone("Meshy no longer has this task.")
    return f"/openapi/v2/tasks/{task}"


def _code(answer: httpx.Response) -> str:
    try:
        return str(answer.json().get("code", ""))[:60]
    except (ValueError, AttributeError):
        return ""


def _seconds(text: str | None, otherwise: float) -> float:
    try:
        return max(float(text or ""), 0.0)
    except ValueError:
        return otherwise


def _png(picture: NDArray[np.uint8]) -> bytes:
    """Written afresh from the pixels, so nothing the camera noted goes along."""
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(picture).save(out, "PNG")
    return out.getvalue()


def read_glb(data: bytes) -> Mesh:
    import trimesh

    from ..geometry.io import weld

    try:
        scene: Any = trimesh.load(io.BytesIO(data), file_type="glb", force="mesh")
        corners = np.asarray(scene.triangles, np.float64)
    except Exception as e:
        raise MeshyError("The model from Meshy can't be read.") from e
    if len(corners) < 100 or not np.isfinite(corners).all():
        raise MeshyError("The model from Meshy can't be read.")
    lo, hi = corners.min(axis=(0, 1)), corners.max(axis=(0, 1))
    size = float((hi - lo).max())
    if size <= 0:
        raise MeshyError("The model from Meshy can't be read.")
    # Around the origin and 1000 long, whatever its unit was.
    mesh = weld((corners - (lo + hi) / 2) * (1000 / size), 1e-3)
    f = mesh.faces
    return mesh.submesh((f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0]))
