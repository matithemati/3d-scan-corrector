"""Runs each heavy job in its own process, so it can be cancelled and a crash can't take the app down.

Jobs run one at a time in the order they were asked for. A single 6-million-triangle scan already needs
several gigabytes of memory.
"""

from __future__ import annotations

import errno
import multiprocessing as mp
import queue
import threading
import traceback
import uuid
from collections.abc import Iterator
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Protocol

from ..api.schemas import JobStatus
from ..project.store import Store

_FINISHED = ("succeeded", "failed", "cancelled")


class _Receiver(Protocol):
    """The receiving end of a pipe. Python uses another class for it on Windows."""

    def recv(self) -> Any: ...
    def close(self) -> None: ...


def _run(kind: str, project: Path, request: Any, secret: str | None, conn: Connection) -> None:
    from .tasks import TASKS, Context, UserError

    try:
        ctx = Context(Store(project), lambda p, m: conn.send(("progress", p, m)), secret=secret)
        TASKS[kind](request, ctx)
        conn.send(("done", ctx.notes))
    except UserError as e:
        conn.send(("error", str(e)))
    except MemoryError:
        conn.send(("error", "There is not enough memory for this scan."))
    except OSError as e:
        traceback.print_exc()
        full = e.errno == errno.ENOSPC
        conn.send(("error", "The disk is full." if full else "The project folder could not be written."))
    except Exception:
        traceback.print_exc()  # goes to the engine log, not to the user
        conn.send(("error", "Something went wrong while processing. Details are in the log."))
    finally:
        conn.close()


class Job:
    def __init__(self, kind: str) -> None:
        self.status = JobStatus(id=uuid.uuid4().hex, kind=kind, state="queued", message="Waiting")
        self.version = 0
        self.changed = threading.Condition()
        self.process: mp.process.BaseProcess | None = None

    def update(self, **fields: Any) -> None:
        with self.changed:
            if self.status.state in _FINISHED:
                return
            self.status = self.status.model_copy(update=fields)
            self.version += 1
            self.changed.notify_all()


class JobManager:
    def __init__(self) -> None:
        self._ctx = mp.get_context("spawn")
        self._jobs: dict[str, Job] = {}
        self._queue: queue.SimpleQueue[tuple[Job, Path, Any, str | None]] = queue.SimpleQueue()
        self._lock = threading.Lock()  # guards starting a process against cancelling it
        threading.Thread(target=self._work, daemon=True).start()

    def start(self, kind: str, project: Path, request: Any, secret: str | None = None) -> JobStatus:
        """`secret` reaches the process through a private pipe and is neither stored nor shown."""
        job = Job(kind)
        self._jobs[job.status.id] = job
        self._queue.put((job, project, request, secret))
        return job.status

    def _work(self) -> None:
        while True:
            job, project, request, secret = self._queue.get()
            recv, send = self._ctx.Pipe(duplex=False)
            with self._lock:
                if job.status.state != "queued":
                    continue
                process = self._ctx.Process(
                    target=_run, args=(job.status.kind, project, request, secret, send), daemon=True
                )
                process.start()
                job.process = process
                job.update(state="running", message="Starting")
            send.close()  # only the child holds the sending end, so a crash shows up as end-of-stream
            self._pump(job, recv)
            if job.status.kind == "export":
                Store(project).clear_unfinished(Path(request.path))

    def _pump(self, job: Job, recv: _Receiver) -> None:
        try:
            while True:
                match recv.recv():
                    case ("progress", p, m):
                        job.update(progress=min(max(float(p), 0.0), 1.0), message=m)
                    case ("done", notes):
                        job.update(state="succeeded", progress=1.0, message="Done", notes=notes)
                    case ("error", text):
                        job.update(state="failed", error=text)
        except (EOFError, OSError):
            job.update(state="failed", error="The processing step stopped unexpectedly.")
        finally:
            recv.close()
            if job.process:
                job.process.join()

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> JobStatus | None:
        job = self._jobs.get(job_id)
        if job is None:
            return None
        with self._lock:
            job.update(state="cancelled", message="Cancelled")
            if job.process and job.process.is_alive():
                job.process.terminate()
        return job.status

    def follow(self, job_id: str, heartbeat: float = 10.0) -> Iterator[JobStatus | None]:
        """Yield each new status until the job ends. Yields None as a heartbeat when nothing changes."""
        job = self._jobs[job_id]
        seen = -1
        while True:
            with job.changed:
                if job.version == seen:
                    job.changed.wait(heartbeat)
                status, version = job.status, job.version
            if version == seen:
                yield None
                continue
            seen = version
            yield status
            if status.state in _FINISHED:
                return

    def shutdown(self) -> None:
        for job_id in list(self._jobs):
            self.cancel(job_id)
