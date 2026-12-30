"""Command line entry point: `serve` for the desktop app, `openapi` for type generation."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading


def _keep_stdin() -> int:
    """Move stdin to a descriptor that child processes don't get, and leave an empty one in its place.

    On Windows a process that starts with a pipe as stdin waits until nobody else is reading from that pipe.
    We read from ours for as long as the app runs, so without this no processing step would ever start.
    """
    ours = os.dup(0)
    empty = os.open(os.devnull, os.O_RDONLY)
    os.dup2(empty, 0)
    os.close(empty)
    return ours


def _serve() -> int:
    import uvicorn

    from .api.app import create_app

    # The token comes through the environment because command lines are visible to other users.
    token = os.environ.pop("SCAN_ENGINE_TOKEN", "")
    if len(token) < 32:
        print("SCAN_ENGINE_TOKEN is missing or too short", file=sys.stderr)
        return 2
    origins = [o for o in os.environ.get("SCAN_ENGINE_ORIGINS", "").split(",") if o]

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(
        uvicorn.Config(create_app(token, origins), log_level="warning", timeout_graceful_shutdown=2)
    )

    stdin = _keep_stdin()

    def stop_with_parent() -> None:
        """The desktop app holds our stdin open. When it exits or crashes, stdin closes and so do we."""
        while os.read(stdin, 1024):
            pass
        server.should_exit = True

    def announce() -> None:
        while not server.started:
            if server.should_exit:
                return
            threading.Event().wait(0.02)
        print(json.dumps({"event": "ready", "port": sock.getsockname()[1]}), flush=True)

    threading.Thread(target=stop_with_parent, daemon=True).start()
    threading.Thread(target=announce, daemon=True).start()
    server.run(sockets=[sock])
    return 0


def _openapi() -> int:
    from .api.app import create_app

    print(json.dumps(create_app("x" * 32).openapi(), indent=2))
    return 0


def _selftest() -> int:
    from .selftest import run

    return run()


def main() -> int:
    parser = argparse.ArgumentParser(prog="scan-engine")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("serve", help="run the local service for the desktop app")
    sub.add_parser("openapi", help="print the API description")
    sub.add_parser("selftest", help="check that every bundled library works")
    args = parser.parse_args()
    return {"serve": _serve, "openapi": _openapi, "selftest": _selftest}[args.command]()
