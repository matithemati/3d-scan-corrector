"""Where the user's Anthropic key is kept: in the macOS Keychain or the Windows Credential Manager.

The key is never written to a file or a log and never sent back to the screen. The service hands it to a
job through the private pipe that starts the job's process.
"""

from __future__ import annotations

import os
import sys
from typing import Protocol

SERVICE, USER = "3D Scan Corrector", "Anthropic API key"
API = "https://api.anthropic.com"


class KeyProblem(Exception):
    """The key can't be read or stored. The message is shown to the user."""


class KeyStore(Protocol):
    def get(self) -> str | None: ...
    def save(self, key: str) -> None: ...
    def delete(self) -> None: ...


class SystemStore:
    def __init__(self, service: str = SERVICE) -> None:
        self.service = service

    def _ring(self):  # type: ignore[no-untyped-def]
        # Chosen by hand: the library's own choice can be redirected to a plain text file by its settings.
        if sys.platform == "darwin":
            from keyring.backends.macOS import Keyring

            return Keyring()
        from keyring.backends.Windows import WinVaultKeyring

        return WinVaultKeyring()

    def get(self) -> str | None:
        from keyring.errors import KeyringError

        try:
            return self._ring().get_password(self.service, USER) or None
        except KeyringError:
            raise KeyProblem("The system didn't allow the app to read the saved API key.") from None

    def save(self, key: str) -> None:
        from keyring.errors import KeyringError

        try:
            self._ring().set_password(self.service, USER, key)
        except KeyringError:
            raise KeyProblem("The system didn't allow the app to store the API key.") from None

    def delete(self) -> None:
        from keyring.errors import KeyringError

        if self.get() is None:
            return
        try:
            self._ring().delete_password(self.service, USER)
        except KeyringError:
            raise KeyProblem("The system didn't allow the app to remove the API key.") from None


class MemoryStore:
    """For tests: forgotten when the service ends."""

    def __init__(self) -> None:
        self.key: str | None = None

    def get(self) -> str | None:
        return self.key

    def save(self, key: str) -> None:
        self.key = key

    def delete(self) -> None:
        self.key = None


def stand_in() -> str | None:
    """Address of a pretend Claude for tests. Only ever a program on this computer."""
    url = os.environ.get("SCAN_ENGINE_TEST_API", "")
    return url if url.startswith("http://127.0.0.1:") and "@" not in url else None


def key_store() -> KeyStore:
    # With a stand-in the saved key stays out of reach, so it can't be sent there.
    return MemoryStore() if stand_in() else SystemStore()


def checked(key: str) -> str:
    key = key.strip()
    if not key.startswith("sk-ant-") or not 20 < len(key) < 400 or not key.isascii() or not key.isprintable():
        raise KeyProblem("This doesn't look like an Anthropic API key. They start with sk-ant-.")
    if " " in key:
        raise KeyProblem("The key contains a space. Copy it again from the Claude Console.")
    return key
