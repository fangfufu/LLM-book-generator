"""
Project-local credential storage for LLM provider API keys.

Replaces the legacy credential store used before the ``pydantic-ai-slim``
migration. Credentials live in a non-hidden project-root JSON file
(``tau_credentials.json`` by default); the user's home directory is never
read implicitly and API keys are never stored in ``config.yaml``.
"""

from __future__ import annotations

import json
import pathlib
from tempfile import NamedTemporaryFile
from typing import Any


class CredentialStoreError(RuntimeError):
    """Raised when the credential store cannot be read or written."""


def _credential_value(raw: Any) -> str | None:
    """Extracts an API-key string from a plain or legacy dict value."""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, dict):
        # Legacy Tau format: {"type": "api_key", "key": "..."}.
        key = raw.get("key")
        if isinstance(key, str):
            return key
    return None


class FileCredentialStore:
    """Small atomic JSON-backed credential store bound to one explicit path."""

    def __init__(self, path: pathlib.Path) -> None:
        if not isinstance(path, pathlib.Path):
            raise CredentialStoreError("Credential store path must be a pathlib.Path")
        self.path = path

    def get(self, name: str) -> str | None:
        """Returns a stored credential value by name, if present."""
        return _credential_value(self._load().get(name))

    def set(self, name: str, value: str) -> None:
        """Stores a credential value under ``name`` (atomic 0o600 write)."""
        cleaned_name = str(name or "").strip()
        if not cleaned_name:
            raise CredentialStoreError("Credential name must not be empty")
        cleaned_value = str(value or "").strip()
        if not cleaned_value:
            raise CredentialStoreError("Credential value must not be empty")
        data = self._load()
        data[cleaned_name] = cleaned_value
        self._save(data)

    def set_api_key(self, name: str, value: str) -> None:
        """Alias of :meth:`set` kept for backward compatibility."""
        self.set(name, value)

    def delete(self, name: str) -> None:
        """Removes a stored credential if present."""
        data = self._load()
        if name in data:
            data.pop(name, None)
            self._save(data)

    def names(self, *, prefix: str | None = None) -> tuple[str, ...]:
        """Returns stored credential names without exposing their values."""
        names = tuple(sorted(self._load()))
        if prefix is None:
            return names
        return tuple(name for name in names if name.startswith(prefix))

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise CredentialStoreError(
                f"Could not read credentials file '{self.path}': {exc}"
            ) from exc
        if not isinstance(raw, dict):
            raise CredentialStoreError(
                f"Credentials file '{self.path}' must contain a JSON object"
            )
        return dict(raw)

    def _save(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(data, indent=2, sort_keys=True) + "\n"
        temporary_path: pathlib.Path | None = None
        try:
            with NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                delete=False,
            ) as handle:
                temporary_path = pathlib.Path(handle.name)
                temporary_path.chmod(0o600)
                handle.write(content)
                handle.flush()
            temporary_path.replace(self.path)
            self.path.chmod(0o600)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
