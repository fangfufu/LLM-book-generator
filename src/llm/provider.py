"""
Provider, credential, and context-window resolution for the Tau backend.

Builds runtime model providers from the application configuration:

- Built-in Tau catalogue providers (``openai``, ``anthropic``, ``google``, ...)
  are created via ``tau_coding.provider_runtime.create_model_provider()``.
- Local / custom OpenAI-compatible servers (``llama_cpp``, ``ollama``,
  ``openai_compatible``) are created directly with
  ``tau_ai.OpenAICompatibleProvider``.

Credentials live in a non-hidden project-root JSON file
(``tau_credentials.json`` by default) managed by Tau's
``FileCredentialStore``. The user's home directory (``~/.tau/``) is never
read implicitly and API keys are never stored in ``config.yaml``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import pathlib
import re
from collections.abc import Mapping
from typing import Any, cast
from urllib.parse import urlparse

import httpx
from tau_ai.env import OpenAICompatibleConfig
from tau_ai.openai_compatible import OpenAICompatibleProvider
from tau_coding.credentials import FileCredentialStore
from tau_coding.provider_catalog import (
    BUILTIN_PROVIDER_CATALOG,
    builtin_provider_entry,
)
from tau_coding.provider_config import provider_config_from_catalog_entry
from tau_coding.provider_runtime import (
    ClosableModelProvider,
    create_model_provider,
)
from tau_coding.thinking import ThinkingLevel

from src.constants import DEFAULT_CONTEXT_WINDOW_FALLBACK

DEFAULT_CREDENTIALS_FILE = "tau_credentials.json"
LOCAL_COMPAT_PROVIDERS = ("llama_cpp", "ollama", "openai_compatible")
DEFAULT_LOCAL_BASE_URL = "http://localhost:11434/v1"
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})

# All thinking levels understood by Tau (superset of THINKING_LEVEL_CHOICES).
KNOWN_THINKING_LEVELS: tuple[str, ...] = (
    "off",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)

THINKING_LEVEL_CHOICES = ("", "off", "minimal", "low", "medium", "high", "xhigh")
THINKING_FORMAT_CHOICES = (
    "",
    "openai",
    "qwen-chat-template",
    "qwen",
    "deepseek",
    "zai",
    "openrouter",
    "together",
)

# Project root (the directory containing the `src` package).
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _normalize_provider_alias(provider: str) -> str:
    """Normalises common provider aliases (e.g. 'llama.cpp' -> 'llama_cpp')."""
    normalized = str(provider or "").strip()
    if normalized in ("llama.cpp", "llama-cpp", "llama cpp"):
        return "llama_cpp"
    return normalized.replace(".", "_").replace("-", "_").replace(" ", "_")


def _api_settings(config: Mapping[str, Any]) -> Mapping[str, Any]:
    settings = config.get("api_settings", {})
    return settings if isinstance(settings, Mapping) else {}


def _is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").strip().lower()
    return host in _LOOPBACK_HOSTS


def _server_root_from_base_url(base_url: str) -> str:
    if base_url.endswith("/v1"):
        return base_url[: -len("/v1")]
    return base_url


def resolve_credentials_path(config: Mapping[str, Any]) -> pathlib.Path:
    """
    Resolves the credentials file path from ``api_settings.credentials_file``.

    Relative paths are resolved against the project root. Never defaults to
    ``~/.tau/``.
    """
    path_str = str(
        _api_settings(config).get("credentials_file") or DEFAULT_CREDENTIALS_FILE
    ).strip()
    path = pathlib.Path(path_str)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def get_credential_store(config: Mapping[str, Any]) -> FileCredentialStore:
    """Returns a ``FileCredentialStore`` bound to the credentials file."""
    return FileCredentialStore(path=resolve_credentials_path(config))


def get_available_provider_names() -> list[str]:
    """Returns local OpenAI-compatible aliases plus Tau catalogue providers."""
    return [
        *LOCAL_COMPAT_PROVIDERS,
        *(entry.name for entry in BUILTIN_PROVIDER_CATALOG),
    ]


def get_configured_model_name(config: Mapping[str, Any]) -> str:
    """
    Resolves the configured model name for cache/memory directory naming.

    Falls back to the catalogue entry's ``default_model`` for built-in
    providers, or ``<provider>_default_model`` otherwise.
    """
    api_settings = _api_settings(config)
    provider = _normalize_provider_alias(
        str(api_settings.get("provider") or "llama_cpp")
    )
    model = str(api_settings.get("model") or "").strip()
    if model:
        return model

    entry = builtin_provider_entry(provider)
    if entry is not None and entry.default_model:
        return entry.default_model
    return f"{provider}_default_model"


def normalize_local_base_url(base_url: str) -> str:
    """
    Normalises a local OpenAI-compatible base URL.

    Strips trailing slashes. Bare host URLs like ``http://localhost:11434``
    get ``/v1`` appended, while URLs already ending in ``/v1``,
    ``/chat/completions``, or ``/responses`` are left unchanged.
    """
    url = str(base_url or "").strip().rstrip("/")
    if not url:
        return url
    lowered = url.lower()
    if lowered.endswith(("/v1", "/chat/completions", "/responses")):
        return url
    return f"{url}/v1"


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _probe_llama_cpp_context_window(
    base_url: str, model: str
) -> tuple[int, str] | None:
    server_root = _server_root_from_base_url(base_url)
    trust_env = not _is_loopback_url(base_url)

    # 1. GET /props
    try:
        resp = httpx.get(f"{server_root}/props", timeout=5, trust_env=trust_env)
        if resp.status_code < 400:
            data = resp.json()
            if isinstance(data, Mapping):
                gen = data.get("default_generation_settings")
                if isinstance(gen, Mapping):
                    n_ctx = _positive_int(gen.get("n_ctx"))
                    if n_ctx is not None:
                        return n_ctx, "llama.cpp /props"
                n_ctx = _positive_int(data.get("n_ctx"))
                if n_ctx is not None:
                    return n_ctx, "llama.cpp /props"
    except Exception as exc:
        logging.debug("Context window probe failed for /props: %s", exc)

    # 2. GET /slots
    try:
        resp = httpx.get(f"{server_root}/slots", timeout=5, trust_env=trust_env)
        if resp.status_code < 400:
            data = resp.json()
            slot_list = (
                data
                if isinstance(data, list)
                else data.get("slots")
                if isinstance(data, Mapping)
                else None
            )
            if isinstance(slot_list, list) and slot_list:
                first = slot_list[0]
                if isinstance(first, Mapping):
                    n_ctx = _positive_int(first.get("n_ctx"))
                    if n_ctx is not None:
                        return n_ctx, "llama.cpp /slots"
    except Exception as exc:
        logging.debug("Context window probe failed for /slots: %s", exc)

    # 3. GET /v1/models
    try:
        resp = httpx.get(f"{base_url}/models", timeout=5, trust_env=trust_env)
        if resp.status_code < 400:
            data = resp.json()
            entries = data.get("data") if isinstance(data, Mapping) else None
            if isinstance(entries, list) and entries:
                matched = next(
                    (
                        item
                        for item in entries
                        if isinstance(item, Mapping)
                        and str(item.get("id") or "") == model
                    ),
                    entries[0],
                )
                if isinstance(matched, Mapping):
                    meta = matched.get("meta")
                    candidates = [
                        meta.get("n_ctx_train") if isinstance(meta, Mapping) else None,
                        meta.get("n_ctx") if isinstance(meta, Mapping) else None,
                        matched.get("n_ctx"),
                        matched.get("context_window"),
                        matched.get("max_model_len"),
                    ]
                    for cand in candidates:
                        n_ctx = _positive_int(cand)
                        if n_ctx is not None:
                            return n_ctx, "OpenAI /models"
    except Exception as exc:
        logging.debug("Context window probe failed for /models: %s", exc)

    return None


def _probe_ollama_context_window(base_url: str, model: str) -> tuple[int, str] | None:
    server_root = _server_root_from_base_url(base_url)
    trust_env = not _is_loopback_url(base_url)
    try:
        resp = httpx.post(
            f"{server_root}/api/show",
            json={"name": model},
            timeout=5,
            trust_env=trust_env,
        )
        if resp.status_code < 400:
            data = resp.json()
            if isinstance(data, Mapping):
                params_text = str(data.get("parameters") or "")
                match = re.search(r"\bnum_ctx\s+(\d+)", params_text)
                if match:
                    n_ctx = _positive_int(match.group(1))
                    if n_ctx is not None:
                        return n_ctx, "ollama /api/show (parameters)"
                direct = _positive_int(data.get("num_ctx"))
                if direct is not None:
                    return direct, "ollama /api/show"
                model_info = data.get("model_info")
                if isinstance(model_info, Mapping):
                    for key, val in model_info.items():
                        if str(key).endswith(".context_length"):
                            n_ctx = _positive_int(val)
                            if n_ctx is not None:
                                return n_ctx, "ollama /api/show (model_info)"
    except Exception as exc:
        logging.debug("Context window probe failed for ollama /api/show: %s", exc)
    return None


def detect_context_window(config: Mapping[str, Any]) -> tuple[int, str]:
    """
    Resolves the active model's context window (in tokens) and its source.

    Precedence:
    1. Explicit ``api_settings.context_window > 0`` override.
    2. Built-in Tau catalogue metadata (``context_windows`` / ``model_metadata``).
    3. Local ``llama_cpp`` / ``openai_compatible`` endpoints (``/props``,
       ``/slots``, ``/models``).
    4. Local ``ollama`` endpoint (``POST /api/show``).
    5. Safe fallback (``32_768`` tokens).
    """
    api_settings = _api_settings(config)
    override = _positive_int(api_settings.get("context_window"))
    if override is not None:
        return override, "config override"

    provider = _normalize_provider_alias(
        str(api_settings.get("provider") or "llama_cpp")
    )
    model = get_configured_model_name(config)

    entry = builtin_provider_entry(provider)
    if entry is not None:
        if entry.context_windows:
            cw = _positive_int(entry.context_windows.get(model))
            if cw is not None:
                return cw, f"tau catalogue ({provider})"
        meta = entry.model_metadata.get(model)
        if meta is not None:
            cw = _positive_int(meta.context_window)
            if cw is not None:
                return cw, f"tau catalogue ({provider})"

    if provider in LOCAL_COMPAT_PROVIDERS:
        configured_base_url = str(api_settings.get("base_url") or "").strip()
        base_url = normalize_local_base_url(
            configured_base_url or DEFAULT_LOCAL_BASE_URL
        )
        if provider == "ollama":
            found = _probe_ollama_context_window(base_url, model)
            if found is not None:
                return found
        found = _probe_llama_cpp_context_window(base_url, model)
        if found is not None:
            return found

    return DEFAULT_CONTEXT_WINDOW_FALLBACK, "default fallback"


def get_resolved_context_window(config: Mapping[str, Any]) -> int:
    """Returns cached ``resolved_context_window``, config override, or 32K."""
    cached = _positive_int(config.get("resolved_context_window"))
    if cached is not None:
        return cached
    override = _positive_int(_api_settings(config).get("context_window"))
    if override is not None:
        return override
    return DEFAULT_CONTEXT_WINDOW_FALLBACK


def get_bm_tool_output_char_cap(config: Mapping[str, Any]) -> int:
    """Computes per-call Basic Memory tool output truncation cap in chars."""
    ctx_tokens = get_resolved_context_window(config)
    context_chars = ctx_tokens * 4
    return min(16_000, max(3_000, context_chars // 12))


def get_editorial_summary_window(config: Mapping[str, Any]) -> int:
    """Computes rolling full-summary count for the Editorial Director."""
    ctx_tokens = get_resolved_context_window(config)
    return max(6, min(30, ctx_tokens // 2_500))


def get_section_chunking_char_limit(config: Mapping[str, Any]) -> int:
    """Computes single-pass vs per-section threshold (~35% of ctx window)."""
    ctx_tokens = get_resolved_context_window(config)
    return max(8_000, int(ctx_tokens * 4 * 0.35))


def build_model_provider(
    config: Mapping[str, Any],
) -> tuple[ClosableModelProvider, str]:
    """
    Builds a runtime Tau model provider from the configuration.

    Returns a ``(provider, model)`` tuple. The caller owns the provider and
    must close it with ``await provider.aclose()`` when done.
    """
    api_settings = _api_settings(config)
    provider = _normalize_provider_alias(
        str(api_settings.get("provider") or "llama_cpp")
    )
    configured_model = str(api_settings.get("model") or "").strip() or None
    configured_base_url = str(api_settings.get("base_url") or "").strip() or None
    thinking_level = str(api_settings.get("thinking_level") or "").strip().lower()
    if thinking_level and thinking_level not in KNOWN_THINKING_LEVELS:
        raise ValueError(
            f"Invalid thinking_level '{thinking_level}' in api_settings. "
            f"Valid levels: {', '.join(KNOWN_THINKING_LEVELS)} "
            "(use 'off' or leave empty to disable thinking)."
        )
    thinking_format = str(api_settings.get("thinking_format") or "").strip()
    max_tokens = api_settings.get("max_tokens")
    timeout_seconds = float(api_settings.get("timeout_seconds") or 180)
    max_retries = int(api_settings.get("default_max_retries") or 3)
    retry_delay_seconds = float(api_settings.get("default_retry_delay_seconds") or 5)

    credential_store = get_credential_store(config)

    # --- Path A: Built-in Tau catalogue provider ---
    if builtin_provider_entry(provider) is not None:
        provider_cfg = provider_config_from_catalog_entry(provider)
        model = configured_model or provider_cfg.default_model

        overrides: dict[str, Any] = {
            "timeout_seconds": timeout_seconds,
            "max_retries": max_retries,
            "max_retry_delay_seconds": retry_delay_seconds,
        }
        if configured_base_url:
            overrides["base_url"] = configured_base_url.rstrip("/")
        if model not in provider_cfg.models:
            # Allow custom or newer model IDs unlisted in Tau's static catalog.
            overrides["models"] = (*provider_cfg.models, model)
        provider_cfg = dataclasses.replace(provider_cfg, **overrides)

        runtime_provider = create_model_provider(
            provider_cfg,
            credential_store=credential_store,
            model=model,
            thinking_level=cast(ThinkingLevel | None, thinking_level or None),
        )
        logging.info(
            "Built Tau catalogue provider '%s' for model '%s'.",
            provider,
            model,
        )
        return runtime_provider, model

    # --- Path B: Local / custom OpenAI-compatible provider ---
    if provider in LOCAL_COMPAT_PROVIDERS:
        base_url = normalize_local_base_url(
            configured_base_url or DEFAULT_LOCAL_BASE_URL
        )
        api_key = credential_store.get(provider)
        reasoning_effort = None if thinking_level in ("", "off") else thinking_level
        effective_thinking_format = thinking_format or "openai"
        max_tokens_value = int(max_tokens) if max_tokens else None

        local_provider = OpenAICompatibleProvider(
            OpenAICompatibleConfig(
                api_key=api_key or "",
                base_url=base_url,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
                max_retry_delay_seconds=retry_delay_seconds,
                max_tokens=max_tokens_value,
                reasoning_effort=reasoning_effort,
                thinking_format=effective_thinking_format,
                compat={"supportsStore": False},
                model_aliases={},
                provider_name=provider,
                omit_authorization_header=not bool(api_key),
                infer_api_from_model=False,
            )
        )
        model = configured_model or f"{provider}_default_model"
        logging.info(
            "Built local OpenAI-compatible provider '%s' at %s for model "
            "'%s' (thinking_level='%s', thinking_format='%s').",
            provider,
            base_url,
            model,
            thinking_level or "off",
            effective_thinking_format,
        )
        return local_provider, model

    supported = ", ".join(get_available_provider_names())
    raise ValueError(
        f"Unsupported API provider '{provider}'. Supported providers: {supported}"
    )


def _check_local_server_reachable(config: Mapping[str, Any]) -> None:
    """Fails fast if a local OpenAI-compatible server is unreachable."""
    api_settings = _api_settings(config)
    provider = _normalize_provider_alias(
        str(api_settings.get("provider") or "llama_cpp")
    )
    if provider not in LOCAL_COMPAT_PROVIDERS:
        return

    configured_base_url = str(api_settings.get("base_url") or "").strip()
    base_url = normalize_local_base_url(configured_base_url or DEFAULT_LOCAL_BASE_URL)
    server_root = _server_root_from_base_url(base_url)

    probe_urls = [f"{base_url}/models", f"{server_root}/health"]
    last_error: Exception | None = None
    for url in probe_urls:
        try:
            response = httpx.get(
                url,
                timeout=5,
                trust_env=not _is_loopback_url(url),
            )
            if response.status_code < 500:
                logging.info(
                    "Successfully reached local provider '%s' at %s "
                    "(probe %s returned HTTP %s).",
                    provider,
                    base_url,
                    url,
                    response.status_code,
                )
                return
            last_error = RuntimeError(
                f"Probe {url} returned HTTP {response.status_code}"
            )
        except httpx.HTTPError as exc:
            last_error = exc
            logging.debug("Local provider probe failed for %s: %s", url, exc)

    raise RuntimeError(
        f"Could not connect to local provider '{provider}' at {base_url}. "
        "Please ensure the server is running and accessible. "
        f"Last error: {last_error}"
    )


def verify_provider_connection(config: dict[str, Any]) -> None:
    """
    Validates provider, model, credentials, reachability, and context window.

    Caches ``config["resolved_context_window"]``. Raises ``ValueError`` for
    unsupported providers/configurations and ``RuntimeError`` for missing
    credentials or unreachable local servers.
    """
    api_settings = _api_settings(config)
    provider = _normalize_provider_alias(
        str(api_settings.get("provider") or "llama_cpp")
    )

    async def _validate() -> str:
        runtime_provider, model = build_model_provider(config)
        try:
            logging.info(
                "Provider configuration validated: provider='%s', model='%s'.",
                provider,
                model,
            )
            return model
        finally:
            await runtime_provider.aclose()

    try:
        asyncio.run(_validate())
    except RuntimeError as exc:
        credentials_path = resolve_credentials_path(config)
        raise RuntimeError(
            f"Provider '{provider}' could not be initialised: {exc}. "
            f"If a credential is missing, add it to '{credentials_path}' "
            f"(copy 'tau_credentials.example.json' and set the '{provider}' "
            "entry) or save it via the GUI's Project Credentials panel."
        ) from exc

    _check_local_server_reachable(config)
    ctx_window, source = detect_context_window(config)
    config["resolved_context_window"] = ctx_window
    logging.info(
        "Resolved context window: %d tokens (source: %s).",
        ctx_window,
        source,
    )
