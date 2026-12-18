"""
Provider, credential, and context-window resolution for the LLM backend.

Builds runtime ``pydantic-ai-slim`` models from the application configuration:

- Native SDK providers (``openai``, ``anthropic``, ``google``) are created
  via ``OpenAIChatModel`` / ``AnthropicModel`` / ``GoogleModel`` with their
  official provider clients.
- OpenAI-compatible cloud providers and local / custom servers
  (``llama_cpp``, ``ollama``, ``openai_compatible``) run over
  ``OpenAIChatModel`` + ``OpenAIProvider(base_url=...)``.

Credentials live in a non-hidden project-root JSON file
(``tau_credentials.json`` by default) managed by the internal
``FileCredentialStore``. The user's home directory is never read implicitly
and API keys are never stored in ``config.yaml``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import pathlib
import re
from collections.abc import Mapping
from typing import Any, cast
from urllib.parse import urlparse

import httpx2
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import (
    OpenAIChatModel,
    OpenAIChatModelSettings,
)
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from src.constants import DEFAULT_CONTEXT_WINDOW_FALLBACK
from src.llm.credentials import FileCredentialStore

DEFAULT_CREDENTIALS_FILE = "tau_credentials.json"
LOCAL_COMPAT_PROVIDERS = ("llama_cpp", "ollama", "openai_compatible")
DEFAULT_LOCAL_BASE_URL = "http://localhost:11434/v1"
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})

# All thinking levels understood by the backend (superset of choices).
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


# ---------------------------------------------------------------------------
# Built-in provider catalogue
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ProviderCatalogEntry:
    """A curated built-in provider entry for the internal catalogue."""

    name: str
    sdk: str
    """One of ``"openai"``, ``"anthropic"``, ``"google"``, ``"openai_compat"``."""
    default_model: str
    base_url: str
    api_key_env_vars: tuple[str, ...]
    context_windows: Mapping[str, int]
    default_thinking_format: str = "openai"


_BUILTIN_PROVIDER_CATALOG: tuple[ProviderCatalogEntry, ...] = (
    ProviderCatalogEntry(
        name="openai",
        sdk="openai",
        default_model="gpt-5.4",
        base_url="https://api.openai.com/v1",
        api_key_env_vars=("OPENAI_API_KEY",),
        context_windows={
            "gpt-4": 8192,
            "gpt-4-turbo": 128_000,
            "gpt-4.1": 1_047_576,
            "gpt-4.1-mini": 1_047_576,
            "gpt-4.1-nano": 1_047_576,
            "gpt-4o": 128_000,
            "gpt-4o-mini": 128_000,
            "gpt-5": 400_000,
            "gpt-5-mini": 400_000,
            "gpt-5-nano": 400_000,
            "gpt-5.1": 400_000,
            "gpt-5.2": 400_000,
            "gpt-5.4": 272_000,
            "gpt-5.4-mini": 400_000,
            "gpt-5.4-pro": 1_050_000,
            "gpt-5.5": 272_000,
            "o3": 200_000,
            "o4-mini": 200_000,
        },
    ),
    ProviderCatalogEntry(
        name="anthropic",
        sdk="anthropic",
        default_model="claude-sonnet-4-6",
        base_url="https://api.anthropic.com",
        api_key_env_vars=("ANTHROPIC_API_KEY",),
        context_windows={
            "claude-haiku-4-5": 200_000,
            "claude-sonnet-4-5": 200_000,
            "claude-opus-4-5": 200_000,
            "claude-opus-4-6": 1_000_000,
            "claude-sonnet-4-6": 1_000_000,
            "claude-opus-4-1": 200_000,
        },
    ),
    ProviderCatalogEntry(
        name="google",
        sdk="google",
        default_model="gemini-flash-latest",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        api_key_env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        context_windows={
            "gemini-2.5-flash": 1_048_576,
            "gemini-2.5-flash-lite": 1_048_576,
            "gemini-2.5-pro": 1_048_576,
            "gemini-3-flash-preview": 1_048_576,
            "gemini-3.1-pro-preview": 1_048_576,
            "gemini-3.5-flash": 1_048_576,
            "gemini-flash-latest": 1_048_576,
        },
    ),
    ProviderCatalogEntry(
        name="openrouter",
        sdk="openai_compat",
        default_model="qwen/qwen3.7-max",
        base_url="https://openrouter.ai/api/v1",
        api_key_env_vars=("OPENROUTER_API_KEY",),
        default_thinking_format="openrouter",
        context_windows={
            "anthropic/claude-sonnet-4.6": 1_000_000,
            "anthropic/claude-opus-4.6": 1_000_000,
            "deepseek/deepseek-v4-pro": 1_000_000,
            "google/gemini-3.1-pro-preview": 1_048_576,
            "meta-llama/llama-3.3-70b-instruct": 131_072,
            "moonshotai/kimi-k2.7-code": 262_144,
            "openai/gpt-5.4": 272_000,
            "qwen/qwen3.7-max": 1_000_000,
        },
    ),
    ProviderCatalogEntry(
        name="deepseek",
        sdk="openai_compat",
        default_model="deepseek-v4-pro",
        base_url="https://api.deepseek.com/v1",
        api_key_env_vars=("DEEPSEEK_API_KEY",),
        default_thinking_format="deepseek",
        context_windows={
            "deepseek-v4-flash": 1_000_000,
            "deepseek-v4-pro": 1_000_000,
        },
    ),
    ProviderCatalogEntry(
        name="xai",
        sdk="openai_compat",
        default_model="grok-4.20-0309-reasoning",
        base_url="https://api.x.ai/v1",
        api_key_env_vars=("XAI_API_KEY",),
        context_windows={
            "grok-3": 131_072,
            "grok-4.20-0309-non-reasoning": 2_000_000,
            "grok-4.20-0309-reasoning": 2_000_000,
            "grok-4.3": 1_000_000,
        },
    ),
    ProviderCatalogEntry(
        name="groq",
        sdk="openai_compat",
        default_model="openai/gpt-oss-120b",
        base_url="https://api.groq.com/openai/v1",
        api_key_env_vars=("GROQ_API_KEY",),
        context_windows={
            "llama-3.1-8b-instant": 131_072,
            "llama-3.3-70b-versatile": 131_072,
            "openai/gpt-oss-120b": 131_072,
            "openai/gpt-oss-20b": 131_072,
            "qwen/qwen3-32b": 131_072,
        },
    ),
    ProviderCatalogEntry(
        name="cerebras",
        sdk="openai_compat",
        default_model="zai-glm-4.7",
        base_url="https://api.cerebras.ai/v1",
        api_key_env_vars=("CEREBRAS_API_KEY",),
        context_windows={
            "gpt-oss-120b": 131_072,
            "llama3.1-8b": 32_000,
            "qwen-3-235b-a22b-instruct-2507": 131_000,
            "zai-glm-4.7": 131_072,
        },
    ),
    ProviderCatalogEntry(
        name="nvidia",
        sdk="openai_compat",
        default_model="nvidia/llama-3.3-nemotron-super-49b-v1.5",
        base_url="https://integrate.api.nvidia.com/v1",
        api_key_env_vars=("NVIDIA_API_KEY",),
        context_windows={
            "deepseek-ai/deepseek-v4-pro": 1_000_000,
            "meta/llama-3.1-8b-instruct": 131_072,
            "meta/llama-3.3-70b-instruct": 131_072,
            "nvidia/llama-3.3-nemotron-super-49b-v1.5": 131_072,
            "qwen/qwen3.5-122b-a10b": 262_144,
        },
    ),
    ProviderCatalogEntry(
        name="mistral",
        sdk="openai_compat",
        default_model="devstral-medium-latest",
        base_url="https://api.mistral.ai/v1",
        api_key_env_vars=("MISTRAL_API_KEY",),
        context_windows={
            "codestral-latest": 256_000,
            "devstral-medium-latest": 262_144,
            "mistral-large-latest": 262_144,
            "ministral-8b-latest": 128_000,
        },
    ),
    ProviderCatalogEntry(
        name="together",
        sdk="openai_compat",
        default_model="moonshotai/Kimi-K2.6",
        base_url="https://api.together.ai/v1",
        api_key_env_vars=("TOGETHER_API_KEY",),
        default_thinking_format="together",
        context_windows={
            "Qwen/Qwen3.5-397B-A17B": 262_144,
            "Qwen/Qwen3.7-Max": 1_000_000,
            "deepseek-ai/DeepSeek-V4-Pro": 512_000,
            "meta-llama/Llama-3.3-70B-Instruct-Turbo": 131_072,
            "moonshotai/Kimi-K2.6": 262_144,
        },
    ),
    ProviderCatalogEntry(
        name="huggingface",
        sdk="openai_compat",
        default_model="moonshotai/Kimi-K2.6",
        base_url="https://router.huggingface.co/v1",
        api_key_env_vars=("HF_TOKEN",),
        context_windows={
            "MiniMaxAI/MiniMax-M2.7": 204_800,
            "Qwen/Qwen3-235B-A22B": 40_960,
            "Qwen/Qwen3-Coder-480B-A35B-Instruct": 262_144,
            "Qwen/Qwen3.5-122B-A10B": 262_144,
            "moonshotai/Kimi-K2.6": 262_144,
        },
    ),
    ProviderCatalogEntry(
        name="fireworks",
        sdk="openai_compat",
        default_model="accounts/fireworks/models/kimi-k2p6",
        base_url="https://api.fireworks.ai/inference/v1",
        api_key_env_vars=("FIREWORKS_API_KEY",),
        context_windows={
            "accounts/fireworks/models/deepseek-v4-pro": 1_000_000,
            "accounts/fireworks/models/gpt-oss-120b": 131_072,
            "accounts/fireworks/models/kimi-k2p6": 262_000,
        },
    ),
    ProviderCatalogEntry(
        name="zai",
        sdk="openai_compat",
        default_model="glm-5.1",
        base_url="https://api.z.ai/api/coding/paas/v4",
        api_key_env_vars=("ZAI_API_KEY",),
        default_thinking_format="zai",
        context_windows={
            "glm-4.7": 204_800,
            "glm-5-turbo": 200_000,
            "glm-5.1": 200_000,
        },
    ),
    ProviderCatalogEntry(
        name="moonshotai",
        sdk="openai_compat",
        default_model="kimi-k2.7-code",
        base_url="https://api.moonshot.ai/v1",
        api_key_env_vars=("MOONSHOT_API_KEY",),
        context_windows={
            "kimi-k2-turbo-preview": 262_144,
            "kimi-k2.5": 262_144,
            "kimi-k2.6": 262_144,
            "kimi-k2.7-code": 262_144,
        },
    ),
)

BUILTIN_PROVIDER_CATALOG = _BUILTIN_PROVIDER_CATALOG


def builtin_provider_entry(name: str) -> ProviderCatalogEntry | None:
    """Returns a built-in catalogue entry by provider name."""
    for entry in BUILTIN_PROVIDER_CATALOG:
        if entry.name == name:
            return entry
    return None


# ---------------------------------------------------------------------------
# Reasoning payload construction (ported from the legacy OpenAI-compatible
# provider implementation)
# ---------------------------------------------------------------------------


def _apply_chat_reasoning_extra_body(
    thinking_level: str,
    thinking_format: str,
) -> tuple[str | None, dict[str, Any]]:
    """
    Maps a thinking level/format pair onto OpenAI-compatible payload knobs.

    Returns ``(openai_reasoning_effort, extra_body)``. ``extra_body`` entries
    are merged verbatim into the chat-completions request body; the effort
    value is ``None`` when reasoning is disabled or handled by ``extra_body``.
    """
    level = str(thinking_level or "").strip().lower()
    reasoning_enabled = bool(level) and level not in ("off", "none")
    fmt = str(thinking_format or "").strip() or "openai"
    extra_body: dict[str, Any] = {}
    openai_reasoning_effort: str | None = None

    if fmt == "qwen-chat-template":
        extra_body["chat_template_kwargs"] = {
            "enable_thinking": reasoning_enabled,
            "preserve_thinking": True,
        }
    elif fmt == "qwen":
        extra_body["enable_thinking"] = reasoning_enabled
    elif fmt in ("deepseek", "zai"):
        extra_body["thinking"] = {
            "type": "enabled" if reasoning_enabled else "disabled"
        }
        if reasoning_enabled:
            extra_body["reasoning_effort"] = level
    elif fmt == "openrouter":
        if reasoning_enabled:
            extra_body["reasoning"] = {"effort": level}
    elif fmt == "together":
        extra_body["reasoning"] = {"enabled": reasoning_enabled}
        if reasoning_enabled:
            extra_body["reasoning_effort"] = level
    else:  # "openai" (default)
        if reasoning_enabled:
            openai_reasoning_effort = level
    return openai_reasoning_effort, extra_body


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------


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
    a home-directory store.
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
    """Returns local OpenAI-compatible aliases plus catalogue providers."""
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


# ---------------------------------------------------------------------------
# Model bundles
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ModelBundle:
    """A runtime model plus the settings, capabilities, and HTTP client it owns."""

    model: Model
    model_name: str
    provider_name: str
    model_settings: ModelSettings | None
    capabilities: tuple[AbstractCapability[Any], ...]
    http_client: httpx2.AsyncClient
    config_snapshot: dict[str, Any]
    """Inspect-only snapshot of the resolved runtime configuration."""

    async def aclose(self) -> None:
        """Closes the owned HTTP client."""
        await self.http_client.aclose()


async def _strip_authorization_header(request: httpx2.Request) -> None:
    """httpx request hook removing ``Authorization`` for keyless local servers."""
    request.headers.pop("authorization", None)


def _build_catalog_bundle(
    entry: ProviderCatalogEntry,
    *,
    provider: str,
    model: str,
    configured_base_url: str | None,
    thinking_level: str,
    max_tokens: int | None,
    timeout_seconds: float,
    credential_store: FileCredentialStore,
    credentials_path: pathlib.Path,
) -> ModelBundle:
    """Builds a native-SDK (OpenAI / Anthropic / Google) model bundle."""
    api_key = credential_store.get(provider)
    if not api_key:
        for env_var in entry.api_key_env_vars:
            api_key = (os.environ.get(env_var) or "").strip() or None
            if api_key:
                break
    if not api_key:
        raise RuntimeError(
            f"No API key found for provider '{provider}'. Store one under "
            f"the '{provider}' entry in '{credentials_path}' or set "
            f"{' or '.join(entry.api_key_env_vars)} in the environment."
        )

    http_client = httpx2.AsyncClient(timeout=timeout_seconds)
    base_url = (configured_base_url or entry.base_url).rstrip("/")

    settings_kwargs: dict[str, Any] = {}
    if max_tokens:
        settings_kwargs["max_tokens"] = max_tokens
    if thinking_level and thinking_level not in ("off", "none"):
        settings_kwargs["thinking"] = thinking_level
    bundle_settings = ModelSettings(**settings_kwargs) if settings_kwargs else None

    if entry.sdk == "anthropic":
        runtime_model: Model = AnthropicModel(
            cast("Any", model),
            provider=AnthropicProvider(
                api_key=api_key, base_url=base_url, http_client=http_client
            ),
        )
    elif entry.sdk == "google":
        runtime_model = GoogleModel(
            cast("Any", model),
            provider=GoogleProvider(api_key=api_key),
        )
    else:
        runtime_model = OpenAIChatModel(
            cast("Any", model),
            provider=OpenAIProvider(
                api_key=api_key, base_url=base_url, http_client=http_client
            ),
        )

    logging.info(
        "Built %s catalogue provider '%s' for model '%s'.",
        entry.sdk,
        provider,
        model,
    )
    return ModelBundle(
        model=runtime_model,
        model_name=model,
        provider_name=provider,
        model_settings=bundle_settings,
        capabilities=(),
        http_client=http_client,
        config_snapshot={
            "base_url": base_url,
            "sdk": entry.sdk,
            "thinking_level": thinking_level,
            "max_tokens": max_tokens,
            "timeout_seconds": timeout_seconds,
        },
    )


def _build_local_bundle(
    *,
    provider: str,
    model: str,
    configured_base_url: str | None,
    thinking_level: str,
    thinking_format: str,
    max_tokens: int | None,
    timeout_seconds: float,
    credential_store: FileCredentialStore,
) -> ModelBundle:
    """Builds a local / custom OpenAI-compatible model bundle."""
    base_url = normalize_local_base_url(configured_base_url or DEFAULT_LOCAL_BASE_URL)
    api_key = credential_store.get(provider)
    omit_authorization = not bool(api_key)
    openai_reasoning_effort, extra_body = _apply_chat_reasoning_extra_body(
        thinking_level, thinking_format
    )
    effective_thinking_format = thinking_format or "openai"

    settings_kwargs: dict[str, Any] = {}
    if max_tokens:
        settings_kwargs["max_tokens"] = max_tokens
    if openai_reasoning_effort is not None:
        settings_kwargs["openai_reasoning_effort"] = openai_reasoning_effort
    if extra_body:
        settings_kwargs["extra_body"] = extra_body
    bundle_settings = (
        OpenAIChatModelSettings(**settings_kwargs) if settings_kwargs else None
    )

    event_hooks: dict[str, list[Any]] = {}
    if omit_authorization:
        event_hooks["request"] = [_strip_authorization_header]
    http_client = httpx2.AsyncClient(
        timeout=timeout_seconds,
        trust_env=not _is_loopback_url(base_url),
        event_hooks=event_hooks or None,
    )

    # ``openai.AsyncOpenAI`` refuses an empty api_key, so pass a placeholder
    # and strip the resulting Authorization header via the request hook above.
    openai_provider = OpenAIProvider(
        api_key=api_key or "no-key",
        base_url=base_url,
        http_client=http_client,
    )
    profile = OpenAIModelProfile(
        openai_chat_thinking_field="reasoning_content",
        openai_chat_send_back_thinking_parts="auto",
        thinking_tags=("<think>", "</think>"),
    )
    runtime_model = OpenAIChatModel(
        cast("Any", model),
        provider=openai_provider,
        profile=profile,
    )

    logging.info(
        "Built local OpenAI-compatible provider '%s' at %s for model "
        "'%s' (thinking_level='%s', thinking_format='%s').",
        provider,
        base_url,
        model,
        thinking_level or "off",
        effective_thinking_format,
    )
    return ModelBundle(
        model=runtime_model,
        model_name=model,
        provider_name=provider,
        model_settings=bundle_settings,
        capabilities=(),
        http_client=http_client,
        config_snapshot={
            "base_url": base_url,
            "thinking_format": effective_thinking_format,
            "reasoning_effort": openai_reasoning_effort,
            "extra_body": extra_body,
            "omit_authorization_header": omit_authorization,
            "max_tokens": max_tokens,
            "timeout_seconds": timeout_seconds,
        },
    )


def build_model_provider(config: Mapping[str, Any]) -> tuple[ModelBundle, str]:
    """
    Builds a runtime ``pydantic-ai-slim`` model bundle from the configuration.

    Returns a ``(bundle, model)`` tuple. The caller owns the bundle and must
    close it with ``await bundle.aclose()`` when done.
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
    max_tokens_value = int(max_tokens) if max_tokens else None

    credential_store = get_credential_store(config)

    # --- Path A: Built-in catalogue provider ---
    entry = builtin_provider_entry(provider)
    if entry is not None:
        model = configured_model or entry.default_model
        bundle = _build_catalog_bundle(
            entry,
            provider=provider,
            model=model,
            configured_base_url=configured_base_url,
            thinking_level=thinking_level,
            max_tokens=max_tokens_value,
            timeout_seconds=timeout_seconds,
            credential_store=credential_store,
            credentials_path=resolve_credentials_path(config),
        )
        return bundle, model

    # --- Path B: Local / custom OpenAI-compatible provider ---
    if provider in LOCAL_COMPAT_PROVIDERS:
        model = configured_model or f"{provider}_default_model"
        bundle = _build_local_bundle(
            provider=provider,
            model=model,
            configured_base_url=configured_base_url,
            thinking_level=thinking_level,
            thinking_format=thinking_format,
            max_tokens=max_tokens_value,
            timeout_seconds=timeout_seconds,
            credential_store=credential_store,
        )
        return bundle, model

    supported = ", ".join(get_available_provider_names())
    raise ValueError(
        f"Unsupported API provider '{provider}'. Supported providers: {supported}"
    )


# ---------------------------------------------------------------------------
# Context-window probing and budget helpers
# ---------------------------------------------------------------------------


def _probe_llama_cpp_context_window(
    base_url: str, model: str
) -> tuple[int, str] | None:
    server_root = _server_root_from_base_url(base_url)
    trust_env = not _is_loopback_url(base_url)

    # 1. GET /props
    try:
        resp = httpx2.get(f"{server_root}/props", timeout=5, trust_env=trust_env)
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
        resp = httpx2.get(f"{server_root}/slots", timeout=5, trust_env=trust_env)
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
        resp = httpx2.get(f"{base_url}/models", timeout=5, trust_env=trust_env)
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
        resp = httpx2.post(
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
    2. Built-in provider catalogue metadata (``context_windows``).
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
    if entry is not None and entry.context_windows:
        cw = _positive_int(entry.context_windows.get(model))
        if cw is not None:
            return cw, f"provider catalogue ({provider})"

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
            response = httpx2.get(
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
        except httpx2.HTTPError as exc:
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
        bundle, model = build_model_provider(config)
        try:
            logging.info(
                "Provider configuration validated: provider='%s', model='%s'.",
                provider,
                model,
            )
            return model
        finally:
            await bundle.aclose()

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
