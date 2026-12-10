"""
Provider and credential layer for the Tau (`tau-ai`) backend.

Builds runtime model providers from the application configuration:

- Built-in Tau catalog providers (``openai``, ``anthropic``, ``google``, ...)
  are created via ``tau_coding.provider_runtime.create_model_provider()``.
- Local / custom OpenAI-compatible servers (``llama_cpp``, ``ollama``,
  ``openai_compatible``) are created directly with
  ``tau_ai.OpenAICompatibleProvider``.

Credentials live in a non-hidden project-root JSON file
(``tau_credentials.json`` by default) managed by Tau's
``FileCredentialStore``. The user's home directory (``~/.tau/``) is never
read implicitly and API keys are never stored in ``config.yaml``.
"""

import asyncio
import dataclasses
import logging
import pathlib
from typing import cast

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

DEFAULT_CREDENTIALS_FILE = "tau_credentials.json"
LOCAL_COMPAT_PROVIDERS = ("llama_cpp", "ollama", "openai_compatible")
DEFAULT_LOCAL_BASE_URL = "http://localhost:11434/v1"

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

# Project root (the directory containing the `src` package). Relative
# credential file paths are resolved against it so `tau_credentials.json`
# is always found regardless of the current working directory.
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _normalize_provider_alias(provider: str) -> str:
    """Normalizes common provider aliases (e.g. 'llama.cpp' -> 'llama_cpp')."""
    normalized = str(provider or "").strip()
    if normalized in ("llama.cpp", "llama-cpp", "llama cpp"):
        return "llama_cpp"
    return normalized.replace(".", "_").replace("-", "_").replace(" ", "_")


def _api_settings(config: dict) -> dict:
    settings = config.get("api_settings", {})
    return settings if isinstance(settings, dict) else {}


def resolve_credentials_path(config: dict) -> pathlib.Path:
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


def get_credential_store(config: dict) -> FileCredentialStore:
    """Returns a ``FileCredentialStore`` bound to the configured credentials file."""
    return FileCredentialStore(path=resolve_credentials_path(config))


def get_available_provider_names() -> list[str]:
    """Returns local OpenAI-compatible aliases plus all built-in Tau catalog providers."""
    return [
        *LOCAL_COMPAT_PROVIDERS,
        *(entry.name for entry in BUILTIN_PROVIDER_CATALOG),
    ]


def get_configured_model_name(config: dict) -> str:
    """
    Resolves the configured model name for cache/scratchpad directory naming.

    Falls back to the catalog entry's ``default_model`` for built-in providers,
    or ``<provider>_default_model`` otherwise.
    """
    api_settings = _api_settings(config)
    provider = _normalize_provider_alias(api_settings.get("provider", "llama_cpp"))
    model = str(api_settings.get("model") or "").strip()
    if model:
        return model

    entry = builtin_provider_entry(provider)
    if entry is not None and entry.default_model:
        return entry.default_model
    return f"{provider}_default_model"


def normalize_local_base_url(base_url: str) -> str:
    """
    Normalizes a local OpenAI-compatible base URL.

    Strips trailing slashes. Bare host URLs like ``http://localhost:11434`` get
    ``/v1`` appended, while URLs already ending in ``/v1``, ``/chat/completions``,
    or ``/responses`` are left unchanged.
    """
    url = str(base_url or "").strip().rstrip("/")
    if not url:
        return url
    lowered = url.lower()
    if lowered.endswith(("/v1", "/chat/completions", "/responses")):
        return url
    return f"{url}/v1"


def build_model_provider(config: dict) -> tuple[ClosableModelProvider, str]:
    """
    Builds a runtime Tau model provider from the configuration.

    Returns a ``(provider, model)`` tuple. The caller owns the provider and
    must close it with ``await provider.aclose()`` when done.
    """
    api_settings = _api_settings(config)
    provider = _normalize_provider_alias(api_settings.get("provider", "llama_cpp"))
    configured_model = str(api_settings.get("model") or "").strip() or None
    configured_base_url = str(api_settings.get("base_url") or "").strip() or None
    thinking_level = str(api_settings.get("thinking_level") or "").strip().lower()
    if thinking_level and thinking_level not in KNOWN_THINKING_LEVELS:
        raise ValueError(
            f"Invalid thinking_level '{thinking_level}' in api_settings. "
            f"Valid levels: {', '.join(KNOWN_THINKING_LEVELS)} "
            f"(use 'off' or leave empty to disable thinking)."
        )
    thinking_format = str(api_settings.get("thinking_format") or "").strip()
    max_tokens = api_settings.get("max_tokens")
    timeout_seconds = float(api_settings.get("timeout_seconds") or 180)
    max_retries = int(api_settings.get("default_max_retries") or 3)
    retry_delay_seconds = float(api_settings.get("default_retry_delay_seconds") or 5)

    credential_store = get_credential_store(config)

    # --- Path A: Built-in Tau catalog provider ---
    if builtin_provider_entry(provider) is not None:
        provider_cfg = provider_config_from_catalog_entry(provider)
        model = configured_model or provider_cfg.default_model

        overrides: dict = {
            "timeout_seconds": timeout_seconds,
            "max_retries": max_retries,
            "max_retry_delay_seconds": retry_delay_seconds,
        }
        if configured_base_url:
            overrides["base_url"] = configured_base_url.rstrip("/")
        if model not in provider_cfg.models:
            # Allow custom or newer model IDs not yet listed in Tau's static catalog.
            overrides["models"] = (*provider_cfg.models, model)
        provider_cfg = dataclasses.replace(provider_cfg, **overrides)

        runtime_provider = create_model_provider(
            provider_cfg,
            credential_store=credential_store,
            model=model,
            thinking_level=cast(ThinkingLevel | None, thinking_level or None),
        )
        logging.info(f"Built Tau catalog provider '{provider}' for model '{model}'.")
        return runtime_provider, model

    # --- Path B: Local / custom OpenAI-compatible provider ---
    if provider in LOCAL_COMPAT_PROVIDERS:
        base_url = normalize_local_base_url(
            configured_base_url or DEFAULT_LOCAL_BASE_URL
        )
        api_key = credential_store.get(provider)
        if thinking_level in ("", "off"):
            reasoning_effort = None
        else:
            reasoning_effort = thinking_level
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
            f"Built local OpenAI-compatible provider '{provider}' at {base_url} "
            f"for model '{model}' (thinking_level='{thinking_level or 'off'}', "
            f"thinking_format='{effective_thinking_format}')."
        )
        return local_provider, model

    supported = ", ".join(get_available_provider_names())
    raise ValueError(
        f"Unsupported API provider '{provider}'. Supported providers: {supported}"
    )


def _check_local_server_reachable(config: dict) -> None:
    """Fails fast with a clear error if a local OpenAI-compatible server is unreachable."""
    api_settings = _api_settings(config)
    provider = _normalize_provider_alias(api_settings.get("provider", "llama_cpp"))
    if provider not in LOCAL_COMPAT_PROVIDERS:
        return

    configured_base_url = str(api_settings.get("base_url") or "").strip()
    base_url = normalize_local_base_url(configured_base_url or DEFAULT_LOCAL_BASE_URL)
    server_root = base_url[: -len("/v1")] if base_url.endswith("/v1") else base_url

    probe_urls = [f"{base_url}/models", f"{server_root}/health"]
    last_error: Exception | None = None
    for url in probe_urls:
        try:
            response = httpx.get(url, timeout=5)
            if response.status_code < 500:
                logging.info(
                    f"Successfully reached local provider '{provider}' at {base_url} "
                    f"(probe {url} returned HTTP {response.status_code})."
                )
                return
            last_error = RuntimeError(
                f"Probe {url} returned HTTP {response.status_code}"
            )
        except httpx.HTTPError as exc:
            last_error = exc
            logging.debug(f"Local provider probe failed for {url}: {exc}")

    raise RuntimeError(
        f"Could not connect to local provider '{provider}' at {base_url}. "
        f"Please ensure the server is running and accessible. Last error: {last_error}"
    )


def verify_provider_connection(config: dict) -> None:
    """
    Validates the configured provider, model, and credentials upfront.

    Raises ``ValueError`` for unsupported providers/configurations and
    ``RuntimeError`` for missing credentials or unreachable local servers.
    """
    api_settings = _api_settings(config)
    provider = _normalize_provider_alias(api_settings.get("provider", "llama_cpp"))

    async def _validate() -> str:
        runtime_provider, model = build_model_provider(config)
        try:
            logging.info(
                f"Provider configuration validated: provider='{provider}', model='{model}'."
            )
            return model
        finally:
            await runtime_provider.aclose()

    try:
        asyncio.run(_validate())
    except RuntimeError as exc:
        # Covers both ProviderAuthError and the plain RuntimeError raised by
        # tau_coding when a provider API key cannot be resolved.
        credentials_path = resolve_credentials_path(config)
        raise RuntimeError(
            f"Provider '{provider}' could not be initialized: {exc}. "
            f"If a credential is missing, add it to '{credentials_path}' "
            f"(copy 'tau_credentials.example.json' and set the '{provider}' "
            f"entry) or save it via the GUI's Project Credentials panel."
        ) from exc

    _check_local_server_reachable(config)
