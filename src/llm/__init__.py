"""LLM interaction package handling model connections, tools, and telemetry."""

from src.llm.api import (
    _clean_response_text,
    call_llm_api,
    get_cache_path,
    load_from_cache,
    save_to_cache,
)
from src.llm.memory_tools import (
    create_consolidation_tools,
    create_memory_read_tools,
    create_memory_write_tools,
)
from src.llm.provider import (
    LOCAL_COMPAT_PROVIDERS,
    THINKING_FORMAT_CHOICES,
    THINKING_LEVEL_CHOICES,
    build_model_provider,
    detect_context_window,
    get_available_provider_names,
    get_bm_tool_output_char_cap,
    get_configured_model_name,
    get_credential_store,
    get_editorial_summary_window,
    get_resolved_context_window,
    get_section_chunking_char_limit,
    verify_provider_connection,
)
from src.llm.telemetry import (
    KNOWN_TELEMETRY_STAGES,
    RunTelemetry,
    StageTelemetry,
    format_telemetry_summary,
)

__all__ = [
    "KNOWN_TELEMETRY_STAGES",
    "LOCAL_COMPAT_PROVIDERS",
    "RunTelemetry",
    "StageTelemetry",
    "THINKING_FORMAT_CHOICES",
    "THINKING_LEVEL_CHOICES",
    "_clean_response_text",
    "build_model_provider",
    "call_llm_api",
    "create_consolidation_tools",
    "create_memory_read_tools",
    "create_memory_write_tools",
    "detect_context_window",
    "format_telemetry_summary",
    "get_available_provider_names",
    "get_bm_tool_output_char_cap",
    "get_cache_path",
    "get_configured_model_name",
    "get_credential_store",
    "get_editorial_summary_window",
    "get_resolved_context_window",
    "get_section_chunking_char_limit",
    "load_from_cache",
    "save_to_cache",
    "verify_provider_connection",
]
