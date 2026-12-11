"""Offline unit tests for Tau LLM API, provider probing, compaction, and telemetry."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import pathlib
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from tau_agent import (
    AssistantMessage,
    TextContent,
    ToolCall,
    Usage,
    UsageCost,
)
from tau_agent.harness import AgentHarness
from tau_ai import (
    AssistantDoneEvent,
    AssistantErrorEvent,
    AssistantStartEvent,
    FakeProvider,
    TextDeltaEvent,
    ThinkingDeltaEvent,
)
from tau_ai.openai_compatible import _apply_chat_reasoning
from tau_coding.context_window import COMPACTION_SUMMARY_PREFIX
from tau_coding.credentials import FileCredentialStore
from tau_coding.provider_config import (
    ProviderConfigError,
    provider_config_from_catalog_entry,
)
from tau_coding.provider_runtime import create_model_provider

from src.llm.api import (
    _clean_response_text,
    _run_tau_agent_async,
    call_llm_api,
    get_cache_path,
    load_from_cache,
    save_to_cache,
)
from src.llm.provider import (
    build_model_provider,
    detect_context_window,
    get_available_provider_names,
    get_configured_model_name,
    get_credential_store,
    normalize_local_base_url,
    verify_provider_connection,
)
from src.llm.telemetry import RunTelemetry, format_telemetry_summary


def _partial() -> AssistantMessage:
    return AssistantMessage(content=[])


def _text_stream(
    text: str,
    reasoning: str = "",
    *,
    input_tokens: int = 11,
    output_tokens: int = 7,
) -> list:
    events = [AssistantStartEvent(partial=_partial())]
    if reasoning:
        events.append(
            ThinkingDeltaEvent(content_index=0, delta=reasoning, partial=_partial())
        )
    events.append(TextDeltaEvent(content_index=0, delta=text, partial=_partial()))
    events.append(
        AssistantDoneEvent(
            reason="stop",
            message=AssistantMessage(
                content=[TextContent(text=text)],
                stop_reason="stop",
                usage=Usage(
                    input=input_tokens,
                    output=output_tokens,
                    reasoning=3,
                    total_tokens=input_tokens + output_tokens + 3,
                    cost=UsageCost(total=0.00042),
                ),
            ),
        )
    )
    return events


def _tool_call_stream(
    tool_name: str,
    arguments: dict,
    call_id: str = "call_1",
    *,
    input_tokens: int = 10,
) -> list:
    message = AssistantMessage(
        content=[ToolCall(id=call_id, name=tool_name, arguments=arguments)],
        stop_reason="toolUse",
        usage=Usage(
            input=input_tokens,
            output=5,
            total_tokens=input_tokens + 5,
            cost=UsageCost(total=0.0001),
        ),
    )
    return [
        AssistantStartEvent(partial=_partial()),
        AssistantDoneEvent(reason="toolUse", message=message),
    ]


def _error_stream(reason: str = "error") -> list:
    return [
        AssistantErrorEvent(
            reason=reason,
            error=AssistantMessage(
                content=[],
                stop_reason="error",
                error_message="simulated failure",
            ),
        )
    ]


class TestCleanResponseText(unittest.TestCase):
    def test_strips_thinking_blocks(self):
        raw = "<think>Internal deliberation</think>Final chapter text."
        self.assertEqual(_clean_response_text(raw), "Final chapter text.")

    def test_strips_channel_delimiters(self):
        raw = "<|channel|>thought<channel|>Hidden reasoning. Actual story output."
        cleaned = _clean_response_text(raw)
        self.assertNotIn("<|channel|>", cleaned)
        self.assertNotIn("<channel|>", cleaned)
        self.assertTrue(cleaned.endswith("Actual story output."))

    def test_strips_partial_thought_channel_block(self):
        raw = "<|channel|>thought some reasoning<|channel|>Actual story output."
        self.assertEqual(_clean_response_text(raw), "Actual story output.")

    def test_empty_text_passthrough(self):
        self.assertEqual(_clean_response_text(""), "")
        self.assertIsNone(_clean_response_text(None))


class TestPromptCache(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.cache_dir = pathlib.Path(self.temp_dir.name) / "cache"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_save_and_load_roundtrip(self):
        prompt = "Write a chapter about rain."
        save_to_cache(prompt, "Cached chapter text.", str(self.cache_dir), "prefix x")
        loaded = load_from_cache(prompt, str(self.cache_dir), "prefix x")
        self.assertEqual(loaded, "Cached chapter text.")

    def test_cache_path_prefix_sanitized(self):
        path = get_cache_path("prompt", str(self.cache_dir), "weird/prefix!*")
        self.assertNotIn("/", path.name)
        self.assertTrue(path.name.startswith("weird_prefix"))

    def test_load_missing_cache_returns_none(self):
        self.assertIsNone(load_from_cache("nope", str(self.cache_dir), None))


class TestProviderHelpers(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp_dir.name)
        self.credentials_file = self.root / "tau_credentials.json"

    def tearDown(self):
        self.temp_dir.cleanup()

    def _config(self, **overrides) -> dict:
        api_settings = {
            "provider": "llama_cpp",
            "model": "qwen4:Q8",
            "credentials_file": str(self.credentials_file),
        }
        api_settings.update(overrides)
        return {"api_settings": api_settings}

    def test_normalize_local_base_url(self):
        self.assertEqual(
            normalize_local_base_url("http://localhost:11434"),
            "http://localhost:11434/v1",
        )
        self.assertEqual(
            normalize_local_base_url("http://localhost:11434/"),
            "http://localhost:11434/v1",
        )
        self.assertEqual(
            normalize_local_base_url("http://localhost:11434/v1"),
            "http://localhost:11434/v1",
        )
        self.assertEqual(
            normalize_local_base_url("https://api.example.com/chat/completions"),
            "https://api.example.com/chat/completions",
        )
        self.assertEqual(
            normalize_local_base_url("https://api.example.com"),
            "https://api.example.com/v1",
        )

    def test_get_credential_store_uses_project_file_not_tau_home(self):
        config = self._config()
        store = get_credential_store(config)
        self.assertEqual(store.path, self.credentials_file)
        with patch(
            "tau_coding.credentials.credentials_path",
            side_effect=AssertionError("~/.tau/ must not be used"),
        ):
            store2 = get_credential_store(config)
            store2.set("llama_cpp", "sk-test")
            self.assertEqual(store2.get("llama_cpp"), "sk-test")

    def test_get_credential_store_default_path(self):
        config = {"api_settings": {"provider": "llama_cpp"}}
        store = get_credential_store(config)
        self.assertEqual(store.path.name, "tau_credentials.json")
        self.assertTrue(store.path.is_absolute())
        self.assertEqual(store.path.parent, pathlib.Path(__file__).resolve().parents[1])

    def test_get_configured_model_name(self):
        self.assertEqual(
            get_configured_model_name(self._config(model="custom-model")),
            "custom-model",
        )
        self.assertEqual(
            get_configured_model_name({"api_settings": {"provider": "openai"}}),
            "gpt-5.4",
        )
        self.assertEqual(
            get_configured_model_name({"api_settings": {"provider": "llama_cpp"}}),
            "llama_cpp_default_model",
        )

    def test_get_available_provider_names(self):
        names = get_available_provider_names()
        self.assertEqual(names[:3], ["llama_cpp", "ollama", "openai_compatible"])
        self.assertIn("openai", names)
        self.assertIn("anthropic", names)
        self.assertIn("google", names)
        self.assertIn("huggingface", names)

    def test_local_provider_alias_normalization(self):
        provider, model = build_model_provider(
            self._config(provider="llama.cpp", base_url="http://localhost:11434")
        )
        try:
            self.assertEqual(model, "qwen4:Q8")
            self.assertEqual(provider._config.base_url, "http://localhost:11434/v1")
        finally:
            asyncio.run(provider.aclose())

    def test_local_provider_omits_authorization_header_without_key(self):
        provider, _ = build_model_provider(
            self._config(base_url="http://localhost:11434/v1")
        )
        try:
            config = provider._config
            self.assertTrue(config.omit_authorization_header)
            self.assertEqual(config.api_key, "")
            self.assertFalse(config.infer_api_from_model)
            self.assertEqual(dict(config.compat), {"supportsStore": False})
        finally:
            asyncio.run(provider.aclose())

    def test_local_provider_includes_key_when_stored(self):
        FileCredentialStore(path=self.credentials_file).set("llama_cpp", "sk-local")
        provider, _ = build_model_provider(self._config())
        try:
            config = provider._config
            self.assertFalse(config.omit_authorization_header)
            self.assertEqual(config.api_key, "sk-local")
        finally:
            asyncio.run(provider.aclose())

    def test_local_provider_thinking_configuration(self):
        provider, _ = build_model_provider(
            self._config(
                thinking_level="low",
                thinking_format="qwen-chat-template",
                max_tokens=16384,
                timeout_seconds=180,
                default_max_retries=10,
                default_retry_delay_seconds=5,
            )
        )
        try:
            config = provider._config
            self.assertEqual(config.thinking_format, "qwen-chat-template")
            self.assertEqual(config.reasoning_effort, "low")
            self.assertEqual(config.max_tokens, 16384)
            self.assertEqual(config.timeout_seconds, 180.0)
            self.assertEqual(config.max_retries, 10)
            self.assertEqual(config.max_retry_delay_seconds, 5.0)
        finally:
            asyncio.run(provider.aclose())

        for level in ("off", ""):
            provider_off, _ = build_model_provider(self._config(thinking_level=level))
            try:
                self.assertIsNone(provider_off._config.reasoning_effort)
            finally:
                asyncio.run(provider_off.aclose())

    def test_qwen_chat_template_payload_generation(self):
        payload_on: dict = {}
        _apply_chat_reasoning(
            payload_on,
            reasoning_effort="low",
            reasoning_effort_parameter="reasoning_effort",
            thinking_format="qwen-chat-template",
            include_reasoning_effort_none=False,
        )
        self.assertEqual(
            payload_on["chat_template_kwargs"],
            {"enable_thinking": True, "preserve_thinking": True},
        )

        payload_off: dict = {}
        _apply_chat_reasoning(
            payload_off,
            reasoning_effort=None,
            reasoning_effort_parameter="reasoning_effort",
            thinking_format="qwen-chat-template",
            include_reasoning_effort_none=False,
        )
        self.assertEqual(
            payload_off["chat_template_kwargs"],
            {"enable_thinking": False, "preserve_thinking": True},
        )

    def test_invalid_thinking_level_rejected(self):
        with self.assertRaises(ValueError):
            build_model_provider(self._config(thinking_level="ultra"))

    def test_unsupported_provider_raises(self):
        with self.assertRaises(ValueError) as ctx:
            build_model_provider(self._config(provider="not_a_provider"))
        self.assertIn("llama_cpp", str(ctx.exception))

    def test_catalog_provider_construction_with_keys(self):
        store = FileCredentialStore(path=self.credentials_file)
        store.set("openai", "sk-openai-test")
        store.set("anthropic", "sk-ant-test")
        store.set("google", "gemini-test")
        with patch(
            "tau_coding.credentials.credentials_path",
            side_effect=AssertionError("~/.tau/ must not be used"),
        ):
            for provider_name in ("openai", "anthropic", "google"):
                provider, model = build_model_provider(
                    self._config(provider=provider_name, model="")
                )
                try:
                    self.assertTrue(model)
                finally:
                    asyncio.run(provider.aclose())

    def test_catalog_provider_missing_key_raises(self):
        with patch.dict(
            "os.environ",
            {"OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": "", "GEMINI_API_KEY": ""},
        ):
            config = self._config(provider="openai", model="")
            with self.assertRaises(RuntimeError) as ctx:
                build_model_provider(config)
            self.assertIn("API key", str(ctx.exception))

    def test_catalog_provider_custom_model_id(self):
        FileCredentialStore(path=self.credentials_file).set("openai", "sk-test")
        provider, model = build_model_provider(
            self._config(provider="openai", model="gpt-99-unlisted-custom")
        )
        try:
            self.assertEqual(model, "gpt-99-unlisted-custom")
        finally:
            asyncio.run(provider.aclose())

    def test_catalog_provider_model_validation_still_applies(self):
        FileCredentialStore(path=self.credentials_file).set("openai", "sk-test")
        store = get_credential_store(self._config(provider="openai"))
        cfg = provider_config_from_catalog_entry("openai")
        with self.assertRaises(ProviderConfigError):
            create_model_provider(
                cfg, credential_store=store, model="totally-unlisted-model"
            )

    def test_verify_provider_connection_local_unreachable(self):
        config = self._config(
            base_url="http://127.0.0.1:1/v1",
            default_max_retries=1,
        )
        with self.assertRaises(RuntimeError) as ctx:
            verify_provider_connection(config)
        self.assertIn("Could not connect", str(ctx.exception))

    def test_verify_provider_connection_missing_cloud_key(self):
        with patch.dict(
            "os.environ",
            {"OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": "", "GEMINI_API_KEY": ""},
        ):
            config = self._config(provider="openai", model="")
            with self.assertRaises(RuntimeError) as ctx:
                verify_provider_connection(config)
        message = str(ctx.exception)
        self.assertIn("could not be initialised", message)
        self.assertIn("tau_credentials", message)

    def test_verify_provider_connection_unsupported_provider(self):
        config = self._config(provider="bogus")
        with self.assertRaises(ValueError):
            verify_provider_connection(config)

    def test_detect_context_window_override_and_catalogue(self):
        cw, src = detect_context_window(self._config(context_window=65536))
        self.assertEqual(cw, 65536)
        self.assertIn("override", src)

        cw_cat, src_cat = detect_context_window(
            {"api_settings": {"provider": "openai", "model": "gpt-4.1"}}
        )
        self.assertEqual(cw_cat, 1047576)
        self.assertIn("catalogue", src_cat)

    def test_detect_context_window_llama_cpp_props_and_slots(self):
        def _resp(status: int, data):
            m = MagicMock()
            m.status_code = status
            m.json.return_value = data
            return m

        with patch(
            "src.llm.provider.httpx.get",
            return_value=_resp(200, {"default_generation_settings": {"n_ctx": 49152}}),
        ):
            cw, src = detect_context_window(
                self._config(base_url="http://localhost:11434/v1")
            )
            self.assertEqual(cw, 49152)
            self.assertIn("/props", src)

        with patch(
            "src.llm.provider.httpx.get",
            side_effect=[
                _resp(404, {}),
                _resp(200, [{"id": 0, "n_ctx": 16384}]),
            ],
        ):
            cw_slots, src_slots = detect_context_window(
                self._config(base_url="http://localhost:11434/v1")
            )
            self.assertEqual(cw_slots, 16384)
            self.assertIn("/slots", src_slots)

    def test_detect_context_window_ollama_and_fallback(self):
        m = MagicMock()
        m.status_code = 200
        m.json.return_value = {
            "parameters": "temperature 0.7\nnum_ctx 24576",
            "model_info": {"qwen.context_length": 32768},
        }
        with patch("src.llm.provider.httpx.post", return_value=m):
            cw, src = detect_context_window(
                self._config(provider="ollama", base_url="http://localhost:11434/v1")
            )
            self.assertEqual(cw, 24576)
            self.assertIn("ollama", src)

        # Safe fallback when unreachable
        cw_fb, src_fb = detect_context_window(
            self._config(base_url="http://127.0.0.1:1/v1")
        )
        self.assertEqual(cw_fb, 32768)
        self.assertIn("fallback", src_fb)


class TestRunTauAgentAsync(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp_dir.name)
        self.credentials_file = self.root / "tau_credentials.json"

    def tearDown(self):
        self.temp_dir.cleanup()

    def _config(self, **overrides) -> dict:
        api_settings = {
            "provider": "llama_cpp",
            "model": "qwen4:Q8",
            "credentials_file": str(self.credentials_file),
        }
        api_settings.update(overrides)
        return {"api_settings": api_settings, "cache_dir": str(self.root)}

    def test_single_turn_streaming_with_thinking(self):
        fake = FakeProvider([_text_stream("Once upon a time.", reasoning="Hmm...")])
        telemetry = RunTelemetry()
        result = asyncio.run(
            _run_tau_agent_async(
                "Write a story.",
                self._config(),
                provider_override=fake,
                telemetry=telemetry,
                stage="writer",
            )
        )
        self.assertEqual(result, "Once upon a time.")
        self.assertEqual(telemetry.total_calls, 1)
        self.assertEqual(telemetry.stages["writer"].input_tokens, 11)
        self.assertIn("writer", format_telemetry_summary(telemetry))

    def test_system_prompt_passed_to_harness(self):
        fake = FakeProvider([_text_stream("Hello!")])
        asyncio.run(
            _run_tau_agent_async(
                "Hi.",
                self._config(),
                system_prompt="You are a novelist.",
                provider_override=fake,
            )
        )
        _, system, _, _ = fake.calls[0]
        self.assertEqual(system, "You are a novelist.")

    def test_defensive_cleaning_of_stray_thinking_tokens(self):
        fake = FakeProvider(
            [_text_stream("<think>Hidden deliberation</think>Real chapter text.")]
        )
        result = asyncio.run(
            _run_tau_agent_async("Write.", self._config(), provider_override=fake)
        )
        self.assertEqual(result, "Real chapter text.")

    def test_assistant_error_event_raises(self):
        fake = FakeProvider([_error_stream()])
        with self.assertRaises(RuntimeError) as ctx:
            asyncio.run(
                _run_tau_agent_async("Write.", self._config(), provider_override=fake)
            )
        self.assertIn("simulated failure", str(ctx.exception))

    def test_multi_turn_tool_execution_and_completion_nudge(self):
        from tau_agent import AgentTool, AgentToolResult

        done = {"ok": False}

        async def finish_fn(tool_call_id, arguments, signal=None, on_update=None):
            done["ok"] = True
            return AgentToolResult(content=[TextContent(text="committed")])

        tool = AgentTool(
            name="commit_step",
            label="Commit",
            description="Commits step.",
            parameters={"type": "object", "properties": {}},
            execute_fn=finish_fn,
        )
        # First turn forgets to call commit_step; nudge recovers it!
        fake = FakeProvider(
            [
                _text_stream("Thinking aloud without calling tool."),
                _tool_call_stream("commit_step", {}),
                _text_stream("Done properly."),
            ]
        )
        result = asyncio.run(
            _run_tau_agent_async(
                "Commit.",
                self._config(),
                tools=[tool],
                completion_check=lambda: (
                    None if done["ok"] else "Please call commit_step now."
                ),
                max_nudges=2,
                provider_override=fake,
            )
        )
        self.assertTrue(done["ok"])
        self.assertEqual(result, "Done properly.")
        self.assertEqual(len(fake.calls), 3)

    def test_duplicate_tool_call_loop_detector(self):
        from tau_agent import AgentTool, AgentToolResult

        async def search_fn(tool_call_id, arguments, signal=None, on_update=None):
            return AgentToolResult(content=[TextContent(text="result")])

        tool = AgentTool(
            name="bm_search",
            label="Search",
            description="Search.",
            parameters={"type": "object", "properties": {}},
            execute_fn=search_fn,
        )
        fake = FakeProvider(
            [
                _tool_call_stream("bm_search", {"query": "same"}, "c1"),
                _tool_call_stream("bm_search", {"query": "same"}, "c2"),
                _tool_call_stream("bm_search", {"query": "same"}, "c3"),
                _text_stream("Stopped repeating."),
            ]
        )
        result = asyncio.run(
            _run_tau_agent_async(
                "Search.",
                self._config(),
                tools=[tool],
                max_turns=None,
                provider_override=fake,
            )
        )
        self.assertEqual(result, "Stopped repeating.")
        # On the 4th call (after c3 was intercepted), toolResult contains LOOP_DETECTED.
        last_msgs = fake.calls[-1][2]
        tool_texts = [m.text for m in last_msgs if m.role == "toolResult"]
        self.assertTrue(any("LOOP_DETECTED" in t for t in tool_texts))

    def test_tiered_context_compaction_and_read_gate(self):
        from tau_agent import AgentTool, AgentToolResult

        big_payload = "X" * 1000

        async def read_fn(tool_call_id, arguments, signal=None, on_update=None):
            return AgentToolResult(content=[TextContent(text=big_payload)])

        async def write_fn(tool_call_id, arguments, signal=None, on_update=None):
            return AgentToolResult(content=[TextContent(text="saved")])

        bm_read = AgentTool(
            name="bm_read",
            label="Read",
            description="Read.",
            parameters={"type": "object", "properties": {}},
            execute_fn=read_fn,
        )
        plan_tool = AgentTool(
            name="plan_next_chapter",
            label="Plan",
            description="Plan.",
            parameters={"type": "object", "properties": {}},
            execute_fn=write_fn,
        )

        # Tier 1 (>= 70% of 1000 = 700) across 3 turns prunes earliest toolResult
        cfg_t1 = self._config(context_window=1000)
        fake_t1 = FakeProvider(
            [
                _tool_call_stream("bm_read", {"id": "1"}, "c1", input_tokens=200),
                _tool_call_stream("bm_read", {"id": "2"}, "c2", input_tokens=300),
                _tool_call_stream("bm_read", {"id": "3"}, "c3", input_tokens=760),
                _text_stream("Finished with Tier 1 pruning."),
            ]
        )
        res_t1 = asyncio.run(
            _run_tau_agent_async(
                "Initial prompt.",
                cfg_t1,
                tools=[bm_read, plan_tool],
                provider_override=fake_t1,
            )
        )
        self.assertEqual(res_t1, "Finished with Tier 1 pruning.")
        msgs_after_t1 = fake_t1.calls[-1][2]
        self.assertEqual(msgs_after_t1[0].text, "Initial prompt.")
        self.assertTrue(
            any(
                "[Compacted earlier bm_read result" in getattr(m, "text", "")
                for m in msgs_after_t1
            )
        )

        # Tier 2 (>= 85% of 1000 = 850) + Tier 3 read gate
        cfg_t2 = self._config(context_window=1000)
        fake_t2 = FakeProvider(
            [
                _tool_call_stream("bm_read", {"id": "a"}, "ca", input_tokens=200),
                _tool_call_stream("bm_read", {"id": "b"}, "cb", input_tokens=900),
                # Compaction summary call consumed here:
                _text_stream("Summary of early turn."),
                # Compaction #2 completes max_compactions=2; next over-limit turn
                # activates Tier 3 read-tool gate for subsequent reads.
                _tool_call_stream("bm_read", {"id": "c"}, "cc", input_tokens=900),
                _text_stream("Summary 2."),
                _tool_call_stream("bm_read", {"id": "d"}, "cd", input_tokens=950),
                _tool_call_stream("bm_read", {"id": "e"}, "ce", input_tokens=950),
                _tool_call_stream(
                    "plan_next_chapter", {"title": "Ch"}, "cp", input_tokens=950
                ),
                _text_stream("Finished despite context pressure."),
            ]
        )
        res_t2 = asyncio.run(
            _run_tau_agent_async(
                "Initial prompt.",
                cfg_t2,
                tools=[bm_read, plan_tool],
                provider_override=fake_t2,
            )
        )
        self.assertEqual(res_t2, "Finished despite context pressure.")

        # Verify COMPACTION_SUMMARY_PREFIX appeared and read gate fired on cd!
        def _msg_text(msg) -> str:
            if hasattr(msg, "text") and isinstance(msg.text, str):
                return msg.text
            content = getattr(msg, "content", None)
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "\n".join(getattr(part, "text", "") for part in content)
            return ""

        all_texts = [_msg_text(m) for call in fake_t2.calls for m in call[2]]
        self.assertTrue(any(t.startswith(COMPACTION_SUMMARY_PREFIX) for t in all_texts))
        self.assertTrue(any("CONTEXT_LIMIT_APPROACHING" in t for t in all_texts))


class TestCallLlmApi(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp_dir.name)
        self.credentials_file = self.root / "tau_credentials.json"

    def tearDown(self):
        self.temp_dir.cleanup()

    def _config(self, **overrides) -> dict:
        api_settings = {
            "provider": "llama_cpp",
            "model": "qwen4:Q8",
            "credentials_file": str(self.credentials_file),
            "default_max_retries": 3,
            "default_retry_delay_seconds": 0,
        }
        api_settings.update(overrides)
        return {
            "api_settings": api_settings,
            "cache_dir": str(self.root / "cache"),
        }

    def test_success_and_cache_write(self):
        fake = FakeProvider([_text_stream("Chapter text.")])
        with patch("src.llm.api.build_model_provider", return_value=(fake, "qwen4:Q8")):
            result = call_llm_api("Write.", self._config(), cache_prefix="ch1")
        self.assertEqual(result, "Chapter text.")
        cached_files = list((self.root / "cache").glob("ch1_*.json"))
        self.assertEqual(len(cached_files), 1)
        cached = json.loads(cached_files[0].read_text(encoding="utf-8"))
        self.assertEqual(cached["response"], "Chapter text.")

    def test_cache_hit_skips_provider(self):
        fake = FakeProvider([_text_stream("Chapter text."), _text_stream("Unused.")])
        config = self._config()
        with patch("src.llm.api.build_model_provider", return_value=(fake, "qwen4:Q8")):
            first = call_llm_api("Write.", config, cache_prefix="ch1")
            second = call_llm_api("Write.", config, cache_prefix="ch1")
        self.assertEqual(first, "Chapter text.")
        self.assertEqual(second, "Chapter text.")
        self.assertEqual(len(fake.calls), 1)

    def test_use_cache_false_always_calls_provider(self):
        fake = FakeProvider([_text_stream("One."), _text_stream("Two.")])
        config = self._config()
        with patch("src.llm.api.build_model_provider", return_value=(fake, "qwen4:Q8")):
            first = call_llm_api("Write.", config, use_cache=False)
            second = call_llm_api("Write.", config, use_cache=False)
        self.assertEqual(first, "One.")
        self.assertEqual(second, "Two.")
        self.assertEqual(len(fake.calls), 2)

    def test_tools_bypass_cache(self):
        from tau_agent import AgentTool, AgentToolResult

        async def ok_tool(tool_call_id, arguments, signal=None, on_update=None):
            return AgentToolResult(content=[TextContent(text="ok")])

        tool = AgentTool(
            name="noop",
            label="Noop",
            description="No-op tool.",
            parameters={"type": "object", "properties": {}},
            execute_fn=ok_tool,
        )
        fake = FakeProvider(
            [_tool_call_stream("noop", {}), _text_stream("Answer.")] * 2
        )
        config = self._config()
        with patch("src.llm.api.build_model_provider", return_value=(fake, "qwen4:Q8")):
            first = call_llm_api("Write.", config, tools=[tool], cache_prefix="ch1")
            second = call_llm_api("Write.", config, tools=[tool], cache_prefix="ch1")
        self.assertEqual(first, "Answer.")
        self.assertEqual(second, "Answer.")
        self.assertEqual(len(fake.calls), 4)
        self.assertFalse(any((self.root / "cache").glob("*.json")))

    def test_retry_then_success(self):
        fake = FakeProvider([_error_stream(), _text_stream("Recovered text.")])
        config = self._config(default_max_retries=3, default_retry_delay_seconds=7)
        with (
            patch(
                "src.llm.api.build_model_provider",
                return_value=(fake, "qwen4:Q8"),
            ),
            patch("src.llm.api.time.sleep") as mock_sleep,
        ):
            result = call_llm_api("Write.", config)
        self.assertEqual(result, "Recovered text.")
        mock_sleep.assert_called_once_with(7)

    def test_exhausted_retries_returns_none(self):
        fake = FakeProvider([_error_stream(), _error_stream(), _error_stream()])
        config = self._config(default_max_retries=3)
        with (
            patch(
                "src.llm.api.build_model_provider",
                return_value=(fake, "qwen4:Q8"),
            ),
            patch("src.llm.api.time.sleep"),
        ):
            result = call_llm_api("Write.", config)
        self.assertIsNone(result)

    def test_terminate_on_api_failure_exits(self):
        fake = FakeProvider([_error_stream()])
        config = self._config(default_max_retries=1, terminate_on_api_failure=True)
        with (
            patch(
                "src.llm.api.build_model_provider",
                return_value=(fake, "qwen4:Q8"),
            ),
            patch("src.llm.api.time.sleep"),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit):
                call_llm_api("Write.", config)

    def test_max_turns_zero_maps_to_unlimited_none(self):
        from tau_agent import AgentTool, AgentToolResult

        async def ok_tool(tool_call_id, arguments, signal=None, on_update=None):
            return AgentToolResult(content=[TextContent(text="ok")])

        tool = AgentTool(
            name="noop",
            label="Noop",
            description="No-op tool.",
            parameters={"type": "object", "properties": {}},
            execute_fn=ok_tool,
        )
        fake = FakeProvider([_tool_call_stream("noop", {}), _text_stream("Done.")])
        captured: dict = {}

        def spy_harness(harness_config, **kwargs):
            captured["max_turns"] = harness_config.max_turns
            return AgentHarness(harness_config, **kwargs)

        with (
            patch(
                "src.llm.api.build_model_provider",
                return_value=(fake, "qwen4:Q8"),
            ),
            patch("src.llm.api.AgentHarness", side_effect=spy_harness),
        ):
            res = call_llm_api("Write.", self._config(max_turns=0), tools=[tool])
        self.assertEqual(res, "Done.")
        self.assertIsNone(captured["max_turns"])


if __name__ == "__main__":
    unittest.main()
