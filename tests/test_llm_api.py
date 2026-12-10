import asyncio
import contextlib
import io
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from tau_ai import (
    AssistantDoneEvent,
    AssistantErrorEvent,
    AssistantStartEvent,
    FakeProvider,
    TextDeltaEvent,
    ThinkingDeltaEvent,
)
from tau_ai.openai_compatible import _apply_chat_reasoning
from tau_agent import (
    AssistantMessage,
    TextContent,
    ToolCall,
    Usage,
    UsageCost,
)
from tau_agent.harness import AgentHarness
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
    get_available_provider_names,
    get_configured_model_name,
    get_credential_store,
    normalize_local_base_url,
    verify_provider_connection,
)


def _partial() -> AssistantMessage:
    """Minimal placeholder partial message for provider delta events."""
    return AssistantMessage(content=[])


def _text_stream(text: str, reasoning: str = "") -> list:
    """Builds a one-turn FakeProvider stream emitting the given text."""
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
                    input=11,
                    output=7,
                    reasoning=3,
                    total_tokens=21,
                    cost=UsageCost(total=0.00042),
                ),
            ),
        )
    )
    return events


def _tool_call_stream(tool_name: str, arguments: dict, call_id: str = "call_1") -> list:
    """Builds a FakeProvider stream emitting a single tool call turn."""
    message = AssistantMessage(
        content=[ToolCall(id=call_id, name=tool_name, arguments=arguments)],
        stop_reason="toolUse",
    )
    return [
        AssistantStartEvent(partial=_partial()),
        AssistantDoneEvent(reason="toolUse", message=message),
    ]


def _error_stream(reason: str = "error") -> list:
    """Builds a FakeProvider stream emitting an assistant error."""
    return [
        AssistantErrorEvent(
            reason=reason,
            error=AssistantMessage(
                content=[], stop_reason="error", error_message="simulated failure"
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

        # The store must never fall back to ~/.tau/: patch the default path
        # resolver so any implicit use raises.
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
        # Relative default resolves against the project root.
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
            "gpt-5.4",  # openai catalog default_model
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

        # thinking_level "off" or empty disables reasoning effort.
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
                    self.assertTrue(model)  # catalog default_model resolved
                finally:
                    asyncio.run(provider.aclose())

    def test_catalog_provider_missing_key_raises(self):
        # Hermetic: ensure no ambient environment credentials mask the check.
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

    def test_catalog_provider_model_validation_still_applies_without_override(self):
        # Guard: build_model_provider appends unknown models, so validation
        # must pass; a raw create_model_provider call without the override
        # would raise ProviderConfigError.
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
        self.assertIn("could not be initialized", message)
        self.assertIn("tau_credentials", message)

    def test_verify_provider_connection_unsupported_provider(self):
        config = self._config(provider="bogus")
        with self.assertRaises(ValueError):
            verify_provider_connection(config)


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
        result = asyncio.run(
            _run_tau_agent_async(
                "Write a story.",
                self._config(),
                provider_override=fake,
            )
        )
        self.assertEqual(result, "Once upon a time.")
        self.assertEqual(len(fake.calls), 1)
        model, system, messages, tools = fake.calls[0]
        self.assertEqual(model, "qwen4:Q8")
        self.assertEqual(system, "")
        self.assertEqual(tools, [])
        self.assertEqual(messages[-1].role, "user")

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

    def test_multi_turn_tool_execution(self):
        from tau_agent import AgentTool, AgentToolResult

        executed: list[dict] = []

        async def echo_tool(tool_call_id, arguments, signal=None, on_update=None):
            executed.append(dict(arguments))
            return AgentToolResult(content=[TextContent(text="Alice, Bob")])

        tool = AgentTool(
            name="list_characters",
            label="List",
            description="Lists characters.",
            parameters={"type": "object", "properties": {}},
            execute_fn=echo_tool,
        )
        fake = FakeProvider(
            [
                _tool_call_stream("list_characters", {}),
                _text_stream("The characters are Alice and Bob."),
            ]
        )
        result = asyncio.run(
            _run_tau_agent_async(
                "Write.",
                self._config(),
                tools=[tool],
                max_turns=8,
                provider_override=fake,
            )
        )
        self.assertEqual(result, "The characters are Alice and Bob.")
        self.assertEqual(len(executed), 1)
        self.assertEqual(len(fake.calls), 2)
        # The second provider call must include the tool result message.
        second_messages = fake.calls[1][2]
        self.assertEqual(
            [m.role for m in second_messages], ["user", "assistant", "toolResult"]
        )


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
        cache_dir = self.root / "cache"
        self.assertFalse(cache_dir.exists() or list(cache_dir.glob("*.json")))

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
            [
                _tool_call_stream("noop", {}),
                _text_stream("Answer."),
            ]
            * 2
        )
        config = self._config()
        with patch("src.llm.api.build_model_provider", return_value=(fake, "qwen4:Q8")):
            first = call_llm_api("Write.", config, tools=[tool], cache_prefix="ch1")
            second = call_llm_api("Write.", config, tools=[tool], cache_prefix="ch1")
        self.assertEqual(first, "Answer.")
        self.assertEqual(second, "Answer.")
        # Two full agentic runs => 4 provider calls; no cache files written.
        self.assertEqual(len(fake.calls), 4)
        self.assertFalse(any((self.root / "cache").glob("*.json")))

    def test_retry_then_success(self):
        fake = FakeProvider([_error_stream(), _text_stream("Recovered text.")])
        config = self._config(default_max_retries=3, default_retry_delay_seconds=7)
        with (
            patch("src.llm.api.build_model_provider", return_value=(fake, "qwen4:Q8")),
            patch("src.llm.api.time.sleep") as mock_sleep,
        ):
            result = call_llm_api("Write.", config)
        self.assertEqual(result, "Recovered text.")
        mock_sleep.assert_called_once_with(7)

    def test_exhausted_retries_returns_none(self):
        fake = FakeProvider([_error_stream(), _error_stream(), _error_stream()])
        config = self._config(default_max_retries=3)
        with (
            patch("src.llm.api.build_model_provider", return_value=(fake, "qwen4:Q8")),
            patch("src.llm.api.time.sleep"),
        ):
            result = call_llm_api("Write.", config)
        self.assertIsNone(result)

    def test_terminate_on_api_failure_exits(self):
        fake = FakeProvider([_error_stream()])
        config = self._config(default_max_retries=1, terminate_on_api_failure=True)
        with (
            patch("src.llm.api.build_model_provider", return_value=(fake, "qwen4:Q8")),
            patch("src.llm.api.time.sleep"),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit):
                call_llm_api("Write.", config)

    def test_default_max_turns_applied_for_tools(self):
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
        config = self._config(max_turns=5)

        captured: dict = {}

        def spy_harness(harness_config, **kwargs):
            captured["max_turns"] = harness_config.max_turns
            return AgentHarness(harness_config, **kwargs)

        with (
            patch("src.llm.api.build_model_provider", return_value=(fake, "qwen4:Q8")),
            patch("src.llm.api.AgentHarness", side_effect=spy_harness),
        ):
            result = call_llm_api("Write.", config, tools=[tool])
        self.assertEqual(result, "Done.")
        self.assertEqual(captured["max_turns"], 5)


if __name__ == "__main__":
    unittest.main()
