"""Offline unit tests for the Pydantic AI LLM API, provider probing, compaction, and telemetry."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import pathlib
import stat
import tempfile
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

import httpx2
from pydantic_ai import UsageLimits
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ToolReturnPart,
    UserPromptPart,
)

from src.llm.api import (
    _clean_response_text,
    _run_pydantic_agent_async,
    call_llm_api,
    get_cache_path,
    load_from_cache,
    save_to_cache,
)
from src.llm.compaction import COMPACTION_SUMMARY_PREFIX, tool_return_text
from src.llm.credentials import CredentialStoreError, FileCredentialStore
from src.llm.provider import (
    _apply_chat_reasoning_extra_body,
    _strip_authorization_header,
    build_model_provider,
    detect_context_window,
    get_available_provider_names,
    get_configured_model_name,
    get_credential_store,
    normalize_local_base_url,
    verify_provider_connection,
)
from src.llm.telemetry import RunTelemetry, format_telemetry_summary
from src.llm.tool_utils import make_flat_tool
from tests.llm_test_helpers import (
    error_turn,
    make_fake_bundle,
    make_scripted_model,
    text_turn,
    tool_call_turn,
)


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


class TestCredentialStore(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp_dir.name)
        self.credentials_file = self.root / "tau_credentials.json"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_set_get_delete_roundtrip_with_0600_permissions(self):
        store = FileCredentialStore(path=self.credentials_file)
        store.set("llama_cpp", "sk-test")
        self.assertEqual(store.get("llama_cpp"), "sk-test")
        mode = stat.S_IMODE(self.credentials_file.stat().st_mode)
        self.assertEqual(mode, 0o600)
        store.delete("llama_cpp")
        self.assertIsNone(store.get("llama_cpp"))
        self.assertEqual(store.names(), ())

    def test_legacy_api_key_dict_compatibility(self):
        self.credentials_file.write_text(
            json.dumps({"openai": {"type": "api_key", "key": "sk-legacy"}}),
            encoding="utf-8",
        )
        store = FileCredentialStore(path=self.credentials_file)
        self.assertEqual(store.get("openai"), "sk-legacy")
        self.assertEqual(store.names(prefix="o"), ("openai",))

    def test_empty_name_or_value_rejected(self):
        store = FileCredentialStore(path=self.credentials_file)
        with self.assertRaises(CredentialStoreError):
            store.set("  ", "sk-test")
        with self.assertRaises(CredentialStoreError):
            store.set("llama_cpp", "   ")

    def test_explicit_path_required(self):
        with self.assertRaises(TypeError):
            FileCredentialStore()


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

    def test_get_credential_store_uses_project_file(self):
        config = self._config()
        store = get_credential_store(config)
        self.assertEqual(store.path, self.credentials_file)
        store.set("llama_cpp", "sk-test")
        self.assertEqual(
            FileCredentialStore(path=self.credentials_file).get("llama_cpp"),
            "sk-test",
        )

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
        bundle, model = build_model_provider(
            self._config(provider="llama.cpp", base_url="http://localhost:11434")
        )
        try:
            self.assertEqual(model, "qwen4:Q8")
            self.assertEqual(
                bundle.config_snapshot["base_url"], "http://localhost:11434/v1"
            )
        finally:
            asyncio.run(bundle.aclose())

    def test_local_provider_omits_authorization_header_without_key(self):
        bundle, _ = build_model_provider(
            self._config(base_url="http://localhost:11434/v1")
        )
        try:
            self.assertTrue(bundle.config_snapshot["omit_authorization_header"])
            hooks = bundle.http_client._event_hooks.get("request", [])
            self.assertTrue(hooks)
        finally:
            asyncio.run(bundle.aclose())

    def test_authorization_header_stripped_by_request_hook(self):
        request = httpx2.Request(
            "POST",
            "http://localhost:11434/v1/chat/completions",
            headers={"Authorization": "Bearer no-key"},
        )
        asyncio.run(_strip_authorization_header(request))
        self.assertNotIn("authorization", request.headers)

    def test_local_provider_includes_key_when_stored(self):
        FileCredentialStore(path=self.credentials_file).set("llama_cpp", "sk-local")
        bundle, _ = build_model_provider(self._config())
        try:
            self.assertFalse(bundle.config_snapshot["omit_authorization_header"])
        finally:
            asyncio.run(bundle.aclose())

    def test_local_provider_thinking_configuration(self):
        bundle, _ = build_model_provider(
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
            snapshot = bundle.config_snapshot
            self.assertEqual(snapshot["thinking_format"], "qwen-chat-template")
            self.assertIsNone(snapshot["reasoning_effort"])
            self.assertEqual(
                snapshot["extra_body"]["chat_template_kwargs"],
                {"enable_thinking": True, "preserve_thinking": True},
            )
            self.assertEqual(snapshot["max_tokens"], 16384)
            self.assertEqual(snapshot["timeout_seconds"], 180.0)
        finally:
            asyncio.run(bundle.aclose())

        for level in ("off", ""):
            bundle_off, _ = build_model_provider(
                self._config(thinking_level=level, thinking_format="qwen-chat-template")
            )
            try:
                self.assertIsNone(bundle_off.config_snapshot["reasoning_effort"])
                self.assertEqual(
                    bundle_off.config_snapshot["extra_body"],
                    {
                        "chat_template_kwargs": {
                            "enable_thinking": False,
                            "preserve_thinking": True,
                        }
                    },
                )
            finally:
                asyncio.run(bundle_off.aclose())

        # Default "openai" format with reasoning disabled sends no knobs.
        bundle_plain, _ = build_model_provider(self._config(thinking_level="off"))
        try:
            self.assertEqual(bundle_plain.config_snapshot["extra_body"], {})
            self.assertIsNone(bundle_plain.config_snapshot["reasoning_effort"])
        finally:
            asyncio.run(bundle_plain.aclose())

    def test_local_provider_openai_reasoning_effort(self):
        bundle, _ = build_model_provider(
            self._config(thinking_level="high", thinking_format="openai")
        )
        try:
            self.assertEqual(bundle.config_snapshot["reasoning_effort"], "high")
            settings = bundle.model_settings or {}
            self.assertEqual(settings.get("openai_reasoning_effort"), "high")
        finally:
            asyncio.run(bundle.aclose())

    def test_qwen_chat_template_payload_generation(self):
        effort_on, extra_on = _apply_chat_reasoning_extra_body(
            "low", "qwen-chat-template"
        )
        self.assertIsNone(effort_on)
        self.assertEqual(
            extra_on["chat_template_kwargs"],
            {"enable_thinking": True, "preserve_thinking": True},
        )

        effort_off, extra_off = _apply_chat_reasoning_extra_body(
            "off", "qwen-chat-template"
        )
        self.assertIsNone(effort_off)
        self.assertEqual(
            extra_off["chat_template_kwargs"],
            {"enable_thinking": False, "preserve_thinking": True},
        )

    def test_other_reasoning_payload_formats(self):
        _, deepseek_on = _apply_chat_reasoning_extra_body("low", "deepseek")
        self.assertEqual(deepseek_on["thinking"], {"type": "enabled"})
        self.assertEqual(deepseek_on["reasoning_effort"], "low")

        _, deepseek_off = _apply_chat_reasoning_extra_body("off", "deepseek")
        self.assertEqual(deepseek_off["thinking"], {"type": "disabled"})
        self.assertNotIn("reasoning_effort", deepseek_off)

        _, qwen = _apply_chat_reasoning_extra_body("medium", "qwen")
        self.assertEqual(qwen["enable_thinking"], True)

        _, openrouter = _apply_chat_reasoning_extra_body("high", "openrouter")
        self.assertEqual(openrouter["reasoning"], {"effort": "high"})

        _, together = _apply_chat_reasoning_extra_body("high", "together")
        self.assertEqual(together["reasoning"], {"enabled": True})
        self.assertEqual(together["reasoning_effort"], "high")

        effort, extra = _apply_chat_reasoning_extra_body("xhigh", "openai")
        self.assertEqual(effort, "xhigh")
        self.assertEqual(extra, {})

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
        for provider_name in ("openai", "anthropic", "google"):
            bundle, model = build_model_provider(
                self._config(provider=provider_name, model="")
            )
            try:
                self.assertTrue(model)
            finally:
                asyncio.run(bundle.aclose())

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
        bundle, model = build_model_provider(
            self._config(provider="openai", model="gpt-99-unlisted-custom")
        )
        try:
            self.assertEqual(model, "gpt-99-unlisted-custom")
        finally:
            asyncio.run(bundle.aclose())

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
            "src.llm.provider.httpx2.get",
            return_value=_resp(200, {"default_generation_settings": {"n_ctx": 49152}}),
        ):
            cw, src = detect_context_window(
                self._config(base_url="http://localhost:11434/v1")
            )
            self.assertEqual(cw, 49152)
            self.assertIn("/props", src)

        with patch(
            "src.llm.provider.httpx2.get",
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
        with patch("src.llm.provider.httpx2.post", return_value=m):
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


class TestRunPydanticAgentAsync(unittest.TestCase):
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
        model, _ = make_scripted_model(
            [
                text_turn(
                    "Once upon a time.",
                    reasoning="Hmm...",
                    input_tokens=11,
                    output_tokens=7,
                    reasoning_tokens=3,
                )
            ]
        )
        telemetry = RunTelemetry()
        result = asyncio.run(
            _run_pydantic_agent_async(
                "Write a story.",
                self._config(),
                model_override=model,
                telemetry=telemetry,
                stage="writer",
            )
        )
        self.assertEqual(result, "Once upon a time.")
        self.assertEqual(telemetry.total_calls, 1)
        writer = telemetry.stages["writer"]
        self.assertEqual(writer.input_tokens, 11)
        self.assertEqual(writer.output_tokens, 7)
        self.assertEqual(writer.reasoning_tokens, 3)
        self.assertIn("writer", format_telemetry_summary(telemetry))

    def test_system_prompt_passed_to_model(self):
        model, _ = make_scripted_model([text_turn("Hello!")])
        asyncio.run(
            _run_pydantic_agent_async(
                "Hi.",
                self._config(),
                system_prompt="You are a novelist.",
                model_override=model,
            )
        )
        self.assertIn("You are a novelist.", model.instructions_seen)

    def test_defensive_cleaning_of_stray_thinking_tokens(self):
        model, _ = make_scripted_model(
            [text_turn("<think>Hidden deliberation</think>Real chapter text.")]
        )
        result = asyncio.run(
            _run_pydantic_agent_async("Write.", self._config(), model_override=model)
        )
        self.assertEqual(result, "Real chapter text.")

    def test_model_error_raises(self):
        model, _ = make_scripted_model([error_turn()])
        with self.assertRaises(RuntimeError) as ctx:
            asyncio.run(
                _run_pydantic_agent_async(
                    "Write.", self._config(), model_override=model
                )
            )
        self.assertIn("simulated failure", str(ctx.exception))

    def test_multi_turn_tool_execution_and_completion_nudge(self):
        done = {"ok": False}

        async def commit_fn(arguments):
            done["ok"] = True
            return "committed"

        tool = make_flat_tool(
            name="commit_step",
            description="Commits step.",
            parameters={"type": "object", "properties": {}},
            execute_fn=commit_fn,
        )
        # First turn forgets to call commit_step; nudge recovers it!
        model, _ = make_scripted_model(
            [
                text_turn("Thinking aloud without calling tool."),
                tool_call_turn("commit_step", {}),
                text_turn("Done properly."),
            ]
        )
        result = asyncio.run(
            _run_pydantic_agent_async(
                "Commit.",
                self._config(),
                tools=[tool],
                completion_check=lambda: (
                    None if done["ok"] else "Please call commit_step now."
                ),
                max_nudges=2,
                model_override=model,
            )
        )
        self.assertTrue(done["ok"])
        self.assertEqual(result, "Done properly.")
        self.assertEqual(len(model.calls), 3)

    def test_duplicate_tool_call_loop_detector(self):
        async def search_fn(arguments):
            return "result"

        tool = make_flat_tool(
            name="bm_search",
            description="Search.",
            parameters={"type": "object", "properties": {}},
            execute_fn=search_fn,
        )
        model, _ = make_scripted_model(
            [
                tool_call_turn("bm_search", {"query": "same"}, "c1"),
                tool_call_turn("bm_search", {"query": "same"}, "c2"),
                tool_call_turn("bm_search", {"query": "same"}, "c3"),
                text_turn("Stopped repeating."),
            ]
        )
        result = asyncio.run(
            _run_pydantic_agent_async(
                "Search.",
                self._config(),
                tools=[tool],
                max_turns=None,
                model_override=model,
            )
        )
        self.assertEqual(result, "Stopped repeating.")
        # On the 3rd identical call the guard intercepts with LOOP_DETECTED,
        # so the 4th model request sees it as a tool result.
        last_msgs: list[ModelMessage] = model.calls[-1]
        tool_texts = [
            part.content
            for msg in last_msgs
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, ToolReturnPart)
        ]
        self.assertTrue(any("LOOP_DETECTED" in str(t) for t in tool_texts))

    def test_tier1_context_pruning(self):
        small_payload = "X" * 1200

        async def read_fn(arguments):
            return small_payload

        async def plan_fn(arguments):
            return "saved"

        bm_read = make_flat_tool(
            name="bm_read",
            description="Read.",
            parameters={"type": "object", "properties": {}},
            execute_fn=read_fn,
        )
        plan_tool = make_flat_tool(
            name="plan_next_chapter",
            description="Plan.",
            parameters={"type": "object", "properties": {}},
            execute_fn=plan_fn,
        )

        # Tier 1 (>= 70% of 1000 = 700) on the 4th request prunes the
        # earliest tool result while keeping the last two turns intact.
        cfg_t1 = self._config(context_window=1000)
        model, _ = make_scripted_model(
            [
                tool_call_turn("bm_read", {"id": "1"}, "c1", input_tokens=200),
                tool_call_turn("bm_read", {"id": "2"}, "c2", input_tokens=300),
                tool_call_turn("bm_read", {"id": "3"}, "c3", input_tokens=760),
                text_turn("Finished with Tier 1 pruning."),
            ]
        )
        res_t1 = asyncio.run(
            _run_pydantic_agent_async(
                "Initial prompt.",
                cfg_t1,
                tools=[bm_read, plan_tool],
                model_override=model,
            )
        )
        self.assertEqual(res_t1, "Finished with Tier 1 pruning.")
        msgs_after_t1 = model.calls[-1]
        self.assertEqual(str(msgs_after_t1[0].parts[0].content), "Initial prompt.")
        self.assertTrue(
            any(
                "[Compacted earlier bm_read result" in tool_return_text(part.content)
                for msg in msgs_after_t1
                for part in getattr(msg, "parts", [])
                if isinstance(part, ToolReturnPart)
            )
        )

    def test_tier2_compaction_and_read_gate(self):
        def _payload(arguments):
            return "X" * (1200 if arguments.get("id") in ("a", "b") else 4000)

        async def read_fn(arguments):
            return _payload(arguments)

        async def plan_fn(arguments):
            return "saved"

        bm_read = make_flat_tool(
            name="bm_read",
            description="Read.",
            parameters={"type": "object", "properties": {}},
            execute_fn=read_fn,
        )
        plan_tool = make_flat_tool(
            name="plan_next_chapter",
            description="Plan.",
            parameters={"type": "object", "properties": {}},
            execute_fn=plan_fn,
        )

        # Tier 2 (>= 85% of 1000 = 850) compacts the middle history (max 2
        # per session) and Tier 3 then gates further bm_read calls.
        cfg_t2 = self._config(context_window=1000)
        model, _ = make_scripted_model(
            [
                tool_call_turn("bm_read", {"id": "a"}, "ca", input_tokens=200),
                tool_call_turn("bm_read", {"id": "b"}, "cb", input_tokens=300),
                tool_call_turn("bm_read", {"id": "c"}, "cc", input_tokens=760),
                # Compaction summary call consumed here:
                text_turn("Summary of early turns."),
                # Tier 3 read-tool gate blocks this call:
                tool_call_turn("bm_read", {"id": "d"}, "cd", input_tokens=900),
                # Non-read tools remain available under the gate:
                tool_call_turn(
                    "plan_next_chapter", {"title": "Ch"}, "cp", input_tokens=950
                ),
                text_turn("Finished despite context pressure."),
            ]
        )
        res_t2 = asyncio.run(
            _run_pydantic_agent_async(
                "Initial prompt.",
                cfg_t2,
                tools=[bm_read, plan_tool],
                model_override=model,
            )
        )
        self.assertEqual(res_t2, "Finished despite context pressure.")

        def _part_text(part: Any) -> str:
            if isinstance(part, (ToolReturnPart, UserPromptPart)):
                return tool_return_text(part.content)
            return ""

        all_texts = [
            _part_text(part)
            for call in model.calls
            for msg in call
            for part in getattr(msg, "parts", [])
            if isinstance(part, (ToolReturnPart, UserPromptPart))
        ]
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
        model, _ = make_scripted_model([text_turn("Chapter text.")])
        bundle = make_fake_bundle(model)
        with patch(
            "src.llm.api.build_model_provider", return_value=(bundle, "qwen4:Q8")
        ):
            result = call_llm_api("Write.", self._config(), cache_prefix="ch1")
        self.assertEqual(result, "Chapter text.")
        cached_files = list((self.root / "cache").glob("ch1_*.json"))
        self.assertEqual(len(cached_files), 1)
        cached = json.loads(cached_files[0].read_text(encoding="utf-8"))
        self.assertEqual(cached["response"], "Chapter text.")

    def test_cache_hit_skips_provider(self):
        model, _ = make_scripted_model(
            [text_turn("Chapter text."), text_turn("Unused.")]
        )
        bundle = make_fake_bundle(model)
        config = self._config()
        with patch(
            "src.llm.api.build_model_provider", return_value=(bundle, "qwen4:Q8")
        ):
            first = call_llm_api("Write.", config, cache_prefix="ch1")
            second = call_llm_api("Write.", config, cache_prefix="ch1")
        self.assertEqual(first, "Chapter text.")
        self.assertEqual(second, "Chapter text.")
        self.assertEqual(len(model.calls), 1)

    def test_use_cache_false_always_calls_provider(self):
        model, _ = make_scripted_model([text_turn("One."), text_turn("Two.")])
        bundle = make_fake_bundle(model)
        config = self._config()
        with patch(
            "src.llm.api.build_model_provider", return_value=(bundle, "qwen4:Q8")
        ):
            first = call_llm_api("Write.", config, use_cache=False)
            second = call_llm_api("Write.", config, use_cache=False)
        self.assertEqual(first, "One.")
        self.assertEqual(second, "Two.")
        self.assertEqual(len(model.calls), 2)

    def test_tools_bypass_cache(self):
        async def ok_tool(arguments):
            return "ok"

        tool = make_flat_tool(
            name="noop",
            description="No-op tool.",
            parameters={"type": "object", "properties": {}},
            execute_fn=ok_tool,
        )
        model, _ = make_scripted_model(
            [tool_call_turn("noop", {}), text_turn("Answer.")] * 2
        )
        bundle = make_fake_bundle(model)
        config = self._config()
        with patch(
            "src.llm.api.build_model_provider", return_value=(bundle, "qwen4:Q8")
        ):
            first = call_llm_api("Write.", config, tools=[tool], cache_prefix="ch1")
            second = call_llm_api("Write.", config, tools=[tool], cache_prefix="ch1")
        self.assertEqual(first, "Answer.")
        self.assertEqual(second, "Answer.")
        self.assertEqual(len(model.calls), 4)
        self.assertFalse(any((self.root / "cache").glob("*.json")))

    def test_retry_then_success(self):
        model, _ = make_scripted_model([error_turn(), text_turn("Recovered text.")])
        bundle = make_fake_bundle(model)
        config = self._config(default_max_retries=3, default_retry_delay_seconds=7)
        with (
            patch(
                "src.llm.api.build_model_provider",
                return_value=(bundle, "qwen4:Q8"),
            ),
            patch("src.llm.api.time.sleep") as mock_sleep,
        ):
            result = call_llm_api("Write.", config)
        self.assertEqual(result, "Recovered text.")
        mock_sleep.assert_called_once_with(7)

    def test_exhausted_retries_returns_none(self):
        model, _ = make_scripted_model([error_turn(), error_turn(), error_turn()])
        bundle = make_fake_bundle(model)
        config = self._config(default_max_retries=3)
        with (
            patch(
                "src.llm.api.build_model_provider",
                return_value=(bundle, "qwen4:Q8"),
            ),
            patch("src.llm.api.time.sleep"),
        ):
            result = call_llm_api("Write.", config)
        self.assertIsNone(result)

    def test_terminate_on_api_failure_exits(self):
        model, _ = make_scripted_model([error_turn()])
        bundle = make_fake_bundle(model)
        config = self._config(default_max_retries=1, terminate_on_api_failure=True)
        with (
            patch(
                "src.llm.api.build_model_provider",
                return_value=(bundle, "qwen4:Q8"),
            ),
            patch("src.llm.api.time.sleep"),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit):
                call_llm_api("Write.", config)

    def test_max_turns_zero_maps_to_unlimited_none(self):
        async def ok_tool(arguments):
            return "ok"

        tool = make_flat_tool(
            name="noop",
            description="No-op tool.",
            parameters={"type": "object", "properties": {}},
            execute_fn=ok_tool,
        )
        model, _ = make_scripted_model([tool_call_turn("noop", {}), text_turn("Done.")])
        bundle = make_fake_bundle(model)
        captured: dict = {}
        real_usage_limits = UsageLimits

        def spy_usage_limits(**kwargs):
            captured.update(kwargs)
            return real_usage_limits(**kwargs)

        with (
            patch(
                "src.llm.api.build_model_provider",
                return_value=(bundle, "qwen4:Q8"),
            ),
            patch("src.llm.api.UsageLimits", side_effect=spy_usage_limits),
        ):
            res = call_llm_api("Write.", self._config(max_turns=0), tools=[tool])
        self.assertEqual(res, "Done.")
        self.assertIsNone(captured["request_limit"])


if __name__ == "__main__":
    unittest.main()
