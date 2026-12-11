"""
Live integration tests against a running local llama.cpp server.

These tests are opt-in (excluded from the default ``pytest`` run by the
``integration`` marker filter configured in ``pyproject.toml``). Run them with:

    uv run pytest -m integration

They expect a local OpenAI-compatible server (default:
``http://localhost:11434/v1``) serving a thinking-capable model (default:
``qwen4:Q8``). Override via the ``LLM_BOOK_TEST_BASE_URL`` and
``LLM_BOOK_TEST_MODEL`` environment variables.
"""

import asyncio
import os
import pathlib
import tempfile
import unittest

import pytest
from tau_ai import AssistantDoneEvent, TextDeltaEvent, ThinkingDeltaEvent
from tau_agent import UserMessage

from src.llm.api import call_llm_api
from src.llm.memory_tools import (
    create_memory_read_tools,
    create_memory_write_tools,
)
from src.llm.provider import build_model_provider, verify_provider_connection
from src.memory.backend import BasicMemoryMcpSession
from src.memory.book_memory import BookMemoryStore

BASE_URL = os.environ.get("LLM_BOOK_TEST_BASE_URL", "http://localhost:11434/v1")
MODEL = os.environ.get("LLM_BOOK_TEST_MODEL", "qwen4:Q8")


def _live_config(temp_dir: pathlib.Path, **overrides) -> dict:
    """Builds a config targeting the live local server with a temp credentials file."""
    api_settings = {
        "provider": "llama_cpp",
        "model": MODEL,
        "base_url": BASE_URL,
        "credentials_file": str(temp_dir / "tau_credentials.json"),
        "thinking_level": "low",
        "thinking_format": "qwen-chat-template",
        "timeout_seconds": 600,
        "default_max_retries": 1,
        "default_retry_delay_seconds": 1,
        "max_turns": 8,
    }
    api_settings.update(overrides)
    return {
        "api_settings": api_settings,
        "cache_dir": str(temp_dir / "cache"),
        "debug_options": {"verbose_debug": False},
    }


@pytest.mark.integration
class TestTauLiveIntegration(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.temp_dir = pathlib.Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_verify_provider_connection(self):
        """The configured local provider, model, and server must be reachable."""
        verify_provider_connection(_live_config(self.temp_dir))

    def test_live_streaming_thinking_text_and_usage(self):
        """Live qwen-chat-template streaming emits thinking + text deltas and Usage."""
        config = _live_config(self.temp_dir)
        provider, model = build_model_provider(config)
        try:
            thinking_deltas = 0
            text_deltas = 0
            usage = None
            final_text_parts: list[str] = []

            async def consume():
                nonlocal thinking_deltas, text_deltas, usage
                async for event in provider.stream_response(
                    model=model,
                    system="You are a helpful assistant that thinks briefly before answering.",
                    messages=[
                        UserMessage(
                            content=(
                                "Think briefly, then answer in one short sentence: "
                                "what is 17 * 23?"
                            )
                        )
                    ],
                    tools=[],
                ):
                    if isinstance(event, ThinkingDeltaEvent):
                        thinking_deltas += 1
                    elif isinstance(event, TextDeltaEvent):
                        text_deltas += 1
                        final_text_parts.append(event.delta)
                    elif isinstance(event, AssistantDoneEvent):
                        usage = event.message.usage

            asyncio.run(consume())

            # Text streaming must work...
            self.assertGreater(text_deltas, 0)
            self.assertTrue("".join(final_text_parts).strip())
            # ...native Usage must be reported by the provider...
            self.assertIsNotNone(usage)
            self.assertGreater(usage.total_tokens, 0)
            self.assertGreater(usage.output, 0)
            # ...and with thinking enabled via qwen-chat-template
            # (enable_thinking + preserve_thinking), reasoning deltas must stream.
            self.assertGreater(thinking_deltas, 0)
        finally:
            asyncio.run(provider.aclose())

    def test_live_multi_turn_tool_execution(self):
        """A live AgentHarness run must execute Basic Memory bm_* tools."""
        vault_dir = self.temp_dir / "memory_vault"
        with BasicMemoryMcpSession(
            vault_dir, semantic_search=False, book_slug="live_test_book"
        ) as session:
            store = BookMemoryStore(
                session,
                book_slug="live_test_book",
                book_title="Live Integration Novel",
            )
            store.initialise_book_memory(
                [
                    {
                        "name": "Elena Vance",
                        "description": "Undercover field agent.",
                    }
                ],
                [
                    {
                        "name": "Whitehall Bunker",
                        "description": "Secret command centre.",
                    }
                ],
            )

            read_tools = create_memory_read_tools(store)
            write_tools, stats = create_memory_write_tools(store, chapter_num=1)

            config = _live_config(self.temp_dir)
            prompt = (
                "You are updating a novel's Basic Memory knowledge graph after "
                "Chapter 1.\n\n"
                "Chapter 1 summary: Elena Vance is briefed at the Whitehall "
                "Bunker and given her first mission.\n\n"
                "Do the following, in order:\n"
                "1. Call bm_list on 'characters'.\n"
                "2. Call bm_edit on 'characters/Elena Vance.md' (command "
                "'insert_after_section', section 'Observations') to add an "
                "observation mentioning the Whitehall Bunker briefing in "
                "Chapter 1.\n"
                "3. Call bm_edit on 'locations/Whitehall Bunker.md' (command "
                "'insert_after_section', section 'Observations') to record "
                "hosting Elena's briefing in Chapter 1.\n"
                "4. Finish with a single short sentence confirming the updates."
            )
            response = call_llm_api(
                prompt,
                config,
                system_prompt=(
                    "You are a meticulous continuity editor. You must use the "
                    "provided Basic Memory tools to persist every update."
                ),
                tools=read_tools + write_tools,
                max_turns=8,
                use_cache=False,
            )

            self.assertTrue(response, "Live agentic run returned no response.")
            self.assertGreater(
                stats["writes"] + stats["edits"],
                0,
                "The live model did not call any Basic Memory write tools.",
            )

            elena_note = (vault_dir / "characters" / "Elena Vance.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("Chapter 1", elena_note)


if __name__ == "__main__":
    unittest.main()
