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
from pydantic_ai import Agent, AgentRunResultEvent
from pydantic_ai.messages import PartDeltaEvent, TextPartDelta, ThinkingPartDelta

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
class TestLLMLiveIntegration(unittest.TestCase):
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
        bundle, model = build_model_provider(config)
        thinking_deltas = 0
        text_deltas = 0
        usage = None
        final_text_parts: list[str] = []

        agent: Agent[None, str] = Agent(
            model=bundle.model,
            instructions=(
                "You are a helpful assistant that thinks briefly before answering."
            ),
            model_settings=bundle.model_settings,
            output_type=str,
        )

        async def consume():
            nonlocal thinking_deltas, text_deltas, usage
            try:
                async with agent.run_stream_events(
                    "Think briefly, then answer in one short sentence: what is 17 * 23?"
                ) as events:
                    async for event in events:
                        if isinstance(event, PartDeltaEvent):
                            delta = event.delta
                            if isinstance(delta, ThinkingPartDelta):
                                thinking_deltas += 1
                            elif isinstance(delta, TextPartDelta):
                                text_deltas += 1
                                final_text_parts.append(delta.content_delta or "")
                        elif isinstance(event, AgentRunResultEvent):
                            usage = event.result.usage
            finally:
                # Close inside the same event loop that opened the
                # connections so teardown never touches a closed loop.
                await bundle.aclose()

        asyncio.run(consume())

        # Text streaming must work...
        self.assertGreater(text_deltas, 0)
        self.assertTrue("".join(final_text_parts).strip())
        # ...native Usage must be reported by the provider...
        self.assertIsNotNone(usage)
        self.assertGreater(usage.total_tokens, 0)
        self.assertGreater(usage.output_tokens, 0)
        # ...and with thinking enabled via qwen-chat-template
        # (enable_thinking + preserve_thinking), reasoning deltas must stream.
        self.assertGreater(thinking_deltas, 0)

    def test_live_multi_turn_tool_execution(self):
        """A live Pydantic AI agent run must execute Basic Memory bm_* tools."""
        vault_dir = self.temp_dir / "memory_vault"
        with BasicMemoryMcpSession(
            vault_dir, semantic_search=False, book_slug="live_test_book"
        ) as session:
            store = BookMemoryStore(
                session,
                book_slug="live_test_book",
                book_title="Live Integration Novel",
            )
            from src.memory.book_memory import CategorySpec
            from src.models import BookBlueprint

            store.save_taxonomy(
                [
                    CategorySpec("characters", "character", "Characters."),
                    CategorySpec("locations", "location", "Locations."),
                ]
            )
            store.save_book_blueprint(
                BookBlueprint(
                    book_title="Live Integration Novel",
                    writing_tone="Atmospheric",
                    book_form="novel",
                    blueprint="Live test mission.",
                    initial_direction="Start at Whitehall.",
                )
            )
            store.upsert_entity(
                name="Elena Vance",
                summary="Undercover field agent.",
                development_note="Undercover field agent.",
                chapter_num=0,
                folder="characters",
                note_type="character",
            )
            store.upsert_entity(
                name="Whitehall Bunker",
                summary="Secret command centre.",
                development_note="Secret command centre.",
                chapter_num=0,
                folder="locations",
                note_type="location",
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

    def test_live_action_tools_smoke(self):
        """Live model exercises define_taxonomy, plan_next_chapter, submit_critique."""
        from src.llm.book_tools import (
            create_architect_tools,
            create_critic_tools,
            create_editorial_tools,
        )
        from src.models import BookBlueprint

        vault_dir = self.temp_dir / "action_tools_vault"
        config = _live_config(self.temp_dir)
        with BasicMemoryMcpSession(
            vault_dir, semantic_search=False, book_slug="live_action_smoke"
        ) as session:
            store = BookMemoryStore(
                session,
                book_slug="live_action_smoke",
                book_title="Live Action Smoke",
                config=config,
            )
            arch_tools, arch_state = create_architect_tools(store, config)
            call_llm_api(
                "Register 2 categories (concepts, entities) using `define_taxonomy`.",
                config,
                system_prompt="Call `define_taxonomy` once and stop.",
                tools=[arch_tools[0]],
                max_turns=4,
                use_cache=False,
            )
            self.assertTrue(arch_state["taxonomy_defined"])

            store.save_book_blueprint(
                BookBlueprint(
                    book_title="Live Action Smoke",
                    writing_tone="Crisp",
                    book_form="monograph",
                    blueprint="Short test book.",
                    initial_direction="Ch 1.",
                )
            )
            ed_tools, ed_state = create_editorial_tools(
                store, config, completed_chapters=[], next_chapter_num=1
            )
            call_llm_api(
                "Plan Chapter 1 ('Introduction') in continuous mode using `plan_next_chapter`.",
                config,
                system_prompt="Call `plan_next_chapter` once and finish.",
                tools=[ed_tools[0]],
                max_turns=4,
                use_cache=False,
            )
            self.assertEqual(ed_state["decision"], "plan")

            crit_tools, crit_state = create_critic_tools(
                store, chapter_num=1, round_num=1
            )
            call_llm_api(
                "Approve Chapter 1 with zero issues using `submit_critique`.",
                config,
                system_prompt="Call `submit_critique` once and finish.",
                tools=crit_tools,
                max_turns=4,
                use_cache=False,
            )
            self.assertIsNotNone(crit_state["critique"])


if __name__ == "__main__":
    unittest.main()
