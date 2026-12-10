import asyncio
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from tau_ai import (
    AssistantDoneEvent,
    AssistantStartEvent,
    FakeProvider,
    TextDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
)
from tau_agent import AssistantMessage, TextContent, ToolCall

from src.generators.fiction import (
    generate_fiction_chapter,
    generate_location_list,
)
from src.generators.scratchpad import (
    canonicalize_location_name,
    detect_relevant_entities,
    find_existing_location_file,
    get_character_dir,
    get_chapters_dir,
    get_location_dir,
    get_scratchpad_dir,
    has_initialized_scratchpad,
    init_scratchpad,
    load_chapter_from_scratchpad,
    load_character_summary_text,
    load_characters_from_scratchpad,
    load_location_summary_text,
    load_locations_from_scratchpad,
    load_specific_character_notes,
    load_specific_location_notes,
    normalize_location_key,
    save_chapter_content,
    save_chapter_summary,
    title_case_location_name,
    update_scratchpad_entities,
    upsert_character_entity,
    upsert_location_entity,
)
from src.llm.tools import create_scratchpad_read_tools, create_scratchpad_write_tools


def _partial() -> AssistantMessage:
    """Minimal placeholder partial message for provider delta events."""
    return AssistantMessage(content=[])


def _text_stream(text: str) -> list:
    """Builds a one-turn FakeProvider stream emitting the given text."""
    return [
        AssistantStartEvent(partial=_partial()),
        TextDeltaEvent(content_index=0, delta=text, partial=_partial()),
        AssistantDoneEvent(
            reason="stop",
            message=AssistantMessage(
                content=[TextContent(text=text)], stop_reason="stop"
            ),
        ),
    ]


def _tool_call_stream(calls: list[tuple[str, str, dict]]) -> list:
    """Builds a FakeProvider stream emitting the given tool calls in one turn."""
    blocks = []
    for index, (call_id, name, arguments) in enumerate(calls):
        blocks.append(ToolCall(id=call_id, name=name, arguments=arguments))
    message = AssistantMessage(content=blocks, stop_reason="toolUse")
    events = [AssistantStartEvent(partial=_partial())]
    for index, (call_id, name, arguments) in enumerate(calls):
        events.append(ToolCallStartEvent(content_index=index, partial=_partial()))
        events.append(
            ToolCallEndEvent(
                content_index=index,
                tool_call=ToolCall(id=call_id, name=name, arguments=arguments),
                partial=_partial(),
            )
        )
    events.append(AssistantDoneEvent(reason="toolUse", message=message))
    return events


class TestScratchpad(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_scratchpad = pathlib.Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_get_scratchpad_dir_naming_scheme(self):
        config = {
            "api_settings": {
                "provider": "llama_cpp",
                "model": "test_model:latest",
                "base_scratchpad_dir": str(self.base_scratchpad),
            },
            "generation_params": {"main_topic": "Operation Reptilian Infiltration"},
        }

        scratchpad_dir = get_scratchpad_dir(config)
        self.assertTrue(scratchpad_dir.exists())
        # Should be inside base_scratchpad / sanitized_model / topic_dir
        self.assertIn("test_model_latest", str(scratchpad_dir))
        self.assertIn("Operation_Reptilian_Infiltration", str(scratchpad_dir))

    def test_init_scratchpad_and_loading(self):
        scratchpad_dir = self.base_scratchpad / "test_scratchpad"
        scratchpad_dir.mkdir(parents=True, exist_ok=True)

        self.assertFalse(has_initialized_scratchpad(scratchpad_dir))

        characters = [
            {"name": "James Smith", "description": "Veteran MI6 handler."},
            {"name": "Elena Vance", "description": "Undercover field agent."},
        ]
        locations = [
            {"name": "Whitehall Bunker", "description": "Secret command center."},
            {
                "name": "Vauxhall Cross",
                "description": "MI6 Headquarters on the Thames.",
            },
        ]

        init_scratchpad(scratchpad_dir, characters, locations)
        self.assertTrue(has_initialized_scratchpad(scratchpad_dir))

        # Check character files
        char_dir = get_character_dir(scratchpad_dir)
        self.assertTrue((char_dir / "summary.md").exists())
        self.assertTrue((char_dir / "James_Smith.md").exists())
        self.assertTrue((char_dir / "Elena_Vance.md").exists())

        # Check location files
        loc_dir = get_location_dir(scratchpad_dir)
        self.assertTrue((loc_dir / "summary.md").exists())
        self.assertTrue((loc_dir / "Whitehall_Bunker.md").exists())
        self.assertTrue((loc_dir / "Vauxhall_Cross.md").exists())

        # Test loading
        loaded_chars = load_characters_from_scratchpad(scratchpad_dir)
        self.assertEqual(len(loaded_chars), 2)
        self.assertEqual(loaded_chars[0]["name"], "James Smith")
        self.assertEqual(loaded_chars[1]["name"], "Elena Vance")

        loaded_locs = load_locations_from_scratchpad(scratchpad_dir)
        self.assertEqual(len(loaded_locs), 2)
        self.assertEqual(loaded_locs[0]["name"], "Whitehall Bunker")
        self.assertEqual(loaded_locs[1]["name"], "Vauxhall Cross")

        char_summary_text = load_character_summary_text(scratchpad_dir)
        self.assertIn("James Smith", char_summary_text)
        self.assertIn("Elena Vance", char_summary_text)

        loc_summary_text = load_location_summary_text(scratchpad_dir)
        self.assertIn("Whitehall Bunker", loc_summary_text)
        self.assertIn("Vauxhall Cross", loc_summary_text)

    def test_detect_relevant_entities(self):
        scratchpad_dir = self.base_scratchpad / "test_detect"
        scratchpad_dir.mkdir(parents=True, exist_ok=True)

        characters = [
            {"name": "James Smith", "description": "Veteran MI6 handler."},
            {"name": "Elena Vance", "description": "Undercover field agent."},
            {"name": "Marcus Kane", "description": "Rogue operative."},
        ]
        locations = [
            {"name": "Whitehall Bunker", "description": "Secret command center."},
            {
                "name": "Vauxhall Cross",
                "description": "MI6 Headquarters on the Thames.",
            },
            {
                "name": "Berlin Safehouse",
                "description": "Covert apartment in Kreuzberg.",
            },
        ]
        init_scratchpad(scratchpad_dir, characters, locations)

        chapter_title = "The Breach at Whitehall"
        chapter_summary = (
            "Elena enters the Whitehall Bunker to retrieve classified cipher files."
        )
        chapter_draft = (
            "Elena crept quietly down the reinforced corridor of the Whitehall Bunker."
        )

        detected_chars, detected_locs = detect_relevant_entities(
            scratchpad_dir, chapter_title, chapter_summary, chapter_draft
        )

        self.assertIn("Elena Vance", detected_chars)
        self.assertNotIn("Marcus Kane", detected_chars)
        self.assertIn("Whitehall Bunker", detected_locs)
        self.assertNotIn("Berlin Safehouse", detected_locs)

    def test_load_specific_notes(self):
        scratchpad_dir = self.base_scratchpad / "test_notes"
        scratchpad_dir.mkdir(parents=True, exist_ok=True)

        characters = [{"name": "Elena Vance", "description": "Undercover field agent."}]
        locations = [
            {"name": "Whitehall Bunker", "description": "Secret command center."}
        ]
        init_scratchpad(scratchpad_dir, characters, locations)

        char_notes = load_specific_character_notes(scratchpad_dir, ["Elena Vance"])
        self.assertIn("Specific Character Notes", char_notes)
        self.assertIn("Elena Vance", char_notes)

        loc_notes = load_specific_location_notes(scratchpad_dir, ["Whitehall Bunker"])
        self.assertIn("Specific Location Notes", loc_notes)
        self.assertIn("Whitehall Bunker", loc_notes)

    def test_single_pass_chapter_saving_and_resumption(self):
        scratchpad_dir = self.base_scratchpad / "test_resume"
        scratchpad_dir.mkdir(parents=True, exist_ok=True)

        # Before saving, no chapter should be found
        self.assertIsNone(load_chapter_from_scratchpad(scratchpad_dir, 1))

        # Save single-pass chapter content & summary
        save_chapter_content(
            scratchpad_dir,
            1,
            "The Beginning",
            content="Single-pass chapter text.",
        )
        save_chapter_summary(
            scratchpad_dir, 1, "The Beginning", summary="Summary of the beginning."
        )

        # Now load_chapter_from_scratchpad should find the completed chapter
        loaded = load_chapter_from_scratchpad(scratchpad_dir, 1)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["content"], "Single-pass chapter text.")
        self.assertEqual(loaded["summary"], "Summary of the beginning.")

        # Failed content must not be treated as completed (enables resumption)
        save_chapter_content(
            scratchpad_dir,
            2,
            "The Fall",
            content="**Content generation failed for Chapter 'The Fall'.**",
        )
        self.assertIsNone(load_chapter_from_scratchpad(scratchpad_dir, 2))

    def test_chapter_loading_legacy_pass2_fallback(self):
        scratchpad_dir = self.base_scratchpad / "test_legacy"
        chap_dir = get_chapters_dir(scratchpad_dir)

        # Legacy two-pass artifacts from an older run
        (chap_dir / "chapter_01_Old_Title_pass1.md").write_text(
            "Legacy pass 1 draft.", encoding="utf-8"
        )
        (chap_dir / "chapter_01_Old_Title_pass2.md").write_text(
            "Legacy pass 2 final.", encoding="utf-8"
        )
        (chap_dir / "chapter_01_Old_Title_summary.md").write_text(
            "Legacy summary.", encoding="utf-8"
        )

        loaded = load_chapter_from_scratchpad(scratchpad_dir, 1)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["content"], "Legacy pass 2 final.")
        self.assertEqual(loaded["summary"], "Legacy summary.")

        # Single-pass files take preference over legacy pass2 files
        (chap_dir / "chapter_01_Old_Title.md").write_text(
            "Single-pass content.", encoding="utf-8"
        )
        loaded = load_chapter_from_scratchpad(scratchpad_dir, 1)
        self.assertEqual(loaded["content"], "Single-pass content.")

    def test_upsert_character_entity(self):
        scratchpad_dir = self.base_scratchpad / "test_upsert_char"
        init_scratchpad(
            scratchpad_dir,
            [{"name": "Elena Vance", "description": "Undercover field agent."}],
            None,
        )
        char_dir = get_character_dir(scratchpad_dir)

        # Update an existing character (dedup by name)
        char_file = upsert_character_entity(
            scratchpad_dir,
            "Elena Vance",
            "Wounded field agent.",
            "Escaped the bunker with the microfiche.",
            chapter_num=1,
        )
        self.assertEqual(char_file.name, "Elena_Vance.md")
        content = char_file.read_text(encoding="utf-8")
        self.assertIn("Wounded field agent.", content)
        self.assertIn("Chapter 1:", content)
        self.assertIn("Escaped the bunker", content)

        # Create a new character
        new_file = upsert_character_entity(
            scratchpad_dir,
            "Arthur Pendelton",
            "Corrupt senior cabinet minister.",
            "Revealed as the mole.",
            chapter_num=2,
        )
        self.assertEqual(new_file.name, "Arthur_Pendelton.md")
        self.assertTrue(new_file.exists())

        # Summary stays deduplicated
        summary_text = (char_dir / "summary.md").read_text(encoding="utf-8")
        self.assertEqual(summary_text.count("Elena Vance"), 1)
        self.assertIn("Arthur Pendelton", summary_text)

    def test_upsert_location_entity_collapses_variants(self):
        scratchpad_dir = self.base_scratchpad / "test_upsert_loc"
        loc_dir = get_location_dir(scratchpad_dir)
        init_scratchpad(
            scratchpad_dir,
            None,
            [
                {
                    "name": "Victorian Service Tunnels",
                    "description": "Subterranean tunnels.",
                }
            ],
        )
        canonical_file = loc_dir / "Victorian_Service_Tunnels.md"
        self.assertTrue(canonical_file.exists())

        # Lowercase variant must update the canonical file, not create a new one
        loc_file = upsert_location_entity(
            scratchpad_dir,
            "victorian service tunnels",
            "Heavy soot and moisture.",
            "Elias navigates through junction 4.",
            chapter_num=1,
        )
        self.assertEqual(loc_file, canonical_file)

        # Leading-article variant must also collapse
        loc_file = upsert_location_entity(
            scratchpad_dir,
            "The Victorian service tunnels",
            "Reality distortion detected.",
            "Walls flicker between masonry and wireframes.",
            chapter_num=2,
        )
        self.assertEqual(loc_file, canonical_file)
        self.assertFalse((loc_dir / "The_Victorian_service_tunnels.md").exists())

        content = canonical_file.read_text(encoding="utf-8")
        self.assertIn("Chapter 1:", content)
        self.assertIn("Chapter 2:", content)

        summary_text = (loc_dir / "summary.md").read_text(encoding="utf-8")
        self.assertEqual(summary_text.count("Victorian Service Tunnels"), 1)

    @patch("src.generators.scratchpad.call_llm_api")
    def test_update_scratchpad_entities_markdown_fallback(self, mock_llm):
        scratchpad_dir = self.base_scratchpad / "test_updates"
        scratchpad_dir.mkdir(parents=True, exist_ok=True)

        characters = [{"name": "Elena Vance", "description": "Undercover field agent."}]
        locations = [
            {"name": "Whitehall Bunker", "description": "Secret command center."}
        ]
        init_scratchpad(scratchpad_dir, characters, locations)

        # Model emits the legacy Markdown format instead of tool calls.
        mock_llm.return_value = """--- CHARACTERS UPDATE ---
* **Elena Vance**: Wounded field agent who uncovered deep conspiracy.
  - Notes: Sustained arm injury in shoot-out and escaped with microfiche.
* **Arthur Pendelton**: Corrupt senior cabinet minister.
  - Notes: Revealed as the mole passing intelligence.

--- LOCATIONS UPDATE ---
* **Whitehall Bunker**: Heavily compromised command facility now under lockdown.
  - Notes: Fire broke out in server room after Elena's escape.
--- END UPDATE ---
"""
        config = {
            "cache_dir": str(self.base_scratchpad),
            "api_settings": {"enable_scratchpad_tools": True},
        }
        update_scratchpad_entities(
            config,
            scratchpad_dir,
            chapter_title="Fire in the Deep",
            chapter_content="Gunfire echoed through the halls...",
            chapter_num=1,
        )

        # The fallback path must have been taken (mock returned Markdown, no tools).
        self.assertEqual(mock_llm.call_count, 1)
        kwargs = mock_llm.call_args.kwargs
        self.assertTrue(kwargs.get("tools"))

        char_dir = get_character_dir(scratchpad_dir)
        loc_dir = get_location_dir(scratchpad_dir)

        # Check Elena Vance updated
        elena_text = (char_dir / "Elena_Vance.md").read_text(encoding="utf-8")
        self.assertIn("Wounded field agent", elena_text)
        self.assertIn("Sustained arm injury", elena_text)

        # Check new character Arthur Pendelton created
        self.assertTrue((char_dir / "Arthur_Pendelton.md").exists())
        arthur_text = (char_dir / "Arthur_Pendelton.md").read_text(encoding="utf-8")
        self.assertIn("Corrupt senior cabinet minister", arthur_text)

        # Check location updated
        loc_text = (loc_dir / "Whitehall_Bunker.md").read_text(encoding="utf-8")
        self.assertIn("Heavily compromised", loc_text)
        self.assertIn("Fire broke out", loc_text)

        # Check summary.md synchronized
        char_summary = (char_dir / "summary.md").read_text(encoding="utf-8")
        self.assertIn("Arthur Pendelton", char_summary)

    @patch("src.llm.api.build_model_provider")
    def test_update_scratchpad_entities_via_agent_tools(self, mock_build):
        scratchpad_dir = self.base_scratchpad / "test_updates_tools"
        scratchpad_dir.mkdir(parents=True, exist_ok=True)

        characters = [{"name": "Elena Vance", "description": "Undercover field agent."}]
        locations = [
            {"name": "Whitehall Bunker", "description": "Secret command center."}
        ]
        init_scratchpad(scratchpad_dir, characters, locations)

        fake = FakeProvider(
            [
                _tool_call_stream(
                    [
                        (
                            "t1",
                            "upsert_character_note",
                            {
                                "name": "Elena Vance",
                                "summary": "Wounded field agent.",
                                "development_note": "Escaped with the microfiche.",
                            },
                        ),
                        (
                            "t2",
                            "upsert_location_note",
                            {
                                "name": "Whitehall Bunker",
                                "summary": "Compromised command facility.",
                                "development_note": "Server room fire during the escape.",
                            },
                        ),
                    ]
                ),
                _text_stream("Updated Elena Vance and Whitehall Bunker."),
            ]
        )
        mock_build.return_value = (fake, "qwen4:Q8")

        config = {
            "cache_dir": str(self.base_scratchpad),
            "api_settings": {
                "model": "qwen4:Q8",
                "enable_scratchpad_tools": True,
            },
        }
        update_scratchpad_entities(
            config,
            scratchpad_dir,
            chapter_title="Fire in the Deep",
            chapter_content="Gunfire echoed through the halls...",
            chapter_num=1,
        )

        # Two provider turns: tool calls, then final confirmation.
        self.assertEqual(len(fake.calls), 2)
        # Both write tools executed against the real scratchpad.
        elena_text = (get_character_dir(scratchpad_dir) / "Elena_Vance.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("Wounded field agent.", elena_text)
        self.assertIn("Escaped with the microfiche.", elena_text)
        loc_text = (get_location_dir(scratchpad_dir) / "Whitehall_Bunker.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("Compromised command facility.", loc_text)
        self.assertIn("Server room fire", loc_text)

    @patch("src.llm.api.build_model_provider")
    def test_update_scratchpad_entities_no_updates_generated(self, mock_build):
        scratchpad_dir = self.base_scratchpad / "test_updates_none"
        scratchpad_dir.mkdir(parents=True, exist_ok=True)
        init_scratchpad(
            scratchpad_dir,
            [{"name": "Elena Vance", "description": "Undercover field agent."}],
            None,
        )

        # Model confirms without calling any write tools and without Markdown.
        fake = FakeProvider([_text_stream("Nothing changed in this chapter.")])
        mock_build.return_value = (fake, "qwen4:Q8")

        config = {
            "cache_dir": str(self.base_scratchpad),
            "api_settings": {"model": "qwen4:Q8"},
        }
        update_scratchpad_entities(
            config, scratchpad_dir, "Quiet Chapter", "A calm interlude...", 1
        )

        # Elena's note must be untouched (no developments appended).
        elena_text = (get_character_dir(scratchpad_dir) / "Elena_Vance.md").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("Chapter 1:", elena_text)

    @patch("src.generators.fiction.call_llm_api")
    def test_generate_fiction_chapter_tools_disabled(self, mock_llm):
        mock_llm.return_value = "Single-pass chapter content."

        config = {
            "cache_dir": str(self.base_scratchpad),
            "api_settings": {
                "model": "qwen4:Q8",
                "enable_scratchpad_tools": False,
            },
        }
        content = generate_fiction_chapter(
            config=config,
            previous_chapters_summary="Previous events...",
            chapter_title="The Cold Arrival",
            chapter_summary="Elena arrives in London in the rain.",
            character_summary="- Elena: Agent",
            location_summary="- London: City",
            writing_tone="Suspenseful",
            chapter_num=1,
            scratchpad_dir=None,
        )
        self.assertEqual(content, "Single-pass chapter content.")
        self.assertEqual(mock_llm.call_count, 1)
        kwargs = mock_llm.call_args.kwargs
        self.assertIsNone(kwargs.get("tools"))
        prompt_arg = mock_llm.call_args.args[0]
        self.assertIn("Elena: Agent", prompt_arg)

    @patch("src.generators.fiction.call_llm_api")
    def test_generate_fiction_chapter_tools_disabled_with_scratchpad(self, mock_llm):
        mock_llm.return_value = "Static-notes chapter content."
        scratchpad_dir = self.base_scratchpad / "test_static_notes"
        init_scratchpad(
            scratchpad_dir,
            [{"name": "Elena Vance", "description": "Undercover field agent."}],
            [{"name": "Whitehall Bunker", "description": "Secret command center."}],
        )

        config = {
            "cache_dir": str(self.base_scratchpad),
            "api_settings": {
                "model": "qwen4:Q8",
                "enable_scratchpad_tools": False,
            },
        }
        content = generate_fiction_chapter(
            config=config,
            previous_chapters_summary="Previous events...",
            chapter_title="The Breach",
            chapter_summary="Elena enters the Whitehall Bunker.",
            writing_tone="Suspenseful",
            chapter_num=2,
            scratchpad_dir=scratchpad_dir,
        )
        self.assertEqual(content, "Static-notes chapter content.")
        prompt_arg = mock_llm.call_args.args[0]
        # Specific entity notes are statically injected when tools are disabled.
        self.assertIn("Specific Character Notes", prompt_arg)
        self.assertIn("Elena Vance", prompt_arg)
        self.assertIn("Specific Location Notes", prompt_arg)

    @patch("src.llm.api.build_model_provider")
    def test_generate_fiction_chapter_with_agent_tools(self, mock_build):
        scratchpad_dir = self.base_scratchpad / "test_fiction_tools"
        init_scratchpad(
            scratchpad_dir,
            [{"name": "Elena Vance", "description": "Undercover field agent."}],
            [{"name": "Whitehall Bunker", "description": "Secret command center."}],
        )

        fake = FakeProvider(
            [
                _tool_call_stream(
                    [("t1", "read_character_note", {"name": "Elena Vance"})]
                ),
                _tool_call_stream(
                    [("t2", "read_location_note", {"name": "Whitehall Bunker"})]
                ),
                _text_stream("Elena slipped into the Whitehall Bunker..."),
            ]
        )
        mock_build.return_value = (fake, "qwen4:Q8")

        config = {
            "cache_dir": str(self.base_scratchpad),
            "api_settings": {
                "model": "qwen4:Q8",
                "enable_scratchpad_tools": True,
            },
        }
        content = generate_fiction_chapter(
            config=config,
            previous_chapters_summary="Previous events...",
            chapter_title="The Cold Arrival",
            chapter_summary="Elena arrives in London in the rain.",
            character_summary="- Elena: Agent",
            location_summary="- London: City",
            writing_tone="Suspenseful",
            chapter_num=1,
            scratchpad_dir=scratchpad_dir,
        )
        self.assertEqual(content, "Elena slipped into the Whitehall Bunker...")
        # Three provider turns: two read-tool turns, then the final chapter.
        self.assertEqual(len(fake.calls), 3)

    def test_scratchpad_read_tools(self):
        scratchpad_dir = self.base_scratchpad / "test_read_tools"
        init_scratchpad(
            scratchpad_dir,
            [{"name": "Elena Vance", "description": "Undercover field agent."}],
            [{"name": "Whitehall Bunker", "description": "Secret command center."}],
        )
        save_chapter_summary(
            scratchpad_dir, 1, "The Beginning", "Chapter one went well."
        )

        tools = {
            tool.name: tool for tool in create_scratchpad_read_tools(scratchpad_dir)
        }
        self.assertEqual(
            sorted(tools),
            [
                "list_chapter_summaries",
                "list_characters",
                "list_locations",
                "read_chapter_summary",
                "read_character_note",
                "read_location_note",
            ],
        )

        def run(tool_name, arguments):
            result = asyncio.run(tools[tool_name].execute("call_1", arguments))
            return result.content[0].text

        self.assertIn("Elena Vance", run("list_characters", {}))
        self.assertIn("Whitehall Bunker", run("list_locations", {}))

        elena_note = run("read_character_note", {"name": "Elena Vance"})
        self.assertIn("Undercover field agent.", elena_note)

        # Filename-style lookup also resolves
        self.assertIn(
            "Elena Vance", run("read_character_note", {"name": "Elena_Vance"})
        )

        bunker_note = run("read_location_note", {"name": "Whitehall Bunker"})
        self.assertIn("Secret command center.", bunker_note)

        # Not-found handling lists available entities
        missing_char = run("read_character_note", {"name": "Nobody Here"})
        self.assertIn("No character note found", missing_char)
        self.assertIn("Elena_Vance", missing_char)
        missing_loc = run("read_location_note", {"name": "Nowhere"})
        self.assertIn("No location note found", missing_loc)
        self.assertIn("Whitehall_Bunker", missing_loc)

        # Missing/invalid arguments return helpful errors, not exceptions
        bad_args = run("read_character_note", {})
        self.assertTrue(bad_args.startswith("Error:"))
        bad_num = run("read_chapter_summary", {"chapter_num": "abc"})
        self.assertTrue(bad_num.startswith("Error:"))

        summaries = run("list_chapter_summaries", {})
        self.assertIn("Chapter 1: The Beginning", summaries)
        chapter_one = run("read_chapter_summary", {"chapter_num": 1})
        self.assertEqual(chapter_one, "Chapter one went well.")
        no_chapter = run("read_chapter_summary", {"chapter_num": 9})
        self.assertIn("No chapter summary found", no_chapter)

    def test_scratchpad_write_tools(self):
        scratchpad_dir = self.base_scratchpad / "test_write_tools"
        init_scratchpad(
            scratchpad_dir,
            [{"name": "Elena Vance", "description": "Undercover field agent."}],
            None,
        )

        tools, stats = create_scratchpad_write_tools(scratchpad_dir, chapter_num=3)
        self.assertEqual(
            [tool.name for tool in tools],
            ["upsert_character_note", "upsert_location_note"],
        )
        for tool in tools:
            self.assertEqual(tool.execution_mode, "sequential")
        self.assertEqual(stats, {"character_updates": 0, "location_updates": 0})

        by_name = {tool.name: tool for tool in tools}

        def run(tool_name, arguments):
            result = asyncio.run(by_name[tool_name].execute("call_1", arguments))
            return result.content[0].text

        confirmation = run(
            "upsert_character_note",
            {
                "name": "Elena Vance",
                "summary": "Wounded field agent.",
                "development_note": "Escaped the bunker.",
            },
        )
        self.assertIn("Elena Vance", confirmation)
        self.assertEqual(stats["character_updates"], 1)

        loc_confirmation = run(
            "upsert_location_note",
            {
                "name": "Whitehall Bunker",
                "summary": "Compromised facility.",
                "development_note": "Under lockdown.",
            },
        )
        self.assertIn("Whitehall Bunker", loc_confirmation)
        self.assertEqual(stats["location_updates"], 1)

        # Invalid arguments return errors without touching stats
        error_text = run("upsert_character_note", {"name": "Elena"})
        self.assertTrue(error_text.startswith("Error:"))
        self.assertEqual(stats["character_updates"], 1)

        # Files reflect the writes
        elena_text = (get_character_dir(scratchpad_dir) / "Elena_Vance.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("Chapter 3:", elena_text)
        self.assertTrue(
            (get_location_dir(scratchpad_dir) / "Whitehall_Bunker.md").exists()
        )

    @patch("src.orchestrator.assemble_marketing_docx")
    @patch("src.orchestrator.assemble_docx")
    @patch("src.orchestrator.generate_book_blurb")
    @patch("src.orchestrator.generate_back_matter")
    @patch("src.orchestrator.generate_front_matter")
    @patch("src.orchestrator.save_summary_to_markdown")
    @patch("src.orchestrator.generate_overall_summary")
    @patch("src.orchestrator.update_scratchpad_entities")
    @patch("src.orchestrator.summarize_fiction_chapter")
    @patch("src.orchestrator.generate_fiction_chapter")
    @patch("src.orchestrator.generate_fiction_chapter_outline")
    @patch("src.orchestrator.generate_location_list")
    @patch("src.orchestrator.generate_character_list")
    @patch("src.orchestrator.generate_overall_story")
    def test_orchestrator_fiction_resumption(
        self,
        mock_story,
        mock_char_list,
        mock_loc_list,
        mock_outline,
        mock_chapter,
        mock_summary,
        mock_update_ent,
        mock_overall_sum,
        mock_save_sum_md,
        mock_front_matter,
        mock_back_matter,
        mock_marketing,
        mock_assemble_docx,
        mock_assemble_marketing,
    ):
        from src.orchestrator import run_generation_process_fiction

        scratchpad_dir = self.base_scratchpad / "test_orch_resume"
        scratchpad_dir.mkdir(parents=True, exist_ok=True)

        config = {
            "scratchpad_dir_resolved": scratchpad_dir,
            "generation_params": {
                "book_title": "Test Book",
                "writing_tone": "Neutral",
                "author_name": "Author",
                "author_gender": "male",
                "fiction_chapter_count": 2,
            },
        }

        mock_story.return_value = "Overall master plot."
        mock_char_list.return_value = [{"name": "Elena Vance", "description": "Agent"}]
        mock_loc_list.return_value = [{"name": "Whitehall", "description": "Bunker"}]
        mock_outline.return_value = [
            {"title": "Chapter One", "summary": "First chapter summary"},
            {"title": "Chapter Two", "summary": "Second chapter summary"},
        ]
        mock_chapter.return_value = "Single-pass chapter text"
        mock_summary.return_value = "Generated new summary"

        # First run: should generate chapter 1 and chapter 2
        run_generation_process_fiction(
            config, self.base_scratchpad, self.base_scratchpad
        )

        self.assertEqual(mock_chapter.call_count, 2)
        self.assertTrue(has_initialized_scratchpad(scratchpad_dir))
        self.assertIsNotNone(load_chapter_from_scratchpad(scratchpad_dir, 1))
        self.assertIsNotNone(load_chapter_from_scratchpad(scratchpad_dir, 2))

        # Reset call counts
        mock_chapter.reset_mock()
        mock_char_list.reset_mock()
        mock_loc_list.reset_mock()

        # Second run (simulating restarting after interruption / completion):
        # Chapters are already completed in scratchpad -> chapter generation
        # should NOT be called! Character and location lists should be loaded
        # from scratchpad without calling generation APIs!
        run_generation_process_fiction(
            config, self.base_scratchpad, self.base_scratchpad
        )

        self.assertEqual(mock_chapter.call_count, 0)
        self.assertEqual(mock_char_list.call_count, 0)
        self.assertEqual(mock_loc_list.call_count, 0)

    def test_normalize_location_key(self):
        # The user's exact examples:
        key1 = normalize_location_key("Victorian_service_tunnels.md")
        key2 = normalize_location_key("Victorian_Service_Tunnels.md")
        key3 = normalize_location_key("The_Victorian_service_tunnels.md")
        self.assertEqual(key1, "victorian service tunnels")
        self.assertEqual(key2, "victorian service tunnels")
        self.assertEqual(key3, "victorian service tunnels")

        # More variations with articles, spaces, case, and punctuation:
        self.assertEqual(
            normalize_location_key("The Victorian service tunnels"),
            "victorian service tunnels",
        )
        self.assertEqual(
            normalize_location_key("Victorian Service Tunnels"),
            "victorian service tunnels",
        )
        self.assertEqual(
            normalize_location_key("A Chelsea townhouse"),
            "chelsea townhouse",
        )
        self.assertEqual(
            normalize_location_key("Chelsea townhouse"),
            "chelsea townhouse",
        )
        self.assertEqual(
            normalize_location_key("The Grand Ballroom"),
            "grand ballroom",
        )
        self.assertEqual(
            normalize_location_key("Grand Ballroom"),
            "grand ballroom",
        )

    def test_canonicalize_and_title_case_location_name(self):
        self.assertEqual(
            canonicalize_location_name("The Victorian service tunnels"),
            "Victorian service tunnels",
        )
        self.assertEqual(
            title_case_location_name("The Victorian service tunnels"),
            "Victorian Service Tunnels",
        )
        self.assertEqual(
            title_case_location_name("Victorian_service_tunnels"),
            "Victorian Service Tunnels",
        )
        self.assertEqual(
            title_case_location_name("A Chelsea townhouse"),
            "Chelsea Townhouse",
        )
        self.assertEqual(
            title_case_location_name("MI6 Headquarters"),
            "MI6 Headquarters",
        )

    def test_find_existing_location_file(self):
        scratchpad_dir = self.base_scratchpad / "test_find_loc"
        loc_dir = get_location_dir(scratchpad_dir)
        target_file = loc_dir / "Victorian_Service_Tunnels.md"
        target_file.write_text("# Victorian Service Tunnels\n", encoding="utf-8")

        # Search with various names:
        found1 = find_existing_location_file(loc_dir, "Victorian service tunnels")
        found2 = find_existing_location_file(loc_dir, "The Victorian service tunnels")
        found3 = find_existing_location_file(loc_dir, "Victorian_Service_Tunnels")
        found4 = find_existing_location_file(
            loc_dir, "Victorian service tunnels (Buckingham Palace)"
        )

        self.assertEqual(found1, target_file)
        self.assertEqual(found2, target_file)
        self.assertEqual(found3, target_file)
        self.assertEqual(found4, target_file)

    @patch("src.generators.scratchpad.call_llm_api")
    def test_location_collapsing_during_updates(self, mock_llm):
        scratchpad_dir = self.base_scratchpad / "test_update_collapse"
        loc_dir = get_location_dir(scratchpad_dir)

        # Init with canonical location
        locations = [
            {
                "name": "Victorian Service Tunnels",
                "description": "Subterranean tunnels.",
            }
        ]
        init_scratchpad(scratchpad_dir, None, locations)

        canonical_file = loc_dir / "Victorian_Service_Tunnels.md"
        self.assertTrue(canonical_file.exists())

        # Chapter 1 update: LLM outputs lowercase variant
        mock_llm.return_value = """--- CHARACTERS UPDATE ---
--- LOCATIONS UPDATE ---
* **Victorian service tunnels**: Heavy soot and moisture.
  - Notes: Elias navigates through junction 4.
--- END UPDATE ---
"""
        config = {
            "cache_dir": str(self.base_scratchpad),
            "api_settings": {"enable_scratchpad_tools": False},
        }
        update_scratchpad_entities(
            config, scratchpad_dir, "Chapter One", "Text...", chapter_num=1
        )

        # Should not create Victorian_service_tunnels.md
        self.assertFalse((loc_dir / "Victorian_service_tunnels.md").exists())
        content = canonical_file.read_text(encoding="utf-8")
        self.assertIn("Chapter 1", content)
        self.assertIn("junction 4", content)

        # Chapter 2 update: LLM outputs leading 'The' variant
        mock_llm.return_value = """--- CHARACTERS UPDATE ---
--- LOCATIONS UPDATE ---
* **The Victorian service tunnels**: Reality distortion detected.
  - Notes: Walls flicker between masonry and wireframes.
--- END UPDATE ---
"""
        update_scratchpad_entities(
            config, scratchpad_dir, "Chapter Two", "Text...", chapter_num=2
        )

        # Should not create The_Victorian_service_tunnels.md
        self.assertFalse((loc_dir / "The_Victorian_service_tunnels.md").exists())
        content = canonical_file.read_text(encoding="utf-8")
        self.assertIn("Chapter 2", content)
        self.assertIn("wireframes", content)

        # Summary.md should remain single-entry
        summary_text = (loc_dir / "summary.md").read_text(encoding="utf-8")
        self.assertEqual(summary_text.count("Victorian Service Tunnels"), 1)
        self.assertNotIn("The Victorian service tunnels", summary_text)

    def test_load_specific_notes_with_location_variant(self):
        scratchpad_dir = self.base_scratchpad / "test_load_notes_variant"
        loc_dir = get_location_dir(scratchpad_dir)
        loc_file = loc_dir / "Victorian_Service_Tunnels.md"
        loc_file.write_text(
            """# Victorian Service Tunnels

## Short Summary
Subterranean tunnels.

## Location Details & Atmosphere
- **Significance:** Subterranean tunnels.
- **Story Developments:**
  - **Chapter 1:** Secret passage discovered.
""",
            encoding="utf-8",
        )

        # Query with variant name containing 'The' and lowercase:
        notes = load_specific_location_notes(
            scratchpad_dir, ["The Victorian service tunnels"]
        )
        self.assertIn("Secret passage discovered", notes)
        self.assertIn("Victorian Service Tunnels", notes)

    @patch("src.generators.fiction.call_llm_api")
    def test_generate_location_list_deduplication(self, mock_llm):
        mock_llm.return_value = """* **Victorian Service Tunnels**: Analogue tunnel system.
* **The Victorian service tunnels**: Subterranean tunnels under London.
* **Chelsea Townhouse**: Julian Vane's residence.
* **A Chelsea townhouse**: Luxurious building.
"""
        config = {}
        locations = generate_location_list(config, "Overall master plot")
        self.assertIsNotNone(locations)
        # Should be deduplicated to exactly 2 locations:
        self.assertEqual(len(locations), 2)
        names = [loc["name"] for loc in locations]
        self.assertIn("Victorian Service Tunnels", names)
        self.assertIn("Chelsea Townhouse", names)


if __name__ == "__main__":
    unittest.main()
