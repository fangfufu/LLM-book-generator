"""
Offline unit tests for Basic Memory per-book & shared-universe continuity,
taxonomy autocategorisation, three-layer semantic entity resolution,
MCP-to-Tau tool adaptation, and fiction orchestration.
"""

import asyncio
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from tau_agent import AssistantMessage, TextContent, ToolCall
from tau_ai import (
    AssistantDoneEvent,
    AssistantStartEvent,
    FakeProvider,
    TextDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
)

from src.generators.fiction import (
    generate_fiction_chapter,
    generate_location_list,
    generate_universe_taxonomy,
)
from src.llm.memory_tools import (
    create_memory_read_tools,
    create_memory_write_tools,
    normalise_tool_schema,
)
from src.memory.backend import (
    CONFIG_DIR_NAME,
    FakeMemoryBackend,
    VaultLock,
    bootstrap_vault_config,
)
from src.memory.book_memory import (
    BookMemoryStore,
    CategorySpec,
    TAXONOMY_PATH,
    canonicalise_location_name,
    compute_book_slug,
    is_memory_tools_enabled,
    normalise_location_key,
    resolve_memory_dir,
    title_case_location_name,
)


def _partial() -> AssistantMessage:
    return AssistantMessage(content=[])


def _text_stream(text: str) -> list:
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
    blocks = [
        ToolCall(id=call_id, name=name, arguments=arguments)
        for call_id, name, arguments in calls
    ]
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


class TestBookMemory(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_dir = pathlib.Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _make_store(
        self,
        vault_name: str = "vault",
        book_slug: str = "book_one_12345678",
        book_title: str = "Shadow Protocol",
        synonym_groups: list[set[str]] | None = None,
        config: dict | None = None,
    ) -> tuple[FakeMemoryBackend, BookMemoryStore]:
        vault_dir = self.base_dir / vault_name
        backend = FakeMemoryBackend(
            vault_dir,
            book_slug=book_slug,
            synonym_groups=synonym_groups,
        )
        backend.start()
        store = BookMemoryStore(
            backend,
            book_slug=book_slug,
            book_title=book_title,
            config=config or {"api_settings": {"enable_memory_tools": True}},
        )
        return backend, store

    # --- Directory resolution, isolation, and advisory locking ---

    def test_resolve_memory_dir_auto_per_book_and_explicit_override(self):
        cfg_auto = {
            "api_settings": {
                "provider": "llama_cpp",
                "model": "test_model:latest",
                "base_memory_dir": str(self.base_dir / "mem"),
            },
            "generation_params": {"main_topic": "Operation Reptilian Infiltration"},
        }
        auto_dir = resolve_memory_dir(cfg_auto)
        self.assertTrue(auto_dir.exists())
        self.assertIn("test_model_latest", str(auto_dir))
        self.assertIn("Operation_Reptilian_Infiltration", str(auto_dir))

        shared_target = self.base_dir / "shared_universe"
        cfg_shared = {
            "api_settings": {
                "provider": "llama_cpp",
                "model": "test_model:latest",
                "base_memory_dir": str(self.base_dir / "mem"),
                "memory_dir": str(shared_target),
            },
            "generation_params": {"main_topic": "Sequel Topic"},
        }
        self.assertEqual(resolve_memory_dir(cfg_shared), shared_target.resolve())

        cli_target = self.base_dir / "cli_override_universe"
        self.assertEqual(
            resolve_memory_dir(cfg_shared, memory_dir_override=cli_target),
            cli_target.resolve(),
        )

    def test_legacy_scratchpad_config_fallbacks(self):
        cfg = {
            "api_settings": {
                "provider": "llama_cpp",
                "model": "qwen4:Q8",
                "base_scratchpad_dir": str(self.base_dir / "legacy_pad"),
                "enable_scratchpad_tools": False,
            },
            "generation_params": {"main_topic": "Legacy Topic"},
        }
        self.assertFalse(is_memory_tools_enabled(cfg))
        resolved = resolve_memory_dir(cfg)
        self.assertIn("legacy_pad", str(resolved))

    def test_bootstrap_vault_config_isolates_and_writes_bmignore(self):
        vault_dir = self.base_dir / "isolated_vault"
        cache_dir = self.base_dir / "embed_cache"
        cfg_dir = bootstrap_vault_config(
            vault_dir,
            semantic_search=True,
            embedding_cache_dir=cache_dir,
        )
        self.assertEqual(cfg_dir, vault_dir.resolve() / CONFIG_DIR_NAME)
        cfg_json = json.loads((cfg_dir / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg_json["default_project"], "universe")
        self.assertEqual(
            cfg_json["projects"]["universe"]["path"], str(vault_dir.resolve())
        )
        self.assertTrue(cfg_json["cloud_promo_opt_out"])
        self.assertFalse(cfg_json["auto_update"])
        self.assertEqual(cfg_json["default_search_type"], "hybrid")
        self.assertEqual(
            cfg_json["semantic_embedding_cache_dir"], str(cache_dir.resolve())
        )

        bmignore = (vault_dir / ".bmignore").read_text(encoding="utf-8")
        self.assertIn(".basic-memory/", bmignore)
        self.assertIn("*.lock", bmignore)

    def test_vault_lock_rejects_concurrent_and_recovers_stale_pid(self):
        cfg_dir = self.base_dir / "lock_vault" / CONFIG_DIR_NAME
        lock1 = VaultLock(cfg_dir, book_slug="book_1")
        lock2 = VaultLock(cfg_dir, book_slug="book_2")
        lock1.acquire()
        try:
            with self.assertRaises(RuntimeError):
                lock2.acquire()
        finally:
            lock1.release()

        # Simulate stale lock from a dead PID.
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "run.lock").write_text(
            json.dumps({"pid": 999_999_999, "book_slug": "crashed"}),
            encoding="utf-8",
        )
        lock2.acquire()
        lock2.release()
        self.assertFalse((cfg_dir / "run.lock").exists())

    # --- Taxonomy & autocategorisation ---

    @patch("src.generators.fiction.call_llm_api")
    def test_generate_universe_taxonomy_and_preexisting_discovery(self, mock_llm):
        mock_llm.return_value = (
            "* **organisations** (type: organisation): Intelligence agencies "
            "and secret cabals. [tags: mi6, cabal, agency]\n"
            "* **plot-threads** (type: plot_thread): Ongoing mysteries and "
            "conspiracies. [tags: mystery, unresolved]\n"
        )
        cats = generate_universe_taxonomy(
            {"generation_params": {"main_topic": "Spy", "setting": "London"}},
            "A covert thriller in Whitehall.",
        )
        self.assertEqual([c.folder for c in cats], ["organisations", "plot-threads"])
        self.assertEqual(cats[0].note_type, "organisation")
        self.assertIn("mi6", cats[0].example_tags)

        # Pre-existing Obsidian folder is discovered into taxonomy.md.
        obsidian_vault = self.base_dir / "obsidian_vault"
        (obsidian_vault / "factions").mkdir(parents=True)
        (obsidian_vault / "factions" / "Cabal.md").write_text(
            "# Cabal\nSecret society.", encoding="utf-8"
        )
        backend, store = self._make_store(vault_name="obsidian_vault")
        try:
            loaded = store.discover_or_seed_taxonomy(proposed=cats)
            folders = [c.folder for c in loaded]
            self.assertIn("characters", folders)
            self.assertIn("locations", folders)
            self.assertIn("factions", folders)
            self.assertIn("organisations", folders)
            self.assertIn("plot-threads", folders)
            self.assertTrue((obsidian_vault / TAXONOMY_PATH).exists())
        finally:
            backend.close()

    # --- Canonicalisation & Three-Layer Entity Resolution ---

    def test_location_canonicalisation_helpers(self):
        self.assertEqual(
            normalise_location_key("The Victorian service tunnels"),
            "victorian service tunnels",
        )
        self.assertEqual(
            canonicalise_location_name("The Whitehall_Bunker.md"),
            "Whitehall Bunker",
        )
        self.assertEqual(
            title_case_location_name("the mi6 HQ"),
            "Mi6 HQ",
        )
        self.assertEqual(
            title_case_location_name("the MI6 HQ"),
            "MI6 HQ",
        )

    @patch("src.generators.fiction.call_llm_api")
    def test_generate_location_list_deduplicates_variants(self, mock_llm):
        mock_llm.return_value = (
            "* **The Whitehall Bunker**: Underground base.\n"
            "* **whitehall_bunker**: Duplicate entry.\n"
            "* **Vauxhall Cross**: MI6 headquarters.\n"
        )
        locs = generate_location_list({}, "Story text")
        self.assertEqual(len(locs), 2)
        self.assertEqual(locs[0]["name"], "Whitehall Bunker")
        self.assertEqual(locs[1]["name"], "Vauxhall Cross")

    def test_three_layer_entity_resolution_aliases_create_gate_and_merge(self):
        synonyms = [
            {"whitehall", "bunker", "subterranean", "command", "centre", "facility"},
            {"reptilian", "lizard", "infiltrators", "operatives"},
        ]
        backend, store = self._make_store(
            vault_name="res_vault", synonym_groups=synonyms
        )
        try:
            store.initialise_book_memory(
                [
                    {
                        "name": "Elena Vance",
                        "description": "Undercover MI6 field agent.",
                    },
                    {
                        "name": "Arthur Pendelton",
                        "description": "Senior cabinet minister.",
                    },
                ],
                [
                    {
                        "name": "Whitehall Bunker",
                        "description": "Secret subterranean command facility.",
                    }
                ],
            )

            # Layer 1: Add alias to Elena Vance & resolve by alias.
            store.upsert_entity(
                "Elena Vance",
                "Undercover MI6 field agent operating as Sparrow.",
                "Adopted codename Sparrow.",
                chapter_num=1,
                folder="characters",
                note_type="character",
                aliases=["Codename Sparrow"],
                relations=["- suspects [[Shadow Broker]]"],
            )
            resolved_alias = store.resolve_canonical_note(
                "Codename Sparrow", folder="characters"
            )
            self.assertIsNotNone(resolved_alias)
            self.assertEqual(resolved_alias.title, "Elena Vance")

            write_tools, stats = create_memory_write_tools(store, chapter_num=2)
            by_name = {t.name: t for t in write_tools}

            def run_tool(name: str, args: dict) -> str:
                res = asyncio.run(by_name[name].execute("c1", args))
                return res.content[0].text

            # Layer 2a: Hard DUPLICATE_REDIRECT on exact/alias/article match.
            redirect = run_tool(
                "bm_write",
                {
                    "identifier": "characters/Codename Sparrow.md",
                    "content": "# Codename Sparrow\nMI6 agent.",
                },
            )
            self.assertIn("DUPLICATE_REDIRECT", redirect)
            self.assertIn("characters/Elena Vance.md", redirect)
            self.assertEqual(stats["writes"], 0)

            loc_redirect = run_tool(
                "bm_write",
                {
                    "identifier": "locations/The Whitehall Bunker.md",
                    "content": "# The Whitehall Bunker\nDuplicate.",
                },
            )
            self.assertIn("DUPLICATE_REDIRECT", loc_redirect)
            self.assertEqual(stats["writes"], 0)

            # Layer 2b: Semantic Create Gate soft refusal on paraphrase.
            soft = run_tool(
                "bm_write",
                {
                    "identifier": "locations/Subterranean Command Centre.md",
                    "content": (
                        "---\ntitle: Subterranean Command Centre\n"
                        "type: location\nsummary: Hidden command centre.\n---\n"
                        "# Subterranean Command Centre\n"
                    ),
                },
            )
            self.assertIn("POSSIBLE_DUPLICATE_FOUND", soft)
            self.assertIn("locations/Whitehall Bunker.md", soft)
            self.assertEqual(stats["writes"], 0)

            # Confirming distinct entity via confirm_new=True bypasses gate.
            created = run_tool(
                "bm_write",
                {
                    "identifier": "locations/Subterranean Command Centre.md",
                    "content": (
                        "---\ntitle: Subterranean Command Centre\n"
                        "type: location\nsummary: Separate decoy facility.\n---\n"
                        "# Subterranean Command Centre\n"
                    ),
                    "confirm_new": True,
                },
            )
            self.assertNotIn("POSSIBLE_DUPLICATE_FOUND", created)
            self.assertEqual(stats["writes"], 1)

            # Layer 3: Mid-story reveal merge (Shadow Broker -> Arthur Pendelton).
            run_tool(
                "bm_write",
                {
                    "identifier": "characters/Shadow Broker.md",
                    "content": (
                        "---\ntitle: Shadow Broker\ntype: character\n"
                        "tags:\n  - antagonist\n  - mole\n"
                        "summary: Anonymous intelligence broker.\n---\n\n"
                        "# Shadow Broker\n\n## Observations\n"
                        "- [clue] Passed Whitehall cipher codes #clue\n\n"
                        "## Relations\n- operates_in [[Whitehall Bunker]]\n"
                    ),
                    "confirm_new": True,
                },
            )
            merge_out = run_tool(
                "merge_memory_notes",
                {
                    "source_path": "characters/Shadow Broker.md",
                    "target_path": "characters/Arthur Pendelton.md",
                    "reason": "Unmasked as Arthur Pendelton in Chapter 2.",
                },
            )
            self.assertIn("Merged 'characters/Shadow Broker.md'", merge_out)
            self.assertEqual(stats["merges"], 1)
            self.assertFalse(
                (backend.vault_dir / "characters" / "Shadow Broker.md").exists()
            )
            arthur_text = (
                backend.vault_dir / "characters" / "Arthur Pendelton.md"
            ).read_text(encoding="utf-8")
            self.assertIn("Shadow Broker", arthur_text)
            self.assertIn("Passed Whitehall cipher codes", arthur_text)
            self.assertIn("mole", arthur_text)

            # Elena's wikilink to [[Shadow Broker]] was rewritten to Arthur.
            elena_text = (
                backend.vault_dir / "characters" / "Elena Vance.md"
            ).read_text(encoding="utf-8")
            self.assertIn("[[Arthur Pendelton]]", elena_text)
            self.assertNotIn("[[Shadow Broker]]", elena_text)
        finally:
            backend.close()

    # --- MCP-to-Tau adapter schema normalisation & guardrails ---

    def test_schema_normalisation_and_read_write_separation(self):
        raw_schema = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "identifier": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                    "description": "Note path.",
                },
                "tags": {
                    "anyOf": [
                        {"type": "array", "items": {"type": "string"}},
                        {"type": "string"},
                        {"type": "null"},
                    ],
                    "default": None,
                },
                "project": {"type": "string"},
                "projects": {"type": "array", "items": {"type": "string"}},
                "all_projects": {"type": "boolean"},
            },
            "required": ["identifier", "project"],
        }
        norm = normalise_tool_schema(raw_schema)
        self.assertNotIn("$schema", norm)
        self.assertNotIn("additionalProperties", norm)
        self.assertNotIn("project", norm["properties"])
        self.assertNotIn("projects", norm["properties"])
        self.assertNotIn("all_projects", norm["properties"])
        self.assertEqual(norm["properties"]["identifier"]["type"], "string")
        self.assertEqual(norm["properties"]["tags"]["type"], "array")
        self.assertEqual(norm["required"], ["identifier"])

        backend, store = self._make_store(vault_name="adapter_vault")
        try:
            read_tools = create_memory_read_tools(store)
            self.assertEqual(
                [t.name for t in read_tools],
                ["bm_list", "bm_find", "bm_search", "bm_read", "bm_context"],
            )
            for tool in read_tools:
                self.assertEqual(tool.execution_mode, "parallel")
                self.assertNotIn("project", tool.parameters["properties"])

            write_tools, _ = create_memory_write_tools(store, chapter_num=1)
            self.assertEqual(
                [t.name for t in write_tools],
                ["bm_write", "bm_edit", "merge_memory_notes"],
            )
            for tool in write_tools:
                self.assertEqual(tool.execution_mode, "sequential")
            self.assertNotIn("bm_delete", [t.name for t in write_tools])

            # Cross-book archive guardrail blocks writes to other books.
            by_name = {t.name: t for t in write_tools}
            blocked_write = (
                asyncio.run(
                    by_name["bm_write"].execute(
                        "c1",
                        {
                            "identifier": "books/other_book_deadbeef/book.md",
                            "content": "clobber",
                        },
                    )
                )
                .content[0]
                .text
            )
            self.assertIn("Refused to write", blocked_write)

            blocked_edit = (
                asyncio.run(
                    by_name["bm_edit"].execute(
                        "c2",
                        {
                            "identifier": "books/other_book_deadbeef/book.md",
                            "command": "append",
                            "content": "clobber",
                        },
                    )
                )
                .content[0]
                .text
            )
            self.assertIn("Refused to edit", blocked_edit)
        finally:
            backend.close()

    # --- Chapter checkpoints & agentic/static generation ---

    def test_chapter_checkpoints_and_failed_chapter_retry(self):
        backend, store = self._make_store(vault_name="ckpt_vault")
        try:
            self.assertIsNone(store.load_chapter_checkpoint(1))
            store.save_chapter_prose(1, "The Breach", "Prose of chapter 1.")
            store.save_chapter_summary(1, "The Breach", "Elena entered Whitehall.")

            loaded = store.load_chapter_checkpoint(1)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["content"], "Prose of chapter 1.")
            self.assertEqual(loaded["summary"], "Elena entered Whitehall.")

            # Failed chapter content must not be treated as complete.
            store.save_chapter_prose(
                2,
                "The Fall",
                "**Content generation failed for Chapter 'The Fall'.**",
            )
            self.assertIsNone(store.load_chapter_checkpoint(2))
        finally:
            backend.close()

    @patch("src.llm.api.build_model_provider")
    def test_generate_fiction_chapter_with_agent_tools(self, mock_build):
        backend, store = self._make_store(vault_name="fic_tools_vault")
        try:
            store.initialise_book_memory(
                [{"name": "Elena Vance", "description": "MI6 operative."}],
                [{"name": "Whitehall Bunker", "description": "Secret HQ."}],
            )
            fake = FakeProvider(
                [
                    _tool_call_stream(
                        [
                            (
                                "t1",
                                "bm_read",
                                {"identifier": "characters/Elena Vance.md"},
                            )
                        ]
                    ),
                    _tool_call_stream([("t2", "bm_search", {"query": "Whitehall"})]),
                    _text_stream("Elena slipped into the Whitehall Bunker..."),
                ]
            )
            mock_build.return_value = (fake, "qwen4:Q8")

            cfg = {
                "cache_dir": str(self.base_dir / "cache"),
                "api_settings": {
                    "model": "qwen4:Q8",
                    "enable_memory_tools": True,
                },
            }
            content = generate_fiction_chapter(
                config=cfg,
                previous_chapters_summary="This is the first chapter.",
                chapter_title="The Cold Arrival",
                chapter_summary="Elena arrives at Whitehall.",
                character_summary=store.build_character_overview(),
                location_summary=store.build_location_overview(),
                writing_tone="Suspenseful",
                chapter_num=1,
                book_memory=store,
            )
            self.assertEqual(content, "Elena slipped into the Whitehall Bunker...")
            self.assertEqual(len(fake.calls), 3)
        finally:
            backend.close()

    @patch("src.generators.fiction.call_llm_api")
    def test_generate_fiction_chapter_static_fallback(self, mock_llm):
        mock_llm.return_value = "Static fallback prose."
        backend, store = self._make_store(vault_name="static_vault")
        try:
            store.initialise_book_memory(
                [{"name": "Elena Vance", "description": "MI6 operative."}],
                [{"name": "Whitehall Bunker", "description": "Secret HQ."}],
            )
            cfg = {
                "cache_dir": str(self.base_dir / "cache"),
                "api_settings": {
                    "model": "qwen4:Q8",
                    "enable_memory_tools": False,
                },
            }
            content = generate_fiction_chapter(
                config=cfg,
                previous_chapters_summary="Prev...",
                chapter_title="The Breach",
                chapter_summary="Elena enters the Whitehall Bunker.",
                writing_tone="Suspenseful",
                chapter_num=1,
                book_memory=store,
            )
            self.assertEqual(content, "Static fallback prose.")
            prompt_arg = mock_llm.call_args.args[0]
            self.assertIn("Relevant Universe Notes", prompt_arg)
            self.assertIn("Elena Vance", prompt_arg)
        finally:
            backend.close()

    @patch("src.llm.api.build_model_provider")
    def test_update_book_memory_after_chapter_agent_and_fallback(self, mock_build):
        backend, store = self._make_store(vault_name="upd_vault")
        try:
            store.initialise_book_memory(
                [{"name": "Elena Vance", "description": "MI6 operative."}],
                [{"name": "Whitehall Bunker", "description": "Secret HQ."}],
            )
            fake = FakeProvider(
                [
                    _tool_call_stream(
                        [
                            (
                                "t1",
                                "bm_edit",
                                {
                                    "identifier": "characters/Elena Vance.md",
                                    "command": "insert_after_section",
                                    "section": "Observations",
                                    "content": (
                                        "- [development] (Shadow Protocol, Ch. 1) "
                                        "Recovered the microfiche #chapter-1"
                                    ),
                                },
                            ),
                            (
                                "t2",
                                "bm_write",
                                {
                                    "identifier": "organisations/MI6.md",
                                    "content": (
                                        "---\ntitle: MI6\ntype: organisation\n"
                                        "tags:\n  - organisation\n  - british\n"
                                        "summary: British intelligence agency.\n---\n\n"
                                        "# MI6\n\n## Summary\nBritish intelligence agency.\n"
                                    ),
                                    "confirm_new": True,
                                },
                            ),
                        ]
                    ),
                    _text_stream("Updated Elena Vance and created MI6."),
                ]
            )
            mock_build.return_value = (fake, "qwen4:Q8")

            cfg = {
                "cache_dir": str(self.base_dir / "cache"),
                "api_settings": {
                    "model": "qwen4:Q8",
                    "enable_memory_tools": True,
                },
            }
            stats = store.update_book_memory_after_chapter(
                cfg, "Fire in the Deep", "Elena fled MI6 HQ...", chapter_num=1
            )
            self.assertEqual(stats["edits"], 1)
            self.assertEqual(stats["writes"], 1)
            self.assertTrue((backend.vault_dir / "organisations" / "MI6.md").exists())
            elena_text = (
                backend.vault_dir / "characters" / "Elena Vance.md"
            ).read_text(encoding="utf-8")
            self.assertIn("Recovered the microfiche", elena_text)
        finally:
            backend.close()

    @patch("src.memory.book_memory.call_llm_api")
    def test_update_book_memory_markdown_fallback_on_zero_tool_calls(self, mock_llm):
        backend, store = self._make_store(vault_name="fb_vault")
        try:
            store.initialise_book_memory(
                [{"name": "Elena Vance", "description": "MI6 operative."}],
                [{"name": "Whitehall Bunker", "description": "Secret HQ."}],
            )
            mock_llm.return_value = (
                "--- CHARACTERS UPDATE ---\n"
                "* **Elena Vance**: Wounded MI6 operative.\n"
                "  - Notes: Escaped with the cipher.\n"
                "--- LOCATIONS UPDATE ---\n"
                "* **The Whitehall Bunker**: Locked-down HQ.\n"
                "  - Notes: Fire broke out in server room.\n"
                "--- END UPDATE ---\n"
            )
            cfg = {
                "cache_dir": str(self.base_dir / "cache"),
                "api_settings": {"enable_memory_tools": True},
            }
            store.update_book_memory_after_chapter(
                cfg, "Fire", "Gunfire...", chapter_num=1
            )
            elena_text = (
                backend.vault_dir / "characters" / "Elena Vance.md"
            ).read_text(encoding="utf-8")
            self.assertIn("Wounded MI6 operative.", elena_text)
            self.assertIn("Escaped with the cipher.", elena_text)
            # 'The Whitehall Bunker' collapsed onto canonical 'Whitehall Bunker'.
            bunker_files = list((backend.vault_dir / "locations").glob("*.md"))
            self.assertEqual(len(bunker_files), 1)
            self.assertIn("Fire broke out", bunker_files[0].read_text(encoding="utf-8"))
        finally:
            backend.close()

    @patch("src.llm.api.build_model_provider")
    def test_consolidation_pass_skips_when_clean_and_merges_when_duplicate(
        self, mock_build
    ):
        synonyms = [{"shadow", "broker", "pendelton", "mole"}]
        backend, store = self._make_store(
            vault_name="cons_vault", synonym_groups=synonyms
        )
        try:
            store.initialise_book_memory(
                [{"name": "Elena Vance", "description": "MI6 operative."}],
                None,
            )
            cfg = {"api_settings": {"model": "qwen4:Q8", "enable_memory_tools": True}}

            # No duplicates -> zero LLM calls.
            self.assertEqual(store.run_consolidation_pass(cfg), 0)
            mock_build.assert_not_called()

            # Add near-duplicate pair -> consolidation pass merges them.
            store.upsert_entity(
                "Arthur Pendelton",
                "Cabinet mole.",
                "Suspected insider.",
                1,
                folder="characters",
                note_type="character",
            )
            store.upsert_entity(
                "Shadow Broker",
                "Anonymous mole.",
                "Secretly selling intel.",
                2,
                folder="characters",
                note_type="character",
            )

            fake = FakeProvider(
                [
                    _tool_call_stream(
                        [
                            (
                                "m1",
                                "merge_memory_notes",
                                {
                                    "source_path": "characters/Shadow Broker.md",
                                    "target_path": "characters/Arthur Pendelton.md",
                                    "reason": "Same mole",
                                },
                            )
                        ]
                    ),
                    _text_stream("Merged Shadow Broker into Arthur Pendelton."),
                ]
            )
            mock_build.return_value = (fake, "qwen4:Q8")
            merges = store.run_consolidation_pass(cfg)
            self.assertEqual(merges, 1)
            self.assertFalse(
                (backend.vault_dir / "characters" / "Shadow Broker.md").exists()
            )
        finally:
            backend.close()

    # --- Full 3-State Shared-Universe Fiction Orchestration ---

    @patch("src.orchestrator.assemble_marketing_docx")
    @patch("src.orchestrator.assemble_docx")
    @patch("src.orchestrator.generate_book_blurb")
    @patch("src.orchestrator.generate_back_matter")
    @patch("src.orchestrator.generate_front_matter")
    @patch("src.orchestrator.save_summary_to_markdown")
    @patch("src.orchestrator.generate_overall_summary")
    @patch("src.orchestrator.summarize_fiction_chapter")
    @patch("src.orchestrator.generate_fiction_chapter")
    @patch("src.orchestrator.generate_fiction_chapter_outline")
    @patch("src.orchestrator.generate_location_list")
    @patch("src.orchestrator.generate_character_list")
    @patch("src.orchestrator.generate_universe_taxonomy")
    @patch("src.orchestrator.generate_overall_story")
    def test_orchestrator_shared_universe_two_books_and_resumption(
        self,
        mock_story,
        mock_tax,
        mock_char_list,
        mock_loc_list,
        mock_outline,
        mock_chapter,
        mock_summary,
        mock_overall_sum,
        mock_save_sum_md,
        mock_front,
        mock_back,
        mock_blurb,
        mock_docx,
        mock_mkt,
    ):
        from src.orchestrator import run_generation_process_fiction

        shared_vault = self.base_dir / "shared_trilogy_vault"
        mock_tax.return_value = [
            CategorySpec("organisations", "organisation", "Secret agencies.")
        ]
        mock_story.side_effect = ["Book 1 master plot.", "Book 2 sequel plot."]
        mock_char_list.side_effect = [
            [{"name": "Elena Vance", "description": "Junior MI6 analyst."}],
            [
                # Returning character (must NOT clobber Book 1 evolved dossier!)
                {"name": "Elena Vance", "description": "Generic summary."},
                # Brand-new Book 2 character
                {"name": "Marcus Thorne", "description": "MI5 deputy."},
            ],
        ]
        mock_loc_list.side_effect = [
            [{"name": "Whitehall Bunker", "description": "Secret HQ."}],
            [{"name": "Whitehall Bunker", "description": "HQ."}],
        ]
        mock_outline.side_effect = [
            [
                {"title": "B1 Ch1", "summary": "B1 S1"},
                {"title": "B1 Ch2", "summary": "B1 S2"},
            ],
            [
                {"title": "B1 Ch1", "summary": "B1 S1"},
                {"title": "B1 Ch2", "summary": "B1 S2"},
            ],
            [
                {"title": "B2 Ch1", "summary": "B2 S1"},
            ],
        ]
        mock_chapter.side_effect = [
            "Book 1 Chapter 1 prose.",
            "Book 1 Chapter 2 prose.",
            "Book 2 Chapter 1 prose.",
        ]
        mock_summary.side_effect = ["B1 Sum 1", "B1 Sum 2", "B2 Sum 1"]
        mock_overall_sum.side_effect = [
            "Elena unmasked the Whitehall mole in Book 1.",
            "Elena unmasked the Whitehall mole in Book 1.",
            "Elena teamed with Marcus in Book 2.",
        ]
        mock_front.return_value = {}
        mock_back.return_value = {}
        mock_blurb.return_value = "Blurb"
        mock_docx.return_value = "book.docx"

        # --- Run 1: Book 1 on fresh shared vault (State 1) ---
        b1_slug = compute_book_slug("Book One Topic")
        cfg_b1 = {
            "api_settings": {
                "enable_memory_tools": False,
                "memory_consolidation_interval": 0,
            },
            "generation_params": {
                "main_topic": "Book One Topic",
                "book_title": "Shadow Protocol",
                "writing_tone": "Tense",
                "author_name": "Author",
                "author_gender": "male",
                "fiction_chapter_count": 2,
            },
        }
        with FakeMemoryBackend(shared_vault, book_slug=b1_slug) as backend1:
            store1 = BookMemoryStore(
                backend1,
                book_slug=b1_slug,
                book_title="Shadow Protocol",
                config=cfg_b1,
            )
            with patch.object(
                store1,
                "update_book_memory_after_chapter",
                side_effect=lambda *a, **kw: (
                    store1.upsert_entity(
                        "Elena Vance",
                        "Veteran MI6 operative who survived Whitehall.",
                        f"Survived chapter {kw['chapter_num']}.",
                        kw["chapter_num"],
                    ),
                    {"writes": 1, "edits": 0, "merges": 0, "paths": []},
                )[1],
            ):
                run_generation_process_fiction(
                    cfg_b1,
                    self.base_dir,
                    self.base_dir,
                    memory_store=store1,
                )
            self.assertTrue(store1.has_initialised_book())
            self.assertIsNotNone(store1.load_chapter_checkpoint(1))
            self.assertIsNotNone(store1.load_chapter_checkpoint(2))

        # --- Run 2: Resume Book 1 (State 3) -> zero new chapter generations ---
        prev_chapter_calls = mock_chapter.call_count
        with FakeMemoryBackend(shared_vault, book_slug=b1_slug) as backend1_res:
            store1_res = BookMemoryStore(
                backend1_res,
                book_slug=b1_slug,
                book_title="Shadow Protocol",
                config=cfg_b1,
            )
            run_generation_process_fiction(
                cfg_b1,
                self.base_dir,
                self.base_dir,
                memory_store=store1_res,
            )
        self.assertEqual(mock_chapter.call_count, prev_chapter_calls)

        # --- Run 3: Book 2 in the SAME shared vault (State 2) ---
        b2_slug = compute_book_slug("Book Two Sequel Topic")
        cfg_b2 = {
            "api_settings": {
                "enable_memory_tools": False,
                "memory_consolidation_interval": 0,
            },
            "generation_params": {
                "main_topic": "Book Two Sequel Topic",
                "book_title": "Shadow Protocol Returns",
                "writing_tone": "Tense",
                "author_name": "Author",
                "author_gender": "male",
                "fiction_chapter_count": 1,
            },
        }
        with FakeMemoryBackend(shared_vault, book_slug=b2_slug) as backend2:
            store2 = BookMemoryStore(
                backend2,
                book_slug=b2_slug,
                book_title="Shadow Protocol Returns",
                config=cfg_b2,
            )
            self.assertFalse(store2.has_initialised_book())
            self.assertTrue(store2.has_existing_universe())
            with patch.object(
                store2,
                "update_book_memory_after_chapter",
                return_value={"writes": 0, "edits": 0, "merges": 0, "paths": []},
            ):
                run_generation_process_fiction(
                    cfg_b2,
                    self.base_dir,
                    self.base_dir,
                    memory_store=store2,
                )

            # Book 2 generated its own Chapter 1 (did NOT reuse Book 1 Ch 1!).
            self.assertEqual(mock_chapter.call_count, prev_chapter_calls + 1)
            b2_ckpt = store2.load_chapter_checkpoint(1)
            self.assertEqual(b2_ckpt["content"], "Book 2 Chapter 1 prose.")

            # Book 2's generate_overall_story received Book 1's universe context!
            b2_story_kwargs = mock_story.call_args_list[-1].kwargs
            self.assertIn("Shadow Protocol", b2_story_kwargs["universe_context"])
            self.assertIn(
                "unmasked the Whitehall mole",
                b2_story_kwargs["universe_context"],
            )

            # Book 1's evolved Elena dossier was preserved (NOT overwritten!),
            # while Book 2's new Marcus Thorne dossier was added.
            elena_text = (shared_vault / "characters" / "Elena Vance.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("Veteran MI6 operative", elena_text)
            self.assertTrue((shared_vault / "characters" / "Marcus Thorne.md").exists())
            # Taxonomy was inherited rather than re-generated for Book 2.
            self.assertEqual(mock_tax.call_count, 1)


if __name__ == "__main__":
    unittest.main()
