"""
Opt-in integration tests exercising a real ``basic-memory`` (>= 1.0) MCP
subprocess over ``stdio``.

Excluded from the default ``pytest`` run by the ``integration`` marker filter
in ``pyproject.toml``. Run with:

    uv run pytest -m integration tests/test_basic_memory_integration.py
"""

import asyncio
import pathlib
import tempfile
import unittest

import pytest

from src.llm.memory_tools import (
    create_memory_read_tools,
    create_memory_write_tools,
)
from src.memory.backend import (
    BasicMemoryMcpSession,
    CONFIG_DIR_NAME,
    verify_basic_memory,
)
from src.memory.book_memory import (
    BookMemoryStore,
    CategorySpec,
    compute_book_slug,
)


@pytest.mark.integration
class TestBasicMemoryMcpIntegration(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.temp_dir = pathlib.Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_verify_basic_memory_version(self):
        version = verify_basic_memory()
        self.assertTrue(version)

    def test_real_mcp_isolation_shared_universe_and_merge(self):
        vault_dir = self.temp_dir / "shared_universe"
        home_bm = pathlib.Path.home() / CONFIG_DIR_NAME
        home_before = (
            {p.name: p.stat().st_mtime_ns for p in home_bm.iterdir()}
            if home_bm.exists()
            else None
        )

        b1_slug = compute_book_slug("Book One Real MCP")
        with BasicMemoryMcpSession(
            vault_dir,
            semantic_search=False,
            book_slug=b1_slug,
        ) as session1:
            store1 = BookMemoryStore(
                session1,
                book_slug=b1_slug,
                book_title="Shadow Protocol",
            )
            store1.initialise_book_memory(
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
                        "description": "Secret subterranean command HQ.",
                    }
                ],
                overall_story="Elena investigates infiltration in Whitehall.",
                proposed_categories=[
                    CategorySpec("organisations", "organisation", "Secret agencies.")
                ],
            )
            store1.save_chapter_prose(1, "The Breach", "Book 1 chapter prose.")
            store1.save_chapter_summary(1, "The Breach", "Elena entered Whitehall.")

            # Exercise MCP-to-Tau read and write adapters across asyncio.run().
            read_tools = {t.name: t for t in create_memory_read_tools(store1)}
            write_tools, stats = create_memory_write_tools(store1, chapter_num=1)
            by_write = {t.name: t for t in write_tools}

            read_out = (
                asyncio.run(
                    read_tools["bm_read"].execute(
                        "r1", {"identifier": "characters/Elena Vance.md"}
                    )
                )
                .content[0]
                .text
            )
            self.assertIn("Undercover MI6 field agent", read_out)

            # Layer 2a deterministic redirect on leading article variant.
            dup_out = (
                asyncio.run(
                    by_write["bm_write"].execute(
                        "w1",
                        {
                            "identifier": "locations/The Whitehall Bunker.md",
                            "content": "# The Whitehall Bunker\nDuplicate.",
                        },
                    )
                )
                .content[0]
                .text
            )
            self.assertIn("DUPLICATE_REDIRECT", dup_out)

            # Create a second character note, link to it, then merge it.
            asyncio.run(
                by_write["bm_edit"].execute(
                    "e1",
                    {
                        "identifier": "characters/Elena Vance.md",
                        "command": "insert_after_section",
                        "section": "Relations",
                        "content": "- suspects [[Shadow Broker]]",
                    },
                )
            )
            asyncio.run(
                by_write["bm_write"].execute(
                    "w2",
                    {
                        "identifier": "characters/Shadow Broker.md",
                        "content": (
                            "---\ntitle: Shadow Broker\ntype: character\n"
                            "tags:\n  - mole\nsummary: Unknown mole.\n---\n\n"
                            "# Shadow Broker\n\n## Observations\n"
                            "- [clue] Leaked cipher keys #clue\n"
                        ),
                        "confirm_new": True,
                    },
                )
            )
            merge_out = (
                asyncio.run(
                    by_write["merge_memory_notes"].execute(
                        "m1",
                        {
                            "source_path": "characters/Shadow Broker.md",
                            "target_path": "characters/Arthur Pendelton.md",
                            "reason": "Unmasked as Arthur Pendelton.",
                        },
                    )
                )
                .content[0]
                .text
            )
            self.assertIn("Merged", merge_out)
            self.assertEqual(stats["merges"], 1)

            store1.mark_book_complete("Elena unmasked Arthur Pendelton.")

        # Reopen the same vault for Book 2 and verify persistence & isolation.
        b2_slug = compute_book_slug("Book Two Real MCP")
        with BasicMemoryMcpSession(
            vault_dir,
            semantic_search=False,
            book_slug=b2_slug,
        ) as session2:
            store2 = BookMemoryStore(
                session2,
                book_slug=b2_slug,
                book_title="Shadow Protocol Returns",
            )
            self.assertFalse(store2.has_initialised_book())
            self.assertTrue(store2.has_existing_universe())
            self.assertIsNone(store2.load_chapter_checkpoint(1))

            ctx = store2.build_universe_context()
            self.assertIn("Shadow Protocol", ctx)
            self.assertIn("Elena Vance", ctx)
            self.assertIn("Arthur Pendelton", ctx)

            # .basic-memory files must not be indexed as universe notes.
            indexed_paths = [r.file_path for r in store2.refresh_note_index()]
            self.assertFalse(
                any(".basic-memory" in p for p in indexed_paths),
                f"Hidden config files leaked into index: {indexed_paths}",
            )

        # Verify local SQLite DB lives inside vault_dir/.basic-memory and
        # ~/.basic-memory/ was untouched.
        self.assertTrue((vault_dir / CONFIG_DIR_NAME / "memory.db").exists())
        if home_before is None:
            self.assertFalse(home_bm.exists())
        else:
            home_after = {p.name: p.stat().st_mtime_ns for p in home_bm.iterdir()}
            self.assertEqual(home_before, home_after)


if __name__ == "__main__":
    unittest.main()
