"""Live integration tests against real Basic Memory (>= 1.0) MCP subprocess."""

from __future__ import annotations

import asyncio
import pathlib
import tempfile
import unittest

import pytest

from src.llm.memory_tools import create_memory_read_tools, create_memory_write_tools
from src.memory.backend import BasicMemoryMcpSession
from src.memory.book_memory import BookMemoryStore, CategorySpec, compute_book_slug
from src.models import BookBlueprint


@pytest.mark.integration
class TestBasicMemoryIntegration(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.vault_dir = pathlib.Path(self._tmp.name) / "vault"

    def tearDown(self):
        self._tmp.cleanup()

    def test_domain_neutral_mcp_roundtrip_firewall_and_merge(self):
        b1_slug = compute_book_slug("Chronicles Later Book")
        b2_slug = compute_book_slug("Chronicles Prequel Book")

        with BasicMemoryMcpSession(
            self.vault_dir,
            semantic_search=False,
            book_slug=b1_slug,
        ) as session:
            b1 = BookMemoryStore(
                session,
                book_slug=b1_slug,
                book_title="Chronicles Later Book",
                config={
                    "api_settings": {"memory_dir": str(self.vault_dir)},
                    "generation_params": {"main_topic": "Chronicles Later Book"},
                },
            )
            b1.save_taxonomy(
                [
                    CategorySpec("characters", "character", "Figures in the world."),
                    CategorySpec("theorems", "theorem", "Formal mathematical results."),
                ]
            )
            b1.save_book_blueprint(
                BookBlueprint(
                    book_title="Chronicles Later Book",
                    writing_tone="Reflective",
                    book_form="novel",
                    blueprint="Later events.",
                    initial_direction="Ch 1.",
                    director_secrets="Future plot secret.",
                    timeline_position="Year 200",
                )
            )
            elena_path = b1.upsert_entity(
                name="Elena Vance",
                summary="Perished in Year 200.",
                development_note="Fell during the Year 200 siege.",
                chapter_num=1,
                folder="characters",
                note_type="character",
                aliases=["Elena"],
            )
            b1.upsert_entity(
                name="Zero Theorem",
                summary="Proved in Year 200.",
                development_note="Exclusive to Year 200.",
                chapter_num=1,
                folder="theorems",
                note_type="theorem",
            )
            dup_path = b1.upsert_entity(
                name="Agent E Vance",
                summary="Duplicate alias candidate.",
                development_note="Seen near Whitehall.",
                chapter_num=1,
                folder="characters",
                note_type="character",
            )
            b1.mark_book_complete("Later book complete.")

            b2 = BookMemoryStore(
                session,
                book_slug=b2_slug,
                book_title="Chronicles Prequel Book",
                config={
                    "api_settings": {"memory_dir": str(self.vault_dir)},
                    "generation_params": {"main_topic": "Chronicles Prequel Book"},
                },
            )
            b2.save_book_blueprint(
                BookBlueprint(
                    book_title="Chronicles Prequel Book",
                    writing_tone="Crisp",
                    book_form="novel",
                    blueprint="Early events.",
                    initial_direction="Ch 1.",
                    universe_relation="prequel",
                    timeline_position="Year 150",
                    spoiler_books=(b1_slug,),
                )
            )
            b2.upsert_entity(
                name="Elena Vance",
                summary="Perished in Year 200.",
                development_note="Recruited into Whitehall in Year 150.",
                chapter_num=1,
                folder="characters",
                note_type="character",
            )

            overview = b2.build_vault_overview(exclude_future_books=(b1_slug,))
            self.assertIn("Elena Vance", overview)
            self.assertNotIn("Zero Theorem", overview)

            read_tools = {
                t.name: t
                for t in create_memory_read_tools(
                    b2,
                    hide_director_notes=True,
                    future_book_slugs=(b1_slug,),
                )
            }
            dir_res = asyncio.run(
                read_tools["bm_read"].execute(
                    "r1", {"identifier": f"books/{b2_slug}/overview/blueprint.md"}
                )
            )
            self.assertIn("Temporal Firewall", dir_res.content[0].text)

            fut_res = asyncio.run(
                read_tools["bm_read"].execute(
                    "r2", {"identifier": "theorems/Zero Theorem.md"}
                )
            )
            self.assertIn("Temporal Firewall", fut_res.content[0].text)

            shared_res = asyncio.run(
                read_tools["bm_read"].execute(
                    "r3", {"identifier": "characters/Elena Vance.md"}
                )
            )
            self.assertIn("Year 150", shared_res.content[0].text)
            self.assertNotIn(f"#book-{b1_slug}", shared_res.content[0].text)

            write_tools, stats = create_memory_write_tools(b2, chapter_num=1)
            wt = {t.name: t for t in write_tools}
            merge_out = asyncio.run(
                wt["merge_memory_notes"].execute(
                    "m1",
                    {
                        "source_path": dup_path,
                        "target_path": elena_path,
                        "reason": "Same agent",
                    },
                )
            )
            self.assertIn("Merged", merge_out.content[0].text)
            self.assertEqual(stats["merges"], 1)


if __name__ == "__main__":
    unittest.main()
