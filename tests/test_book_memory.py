"""Offline unit tests for domain-neutral Basic Memory store and tools."""

from __future__ import annotations

import asyncio
import pathlib
import tempfile
import unittest
from typing import Any
from unittest.mock import patch

from tau_agent import AssistantMessage, TextContent, ToolCall, Usage, UsageCost
from tau_ai import AssistantDoneEvent, AssistantStartEvent, FakeProvider, TextDeltaEvent

from src.llm.memory_tools import (
    create_memory_read_tools,
    create_memory_write_tools,
    normalise_tool_schema,
)
from src.memory.backend import FakeMemoryBackend, VaultLock
from src.memory.book_memory import (
    FALLBACK_CATEGORIES,
    BookMemoryStore,
    CategorySpec,
    compute_book_slug,
    find_single_in_progress_book_topic,
    resolve_memory_dir,
)
from src.models import (
    BookBlueprint,
    BookStructure,
    ChapterCritique,
    ChapterPlan,
    CritiqueIssue,
    PartPlan,
    PublishingPlan,
    RunTelemetry,
    SectionPlan,
)


def _run(coro):
    return asyncio.run(coro)


def _partial() -> AssistantMessage:
    return AssistantMessage(content=[])


def _text_stream(text: str) -> list[Any]:
    return [
        AssistantStartEvent(partial=_partial()),
        TextDeltaEvent(content_index=0, delta=text, partial=_partial()),
        AssistantDoneEvent(
            reason="stop",
            message=AssistantMessage(
                content=[TextContent(text=text)],
                stop_reason="stop",
                usage=Usage(
                    input=10, output=5, total_tokens=15, cost=UsageCost(total=0.0001)
                ),
            ),
        ),
    ]


def _tool_call_stream(
    tool_name: str,
    arguments: dict[str, Any],
    call_id: str = "call_1",
) -> list[Any]:
    return [
        AssistantStartEvent(partial=_partial()),
        AssistantDoneEvent(
            reason="toolUse",
            message=AssistantMessage(
                content=[ToolCall(id=call_id, name=tool_name, arguments=arguments)],
                stop_reason="toolUse",
                usage=Usage(
                    input=10, output=5, total_tokens=15, cost=UsageCost(total=0.0001)
                ),
            ),
        ),
    ]


class TestMemoryDirAndDiscovery(unittest.TestCase):
    def test_resolve_memory_dir_default_override_and_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp) / "mem"
            cfg = {
                "api_settings": {"memory_dir": str(base)},
                "generation_params": {"main_topic": "Linear Algebra"},
            }
            resolved = resolve_memory_dir(cfg)
            self.assertEqual(resolved, base.resolve())

            override = pathlib.Path(tmp) / "custom_vault"
            self.assertEqual(
                resolve_memory_dir(cfg, memory_dir_override=str(override)),
                override.resolve(),
            )

            # Single in-progress book triggers auto-topic discovery.
            backend = FakeMemoryBackend(
                base, book_slug=compute_book_slug("Linear Algebra")
            )
            backend.start()
            try:
                store = BookMemoryStore(
                    backend,
                    book_slug=compute_book_slug("Linear Algebra"),
                    book_title="Linear Algebra",
                    config=cfg,
                )
                store.save_book_blueprint(
                    BookBlueprint(
                        book_title="Linear Algebra",
                        writing_tone="Rigorous",
                        book_form="textbook",
                        blueprint="Vector spaces.",
                        initial_direction="Start with axioms.",
                    )
                )
            finally:
                backend.close()

            self.assertEqual(
                find_single_in_progress_book_topic(base),
                "Linear Algebra",
            )


class TestTaxonomyOverviewAndCheckpoints(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.vault_dir = pathlib.Path(self._tmp.name) / "vault"
        self.slug = compute_book_slug("Quantum Foundations")
        self.config: dict[str, Any] = {
            "llm_config": {"resolved_context_window": 16384},
            "basic_memory": {"memory_dir": str(self.vault_dir)},
            "generation_params": {"main_topic": "Quantum Foundations"},
        }
        self.backend = FakeMemoryBackend(self.vault_dir, book_slug=self.slug)
        self.backend.start()
        self.store = BookMemoryStore(
            self.backend,
            book_slug=self.slug,
            book_title="Quantum Foundations",
            config=self.config,
        )

    def tearDown(self):
        self.backend.close()
        self._tmp.cleanup()

    def test_fallback_categories_and_taxonomy_discovery(self):
        self.assertEqual(
            [c.folder for c in FALLBACK_CATEGORIES],
            ["concepts", "entities", "references"],
        )
        cats = self.store.discover_or_seed_taxonomy(
            [
                CategorySpec(
                    folder="algorithms",
                    note_type="algorithm",
                    description="Named computational procedures.",
                ),
                CategorySpec(
                    folder="Theorems & Proofs",
                    note_type="theorem",
                    description="Formal mathematical results.",
                ),
            ]
        )
        self.assertEqual([c.folder for c in cats], ["algorithms", "theorems-proofs"])
        reloaded = self.store.load_taxonomy()
        self.assertEqual(
            [c.folder for c in reloaded], ["algorithms", "theorems-proofs"]
        )
        self.assertIn("algorithms/", self.store.format_taxonomy_for_prompt())

    def test_blueprint_secrets_and_editorial_notes(self):
        bp = BookBlueprint(
            book_title="Quantum Foundations",
            writing_tone="Pedagogical",
            book_form="textbook",
            blueprint="Hilbert spaces to Bell inequalities.",
            initial_direction="Introduce dirac notation.",
            pacing_milestones=("Postulates", "Entanglement"),
            estimated_chapter_range="4-6",
            director_secrets="Save CHSH game until Ch. 4.",
            setting="Contemporary physics lecture",
            target_scope="Undergraduate honours",
            universe_relation="standalone",
        )
        self.store.save_book_blueprint(bp)
        self.assertTrue(self.store.has_initialised_book())
        loaded = self.store.load_book_blueprint()
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded.book_title, "Quantum Foundations")
        self.assertEqual(loaded.director_secrets, "Save CHSH game until Ch. 4.")
        self.assertTrue(
            (
                self.vault_dir
                / "books"
                / self.slug
                / "overview"
                / "director-secrets.md"
            ).exists()
        )

        self.store.save_editorial_notes("Opening pacing note.")
        self.store.append_editorial_notes("Introduced Dirac notation.", chapter_num=1)
        notes = self.store.load_editorial_notes()
        self.assertIn("Opening pacing note.", notes)
        self.assertIn("- [Ch. 1] Introduced Dirac notation.", notes)

    def test_chapter_checkpoints_and_progress_reconstruction(self):
        ch1_plan = ChapterPlan(
            chapter_num=1,
            title="State Spaces",
            objective="Define complex Hilbert spaces.",
            structure_mode="continuous",
            target_words=1500,
        )
        self.store.save_chapter_plan(ch1_plan)
        self.store.save_chapter_prose(1, "State Spaces", "A state vector lives in H.")
        self.store.save_chapter_critique(
            1,
            ChapterCritique(
                round_num=1,
                verdict="approve",
                overall_assessment="Rigorous and clear.",
            ),
        )
        self.store.save_chapter_summary(
            1,
            "State Spaces",
            "Defined state vectors and inner products.",
            featured_links=["concepts/Hilbert Space"],
        )
        self.store.update_chapter_plan_stage(1, "complete")

        ch2_plan = ChapterPlan(
            chapter_num=2,
            title="Composite Systems",
            objective="Develop tensor products and partial trace.",
            structure_mode="sectioned",
            sections=(
                SectionPlan(title="Tensor Products", brief="Bipartite states."),
                SectionPlan(title="Partial Trace", brief="Reduced density ops."),
            ),
            target_words=2200,
        )
        self.store.save_chapter_plan(ch2_plan)
        self.store.save_section_prose(
            2,
            1,
            "Tensor Products",
            "Given A and B, their composite space is H_A \\otimes H_B.",
            chapter_title="Composite Systems",
        )
        self.store.update_chapter_plan_stage(2, "revising", revision_round=1)
        self.store.save_chapter_critique(
            2,
            ChapterCritique(
                round_num=1,
                verdict="revise",
                overall_assessment="Finish section 2.",
                affected_sections=("Partial Trace",),
                issues=(
                    CritiqueIssue(
                        severity="major",
                        category="completeness",
                        section="Partial Trace",
                        description="Missing derivation.",
                    ),
                ),
            ),
        )

        completed, in_progress = self.store.reconstruct_book_progress()
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0].title, "State Spaces")
        self.assertIn("Defined state vectors", completed[0].summary)
        self.assertIsNotNone(in_progress)
        assert in_progress is not None
        self.assertEqual(in_progress.chapter_num, 2)
        self.assertEqual(in_progress.stage, "revising")
        self.assertEqual(in_progress.revision_round, 1)

        units = self.store.load_chapter_sections_prose(in_progress)
        self.assertIn("H_A \\otimes H_B", units[1])
        self.assertNotIn(2, units)

        latest_crit = self.store.load_latest_critique(2)
        self.assertIsNotNone(latest_crit)
        assert latest_crit is not None
        self.assertEqual(latest_crit.verdict, "revise")
        self.assertEqual(latest_crit.affected_sections, ("Partial Trace",))

    def test_phase3_and_completion_metadata_roundtrip(self):
        self.store.save_book_blueprint(
            BookBlueprint(
                book_title="Quantum Foundations",
                writing_tone="Rigorous",
                book_form="textbook",
                blueprint="Core outline.",
                initial_direction="Ch 1.",
            )
        )
        structure = BookStructure(
            use_parts=True,
            parts=(
                PartPlan(
                    title="Foundations",
                    start_chapter=1,
                    end_chapter=2,
                    subtitle="Axioms",
                ),
            ),
            chapter_title_overrides=((1, "Quantum State Spaces"),),
        )
        self.store.save_book_structure(structure)
        loaded_struct = self.store.load_book_structure()
        self.assertIsNotNone(loaded_struct)
        assert loaded_struct is not None
        self.assertTrue(loaded_struct.use_parts)
        self.assertEqual(
            loaded_struct.get_chapter_title(1, "Old"), "Quantum State Spaces"
        )

        pub_plan = PublishingPlan(
            book_subtitle="From Axioms to Bell Tests",
            copyright_mode="non_fiction",
            include_glossary=True,
            appendix_subsections=("Notation Reference",),
        )
        self.store.save_publishing_plan(pub_plan)
        loaded_pub = self.store.load_publishing_plan()
        self.assertIsNotNone(loaded_pub)
        assert loaded_pub is not None
        self.assertEqual(loaded_pub.book_subtitle, "From Axioms to Bell Tests")
        self.assertTrue(loaded_pub.include_glossary)

        self.store.save_matter_item(
            "back", "glossary", "## Entanglement\nNon-separable."
        )
        self.assertIn(
            "Entanglement", self.store.load_matter_item("back", "glossary") or ""
        )
        self.store.save_overall_summary_note("Full volume synopsis.")
        self.assertEqual(
            self.store.load_overall_summary_note(), "Full volume synopsis."
        )

        self.store.mark_manuscript_complete("All theorems proved.")
        self.assertTrue(self.store.is_manuscript_complete())
        telemetry = RunTelemetry()
        telemetry.record_usage("architect", input_tokens=100, output_tokens=50)
        self.store.mark_book_complete("Complete.", telemetry=telemetry)
        self.assertTrue(self.store.is_book_complete())


class TestSharedUniverseAndTemporalFirewall(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.vault_dir = pathlib.Path(self._tmp.name) / "vault"
        self.b1_slug = compute_book_slug("Chronicles Era Two")
        self.b2_slug = compute_book_slug("Chronicles Era One Prequel")
        self.cfg: dict[str, Any] = {
            "llm_config": {"resolved_context_window": 16384},
            "basic_memory": {"memory_dir": str(self.vault_dir)},
        }
        self.backend = FakeMemoryBackend(self.vault_dir, book_slug=self.b1_slug)
        self.backend.start()

    def tearDown(self):
        self.backend.close()
        self._tmp.cleanup()

    def test_prior_books_merge_archive_guard_and_temporal_firewall(self):
        b1 = BookMemoryStore(
            self.backend,
            book_slug=self.b1_slug,
            book_title="Chronicles Era Two",
            config=self.cfg,
        )
        b1.discover_or_seed_taxonomy(
            [
                CategorySpec("characters", "character", "Figures in the world."),
                CategorySpec("locations", "location", "Places and landmarks."),
            ]
        )
        b1.save_book_blueprint(
            BookBlueprint(
                book_title="Chronicles Era Two",
                writing_tone="Atmospheric",
                book_form="novel",
                blueprint="Fall of the observatory.",
                initial_direction="Ch 1.",
                director_secrets="Hidden saboteur in Era Two.",
                universe_relation="standalone",
                timeline_position="Year 200",
            )
        )
        b1.save_chapter_prose(
            1, "Echoes", "Mention [[characters/Early Draft Name]] once."
        )
        b1.upsert_entity(
            name="Dr. Vance",
            summary="Died at the Observatory collapse in Year 200.",
            development_note="Sacrificed herself in Era Two.",
            chapter_num=1,
            folder="characters",
            note_type="character",
            tags=["deceased"],
            aliases=["Vance"],
        )
        b1.upsert_entity(
            name="Future Relic",
            summary="Built exclusively in Year 200.",
            development_note="Forged in Era Two.",
            chapter_num=1,
            folder="characters",
            note_type="character",
        )
        b1.upsert_entity(
            name="Early Draft Name",
            summary="Should merge into Dr. Vance.",
            development_note="Duplicate entry.",
            chapter_num=1,
            folder="characters",
            note_type="character",
        )

        # Now open prequel store b2 declaring b1 as chronologically later.
        self.backend.book_slug = self.b2_slug
        b2 = BookMemoryStore(
            self.backend,
            book_slug=self.b2_slug,
            book_title="Chronicles Era One Prequel",
            config=self.cfg,
        )
        b2.save_book_blueprint(
            BookBlueprint(
                book_title="Chronicles Era One Prequel",
                writing_tone="Tense",
                book_form="novel",
                blueprint="Construction of the observatory.",
                initial_direction="Ch 1.",
                director_secrets="Prequel secret climax.",
                universe_relation="prequel",
                timeline_position="Year 180",
                spoiler_books=(self.b1_slug,),
            )
        )
        b2.upsert_entity(
            name="Dr. Vance",
            summary="Died at the Observatory collapse in Year 200.",
            development_note="Started apprenticeship at the observatory in Year 180.",
            chapter_num=1,
            folder="characters",
            note_type="character",
        )
        b2.save_chapter_prose(
            1, "Apprenticeship", "See [[characters/Early Draft Name]]."
        )

        prior = b2.list_prior_books()
        self.assertEqual(len(prior), 1)
        self.assertEqual(prior[0]["book_slug"], self.b1_slug)
        self.assertEqual(prior[0]["timeline_position"], "Year 200")
        self.assertIn("novel", prior[0]["book_form"])

        # Filtered vault overview hides future-only 'Future Relic'.
        overview = b2.build_vault_overview(exclude_future_books=(self.b1_slug,))
        self.assertIn("Dr. Vance", overview)
        self.assertNotIn("Future Relic", overview)

        # Writer/Critic read tools apply Temporal Firewall.
        tools = {
            t.name: t
            for t in create_memory_read_tools(
                b2,
                hide_director_notes=True,
                future_book_slugs=(self.b1_slug,),
            )
        }
        blocked_dir = _run(
            tools["bm_read"].execute(
                "c1",
                {"identifier": f"books/{self.b2_slug}/overview/book-blueprint.md"},
            )
        )
        self.assertIn("Temporal Firewall", blocked_dir.content[0].text)

        blocked_fut = _run(
            tools["bm_read"].execute(
                "c2",
                {"identifier": f"books/{self.b1_slug}/chapters/chapter_01_echoes.md"},
            )
        )
        self.assertIn("Temporal Firewall", blocked_fut.content[0].text)

        blocked_fut_only = _run(
            tools["bm_read"].execute("c3", {"identifier": "characters/Future Relic.md"})
        )
        self.assertIn("Temporal Firewall", blocked_fut_only.content[0].text)

        shared_read = _run(
            tools["bm_read"].execute("c4", {"identifier": "characters/Dr. Vance.md"})
        )
        shared_txt = shared_read.content[0].text
        self.assertIn("Year 180", shared_txt)
        self.assertNotIn(f"#book-{self.b1_slug}", shared_txt)

        listed = _run(tools["bm_list"].execute("c5", {"path": "characters"}))
        self.assertIn("Dr. Vance", listed.content[0].text)
        self.assertNotIn("Future Relic", listed.content[0].text)

        # Merging Early Draft Name into Dr. Vance rewrites b2's chapter,
        # while NEVER mutating b1's archived chapter prose!
        b2.merge_notes(
            "characters/Early Draft Name.md",
            "characters/Dr. Vance.md",
            reason="Same character",
        )
        b2_ch = (
            self.vault_dir
            / "books"
            / self.b2_slug
            / "manuscript"
            / "chapter_01_Apprenticeship.md"
        ).read_text(encoding="utf-8")
        self.assertIn("[[characters/Dr. Vance]]", b2_ch)
        b1_ch = (
            self.vault_dir
            / "books"
            / self.b1_slug
            / "manuscript"
            / "chapter_01_Echoes.md"
        ).read_text(encoding="utf-8")
        self.assertIn("[[characters/Early Draft Name]]", b1_ch)

        # Write guards block archived books and internal lifecycle notes.
        write_tools_list, _ = create_memory_write_tools(b2, chapter_num=1)
        wt = {t.name: t for t in write_tools_list}
        err_other = _run(
            wt["bm_write"].execute(
                "w1",
                {
                    "title": "Hacked",
                    "directory": f"books/{self.b1_slug}/chapters",
                    "content": "bad",
                },
            )
        )
        self.assertIn("read-only", err_other.content[0].text)
        err_life = _run(
            wt["bm_write"].execute(
                "w2",
                {
                    "title": "Blueprint Hack",
                    "directory": f"books/{self.b2_slug}/overview",
                    "content": "bad",
                },
            )
        )
        self.assertIn("Refused", err_life.content[0].text)

        # Layer 2a deterministic duplicate redirect & Layer 2b semantic gate.
        dup_redirect = _run(
            wt["bm_write"].execute(
                "w3",
                {
                    "title": "Vance",
                    "directory": "characters",
                    "content": "Another note about Vance",
                },
            )
        )
        self.assertIn("DUPLICATE_REDIRECT", dup_redirect.content[0].text)


class TestContinuityAndSchemaHelpers(unittest.TestCase):
    def test_update_memory_consolidation_and_vault_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            vault = pathlib.Path(tmp) / "vault"
            slug = compute_book_slug("Algorithmic Design")
            cfg: dict[str, Any] = {
                "llm_config": {"resolved_context_window": 4096},
                "basic_memory": {"memory_dir": str(vault)},
            }
            backend = FakeMemoryBackend(vault, book_slug=slug)
            backend.start()
            try:
                store = BookMemoryStore(
                    backend,
                    book_slug=slug,
                    book_title="Algorithmic Design",
                    config=cfg,
                )
                store.discover_or_seed_taxonomy(list(FALLBACK_CATEGORIES))
                store.save_book_blueprint(
                    BookBlueprint(
                        book_title="Algorithmic Design",
                        writing_tone="Clear",
                        book_form="reference manual",
                        blueprint="Graphs and DP.",
                        initial_direction="Ch 1.",
                    )
                )
                # Force chunking by supplying a chapter longer than 35% of window.
                long_para_a = "Dijkstra's algorithm finds shortest paths. " * 140
                long_para_b = "Bellman-Ford handles negative edge weights. " * 140
                provider = FakeProvider(
                    [
                        _tool_call_stream(
                            "bm_write",
                            {
                                "title": "Dijkstra Algorithm",
                                "directory": "concepts",
                                "content": (
                                    "---\ntitle: Dijkstra Algorithm\n---\n"
                                    "# Dijkstra Algorithm\n\nShortest paths."
                                ),
                            },
                            "c1",
                        ),
                        _text_stream("Chunk 1 logged."),
                        _text_stream("Chunk 2 logged."),
                    ]
                )
                telemetry = RunTelemetry()
                with patch(
                    "src.llm.api.build_model_provider",
                    return_value=(provider, "fake-model"),
                ):
                    stats = store.update_book_memory_after_chapter(
                        cfg,
                        "Shortest Paths",
                        f"{long_para_a}\n\n{long_para_b}",
                        1,
                        telemetry=telemetry,
                    )
                self.assertEqual(stats["writes"], 1)
                self.assertGreaterEqual(telemetry.stages["continuity"].calls, 2)

                # Test consolidation pass when similar titles exist.
                store.upsert_entity(
                    name="Graph Traversal Algorithm",
                    summary="Visiting graph nodes.",
                    development_note="BFS.",
                    chapter_num=1,
                    folder="concepts",
                )
                store.upsert_entity(
                    name="Graph Traversal Algorithms",
                    summary="Visiting graph nodes in order.",
                    development_note="DFS.",
                    chapter_num=1,
                    folder="concepts",
                )
                cons_provider = FakeProvider(
                    [
                        _tool_call_stream(
                            "merge_memory_notes",
                            {
                                "source_path": "concepts/Graph Traversal Algorithms.md",
                                "target_path": "concepts/Graph Traversal Algorithm.md",
                                "reason": "Plural duplicate",
                            },
                            "m1",
                        ),
                        _text_stream("Merged duplicate."),
                    ]
                )
                with patch(
                    "src.llm.api.build_model_provider",
                    return_value=(cons_provider, "fake-model"),
                ):
                    merges = store.run_consolidation_pass(cfg, telemetry=telemetry)
                self.assertEqual(merges, 1)
            finally:
                backend.close()

            # VaultLock mutual exclusion check.
            lock1 = VaultLock(vault)
            lock2 = VaultLock(vault)
            lock1.acquire()
            try:
                with self.assertRaises(RuntimeError):
                    lock2.acquire()
            finally:
                lock1.release()

    def test_normalise_tool_schema_flattens_defs_and_anyof(self):
        raw_schema = {
            "$defs": {
                "Nested": {
                    "type": "string",
                    "description": "Resolved ref.",
                }
            },
            "type": "object",
            "properties": {
                "target": {
                    "anyOf": [{"$ref": "#/$defs/Nested"}, {"type": "null"}],
                    "default": None,
                }
            },
        }
        cleaned = normalise_tool_schema(raw_schema)
        self.assertNotIn("$defs", cleaned)
        self.assertEqual(cleaned["properties"]["target"]["type"], "string")
        self.assertEqual(
            cleaned["properties"]["target"]["description"], "Resolved ref."
        )

    def test_global_review_checkpoint_roundtrip_and_protection(self):
        from src.models import GlobalReviewChangeRequest, GlobalReviewReport

        with tempfile.TemporaryDirectory() as tmp:
            vault = pathlib.Path(tmp) / "vault"
            backend = FakeMemoryBackend(vault, book_slug="gr_book_12345678")
            backend.start()
            try:
                store = BookMemoryStore(backend, "Global Review Book")
                self.assertTrue(
                    store.is_protected_lifecycle_path(store.global_review_path)
                )

                report = GlobalReviewReport(
                    verdict="revise",
                    overall_assessment="Strong arc; polish Chapter 1.",
                    strengths=("Consistent voice", "Clear examples"),
                    change_requests=(
                        GlobalReviewChangeRequest(
                            chapter_num=1,
                            affected_sections=("Opening",),
                            category="coherence",
                            description="Foreshadow finale.",
                            suggestion="Add one sentence at end.",
                        ),
                    ),
                    applied_chapters=(),
                    status="in_progress",
                )
                store.save_global_review(report)
                loaded = store.load_global_review()
                assert loaded is not None
                self.assertEqual(loaded.verdict, "revise")
                self.assertEqual(loaded.status, "in_progress")
                self.assertEqual(
                    loaded.strengths, ("Consistent voice", "Clear examples")
                )
                self.assertEqual(len(loaded.change_requests), 1)
                self.assertEqual(loaded.change_requests[0].chapter_num, 1)

                progressed = store.mark_global_review_chapter_applied(1)
                self.assertEqual(progressed.applied_chapters, (1,))
                self.assertEqual(progressed.status, "in_progress")

                done = store.mark_global_review_complete()
                self.assertEqual(done.status, "complete")
                self.assertEqual(done.applied_chapters, (1,))
            finally:
                backend.close()


if __name__ == "__main__":
    unittest.main()
