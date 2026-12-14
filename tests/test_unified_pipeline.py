"""Offline end-to-end tests for the unified agentic pipeline."""

from __future__ import annotations

import pathlib
import tempfile
import threading
import unittest
from typing import Any
from unittest.mock import patch

import docx
from tau_agent import AssistantMessage, TextContent, ToolCall, Usage, UsageCost
from tau_ai import AssistantDoneEvent, AssistantStartEvent, FakeProvider, TextDeltaEvent

from src.memory.backend import FakeMemoryBackend
from src.memory.book_memory import BookMemoryStore, compute_book_slug, split_frontmatter
from src.models import (
    BookBlueprint,
    ChapterPlan,
    SectionPlan,
)
from src.orchestrator import assemble_from_vault, run_generation_process


def _partial() -> AssistantMessage:
    return AssistantMessage(content=[])


def _text_stream(
    text: str,
    *,
    input_tokens: int = 20,
    output_tokens: int = 12,
    cost: float = 0.0005,
) -> list[Any]:
    return [
        AssistantStartEvent(partial=_partial()),
        TextDeltaEvent(content_index=0, delta=text, partial=_partial()),
        AssistantDoneEvent(
            reason="stop",
            message=AssistantMessage(
                content=[TextContent(text=text)],
                stop_reason="stop",
                usage=Usage(
                    input=input_tokens,
                    output=output_tokens,
                    reasoning=2,
                    total_tokens=input_tokens + output_tokens + 2,
                    cost=UsageCost(total=cost),
                ),
            ),
        ),
    ]


def _tool_call_stream(
    tool_name: str,
    arguments: dict[str, Any],
    call_id: str = "call_1",
    *,
    input_tokens: int = 15,
    output_tokens: int = 8,
    cost: float = 0.0003,
) -> list[Any]:
    return [
        AssistantStartEvent(partial=_partial()),
        AssistantDoneEvent(
            reason="toolUse",
            message=AssistantMessage(
                content=[ToolCall(id=call_id, name=tool_name, arguments=arguments)],
                stop_reason="toolUse",
                usage=Usage(
                    input=input_tokens,
                    output=output_tokens,
                    reasoning=1,
                    total_tokens=input_tokens + output_tokens + 1,
                    cost=UsageCost(total=cost),
                ),
            ),
        ),
    ]


def _read_docx_all_text(docx_path: pathlib.Path) -> str:
    doc = docx.Document(str(docx_path))
    parts = [p.text for p in doc.paragraphs if p.text]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(parts)


def _make_config(
    tmp_dir: pathlib.Path,
    *,
    main_topic: str,
    book_title: str = "",
    target_chapters: int = 2,
    max_chapters: int = 10,
    max_revision_rounds: int = 2,
    max_turns: int = 0,
    context_window: int = 16384,
    consolidation_interval: int = 0,
    enable_global_review: bool = False,
    max_global_review_chapters: int = 5,
    front_matter: dict[str, Any] | None = None,
    back_matter: dict[str, Any] | None = None,
) -> dict[str, Any]:
    vault_dir = tmp_dir / "vault"
    return {
        "output_dir": str(tmp_dir / "output"),
        "generation_params": {
            "author_name": "Eleanor Ash",
            "author_gender": "female",
            "main_topic": main_topic,
            "book_instructions": "",
            "book_title": book_title,
            "book_subtitle": "",
            "setting": "Unified Test World",
            "writing_tone": "Lucid and engaging",
            "target_chapters": target_chapters,
            "max_chapters": max_chapters,
            "target_words_per_chapter": 1000,
            "max_revision_rounds": max_revision_rounds,
            "enable_global_review": enable_global_review,
            "max_global_review_chapters": max_global_review_chapters,
            "front_matter": front_matter
            or {
                "table_of_contents": True,
                "dedication": "auto",
                "foreword": False,
                "preface": False,
                "acknowledgements": False,
            },
            "back_matter": back_matter
            or {
                "appendix": "auto",
                "glossary": "auto",
                "bibliography": "auto",
                "about_the_author": True,
            },
        },
        "api_settings": {
            "provider": "llama_cpp",
            "model": "qwen4:Q8",
            "base_url": "http://localhost:11434/v1",
            "max_turns": max_turns,
            "context_window": context_window,
            "resolved_context_window": context_window,
            "base_cache_dir": str(tmp_dir / "cache"),
            "base_memory_dir": str(vault_dir),
            "memory_dir": str(vault_dir),
            "memory_semantic_search": False,
            "memory_consolidation_interval": consolidation_interval,
        },
        "style_params": {
            "font_name": "Cambria",
            "font_size": 11.0,
            "page_size_preset": "6x9",
            "margins_mm": {
                "top": 18,
                "bottom": 18,
                "right": 18,
                "left": 18,
                "gutter": 5,
            },
        },
        "debug_options": {
            "verbose_debug": False,
            "save_intermediate_html": False,
            "log_output_path": str(tmp_dir / "book.log"),
        },
    }


def _open_store(
    vault_dir: pathlib.Path, main_topic: str, cfg: dict[str, Any]
) -> tuple[FakeMemoryBackend, BookMemoryStore]:
    slug = compute_book_slug(main_topic)
    backend = FakeMemoryBackend(vault_dir, book_slug=slug)
    backend.start()
    store = BookMemoryStore(
        backend,
        book_slug=slug,
        book_title=cfg["generation_params"].get("book_title") or main_topic,
        config=cfg,
    )
    return backend, store


class TestUnifiedPipelineEndToEnd(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_novel_end_to_end_parts_revision_telemetry_and_rerun(self):
        topic = "Signals Over Whitehall"
        cfg = _make_config(
            self.root,
            main_topic=topic,
            book_title="Signals Over Whitehall",
            target_chapters=2,
        )
        vault_dir = self.root / "vault"
        backend, store = _open_store(vault_dir, topic, cfg)
        try:
            prose_ch1 = (
                "Agent Clara Rook crossed Westminster Bridge at dawn, counting the "
                "amber sodium lamps reflecting on the Thames."
            )
            prose_ch2_v1 = (
                "In the basement bunker, Inspector Graves reviewed only the oldest "
                "telegrams without checking the cypher key."
            ) * 3
            prose_ch2_v2 = (
                "In the basement bunker, Inspector Graves verified the one-time pad "
                "against the Admiralty ledger and uncovered the double agent."
            ) * 3

            streams = [
                # Phase 1 Architect
                _tool_call_stream(
                    "define_taxonomy",
                    {
                        "categories": [
                            {
                                "folder": "characters",
                                "note_type": "character",
                                "description": "Agents and officials.",
                            },
                            {
                                "folder": "locations",
                                "note_type": "location",
                                "description": "Key operational venues.",
                            },
                        ]
                    },
                    "arch_tax",
                ),
                _tool_call_stream(
                    "bm_write",
                    {
                        "title": "Clara Rook",
                        "directory": "characters",
                        "content": (
                            "---\ntitle: Clara Rook\n---\n# Clara Rook\n\n"
                            "## Summary\nSenior MI5 analyst.\n"
                        ),
                    },
                    "arch_seed",
                ),
                _tool_call_stream(
                    "save_book_blueprint",
                    {
                        "book_title": "Signals Over Whitehall",
                        "writing_tone": "Atmospheric espionage",
                        "book_form": "novel",
                        "blueprint": "Two-act intelligence thriller in London.",
                        "initial_direction": "Open at dawn on Westminster Bridge.",
                        "director_secrets": "Graves runs the mole ring.",
                        "universe_relation": "standalone",
                    },
                    "arch_bp",
                ),
                _text_stream("Architect ready."),
                # Chapter 1 Editorial -> Writer -> Critic (approve) -> Summary -> Continuity
                _tool_call_stream(
                    "plan_next_chapter",
                    {
                        "title": "Dawn Crossing",
                        "objective": "Establish Clara Rook's assignment.",
                        "structure_mode": "continuous",
                        "target_words": 800,
                    },
                    "ed1",
                ),
                _text_stream("Ch 1 planned."),
                _text_stream(prose_ch1),
                _tool_call_stream(
                    "submit_critique",
                    {
                        "verdict": "approve",
                        "overall_assessment": "Tense atmospheric opening.",
                        "issues": [],
                    },
                    "crit1",
                ),
                _text_stream("Ch 1 approved."),
                _text_stream("Clara Rook receives orders at Westminster Bridge."),
                _text_stream("Memory updated for Ch 1."),
                # Chapter 2 Editorial -> Writer -> Critic R1 (revise) -> Reviser -> Critic R2 -> Summary -> Continuity
                _tool_call_stream(
                    "plan_next_chapter",
                    {
                        "title": "The Basement Cypher",
                        "objective": "Expose the mole via the ledger.",
                        "structure_mode": "continuous",
                        "target_words": 800,
                    },
                    "ed2",
                ),
                _text_stream("Ch 2 planned."),
                _text_stream(prose_ch2_v1),
                _tool_call_stream(
                    "submit_critique",
                    {
                        "verdict": "revise",
                        "overall_assessment": "Cypher verification is missing.",
                        "affected_sections": ["The Basement Cypher"],
                        "issues": [
                            {
                                "severity": "major",
                                "category": "plot",
                                "description": "Graves never checks the one-time pad.",
                            }
                        ],
                    },
                    "crit2_r1",
                ),
                _text_stream("Needs cypher verification."),
                _text_stream(prose_ch2_v2),
                _tool_call_stream(
                    "submit_critique",
                    {
                        "verdict": "approve",
                        "overall_assessment": "Revision cleanly resolved the ledger check.",
                        "issues": [],
                    },
                    "crit2_r2",
                ),
                _text_stream("Ch 2 approved."),
                _text_stream("Graves checks the ledger and unmasks the mole."),
                _text_stream("Memory updated for Ch 2."),
                # Editorial Finish
                _tool_call_stream(
                    "finish_book",
                    {"closing_rationale": "Espionage arc concluded."},
                    "ed_fin",
                ),
                _text_stream("Manuscript finished."),
                # Phase 3: overall summary -> structure/pub plan -> front/back/blurb
                _text_stream("A gripping London counterintelligence thriller."),
                _tool_call_stream(
                    "set_book_structure",
                    {
                        "use_parts": True,
                        "parts": [
                            {
                                "title": "Shadows",
                                "start_chapter": 1,
                                "end_chapter": 1,
                            },
                            {
                                "title": "Revelation",
                                "start_chapter": 2,
                                "end_chapter": 2,
                            },
                        ],
                        "chapter_title_overrides": [
                            {"chapter_num": 1, "title": "Dawn Crossing Over the Thames"}
                        ],
                    },
                    "pub_struct",
                ),
                _tool_call_stream(
                    "set_publishing_plan",
                    {
                        "book_subtitle": "A Whitehall Dossier",
                        "copyright_mode": "fiction",
                        "include_table_of_contents": True,
                        "include_dedication": True,
                        "include_foreword": False,
                        "include_preface": False,
                        "include_acknowledgements": False,
                        "include_appendix": False,
                        "include_glossary": False,
                        "include_bibliography": False,
                        "include_about_the_author": True,
                    },
                    "pub_plan",
                ),
                _text_stream("Layout finalised."),
                _text_stream("For those who read between the lines."),
                _text_stream("Eleanor Ash is a British thriller author."),
                _tool_call_stream(
                    "submit_marketing_blurb",
                    {
                        "overall_review": (
                            "Tight, atmospheric Cold War espionage thriller."
                        ),
                        "blurb": (
                            "Whitehall conceals deeper secrets than ever imagined."
                        ),
                    },
                    "rev_blurb",
                ),
                _text_stream("Marketing blurb submitted."),
            ]
            provider = FakeProvider(streams)
            with (
                patch("src.orchestrator.verify_provider_connection"),
                patch(
                    "src.llm.api.build_model_provider",
                    return_value=(provider, "qwen4:Q8"),
                ),
            ):
                result = run_generation_process(config_override=cfg, memory_store=store)

            self.assertEqual(result["status"], "complete")
            docx_path = result["docx_path"]
            mkt_path = result["marketing_docx_path"]
            md_path = result["markdown_path"]
            sum_path = result["summary_path"]
            for p in (docx_path, mkt_path, md_path, sum_path):
                self.assertIsNotNone(p)
                self.assertTrue(pathlib.Path(p).is_file())

            md_text = pathlib.Path(md_path).read_text(encoding="utf-8")
            self.assertIn("Dawn Crossing Over the Thames", md_text)
            self.assertIn("Shadows", md_text)
            self.assertIn("Revelation", md_text)
            self.assertIn("work of fiction", md_text)
            self.assertNotIn("# Bibliography", md_text)
            self.assertIn("one-time pad", _read_docx_all_text(pathlib.Path(docx_path)))
            self.assertIn(
                "Whitehall conceals deeper secrets",
                _read_docx_all_text(pathlib.Path(mkt_path)),
            )

            telemetry = result["telemetry"]
            total_provider_calls = len(provider.calls)
            self.assertEqual(
                sum(s.calls for s in telemetry.stages.values()),
                total_provider_calls,
            )
            self.assertEqual(telemetry.critic_counters["approvals"], 2)
            self.assertEqual(telemetry.critic_counters["revisions"], 1)

            book_md = (vault_dir / "books" / store.book_slug / "book.md").read_text(
                encoding="utf-8"
            )
            fm, _ = split_frontmatter(book_md)
            self.assertEqual(fm["status"], "complete")
            self.assertIn("telemetry", fm)

            # Completed-book re-run & --assemble-only must make ZERO LLM calls.
            empty_provider = FakeProvider([])
            with (
                patch("src.orchestrator.verify_provider_connection"),
                patch(
                    "src.llm.api.build_model_provider",
                    return_value=(empty_provider, "qwen4:Q8"),
                ),
            ):
                rerun = run_generation_process(config_override=cfg, memory_store=store)
                assembled = run_generation_process(
                    config_override=cfg, memory_store=store, assemble_only=True
                )
            self.assertEqual(rerun["status"], "complete")
            self.assertEqual(assembled["status"], "assembled")
            self.assertEqual(len(empty_provider.calls), 0)
        finally:
            backend.close()

    def test_fictional_textbook_targeted_section_revision_latex_and_back_matter(self):
        topic = "Aether Dynamics"
        cfg = _make_config(
            self.root,
            main_topic=topic,
            book_title="Aether Dynamics: A Citadel Treatise",
            target_chapters=1,
            max_revision_rounds=2,
            front_matter={
                "table_of_contents": True,
                "dedication": False,
                "foreword": False,
                "preface": False,
                "acknowledgements": False,
            },
            back_matter={
                "appendix": True,
                "glossary": True,
                "bibliography": True,
                "about_the_author": False,
            },
        )
        vault_dir = self.root / "vault"
        backend, store = _open_store(vault_dir, topic, cfg)
        try:
            sec1 = "Let energy satisfy $E = mc^2$ across all Citadel frames."
            sec2_bad = (
                "The Runic Protocol originally claimed flux vanishes everywhere "
                "without conserved charge."
            ) * 3
            sec2_fixed = (
                "The Runic Protocol balances conserved flux via $\\frac{1}{2} q^2$ "
                "across the Citadel manifold.\n\n"
                "| Mode | Charge |\n| --- | --- |\n| Alpha | 1 |\n"
            ) * 3
            sec3 = "Complexity remains quadratic in lattice sites."

            streams = [
                # Architect: hybrid factions + algorithms
                _tool_call_stream(
                    "define_taxonomy",
                    {
                        "categories": [
                            {
                                "folder": "factions",
                                "note_type": "faction",
                                "description": "Archival orders.",
                            },
                            {
                                "folder": "algorithms",
                                "note_type": "algorithm",
                                "description": "Citadel lattice procedures.",
                            },
                        ]
                    },
                    "t1",
                ),
                _tool_call_stream(
                    "save_book_blueprint",
                    {
                        "book_title": "Aether Dynamics: A Citadel Treatise",
                        "writing_tone": "Academic world-building",
                        "book_form": "textbook",
                        "blueprint": "Formal treatise of an imaginary cosmos.",
                        "initial_direction": "Derive conservation laws.",
                    },
                    "bp1",
                ),
                _text_stream("Architect ready."),
                # Ch 1 sectioned (3 sections)
                _tool_call_stream(
                    "plan_next_chapter",
                    {
                        "title": "Runic Conservation",
                        "objective": "Derive and analyse runic conservation.",
                        "structure_mode": "sectioned",
                        "sections": [
                            {"title": "Axioms", "brief": "State energy law."},
                            {
                                "title": "Runic Protocol",
                                "brief": "Derive flux balance.",
                            },
                            {"title": "Complexity", "brief": "Count scaling."},
                        ],
                    },
                    "ed1",
                ),
                _text_stream("Planned Ch 1."),
                _text_stream(sec1),
                _text_stream(sec2_bad),
                _text_stream(sec3),
                # Critic flags ONLY Section 2 ("Runic Protocol")
                _tool_call_stream(
                    "submit_critique",
                    {
                        "verdict": "revise",
                        "overall_assessment": "Section 2 omits flux conservation.",
                        "affected_sections": ["Runic Protocol"],
                        "issues": [
                            {
                                "severity": "major",
                                "category": "accuracy",
                                "section": "Runic Protocol",
                                "description": "Add conserved charge term.",
                            }
                        ],
                    },
                    "crit_r1",
                ),
                _text_stream("Flagged Runic Protocol."),
                # IMPORTANT: ONLY ONE reviser call (for Section 2)! Sec 1 & 3 stay untouched.
                _text_stream(sec2_fixed),
                _tool_call_stream(
                    "submit_critique",
                    {
                        "verdict": "approve",
                        "overall_assessment": "Runic Protocol is now rigorous.",
                        "issues": [],
                    },
                    "crit_r2",
                ),
                _text_stream("Approved."),
                _text_stream("Derived conservation, runic flux, and complexity."),
                _text_stream("Continuity synced."),
                _tool_call_stream(
                    "finish_book",
                    {"closing_rationale": "Core treatise complete."},
                    "fin1",
                ),
                _text_stream("Finished manuscript."),
                # Phase 3
                _text_stream("A treatise on Citadel Aether Dynamics."),
                _tool_call_stream(
                    "set_book_structure",
                    {
                        "use_parts": True,
                        "parts": [
                            {
                                "title": "Foundations",
                                "start_chapter": 1,
                                "end_chapter": 1,
                            }
                        ],
                    },
                    "st1",
                ),
                _tool_call_stream(
                    "set_publishing_plan",
                    {
                        "book_subtitle": "A Citadel Treatise",
                        "copyright_mode": "hybrid",
                        "include_table_of_contents": True,
                        "include_appendix": True,
                        "include_glossary": True,
                        "include_bibliography": True,
                        "include_about_the_author": False,
                        "appendix_subsections": ["Citadel Symbols"],
                    },
                    "pp1",
                ),
                _text_stream("Structure set."),
                # Appendix subsection ("Citadel Symbols"), Glossary, Bibliography, About Author, Blurb
                _text_stream("**Symbol**: $\\Phi$ denotes runic flux."),
                _text_stream("**Aether**: The conserved Citadel substrate."),
                _text_stream(
                    "- *Archivist Vane (Year 412)*. *Runic Lattices*. Citadel Press."
                ),
                _text_stream("Eleanor Ash studies imaginary formal systems."),
                _tool_call_stream(
                    "submit_marketing_blurb",
                    {
                        "overall_review": "Rigorous imaginary-cosmos treatise.",
                        "blurb": "Discover the mathematics of the Citadel.",
                    },
                    "rev_blurb",
                ),
                _text_stream("Marketing blurb submitted."),
            ]
            provider = FakeProvider(streams)
            with (
                patch("src.orchestrator.verify_provider_connection"),
                patch(
                    "src.llm.api.build_model_provider",
                    return_value=(provider, "qwen4:Q8"),
                ),
            ):
                result = run_generation_process(config_override=cfg, memory_store=store)

            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(provider.calls), len(streams))
            # Verify Sections 1 & 3 stayed verbatim while Section 2 updated.
            plan_reloaded = store.load_chapter_plan(1)
            assert plan_reloaded is not None
            secs = store.load_chapter_sections_prose(plan_reloaded)
            self.assertEqual(secs[1], sec1)
            self.assertIn("conserved flux", secs[2])
            self.assertEqual(secs[3], sec3)

            md_text = pathlib.Path(result["markdown_path"]).read_text(encoding="utf-8")
            self.assertIn("Archivist Vane", md_text)
            self.assertIn("Conserved Citadel substrate".lower(), md_text.lower())
            self.assertIn("creative and educational exploration only", md_text)
            # About the Author excluded from main DOCX/MD when include_about_the_author=False,
            # while included in Marketing DOCX!
            mkt_text = _read_docx_all_text(pathlib.Path(result["marketing_docx_path"]))
            self.assertIn("imaginary formal systems", mkt_text)
        finally:
            backend.close()

    def test_mixed_structure_and_granular_crash_resumption(self):
        # Test 1: mixed structure (continuous + sectioned + continuous) + crash resume at 3 boundaries
        topic = "Hybrid Crash Recovery"
        cfg = _make_config(
            self.root,
            main_topic=topic,
            book_title="Hybrid Structures",
            target_chapters=3,
            max_revision_rounds=1,
            front_matter={
                "table_of_contents": False,
                "dedication": False,
                "foreword": False,
                "preface": False,
                "acknowledgements": False,
            },
            back_matter={
                "appendix": False,
                "glossary": False,
                "bibliography": False,
                "about_the_author": False,
            },
        )
        vault_dir = self.root / "vault"
        backend, store = _open_store(vault_dir, topic, cfg)
        try:
            # Seed Phase 1 + completed Ch. 1 (continuous) + mid-Ch. 2 (sectioned, sec 1 of 2 on disk)
            store.save_book_blueprint(
                BookBlueprint(
                    book_title="Hybrid Structures",
                    writing_tone="Clear",
                    book_form="monograph",
                    blueprint="Mixed continuous and sectioned book.",
                    initial_direction="Ch 1.",
                )
            )
            store.save_chapter_plan(
                ChapterPlan(chapter_num=1, title="Prologue", objective="Open.")
            )
            store.save_chapter_prose(1, "Prologue", "Chapter one continuous prose.")
            store.save_chapter_summary(1, "Prologue", "Opened the book.")
            store.update_chapter_plan_stage(1, "complete")

            ch2_plan = ChapterPlan(
                chapter_num=2,
                title="Formalisms",
                objective="Two formal sections.",
                structure_mode="sectioned",
                sections=(
                    SectionPlan(title="Alpha", brief="First part."),
                    SectionPlan(title="Beta", brief="Second part."),
                ),
            )
            store.save_chapter_plan(ch2_plan)
            store.save_section_prose(
                2, 1, "Alpha", "Checkpointed Alpha prose.", chapter_title="Formalisms"
            )

            # Resuming now must skip Ch. 1 and skip Sec 1 ("Alpha") — writing ONLY Sec 2 ("Beta"),
            # then critiquing Ch. 2, summarising, updating continuity, then planning Ch. 3 continuous!
            streams = [
                # ONLY Ch. 2 Sec 2 ("Beta") written!
                _text_stream("Freshly written Beta prose."),
                _tool_call_stream(
                    "submit_critique",
                    {
                        "verdict": "approve",
                        "overall_assessment": "Solid.",
                        "issues": [],
                    },
                    "c2",
                ),
                _text_stream("Approved Ch 2."),
                _text_stream("Ch 2 summary."),
                _text_stream("Ch 2 continuity."),
                # Ch 3 Editorial (continuous) -> Write -> Critic -> Summary -> Continuity -> Finish
                _tool_call_stream(
                    "plan_next_chapter",
                    {
                        "title": "Synthesis",
                        "objective": "Bring together threads.",
                        "structure_mode": "continuous",
                    },
                    "ed3",
                ),
                _text_stream("Planned Ch 3."),
                _text_stream("Chapter three continuous finale."),
                _tool_call_stream(
                    "submit_critique",
                    {"verdict": "approve", "overall_assessment": "Fine.", "issues": []},
                    "c3",
                ),
                _text_stream("Approved Ch 3."),
                _text_stream("Ch 3 summary."),
                _text_stream("Ch 3 continuity."),
                _tool_call_stream(
                    "finish_book", {"closing_rationale": "All 3 done."}, "fin"
                ),
                _text_stream("Done."),
                # Phase 3
                _text_stream("Overall mixed book summary."),
                _tool_call_stream("set_book_structure", {"use_parts": False}, "st"),
                _tool_call_stream(
                    "set_publishing_plan",
                    {
                        "copyright_mode": "non_fiction",
                        "include_table_of_contents": False,
                        "include_about_the_author": False,
                    },
                    "pp",
                ),
                _text_stream("Pub set."),
                _text_stream("Author bio."),
                _tool_call_stream(
                    "submit_marketing_blurb",
                    {"overall_review": "Solid hybrid structure.", "blurb": "Blurb."},
                    "rev_blurb",
                ),
                _text_stream("Done."),
            ]
            provider = FakeProvider(streams)
            with (
                patch("src.orchestrator.verify_provider_connection"),
                patch(
                    "src.llm.api.build_model_provider",
                    return_value=(provider, "qwen4:Q8"),
                ),
            ):
                res = run_generation_process(config_override=cfg, memory_store=store)

            self.assertEqual(res["status"], "complete")
            self.assertEqual(len(provider.calls), len(streams))
            md_text = pathlib.Path(res["markdown_path"]).read_text(encoding="utf-8")
            self.assertIn("Checkpointed Alpha prose.", md_text)
            self.assertIn("Freshly written Beta prose.", md_text)
            self.assertIn("Chapter three continuous finale.", md_text)
        finally:
            backend.close()

        # Test 2: resume from stage="drafted" skips Writer and starts at Critic
        topic2 = "Drafted Stage Recovery"
        sub_dir = self.root / "drafted_case"
        sub_dir.mkdir(parents=True, exist_ok=True)
        cfg2 = _make_config(
            sub_dir,
            main_topic=topic2,
            book_title="Drafted Resume",
            target_chapters=1,
            max_revision_rounds=1,
            front_matter={
                "table_of_contents": False,
                "dedication": False,
                "foreword": False,
                "preface": False,
                "acknowledgements": False,
            },
            back_matter={
                "appendix": False,
                "glossary": False,
                "bibliography": False,
                "about_the_author": False,
            },
        )
        backend2, store2 = _open_store(sub_dir / "vault", topic2, cfg2)
        try:
            store2.save_book_blueprint(
                BookBlueprint(
                    book_title="Drafted Resume",
                    writing_tone="Crisp",
                    book_form="essay",
                    blueprint="Short.",
                    initial_direction="Ch 1.",
                )
            )
            store2.save_chapter_plan(
                ChapterPlan(chapter_num=1, title="Drafted Ch", objective="Test.")
            )
            store2.save_chapter_prose(1, "Drafted Ch", "Already drafted text.")
            store2.update_chapter_plan_stage(1, "drafted")

            streams2 = [
                # Starts straight at Critic!
                _tool_call_stream(
                    "submit_critique",
                    {"verdict": "approve", "overall_assessment": "Good.", "issues": []},
                    "crit_d",
                ),
                _text_stream("Critiqued."),
                _text_stream("Drafted Ch summary."),
                _text_stream("Continuity ok."),
                _tool_call_stream(
                    "finish_book", {"closing_rationale": "Done."}, "fin_d"
                ),
                _text_stream("Done."),
                _text_stream("Overall."),
                _tool_call_stream("set_book_structure", {"use_parts": False}, "st_d"),
                _tool_call_stream(
                    "set_publishing_plan",
                    {
                        "include_table_of_contents": False,
                        "include_about_the_author": False,
                    },
                    "pp_d",
                ),
                _text_stream("Pub."),
                _text_stream("Bio."),
                _tool_call_stream(
                    "submit_marketing_blurb",
                    {"overall_review": "Solid hybrid structure.", "blurb": "Blurb."},
                    "rev_blurb",
                ),
                _text_stream("Done."),
            ]
            p2 = FakeProvider(streams2)
            with (
                patch("src.orchestrator.verify_provider_connection"),
                patch(
                    "src.llm.api.build_model_provider", return_value=(p2, "qwen4:Q8")
                ),
            ):
                r2 = run_generation_process(config_override=cfg2, memory_store=store2)
            self.assertEqual(r2["status"], "complete")
            self.assertEqual(len(p2.calls), len(streams2))
        finally:
            backend2.close()

    def test_shared_universe_sequel_and_prequel_temporal_firewall(self):
        vault_dir = self.root / "vault"
        b1_topic = "Crimson Protocol"
        b1_cfg = _make_config(
            self.root,
            main_topic=b1_topic,
            book_title="Crimson Protocol",
            target_chapters=1,
            max_revision_rounds=0,
        )
        b1_slug = compute_book_slug(b1_topic)
        b1_backend = FakeMemoryBackend(vault_dir, book_slug=b1_slug)
        b1_backend.start()
        try:
            b1_store = BookMemoryStore(
                b1_backend,
                book_slug=b1_slug,
                book_title="Crimson Protocol",
                config=b1_cfg,
            )
            b1_store.save_book_blueprint(
                BookBlueprint(
                    book_title="Crimson Protocol",
                    writing_tone="Noir",
                    book_form="novel",
                    blueprint="Fall of Sector 9.",
                    initial_direction="Ch 1.",
                    universe_relation="standalone",
                    timeline_position="2090 AD",
                )
            )
            b1_store.save_chapter_prose(1, "Fall", "Ref [[characters/Old Agent]] here.")
            b1_store.upsert_entity(
                name="Director Hale",
                summary="Perished in 2090 AD during Sector 9 collapse.",
                development_note="Died protecting the vault in 2090.",
                chapter_num=1,
                folder="characters",
                note_type="character",
                tags=["deceased"],
            )
            b1_store.upsert_entity(
                name="Omega Beacon",
                summary="Invented in 2090 AD.",
                development_note="Built only in 2090.",
                chapter_num=1,
                folder="concepts",
                note_type="concept",
            )
            b1_store.mark_book_complete("Crimson Protocol completed.")
        finally:
            b1_backend.close()

        # Run a Prequel set in 2075 AD declaring spoiler_books=[b1_slug].
        b2_topic = "Before Sector Nine"
        b2_cfg = _make_config(
            self.root,
            main_topic=b2_topic,
            book_title="Before Sector Nine",
            target_chapters=1,
            max_revision_rounds=1,
            front_matter={
                "table_of_contents": False,
                "dedication": False,
                "foreword": False,
                "preface": False,
                "acknowledgements": False,
            },
            back_matter={
                "appendix": False,
                "glossary": False,
                "bibliography": False,
                "about_the_author": False,
            },
        )
        b2_backend, b2_store = _open_store(vault_dir, b2_topic, b2_cfg)
        try:
            # Tag Director Hale as active in the prequel too so the note is shared
            # across eras (Writer can read 2075 lines while 2090 #book-<b1> lines stay stripped).
            b2_store.upsert_entity(
                name="Director Hale",
                summary="Perished in 2090 AD during Sector 9 collapse.",
                development_note="Young Engineer Hale commissioned Sector 9 in 2075.",
                chapter_num=0,
                folder="characters",
                note_type="character",
            )
            streams = [
                # Architect sets universe_relation="prequel", spoiler_books=[b1_slug]
                _tool_call_stream(
                    "bm_read", {"identifier": "characters/Director Hale.md"}, "a_r"
                ),
                _tool_call_stream(
                    "define_taxonomy",
                    {
                        "categories": [
                            {
                                "folder": "characters",
                                "note_type": "character",
                                "description": "People.",
                            },
                            {
                                "folder": "concepts",
                                "note_type": "concept",
                                "description": "Tech.",
                            },
                        ]
                    },
                    "a_tax",
                ),
                _tool_call_stream(
                    "save_book_blueprint",
                    {
                        "book_title": "Before Sector Nine",
                        "writing_tone": "Crisp techno-thriller",
                        "book_form": "technical companion",
                        "blueprint": "Founding of Sector 9 in 2075.",
                        "initial_direction": "Young Hale designs the first vault.",
                        "universe_relation": "prequel",
                        "timeline_position": "2075 AD",
                        "spoiler_books": [b1_slug],
                    },
                    "a_bp",
                ),
                _text_stream("Prequel blueprint committed."),
                # Editorial plans Ch 1
                _tool_call_stream(
                    "plan_next_chapter",
                    {
                        "title": "Foundation Specs",
                        "objective": "Design the 2075 bunker.",
                        "structure_mode": "continuous",
                    },
                    "ed1",
                ),
                _text_stream("Planned Ch 1."),
                # Writer tries reading future-only note AND shared Director Hale note!
                _tool_call_stream(
                    "bm_read", {"identifier": "concepts/Omega Beacon.md"}, "w_fut"
                ),
                _tool_call_stream(
                    "bm_read", {"identifier": "characters/Director Hale.md"}, "w_hale"
                ),
                _text_stream(
                    "Young Engineer Hale drafted the 2075 vault specs cleanly."
                ),
                # Critic approves
                _tool_call_stream(
                    "submit_critique",
                    {
                        "verdict": "approve",
                        "overall_assessment": "Canon clean.",
                        "issues": [],
                    },
                    "crit1",
                ),
                _text_stream("Approved."),
                _text_stream("Hale drafted the 2075 vault specs."),
                # Continuity updates Hale preserving 2090 fate
                _text_stream("Continuity updated."),
                _tool_call_stream(
                    "finish_book", {"closing_rationale": "Complete."}, "fin"
                ),
                _text_stream("Done."),
                _text_stream("Prequel summary."),
                _tool_call_stream("set_book_structure", {"use_parts": False}, "st"),
                _tool_call_stream(
                    "set_publishing_plan",
                    {
                        "include_table_of_contents": False,
                        "include_about_the_author": False,
                    },
                    "pp",
                ),
                _text_stream("Pub set."),
                _text_stream("Bio."),
                _tool_call_stream(
                    "submit_marketing_blurb",
                    {"overall_review": "Solid hybrid structure.", "blurb": "Blurb."},
                    "rev_blurb",
                ),
                _text_stream("Done."),
            ]
            p = FakeProvider(streams)
            with (
                patch("src.orchestrator.verify_provider_connection"),
                patch("src.llm.api.build_model_provider", return_value=(p, "qwen4:Q8")),
            ):
                res = run_generation_process(
                    config_override=b2_cfg, memory_store=b2_store
                )

            self.assertEqual(res["status"], "complete")
            # Inspect ONLY Writer & Critic calls (beyond Architect's initial calls).
            writer_critic_outputs: list[str] = []
            for call in p.calls:
                sys_txt = str(call[1] or "")
                if (
                    "Write Chapter"
                    not in "\n".join(
                        getattr(m, "content", "")
                        if isinstance(getattr(m, "content", None), str)
                        else ""
                        for m in call[2]
                    )
                    and "Critiquing" not in sys_txt
                ):
                    continue
                for msg in call[2]:
                    content = getattr(msg, "content", None)
                    if isinstance(content, list):
                        for part in content:
                            if hasattr(part, "text"):
                                writer_critic_outputs.append(part.text)
            joined = "\n".join(writer_critic_outputs)
            self.assertIn("Temporal Firewall", joined)
            self.assertIn("commissioned Sector 9 in 2075", joined)
            # Future-only Omega Beacon denied & future #book-<b1> tag stripped.
            self.assertNotIn(f"#book-{b1_slug}", joined)

            # Book 1's archive remains completely untouched.
            b1_prose = (
                vault_dir / "books" / b1_slug / "manuscript" / "chapter_01_Fall.md"
            ).read_text(encoding="utf-8")
            self.assertIn("Ref [[characters/Old Agent]] here.", b1_prose)
        finally:
            b2_backend.close()

    def test_guards_nudge_loop_auto_approve_cap_latex_sanity_stop_and_assemble(self):
        topic = "Guardrail Verification"
        cfg = _make_config(
            self.root,
            main_topic=topic,
            book_title="Guardrails",
            target_chapters=0,
            max_chapters=1,
            max_revision_rounds=2,
            max_turns=0,
            front_matter={
                "table_of_contents": False,
                "dedication": False,
                "foreword": False,
                "preface": False,
                "acknowledgements": False,
            },
            back_matter={
                "appendix": False,
                "glossary": False,
                "bibliography": False,
                "about_the_author": False,
            },
        )
        vault_dir = self.root / "vault"
        backend, store = _open_store(vault_dir, topic, cfg)
        try:
            long_valid_prose = (
                "Broken formula check here: "
                "Let $x = \\frac{1}{2}$ be cleanly defined across the manifold. " * 6
            )
            broken_latex_prose = "Broken math: $\\frac{1}{$" + (" filler words." * 20)

            streams = [
                # Phase 1 Architect
                _tool_call_stream(
                    "define_taxonomy",
                    {
                        "categories": [
                            {
                                "folder": "concepts",
                                "note_type": "concept",
                                "description": "Ideas.",
                            },
                            {
                                "folder": "examples",
                                "note_type": "example",
                                "description": "Cases.",
                            },
                        ]
                    },
                    "tax",
                ),
                _tool_call_stream(
                    "save_book_blueprint",
                    {
                        "book_title": "Guardrails",
                        "writing_tone": "Precise",
                        "book_form": "monograph",
                        "blueprint": "Test all guardrails.",
                        "initial_direction": "Ch 1.",
                    },
                    "bp",
                ),
                _text_stream("BP saved."),
                # Editorial NUDGE test: emits text without calling plan_next_chapter first!
                _text_stream("I should plan Chapter 1 now."),
                _tool_call_stream(
                    "plan_next_chapter",
                    {
                        "title": "LaTeX and Loop Guards",
                        "objective": "Exercise self-healing.",
                        "structure_mode": "continuous",
                    },
                    "ed1",
                ),
                _text_stream("Planned Ch 1."),
                # Writer hits DUPLICATE CALL LOOP GUARD (3x identical bm_search) under max_turns=0
                _tool_call_stream("bm_search", {"query": "loop"}, "l1"),
                _tool_call_stream("bm_search", {"query": "loop"}, "l2"),
                _tool_call_stream("bm_search", {"query": "loop"}, "l3"),
                # Writer finishes with broken LaTeX
                _text_stream(broken_latex_prose),
                # Critic R1 tries to approve EVEN WITH broken LaTeX -> tool forces verdict='revise'!
                _tool_call_stream(
                    "submit_critique",
                    {
                        "verdict": "approve",
                        "overall_assessment": "Text seems fine.",
                        "issues": [],
                    },
                    "cr1",
                ),
                _text_stream("Critic R1 done."),
                # Reviser R1 fixes broken LaTeX to valid $x = \frac{1}{2}$,
                # EXCEPT first verify Prose Sanity Guard by ALSO exercising R2 minor auto-approve!
                _text_stream(long_valid_prose),
                # Critic R2 submits minor-only 'revise' -> anti-nitpick AUTO-APPROVES!
                _tool_call_stream(
                    "submit_critique",
                    {
                        "verdict": "revise",
                        "overall_assessment": "Minor comma tweak.",
                        "issues": [
                            {
                                "severity": "minor",
                                "category": "prose",
                                "description": "Tiny style suggestion.",
                            }
                        ],
                    },
                    "cr2",
                ),
                _text_stream("Auto-approved R2."),
                # Summariser -> Continuity -> effective_max_chapters=1 stops WITHOUT Ch 2 Editorial!
                _text_stream("Summary of Ch 1."),
                _text_stream("Continuity done."),
                # Phase 3
                _text_stream("Overall summary."),
                _tool_call_stream("set_book_structure", {"use_parts": False}, "st"),
                _tool_call_stream(
                    "set_publishing_plan",
                    {
                        "include_table_of_contents": False,
                        "include_about_the_author": False,
                    },
                    "pp",
                ),
                _text_stream("Pub set."),
                _text_stream("Bio."),
                _tool_call_stream(
                    "submit_marketing_blurb",
                    {"overall_review": "Solid hybrid structure.", "blurb": "Blurb."},
                    "rev_blurb",
                ),
                _text_stream("Done."),
            ]
            p = FakeProvider(streams)
            with (
                patch("src.orchestrator.verify_provider_connection"),
                patch("src.llm.api.build_model_provider", return_value=(p, "qwen4:Q8")),
            ):
                res = run_generation_process(config_override=cfg, memory_store=store)

            self.assertEqual(res["status"], "complete")
            # Effective cap = 1 stopped after 1 chapter & all scripted turns executed cleanly.
            self.assertEqual(len(p.calls), len(streams))
            # Check anti-nitpick counter and LaTeX gating.
            self.assertEqual(res["telemetry"].critic_counters["revisions"], 1)
            self.assertEqual(res["telemetry"].critic_counters["auto_approvals"], 1)
            # Check LOOP_DETECTED surfaced to Writer tool response.
            loop_seen = any(
                "LOOP_DETECTED" in getattr(part, "text", "")
                for call in p.calls
                for m in call[2]
                for part in (getattr(m, "content", None) or [])
                if not isinstance(getattr(m, "content", None), str)
            )
            self.assertTrue(loop_seen)
            # Verify fixed formula survived to Markdown.
            md = pathlib.Path(res["markdown_path"]).read_text(encoding="utf-8")
            self.assertIn(r"\frac{1}{2}", md)
        finally:
            backend.close()

        # Cooperative stop_event & Prose Sanity Guard direct checks.
        stop_dir = self.root / "stop_case"
        stop_dir.mkdir(parents=True, exist_ok=True)
        stop_cfg = _make_config(stop_dir, main_topic="Paused Book")
        b_stop, s_stop = _open_store(stop_dir / "vault", "Paused Book", stop_cfg)
        try:
            ev = threading.Event()
            ev.set()
            with patch("src.orchestrator.verify_provider_connection"):
                paused = run_generation_process(
                    config_override=stop_cfg, memory_store=s_stop, stop_event=ev
                )
            self.assertEqual(paused["status"], "paused")

            # Zero-LLM assemble_from_vault smoke test on completed store
            b_stop2, s_stop2 = _open_store(vault_dir, topic, cfg)
            try:
                out_dir = self.root / "reassembled"
                out_dir.mkdir(parents=True, exist_ok=True)
                emitted = assemble_from_vault(
                    cfg, s_stop2, out_dir, self.root / "eq_imgs"
                )
                self.assertTrue(pathlib.Path(emitted["docx_path"]).is_file())
            finally:
                b_stop2.close()
        finally:
            b_stop.close()

        # Prose sanity guard preserves original draft when Reviser emits short meta-reply.
        from src.generators.writer import revise_chapter
        from src.models import ChapterCritique, CritiqueIssue

        g_dir = self.root / "guard_case"
        g_dir.mkdir(parents=True, exist_ok=True)
        g_cfg = _make_config(g_dir, main_topic="Sanity Guard")
        bg, sg = _open_store(g_dir / "vault", "Sanity Guard", g_cfg)
        try:
            plan = ChapterPlan(
                chapter_num=1, title="Guarded Chapter", objective="Hold prose."
            )
            sg.save_book_blueprint(
                BookBlueprint(
                    book_title="Sanity Guard",
                    writing_tone="Clear",
                    book_form="essay",
                    blueprint="BP",
                    initial_direction="Ch 1.",
                )
            )
            sg.save_chapter_plan(plan)
            orig = "Substantial original paragraph sentence for preservation. " * 10
            sg.save_chapter_prose(1, "Guarded Chapter", orig)
            crit = ChapterCritique(
                round_num=1,
                verdict="revise",
                overall_assessment="Fix tone.",
                issues=(CritiqueIssue("major", "tone", description="Tweak tone."),),
            )
            short_provider = FakeProvider(
                [
                    _text_stream("I have revised the chapter."),
                    _text_stream("Summary of changes: updated tone."),
                ]
            )
            with patch(
                "src.llm.api.build_model_provider",
                return_value=(short_provider, "qwen4:Q8"),
            ):
                updated = revise_chapter(g_cfg, sg, plan, {1: orig}, crit, [])
            self.assertEqual(updated[1], orig)
        finally:
            bg.close()

    def test_overall_reviewer_blurb_and_fallback(self):
        from src.generators.publishing import generate_book_blurb
        from src.models import RunTelemetry

        cfg = _make_config(
            self.root,
            main_topic="Quantum Cartography",
            book_title="Maps of the Unseen",
            target_chapters=1,
        )
        bg, sg = _open_store(self.root / "vault_rev", "Quantum Cartography", cfg)
        try:
            sg.save_book_blueprint(
                BookBlueprint(
                    book_title="Maps of the Unseen",
                    writing_tone="Evocative",
                    book_form="novel",
                    blueprint="A cartographer maps folded spacetime.",
                    initial_direction="Begin at the observatory.",
                )
            )
            sg.save_overall_summary_note(
                "An astronomer charts hidden corridors in spacetime."
            )
            telemetry = RunTelemetry()
            # 1) Agent inspects vault via bm_list, gets nudged once, then submits.
            provider = FakeProvider(
                [
                    _tool_call_stream("bm_list", {}, "bm1"),
                    _text_stream("I reviewed the notes."),
                    _tool_call_stream(
                        "submit_marketing_blurb",
                        {
                            "overall_review": "Rich world-building and clear stakes.",
                            "blurb": "Chart the impossible in Maps of the Unseen.",
                        },
                        "sub_blurb",
                    ),
                    _text_stream("Done."),
                ]
            )
            with patch(
                "src.llm.api.build_model_provider",
                return_value=(provider, "qwen4:Q8"),
            ):
                blurb = generate_book_blurb(
                    cfg,
                    sg,
                    "Maps of the Unseen",
                    "Ch 1: The Observatory.",
                    "Evocative",
                    telemetry=telemetry,
                )
            self.assertEqual(blurb, "Chart the impossible in Maps of the Unseen.")
            self.assertEqual(
                sg.load_matter_item("blurb", "blurb"),
                "Chart the impossible in Maps of the Unseen.",
            )
            self.assertIn("overall_reviewer", telemetry.stages)

            # 2) Subsequent call uses checkpointed blurb with zero LLM calls.
            cached_blurb = generate_book_blurb(
                cfg,
                sg,
                "Maps of the Unseen",
                "Ch 1: The Observatory.",
                "Evocative",
            )
            self.assertEqual(
                cached_blurb, "Chart the impossible in Maps of the Unseen."
            )
        finally:
            bg.close()

        # 3) Plain-text fallback when model never calls submit_marketing_blurb.
        bg2, sg2 = _open_store(self.root / "vault_rev_fb", "Fallback Topic", cfg)
        try:
            fb_provider = FakeProvider(
                [
                    _text_stream("Plain-text fallback blurb."),
                    _text_stream("Plain-text fallback blurb."),
                    _text_stream("Plain-text fallback blurb."),
                ]
            )
            with patch(
                "src.llm.api.build_model_provider",
                return_value=(fb_provider, "qwen4:Q8"),
            ):
                fb_blurb = generate_book_blurb(
                    cfg,
                    sg2,
                    "Fallback Book",
                    "Ch 1: Summary.",
                    "Clear",
                )
            self.assertEqual(fb_blurb, "Plain-text fallback blurb.")
        finally:
            bg2.close()

    def test_global_review_revise_resync_blurb_and_marketing_docx(self):
        from src.orchestrator import assemble_from_vault

        topic = "Temporal Acoustics"
        cfg = _make_config(
            self.root,
            main_topic=topic,
            book_title="Echoes of Resonance",
            target_chapters=1,
            max_revision_rounds=1,
            consolidation_interval=1,
            enable_global_review=True,
            max_global_review_chapters=5,
            front_matter={
                "table_of_contents": False,
                "dedication": False,
                "foreword": False,
                "preface": False,
                "acknowledgements": False,
            },
            back_matter={
                "appendix": False,
                "glossary": False,
                "bibliography": False,
                "about_the_author": False,
            },
        )
        vault_dir = self.root / "vault_gr_e2e"
        backend, store = _open_store(vault_dir, topic, cfg)
        try:
            ch1_draft = (
                "Dr. Vance tuned the acoustic chamber in silence. "
                "The brass resonator hummed at a steady frequency."
            ) * 3
            ch1_revised = (
                "Dr. Vance tuned the acoustic chamber in silence, "
                "recalling the harmonic anchor from the prelude. "
                "The brass resonator hummed at a steady frequency."
            ) * 3

            streams = [
                # Phase 1: Architect
                _tool_call_stream(
                    "define_taxonomy",
                    {
                        "categories": [
                            {
                                "folder": "concepts",
                                "note_type": "concept",
                                "description": "Acoustic principles.",
                            }
                        ]
                    },
                    "t1",
                ),
                _tool_call_stream(
                    "save_book_blueprint",
                    {
                        "book_title": "Echoes of Resonance",
                        "writing_tone": "Crisp and atmospheric",
                        "book_form": "novella",
                        "blueprint": "A physicist uncovers time-echoes.",
                        "initial_direction": "Open in the acoustic chamber.",
                    },
                    "bp1",
                ),
                _text_stream("Architect ready."),
                # Phase 2: Editorial -> Writer -> Critic -> Summary -> Memory -> Consolidation
                _tool_call_stream(
                    "plan_next_chapter",
                    {
                        "title": "The Brass Resonator",
                        "objective": "Introduce Vance and the resonator.",
                        "structure_mode": "continuous",
                    },
                    "ed1",
                ),
                _text_stream("Planned Ch 1."),
                _text_stream(ch1_draft),
                _tool_call_stream(
                    "submit_critique",
                    {"verdict": "approve", "overall_assessment": "Clean draft."},
                    "c1",
                ),
                _text_stream("Approved."),
                _text_stream("Vance tunes the brass resonator."),
                _tool_call_stream(
                    "bm_write",
                    {
                        "title": "Brass Resonator",
                        "folder": "concepts",
                        "content": "# Brass Resonator\n\nAcoustic device.",
                    },
                    "mem1",
                ),
                _text_stream("Memory updated."),
                _text_stream("Consolidation clean."),
                _tool_call_stream(
                    "finish_book",
                    {"closing_rationale": "Arc complete."},
                    "ed_fin",
                ),
                _text_stream("Finished."),
                # Phase 3A: Global Reviewer requests targeted edit on Chapter 1
                _tool_call_stream(
                    "submit_global_review",
                    {
                        "verdict": "revise",
                        "overall_assessment": (
                            "Cohesive novella; add a harmonic anchor callback "
                            "in Chapter 1."
                        ),
                        "strengths": [
                            "Atmospheric prose",
                            "Focused scientific premise",
                        ],
                        "change_requests": [
                            {
                                "chapter_num": 1,
                                "category": "coherence",
                                "description": "Mention the harmonic anchor.",
                                "suggestion": "Weave in the harmonic anchor.",
                            }
                        ],
                    },
                    "gr1",
                ),
                _text_stream("Global review submitted."),
                # Phase 3A Targeted Revision -> Refresh Summary -> Memory -> Consolidation
                _text_stream(ch1_revised),
                _text_stream("Vance tunes the resonator with harmonic anchor."),
                _text_stream("Memory resynced."),
                _text_stream("Post-review consolidation clean."),
                # Phase 3B/3C: Overall Summary -> Structure/Pub -> About Author -> Blurb
                _text_stream("A physicist discovers resonant echoes in time."),
                _tool_call_stream("set_book_structure", {"use_parts": False}, "st"),
                _tool_call_stream(
                    "set_publishing_plan",
                    {
                        "copyright_mode": "fiction",
                        "include_table_of_contents": False,
                        "include_about_the_author": False,
                    },
                    "pp",
                ),
                _text_stream("Pub set."),
                _text_stream("Eleanor Ash writes speculative fiction."),
                _tool_call_stream(
                    "submit_marketing_blurb",
                    {
                        "overall_review": "Polished and resonant novella.",
                        "blurb": "Hear the past answer back in Echoes of Resonance.",
                    },
                    "blurb1",
                ),
                _text_stream("Blurb submitted."),
            ]
            provider = FakeProvider(streams)
            with (
                patch("src.orchestrator.verify_provider_connection"),
                patch(
                    "src.llm.api.build_model_provider",
                    return_value=(provider, "qwen4:Q8"),
                ),
            ):
                result = run_generation_process(config_override=cfg, memory_store=store)

            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(provider.calls), len(streams))
            self.assertIn("global_reviewer", result["telemetry"].stages)
            self.assertIn("overall_reviewer", result["telemetry"].stages)

            # Verify Chapter 1 prose & summary were updated by global review
            md_text = pathlib.Path(result["markdown_path"]).read_text(encoding="utf-8")
            self.assertIn("harmonic anchor", md_text)
            gr_saved = store.load_global_review()
            assert gr_saved is not None
            self.assertEqual(gr_saved.status, "complete")
            self.assertEqual(gr_saved.applied_chapters, (1,))

            # Verify Marketing DOCX has BOTH Editorial Review and Book Blurb
            mkt_text = _read_docx_all_text(pathlib.Path(result["marketing_docx_path"]))
            self.assertIn("Editorial Review", mkt_text)
            self.assertIn("Atmospheric prose", mkt_text)
            self.assertIn("Chapters Revised: 1", mkt_text)
            self.assertIn("Hear the past answer back in Echoes of Resonance.", mkt_text)

            # Zero-LLM assemble_from_vault() preserves Editorial Review & Blurb
            reassembled = assemble_from_vault(
                cfg,
                store,
                self.root / "reassembled",
                self.root / "eq_reassembled",
            )
            mkt_re = _read_docx_all_text(
                pathlib.Path(reassembled["marketing_docx_path"])
            )
            self.assertIn("Editorial Review", mkt_re)
            self.assertIn("Hear the past answer back in Echoes of Resonance.", mkt_re)
        finally:
            backend.close()

    def test_global_review_pause_and_resume(self):
        from src.generators.global_reviewer import run_global_review_and_edits
        from src.models import GlobalReviewChangeRequest, GlobalReviewReport

        cfg = _make_config(
            self.root,
            main_topic="Resume Review",
            book_title="Resume Review Book",
            target_chapters=2,
            enable_global_review=True,
            max_global_review_chapters=5,
        )
        backend, store = _open_store(
            self.root / "vault_gr_resume", "Resume Review", cfg
        )
        try:
            p1 = ChapterPlan(chapter_num=1, title="One", objective="First.")
            p2 = ChapterPlan(chapter_num=2, title="Two", objective="Second.")
            store.save_chapter_plan(p1)
            store.save_chapter_prose(1, "One", "Chapter one original text. " * 5)
            store.save_chapter_summary(1, "One", "Summary one.")
            store.save_chapter_plan(p2)
            store.save_chapter_prose(2, "Two", "Chapter two original text. " * 5)
            store.save_chapter_summary(2, "Two", "Summary two.")

            # Simulate crash after Chapter 1 was already applied
            store.save_global_review(
                GlobalReviewReport(
                    verdict="revise",
                    overall_assessment="Tighten both chapters.",
                    change_requests=(
                        GlobalReviewChangeRequest(chapter_num=1, description="Fix 1."),
                        GlobalReviewChangeRequest(chapter_num=2, description="Fix 2."),
                    ),
                    applied_chapters=(1,),
                    status="in_progress",
                )
            )
            completed, _ = store.reconstruct_book_progress()
            # Only Chapter 2 revision + summary + memory update should run
            provider = FakeProvider(
                [
                    _text_stream("Chapter two revised text. " * 5),
                    _text_stream("Updated summary two."),
                    _text_stream("Memory updated."),
                ]
            )
            with patch(
                "src.llm.api.build_model_provider",
                return_value=(provider, "qwen4:Q8"),
            ):
                final_report = run_global_review_and_edits(
                    cfg,
                    store,
                    completed,
                    equation_image_dir=self.root / "eq_resume",
                )
            assert final_report is not None
            self.assertEqual(final_report.status, "complete")
            self.assertEqual(final_report.applied_chapters, (1, 2))
            self.assertEqual(len(provider.calls), 3)
        finally:
            backend.close()


if __name__ == "__main__":
    unittest.main()
