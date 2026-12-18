"""Offline unit tests for bespoke flat-schema Tau action tools."""

from __future__ import annotations

import asyncio
import json
import pathlib
import tempfile
import unittest

from src.llm.book_tools import (
    create_architect_tools,
    create_critic_tools,
    create_editorial_tools,
    create_global_review_tools,
    create_overall_reviewer_tools,
    create_publishing_tools,
)
from src.memory.backend import FakeMemoryBackend
from src.memory.book_memory import BookMemoryStore
from src.models import BookBlueprint, CompletedChapter, SectionContent


def _has_forbidden_schema_keys(node: object) -> bool:
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("anyOf", "oneOf", "$defs", "$ref"):
                return True
            if _has_forbidden_schema_keys(v):
                return True
    elif isinstance(node, list):
        return any(_has_forbidden_schema_keys(item) for item in node)
    return False


class TestBookTools(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.vault_dir = pathlib.Path(self._tmp.name) / "vault"
        self.backend = FakeMemoryBackend(self.vault_dir, book_slug="test_book_12345678")
        self.backend.start()
        self.config = {
            "generation_params": {
                "main_topic": "Test Topic",
                "book_title": "Config Title Override",
                "book_subtitle": "Config Subtitle Override",
                "writing_tone": "",
                "setting": "",
                "target_chapters": 5,
                "target_words_per_chapter": 1500,
                "front_matter": {
                    "table_of_contents": True,
                    "dedication": "auto",
                    "foreword": False,
                    "preface": "auto",
                    "acknowledgements": "auto",
                },
                "back_matter": {
                    "appendix": "auto",
                    "glossary": True,
                    "bibliography": "auto",
                    "about_the_author": False,
                },
            }
        }
        self.store = BookMemoryStore(
            self.backend,
            book_slug="test_book_12345678",
            book_title="Initial Title",
            config=self.config,
        )

    def tearDown(self):
        self.backend.close()
        self._tmp.cleanup()

    def _run(self, tool, args: dict) -> str:
        return asyncio.run(tool.function(**args))

    def test_all_tool_schemas_are_flat_primitives(self):
        arch_tools, _ = create_architect_tools(self.store, self.config)
        ed_tools, _ = create_editorial_tools(
            self.store, self.config, completed_chapters=[], next_chapter_num=1
        )
        crit_tools, _ = create_critic_tools(self.store, chapter_num=1, round_num=1)
        pub_tools, _ = create_publishing_tools(
            self.store,
            self.config,
            chapter_nums=[1, 2],
            matter_overrides=self.config["generation_params"],
        )
        for tool in [*arch_tools, *ed_tools, *crit_tools, *pub_tools]:
            self.assertFalse(
                _has_forbidden_schema_keys(dict(tool.function_schema.json_schema)),
                f"Forbidden JSON schema keyword in {tool.name}: "
                f"{json.dumps(dict(tool.function_schema.json_schema))}",
            )

    def test_architect_tools_taxonomy_and_blueprint_overrides(self):
        tools, state = create_architect_tools(self.store, self.config)
        by_name = {t.name: t for t in tools}

        out_tax = self._run(
            by_name["define_taxonomy"],
            {
                "categories": [
                    {
                        "folder": "concepts",
                        "note_type": "concept",
                        "description": "Core mathematical concepts.",
                        "example_tags": ["axiom", "definition"],
                    },
                    {
                        "folder": "theorems",
                        "note_type": "theorem",
                        "description": "Proven results.",
                    },
                ]
            },
        )
        self.assertIn("concepts/", out_tax)
        self.assertTrue(state["taxonomy_defined"])

        out_bp = self._run(
            by_name["save_book_blueprint"],
            {
                "book_title": "Agent Suggested Title",
                "writing_tone": "Rigorous and lucid",
                "book_form": "textbook",
                "blueprint": "Build foundations from axioms to applications.",
                "initial_direction": "Start with basic definitions.",
                "pacing_milestones": ["Foundations", "Core Theorems"],
                "estimated_chapter_range": "5-8 chapters",
                "director_secrets": "Chapter 4 reveals a counterexample.",
                "universe_relation": "standalone",
            },
        )
        self.assertIn("Config Title Override", out_bp)
        bp = self.store.load_book_blueprint()
        self.assertIsNotNone(bp)
        self.assertEqual(bp.book_title, "Config Title Override")
        self.assertEqual(bp.book_form, "textbook")
        self.assertEqual(bp.director_secrets, "Chapter 4 reveals a counterexample.")
        self.assertTrue(self.store.has_initialised_book())

    def test_editorial_tools_validation_and_early_finish_guardrail(self):
        self.store.save_book_blueprint(
            BookBlueprint(
                book_title="Test",
                writing_tone="Clear",
                book_form="textbook",
                blueprint="BP",
                initial_direction="Dir",
            )
        )
        tools_0, state_0 = create_editorial_tools(
            self.store, self.config, completed_chapters=[], next_chapter_num=1
        )
        by_name_0 = {t.name: t for t in tools_0}

        # Cannot finish at 0 chapters.
        err_0 = self._run(
            by_name_0["finish_book"],
            {"closing_rationale": "Done", "confirm_early_finish": True},
        )
        self.assertIn("Cannot finish_book with 0", err_0)
        self.assertIsNone(state_0["decision"])

        # Sectioned without sections fails cleanly.
        err_sec = self._run(
            by_name_0["plan_next_chapter"],
            {
                "title": "Chapter 1: Foundations",
                "objective": "Introduce sets.",
                "structure_mode": "sectioned",
                "sections": [],
            },
        )
        self.assertIn("requires a non-empty 'sections'", err_sec)

        # Valid sectioned plan strips 'Chapter 1:' prefix & accepts strings.
        ok_plan = self._run(
            by_name_0["plan_next_chapter"],
            {
                "title": "Chapter 1: Foundations",
                "objective": "Introduce sets.",
                "structure_mode": "sectioned",
                "sections": ["Axioms: Basic rules", "Examples: Simple sets"],
                "scope_boundaries": "Do not mention Galois theory yet.",
                "editorial_notes_update": "Started Chapter 1.",
            },
        )
        self.assertIn("'Foundations'", ok_plan)
        plan = state_0["chapter_plan"]
        self.assertEqual(plan.title, "Foundations")
        self.assertEqual(len(plan.sections), 2)
        self.assertEqual(plan.sections[0].title, "Axioms")
        self.assertIn("Started Chapter 1.", self.store.load_editorial_notes())

        # Early finish nudge below 60% (1 of 5 = 20% < 60%).
        ch1 = CompletedChapter(
            chapter_num=1,
            title="Foundations",
            sections=(SectionContent(title="", content="Text"),),
            summary="Done.",
        )
        tools_1, state_1 = create_editorial_tools(
            self.store,
            self.config,
            completed_chapters=[ch1],
            next_chapter_num=2,
        )
        by_name_1 = {t.name: t for t in tools_1}
        warn = self._run(by_name_1["finish_book"], {"closing_rationale": "Short book"})
        self.assertIn("EARLY_FINISH_WARNING", warn)
        self.assertIsNone(state_1["decision"])

        confirm = self._run(
            by_name_1["finish_book"],
            {
                "closing_rationale": "Intentionally concise",
                "confirm_early_finish": True,
            },
        )
        self.assertIn("Marked manuscript complete", confirm)
        self.assertEqual(state_1["decision"], "finish")
        self.assertTrue(self.store.is_manuscript_complete())

    def test_critic_anti_nitpick_and_latex_error_gating(self):
        tools, state = create_critic_tools(self.store, chapter_num=1, round_num=1)
        by_name = {t.name: t for t in tools}
        out = self._run(
            by_name["submit_critique"],
            {
                "verdict": "revise",
                "overall_assessment": "Good overall, minor phrasing tweaks.",
                "affected_sections": ["Intro"],
                "issues": [
                    {
                        "severity": "minor",
                        "category": "prose",
                        "description": "Could tighten sentence 2.",
                    }
                ],
            },
        )
        self.assertIn("minor-only issues auto-approved", out)
        crit = state["critique"]
        self.assertEqual(crit.verdict, "approve")
        self.assertTrue(crit.auto_approved_minor_only)

        # Injected LaTeX errors prevent auto-approval.
        tools_tex, state_tex = create_critic_tools(
            self.store,
            chapter_num=2,
            round_num=1,
            latex_errors=["LaTeX render error for '\\frac{1}{'"],
        )
        out_tex = self._run(
            tools_tex[0],
            {
                "verdict": "approve",
                "overall_assessment": "Looks fine.",
                "issues": [],
            },
        )
        self.assertIn("verdict='revise'", out_tex)
        self.assertEqual(state_tex["critique"].verdict, "revise")

    def test_critic_minor_issue_threshold(self):
        # Within threshold (2 <= 2): minor-only revise is auto-approved.
        tools_ok, state_ok = create_critic_tools(
            self.store,
            chapter_num=3,
            round_num=1,
            max_minor_issues=2,
        )
        out_ok = self._run(
            tools_ok[0],
            {
                "verdict": "revise",
                "overall_assessment": "Two small phrasing notes.",
                "issues": [
                    {
                        "severity": "minor",
                        "category": "prose",
                        "description": "Minor point 1.",
                    },
                    {
                        "severity": "minor",
                        "category": "prose",
                        "description": "Minor point 2.",
                    },
                ],
            },
        )
        self.assertIn("minor-only issues auto-approved", out_ok)
        self.assertEqual(state_ok["critique"].verdict, "approve")
        self.assertTrue(state_ok["critique"].auto_approved_minor_only)

        # Exceeds threshold (3 > 2): approve is escalated to revise.
        tools_over, state_over = create_critic_tools(
            self.store,
            chapter_num=4,
            round_num=1,
            max_minor_issues=2,
        )
        out_over = self._run(
            tools_over[0],
            {
                "verdict": "approve",
                "overall_assessment": "Several minor issues.",
                "issues": [
                    {
                        "severity": "minor",
                        "category": "prose",
                        "section": "Opening",
                        "description": "Minor point 1.",
                    },
                    {
                        "severity": "minor",
                        "category": "clarity",
                        "section": "Middle",
                        "description": "Minor point 2.",
                    },
                    {
                        "severity": "minor",
                        "category": "prose",
                        "section": "Opening",
                        "description": "Minor point 3.",
                    },
                ],
            },
        )
        self.assertIn("verdict='revise'", out_over)
        self.assertIn("revision required", out_over)
        crit_over = state_over["critique"]
        self.assertEqual(crit_over.verdict, "revise")
        self.assertFalse(crit_over.auto_approved_minor_only)
        self.assertEqual(crit_over.affected_sections, ("Opening", "Middle"))

        # Zero threshold: even one minor issue requires revision.
        tools_zero, state_zero = create_critic_tools(
            self.store,
            chapter_num=5,
            round_num=1,
            max_minor_issues=0,
        )
        self._run(
            tools_zero[0],
            {
                "verdict": "approve",
                "overall_assessment": "One minor issue.",
                "issues": [
                    {
                        "severity": "minor",
                        "category": "prose",
                        "description": "Minor point 1.",
                    },
                ],
            },
        )
        self.assertEqual(state_zero["critique"].verdict, "revise")
        self.assertFalse(state_zero["critique"].auto_approved_minor_only)

    def test_publishing_tools_contiguous_parts_and_tristate_overrides(self):
        tools, state = create_publishing_tools(
            self.store,
            self.config,
            chapter_nums=[1, 2, 3, 4],
            matter_overrides=self.config["generation_params"],
        )
        by_name = {t.name: t for t in tools}

        # Gap in parts rejected.
        gap_err = self._run(
            by_name["set_book_structure"],
            {
                "use_parts": True,
                "parts": [
                    {"title": "Part I", "start_chapter": 1, "end_chapter": 2},
                    {"title": "Part II", "start_chapter": 4, "end_chapter": 4},
                ],
            },
        )
        self.assertIn("Error:", gap_err)
        self.assertIsNone(state["structure"])

        # Contiguous parts + title override accepted.
        ok_struct = self._run(
            by_name["set_book_structure"],
            {
                "use_parts": True,
                "parts": [
                    {
                        "title": "Foundations",
                        "subtitle": "Early Ideas",
                        "epigraph": "Start simple.",
                        "start_chapter": 1,
                        "end_chapter": 2,
                    },
                    {
                        "title": "Synthesis",
                        "start_chapter": 3,
                        "end_chapter": 4,
                    },
                ],
                "chapter_title_overrides": [
                    {"chapter_num": 1, "title": "Chapter 1: Polished Intro"}
                ],
            },
        )
        self.assertIn("parts=2", ok_struct)
        struct = state["structure"]
        self.assertEqual(struct.get_chapter_title(1, "Old"), "Polished Intro")

        # Config overrides (foreword=False, glossary=True, about=False, subtitle)
        # take precedence over agent booleans, while 'auto' honours agent.
        self._run(
            by_name["set_publishing_plan"],
            {
                "book_subtitle": "Agent Subtitle",
                "copyright_mode": "hybrid",
                "include_table_of_contents": False,
                "include_dedication": False,
                "include_foreword": True,
                "include_preface": True,
                "include_acknowledgements": False,
                "include_appendix": True,
                "include_glossary": False,
                "include_bibliography": True,
                "include_about_the_author": True,
                "appendix_subsections": ["Notation", "Proofs"],
            },
        )
        pub = state["publishing_plan"]
        self.assertEqual(pub.book_subtitle, "Config Subtitle Override")
        self.assertIs(pub.include_table_of_contents, True)
        self.assertIs(pub.include_foreword, False)
        self.assertIs(pub.include_glossary, True)
        self.assertIs(pub.include_about_the_author, False)
        self.assertIs(pub.include_dedication, False)
        self.assertIs(pub.include_bibliography, True)
        self.assertEqual(pub.appendix_subsections, ("Notation", "Proofs"))

    def test_overall_reviewer_tools_schema_and_validation(self):
        tools, state = create_overall_reviewer_tools()
        self.assertEqual(len(tools), 1)
        tool = tools[0]
        self.assertEqual(tool.name, "submit_marketing_blurb")
        self.assertFalse(_has_forbidden_schema_keys(tool.function_schema.json_schema))

        err = self._run(tool, {"overall_review": "Strong arc.", "blurb": "  "})
        self.assertIn("Error:", err)
        self.assertIsNone(state["blurb"])

        ok = self._run(
            tool,
            {
                "overall_review": "Compelling mystery with tight pacing.",
                "blurb": "A gripping tale of hidden truth.",
            },
        )
        self.assertIn("recorded", ok)
        self.assertEqual(
            state["overall_review"], "Compelling mystery with tight pacing."
        )
        self.assertEqual(state["blurb"], "A gripping tale of hidden truth.")

    def test_global_review_tools_schema_and_validation(self):
        tools, state = create_global_review_tools(
            chapter_nums=[1, 2, 3],
            max_chapters_to_edit=1,
        )
        self.assertEqual(len(tools), 1)
        tool = tools[0]
        self.assertEqual(tool.name, "submit_global_review")
        self.assertFalse(_has_forbidden_schema_keys(tool.function_schema.json_schema))

        # Unknown chapter rejected
        err = self._run(
            tool,
            {
                "verdict": "revise",
                "overall_assessment": "Check ch 99.",
                "change_requests": [{"chapter_num": 99, "description": "Fix"}],
            },
        )
        self.assertIn("unknown chapter_num=99", err)
        self.assertIsNone(state["report"])

        # Cap=1 trims requests for a 2nd distinct chapter
        ok = self._run(
            tool,
            {
                "verdict": "revise",
                "overall_assessment": "Good overall, tighten Ch 1.",
                "strengths": ["Clear structure"],
                "change_requests": [
                    {
                        "chapter_num": 1,
                        "affected_sections": ["Intro"],
                        "category": "coherence",
                        "description": "Clarify thesis.",
                    },
                    {
                        "chapter_num": 2,
                        "description": "Trim repetition.",
                    },
                ],
            },
        )
        self.assertIn("chapters=[1]", ok)
        report = state["report"]
        self.assertEqual(report.verdict, "revise")
        self.assertEqual(len(report.change_requests), 1)
        self.assertEqual(report.change_requests[0].chapter_num, 1)

        # Read-only mode (cap=0) forces approve and drops change_requests
        ro_tools, ro_state = create_global_review_tools(
            chapter_nums=[1, 2],
            max_chapters_to_edit=0,
        )
        self._run(
            ro_tools[0],
            {
                "verdict": "revise",
                "overall_assessment": "Review only.",
                "change_requests": [{"chapter_num": 1, "description": "Edit"}],
            },
        )
        self.assertEqual(ro_state["report"].verdict, "approve")
        self.assertEqual(ro_state["report"].change_requests, ())
        self.assertEqual(ro_state["report"].status, "complete")


if __name__ == "__main__":
    unittest.main()
