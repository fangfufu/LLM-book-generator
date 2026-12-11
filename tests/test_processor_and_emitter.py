"""Offline unit tests for Markdown/HTML processing and refactored DOCX emitter."""

from __future__ import annotations

import pathlib
import tempfile
import unittest
import zipfile

from docx import Document

from src.emitter import (
    assemble_docx,
    assemble_markdown,
    assemble_marketing_docx,
    html_to_docx,
    markdown_to_docx,
)
from src.llm.telemetry import RunTelemetry
from src.models import BookStructure, PartPlan
from src.processor import (
    clean_html_tree,
    clean_markdown_text,
    convert_markdown_to_raw_html,
    process_markdown_to_html,
)


class TestProcessor(unittest.TestCase):
    def test_clean_markdown_text(self):
        raw = "Heading\n\n\n\n\nParagraph text.\n\n\n\n"
        cleaned = clean_markdown_text(raw)
        self.assertEqual(cleaned, "Heading\n\nParagraph text.")

    def test_convert_markdown_to_raw_html(self):
        markdown_text = "# Chapter 1\n\nThis is a **bold** and *italic* paragraph."
        _, html_content = convert_markdown_to_raw_html(markdown_text)
        self.assertIn("<h1>Chapter 1</h1>", html_content)
        self.assertIn("<strong>bold</strong>", html_content)
        self.assertIn("<em>italic</em>", html_content)

    def test_clean_html_tree_removes_empty_and_br_only_paragraphs(self):
        html_input = (
            "<p>Valid text</p>"
            "<p></p>"
            "<p><br></p>"
            "<p><br><br/></p>"
            "<p>Another paragraph</p>"
        )
        cleaned_tree = clean_html_tree(html_input)
        p_tags = cleaned_tree.xpath(".//p")
        self.assertEqual(len(p_tags), 2)
        self.assertEqual(p_tags[0].text_content(), "Valid text")
        self.assertEqual(p_tags[1].text_content(), "Another paragraph")

    def test_save_intermediate_html_when_enabled(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = {
                "cache_dir": tmp_dir,
                "debug_options": {"save_intermediate_html": True},
            }
            process_markdown_to_html(
                "## Test section\n\nHello world.",
                config=config,
                context_label="test_ctx",
            )
            debug_dir = pathlib.Path(tmp_dir) / "debug_html"
            self.assertTrue(debug_dir.exists())
            html_files = list(debug_dir.glob("*.html"))
            self.assertEqual(len(html_files), 1)
            self.assertIn("Hello world.", html_files[0].read_text(encoding="utf-8"))


class TestEmitter(unittest.TestCase):
    def test_markdown_to_docx_with_heading_offset(self):
        doc = Document()
        config = {
            "style_params": {"font_name": "Calibri", "font_size": 11.0},
            "debug_options": {},
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            markdown_to_docx(
                markdown_text="## Sub Heading\n\nParagraph with **bold** text.",
                container_obj=doc,
                doc=doc,
                config=config,
                usable_width_inches=5.0,
                equation_image_dir=pathlib.Path(tmp_dir),
                heading_offset=2,
            )
            headings = [
                (p.text, p.style.name)
                for p in doc.paragraphs
                if p.text == "Sub Heading"
            ]
            self.assertEqual(headings, [("Sub Heading", "Heading 4")])

    def test_html_to_docx_direct(self):
        doc = Document()
        config = {"style_params": {}}
        with tempfile.TemporaryDirectory() as tmp_dir:
            html_input = "<p>Direct HTML to docx test</p>"
            html_to_docx(
                html_tree_or_content=html_input,
                container_obj=doc,
                doc=doc,
                config=config,
                usable_width_inches=5.0,
                equation_image_dir=pathlib.Path(tmp_dir),
            )
            para_texts = [p.text for p in doc.paragraphs]
            self.assertIn("Direct HTML to docx test", para_texts)

    def test_assemble_docx_with_parts_toc_and_markdown_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            eq_dir = tmp_path / "eq"
            out_dir = tmp_path / "out"
            config = {
                "api_settings": {"provider": "openai", "model": "gpt-5.4"},
                "generation_params": {
                    "book_title": "Unified Optics",
                    "book_subtitle": "A Modern Treatise",
                    "author_name": "Ada Lovelace",
                    "author_gender": "female",
                    "main_topic": "Wave optics",
                    "setting": "Academic",
                    "writing_tone": "Lucid",
                },
                "style_params": {"font_name": "Calibri", "font_size": 11.0},
            }
            front = {
                "title_page": {
                    "title": "Unified Optics",
                    "subtitle": "A Modern Treatise",
                    "author": "Ada Lovelace",
                },
                "copyright_page": "Copyright © 2026 Ada Lovelace",
                "table_of_contents": True,
                "preface": "Preface text.",
            }
            body = {
                "Original Ch1": [
                    {
                        "title": "Wave Equation",
                        "content": "## Derivation\n\nBody text.",
                    }
                ],
                "Diffraction": [
                    {"title": "", "content": "## Slits\n\nContinuous prose."}
                ],
            }
            back = {
                "glossary": "**Wave**: Periodic oscillation.",
                "bibliography": "- Born & Wolf, *Principles of Optics*.",
                "about_the_author": "Ada writes on physics.",
            }
            structure = BookStructure(
                use_parts=True,
                parts=(
                    PartPlan(
                        title="Foundations",
                        subtitle="First Principles",
                        epigraph="Let there be light.",
                        start_chapter=1,
                        end_chapter=2,
                    ),
                ),
                chapter_title_overrides=((1, "Harmonised Foundations"),),
            )

            docx_path = assemble_docx(
                config,
                front,
                body,
                back,
                "Unified Optics",
                eq_dir,
                out_dir,
                book_structure=structure,
            )
            self.assertIsNotNone(docx_path)
            self.assertTrue(docx_path.exists())

            doc = Document(str(docx_path))
            styled = [(p.text, p.style.name) for p in doc.paragraphs if p.text]
            self.assertIn(("Part I", "Part Label"), styled)
            self.assertIn(("Foundations", "Heading 1"), styled)
            self.assertIn(("Harmonised Foundations", "Heading 2"), styled)
            self.assertIn(("Wave Equation", "Heading 3"), styled)
            # Inside sectioned chapter under Parts, ## Derivation -> Heading 4.
            self.assertIn(("Derivation", "Heading 4"), styled)
            # Word TOC field and auto-update flag in settings.xml.
            with zipfile.ZipFile(docx_path, "r") as zf:
                doc_xml = zf.read("word/document.xml").decode("utf-8")
                settings_xml = zf.read("word/settings.xml").decode("utf-8")
                self.assertIn("TOC \\o", doc_xml)
                self.assertIn("updateFields", settings_xml)

            md_path = assemble_markdown(
                config,
                front,
                body,
                back,
                "Unified Optics",
                out_dir,
                book_structure=structure,
            )
            self.assertIsNotNone(md_path)
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("# Part I: Foundations", md_text)
            self.assertIn("## Harmonised Foundations", md_text)
            self.assertIn("### Wave Equation", md_text)
            self.assertIn("# Bibliography", md_text)

            telemetry = RunTelemetry()
            telemetry.record_usage("writer", input_tokens=50, output_tokens=100)
            mkt_path = assemble_marketing_docx(
                config,
                back,
                "Compelling blurb.",
                "Chapter 1: Summary.",
                "Unified_Optics",
                eq_dir,
                out_dir,
                blueprint_text="Master plan.",
                book_form="textbook",
                vault_overview="### Concepts\n* **Wave**: Oscillation.",
                chapter_breakdown=[
                    {
                        "chapter_num": 1,
                        "title": "Original Ch1",
                        "sections": ["Wave Equation"],
                        "summary": "Introduces waves.",
                    }
                ],
                book_structure=structure,
                telemetry=telemetry,
            )
            self.assertIsNotNone(mkt_path)
            mkt_doc = Document(str(mkt_path))
            mkt_texts = "\n".join(p.text for p in mkt_doc.paragraphs)
            self.assertIn("gpt-5.4", mkt_texts)
            self.assertIn("Book Blueprint", mkt_texts)
            self.assertIn("Knowledge Graph Overview", mkt_texts)
            self.assertIn("Harmonised Foundations", mkt_texts)
            self.assertIn("textbook", mkt_texts)


if __name__ == "__main__":
    unittest.main()
