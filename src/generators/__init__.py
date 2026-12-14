"""Unified agentic content generation package."""

from src.generators.architect import run_book_architect
from src.generators.common import (
    GenerationPausedError,
    check_stop_requested,
    determine_gender_from_name,
    generate_random_gender,
    generate_random_name,
    generate_random_topic,
    get_language_directive,
    save_summary_to_markdown,
    strip_leading_heading,
)
from src.generators.critic import critique_chapter, run_pre_critique_latex_check
from src.generators.editorial import decide_next_step
from src.generators.global_reviewer import run_global_review_and_edits
from src.generators.publishing import (
    generate_back_matter,
    generate_book_blurb,
    generate_front_matter,
    generate_overall_summary,
    plan_structure_and_publishing,
)
from src.generators.writer import revise_chapter, summarise_chapter, write_chapter

__all__ = [
    "GenerationPausedError",
    "check_stop_requested",
    "critique_chapter",
    "decide_next_step",
    "determine_gender_from_name",
    "generate_back_matter",
    "generate_book_blurb",
    "generate_front_matter",
    "generate_overall_summary",
    "generate_random_gender",
    "generate_random_name",
    "generate_random_topic",
    "get_language_directive",
    "plan_structure_and_publishing",
    "revise_chapter",
    "run_book_architect",
    "run_global_review_and_edits",
    "run_pre_critique_latex_check",
    "save_summary_to_markdown",
    "strip_leading_heading",
    "summarise_chapter",
    "write_chapter",
]
