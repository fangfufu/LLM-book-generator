"""Application constants and unified pipeline defaults."""

from __future__ import annotations

# Default writing tone if not specified or generated.
DEFAULT_WRITING_TONE = "academic, informative, yet engaging"

# --- Unified pipeline defaults ---
DEFAULT_TARGET_CHAPTERS = 0
DEFAULT_MAX_CHAPTERS = 60
DEFAULT_TARGET_WORDS_PER_CHAPTER = 2000
DEFAULT_MAX_REVISION_ROUNDS = 3
DEFAULT_MAX_MINOR_ISSUES = 3
DEFAULT_ENABLE_GLOBAL_REVIEW = True
DEFAULT_MAX_GLOBAL_REVIEW_CHAPTERS = 5
DEFAULT_MAX_TURNS = 0
DEFAULT_CONTEXT_WINDOW = 0
DEFAULT_CONTEXT_WINDOW_FALLBACK = 32_768

FRONT_MATTER_KEYS: tuple[str, ...] = (
    "table_of_contents",
    "dedication",
    "foreword",
    "preface",
    "acknowledgements",
)

BACK_MATTER_KEYS: tuple[str, ...] = (
    "appendix",
    "glossary",
    "bibliography",
    "about_the_author",
)

# --- Constants for docx_emitter ---
# Multiplier for inline math height based on font size.
DEFAULT_INLINE_MATH_HEIGHT_MULTIPLIER = 1.05
# Height in inches for display math images.
DEFAULT_DISPLAY_MATH_HEIGHT_INCHES = 0.375
