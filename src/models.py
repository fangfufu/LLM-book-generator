"""Typed immutable domain models for the unified book generation pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ChapterStage = Literal[
    "planned",
    "drafted",
    "revising",
    "reviewed",
    "complete",
]
StructureMode = Literal["continuous", "sectioned"]
CritiqueVerdict = Literal["approve", "revise"]
CritiqueSeverity = Literal["major", "minor"]
UniverseRelation = Literal[
    "standalone",
    "sequel",
    "prequel",
    "parallel",
    "companion",
]
CopyrightMode = Literal["fiction", "non_fiction", "hybrid"]
MatterToggle = Literal["auto", True, False]
GlobalReviewStatus = Literal["pending", "in_progress", "complete"]


@dataclass(frozen=True, slots=True)
class SectionPlan:
    """Planned subsection inside a sectioned chapter."""

    title: str
    brief: str
    target_words: int = 0


@dataclass(frozen=True, slots=True)
class SectionContent:
    """Generated prose for a single section or continuous chapter."""

    title: str
    content: str


@dataclass(frozen=True, slots=True)
class ChapterPlan:
    """Editorial Director blueprint and checkpoint state for one chapter."""

    chapter_num: int
    title: str
    objective: str
    structure_mode: StructureMode = "continuous"
    sections: tuple[SectionPlan, ...] = ()
    target_words: int = 2000
    formatting_notes: str = ""
    scope_boundaries: str = ""
    relevant_memory_hints: tuple[str, ...] = ()
    stage: ChapterStage = "planned"
    revision_round: int = 0


@dataclass(frozen=True, slots=True)
class CritiqueIssue:
    """Single actionable issue raised by the Critic Agent."""

    severity: CritiqueSeverity
    category: str
    section: str = ""
    description: str = ""
    suggestion: str = ""


@dataclass(frozen=True, slots=True)
class ChapterCritique:
    """Structured Critic Agent review for a drafted chapter."""

    round_num: int
    verdict: CritiqueVerdict
    overall_assessment: str
    affected_sections: tuple[str, ...] = ()
    issues: tuple[CritiqueIssue, ...] = ()
    latex_errors: tuple[str, ...] = ()
    auto_approved_minor_only: bool = False


@dataclass(frozen=True, slots=True)
class GlobalReviewChangeRequest:
    """Targeted post-generation revision request for one chapter."""

    chapter_num: int
    affected_sections: tuple[str, ...] = ()
    category: str = "coherence"
    description: str = ""
    suggestion: str = ""


@dataclass(frozen=True, slots=True)
class GlobalReviewReport:
    """Persisted Phase 3A global manuscript review and edit progress."""

    verdict: CritiqueVerdict
    overall_assessment: str
    strengths: tuple[str, ...] = ()
    change_requests: tuple[GlobalReviewChangeRequest, ...] = ()
    applied_chapters: tuple[int, ...] = ()
    status: GlobalReviewStatus = "pending"


@dataclass(frozen=True, slots=True)
class BookBlueprint:
    """Director-only master plan and universe chronology metadata."""

    book_title: str
    writing_tone: str
    book_form: str
    blueprint: str
    initial_direction: str
    pacing_milestones: tuple[str, ...] = ()
    estimated_chapter_range: str = ""
    director_secrets: str = ""
    setting: str = ""
    target_scope: str = ""
    universe_relation: UniverseRelation = "standalone"
    timeline_position: str = ""
    spoiler_books: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PartPlan:
    """Contiguous range of chapters grouped into a named Part or Act."""

    title: str
    start_chapter: int
    end_chapter: int
    subtitle: str = ""
    epigraph: str = ""


@dataclass(frozen=True, slots=True)
class BookStructure:
    """Final Part/Act grouping and display-title overrides for chapters."""

    use_parts: bool = False
    parts: tuple[PartPlan, ...] = ()
    chapter_title_overrides: tuple[tuple[int, str], ...] = ()

    def get_chapter_title(self, chapter_num: int, default_title: str) -> str:
        """Returns the harmonised chapter title if overridden, else default."""
        for num, title in self.chapter_title_overrides:
            if num == chapter_num and title.strip():
                return title.strip()
        return default_title


@dataclass(frozen=True, slots=True)
class MatterItemPlan:
    """Resolved decision for a single front or back matter item."""

    key: str
    enabled: bool
    notes: str = ""


@dataclass(frozen=True, slots=True)
class PublishingPlan:
    """Phase 3 publishing configuration resolved from agent & user settings."""

    book_subtitle: str = ""
    copyright_mode: CopyrightMode = "non_fiction"
    include_table_of_contents: bool = True
    include_dedication: bool = True
    include_foreword: bool = True
    include_preface: bool = True
    include_acknowledgements: bool = True
    include_appendix: bool = False
    include_glossary: bool = False
    include_bibliography: bool = False
    include_about_the_author: bool = True
    appendix_subsections: tuple[str, ...] = ()
    matter_notes: str = ""

    def is_enabled(self, key: str) -> bool:
        """Returns whether the given front or back matter key is enabled."""
        attr = f"include_{key}"
        return bool(getattr(self, attr, False))


@dataclass(frozen=True, slots=True)
class CompletedChapter:
    """In-memory view of a fully drafted, reviewed, and summarised chapter."""

    chapter_num: int
    title: str
    structure_mode: StructureMode = "continuous"
    sections: tuple[SectionContent, ...] = ()
    summary: str = ""
    objective: str = ""

    @property
    def full_prose(self) -> str:
        """Combines section texts into one Markdown string for review/sync."""
        if self.structure_mode == "sectioned" and self.sections:
            blocks: list[str] = []
            for sec in self.sections:
                if sec.title:
                    blocks.append(f"## {sec.title}\n\n{sec.content.strip()}")
                else:
                    blocks.append(sec.content.strip())
            return "\n\n".join(b for b in blocks if b)
        if self.sections:
            return "\n\n".join(
                sec.content.strip() for sec in self.sections if sec.content
            )
        return ""


@dataclass(slots=True)
class StageTelemetry:
    """Accumulated token, cost, and timing stats for one pipeline stage."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0
    duration_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialises stage statistics into a JSON/YAML-safe dictionary."""
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "cost": round(self.cost, 6),
            "duration_seconds": round(self.duration_seconds, 2),
        }


@dataclass(frozen=True, slots=True)
class RunTelemetry:
    """Per-stage token, cost, timing, and Critic telemetry for a book run."""

    stages: dict[str, StageTelemetry] = field(default_factory=dict)
    critic_counters: dict[str, int] = field(
        default_factory=lambda: {
            "approvals": 0,
            "revisions": 0,
            "auto_approvals": 0,
        }
    )

    def record_usage(
        self,
        stage: str,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        reasoning_tokens: int = 0,
        total_tokens: int = 0,
        cost: float = 0.0,
        duration_seconds: float = 0.0,
        increment_calls: bool = True,
    ) -> None:
        """Accumulates provider usage and timing under ``stage``."""
        key = stage.strip() or "general"
        bucket = self.stages.setdefault(key, StageTelemetry())
        if increment_calls:
            bucket.calls += 1
        bucket.input_tokens += max(0, int(input_tokens))
        bucket.output_tokens += max(0, int(output_tokens))
        bucket.reasoning_tokens += max(0, int(reasoning_tokens))
        computed_total = total_tokens or (
            input_tokens + output_tokens + reasoning_tokens
        )
        bucket.total_tokens += max(0, int(computed_total))
        bucket.cost += max(0.0, float(cost))
        bucket.duration_seconds += max(0.0, float(duration_seconds))

    def record_critique(self, verdict: str, *, auto_approved: bool = False) -> None:
        """Records Critic approval or revision outcomes."""
        if verdict == "approve":
            self.critic_counters["approvals"] = (
                self.critic_counters.get("approvals", 0) + 1
            )
            if auto_approved:
                self.critic_counters["auto_approvals"] = (
                    self.critic_counters.get("auto_approvals", 0) + 1
                )
        elif verdict == "revise":
            self.critic_counters["revisions"] = (
                self.critic_counters.get("revisions", 0) + 1
            )

    @property
    def total_calls(self) -> int:
        return sum(s.calls for s in self.stages.values())

    @property
    def total_input_tokens(self) -> int:
        return sum(s.input_tokens for s in self.stages.values())

    @property
    def total_output_tokens(self) -> int:
        return sum(s.output_tokens for s in self.stages.values())

    @property
    def total_reasoning_tokens(self) -> int:
        return sum(s.reasoning_tokens for s in self.stages.values())

    @property
    def total_tokens(self) -> int:
        return sum(s.total_tokens for s in self.stages.values())

    @property
    def total_cost(self) -> float:
        return sum(s.cost for s in self.stages.values())

    @property
    def total_duration_seconds(self) -> float:
        return sum(s.duration_seconds for s in self.stages.values())

    def to_dict(self) -> dict[str, Any]:
        """Serialises full run telemetry for persistence and reporting."""
        return {
            "totals": {
                "calls": self.total_calls,
                "input_tokens": self.total_input_tokens,
                "output_tokens": self.total_output_tokens,
                "reasoning_tokens": self.total_reasoning_tokens,
                "total_tokens": self.total_tokens,
                "cost": round(self.total_cost, 6),
                "duration_seconds": round(self.total_duration_seconds, 2),
            },
            "critic": dict(self.critic_counters),
            "stages": {
                name: bucket.to_dict() for name, bucket in sorted(self.stages.items())
            },
        }


@dataclass(frozen=True, slots=True)
class ManuscriptSection:
    """Emitter-ready section block inside a manuscript chapter."""

    title: str
    content: str


@dataclass(frozen=True, slots=True)
class ManuscriptChapter:
    """Emitter-ready chapter with display title and ordered sections."""

    chapter_num: int
    title: str
    sections: tuple[ManuscriptSection, ...]
    summary: str = ""


@dataclass(frozen=True, slots=True)
class ManuscriptPart:
    """Emitter-ready Part/Act divider grouping chapters."""

    title: str
    chapters: tuple[ManuscriptChapter, ...]
    subtitle: str = ""
    epigraph: str = ""


@dataclass(frozen=True, slots=True)
class BookManuscript:
    """Complete assembled manuscript passed to DOCX and Markdown emitters."""

    book_title: str
    book_subtitle: str = ""
    author_name: str = ""
    front_matter: dict[str, Any] = field(default_factory=dict)
    parts: tuple[ManuscriptPart, ...] = ()
    chapters: tuple[ManuscriptChapter, ...] = ()
    back_matter: dict[str, Any] = field(default_factory=dict)
    use_parts: bool = False
    include_table_of_contents: bool = False
