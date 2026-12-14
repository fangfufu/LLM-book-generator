# Unified Generation Flow

All book domains execute inside a single cohesive three-phase workflow in
[src/orchestrator.py](../src/orchestrator.py).

## Phase 1–3 Sequence

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant A as Book Architect
    participant E as Editorial Director
    participant W as Writer & Reviser
    participant C as Critic Agent
    participant M as Basic Memory Store
    participant P as Phase 3 Publisher

    O->>M: Open vault, check status & reconstruct progress
    alt Book not yet initialised
        O->>A: Run Phase 1 (discover universe)
        A->>M: define_taxonomy + bm_write T=0 seeds + save_book_blueprint
    end
    loop Phase 2 while manuscript not complete
        O->>E: decide_next_step (Director view, full vault)
        E-->>O: plan_next_chapter or finish_book
        O->>W: write_chapter (Temporal Firewall active)
        W->>M: Checkpoint continuous or per-section prose
        O->>C: critique_chapter + LaTeX pre-check
        alt verdict == revise (major or LaTeX errors)
            O->>W: revise_chapter (affected sections only)
            O->>C: Re-critique up to max_revision_rounds
        end
        O->>W: summarise_chapter
        O->>M: update_book_memory_after_chapter + periodic merge pass
        O->>M: Mark chapter plan stage = complete
    end
    O->>P: generate_overall_summary + plan_structure_and_publishing
    O->>P: generate_front_matter + generate_back_matter + generate_book_blurb
    O->>O: Emit .docx, _Marketing.docx, .md, _Summary.md
    O->>M: mark_book_complete (persists telemetry in book.md)
```

## Phase 1: Book Architect

1. Inspects any existing shared-universe vault (`has_existing_universe()`,
   `list_prior_books()`, `build_vault_overview()`).
2. Registers or extends 2–7 domain-appropriate categories via `define_taxonomy`
   into `taxonomy.md` (for example `characters`/`locations`/`factions` for
   fiction, `concepts`/`algorithms`/`references` for textbooks, or a hybrid).
3. Seeds `T = 0` canonical notes with `bm_write` (never overwriting prior
   books).
4. Commits `overview/blueprint.md`, optional `overview/director-secrets.md`,
   initial `overview/editorial-notes.md`, and `book.md` via
   `save_book_blueprint` (including `universe_relation`, `timeline_position`,
   and any `spoiler_books`).

## Phase 2: Iterative Editorial, Drafting & Critique Loop

- **Stage 2A (Editorial Director)**: Evaluates bounded rolling summaries of
  completed chapters alongside the Master Blueprint and `editorial-notes.md`.
  Calls `plan_next_chapter` (choosing `continuous` or `sectioned` dynamically,
  plus explicit `scope_boundaries` and `relevant_memory_hints`) or `finish_book`
  (guarded against premature completion below 60% of `target_chapters` unless
  `confirm_early_finish=True`).
- **Stage 2B (Writer)**: Runs with the **Temporal Firewall** active. For
  `sectioned` chapters, each section checkpoints immediately to
  `manuscript/chapter_XX_sec_YY_<slug>.md` with intra-chapter rolling digests so
  crashes skip finished sections.
- **Stage 2C (Critic & Targeted Revision)**:
  - Runs `run_pre_critique_latex_check()` deterministically on every `$...$` /
    `$$...$$` formula via `process_markdown_to_html()` and
    `render_latex_to_image_with_error()` before the Critic speaks.
  - Injects any LaTeX render failure directly into `submit_critique`, blocking
    approval until fixed.
  - Minor-only `revise` verdicts with clean LaTeX are **auto-approved** to
    prevent stylistic nitpick loops.
  - `revise_chapter()` rewrites **only** the Critic's `affected_sections`,
    protected by `_is_valid_revision` (rejects short/meta-replies after one
    nudge and preserves the prior valid draft).
- **Stage 2D (Summary & Continuity Engine)**:
  - Generates a chapter summary with graph relations, updates
    `chapter_XX_plan.md` to `complete`, and runs
    `update_book_memory_after_chapter()` (automatically chunking oversized
    chapters and respecting prequel chronology rules).
  - Every `memory_consolidation_interval` chapters (and at manuscript end),
    `run_consolidation_pass()` shortlists candidate duplicates for LLM review
    and archive-safe `merge_memory_notes`.

## Temporal Firewall & Archive Protection

```mermaid
flowchart LR
    Vault["Shared Vault Notes"] --> Gate{"Agent Role"}
    Gate -- "Architect / Editorial / Continuity" --> Full["Full Access (Director notes + prior books)"]
    Gate -- "Writer / Critic" --> FW["Temporal Firewall"]
    FW --> DenyDir["Block books/*/overview/* (Director-only)"]
    FW --> DenyFut["Block books/<spoiler_slug>/* and future-only notes"]
    FW --> Strip["Strip #book-<spoiler_slug> lines from shared notes"]
```

Write tools enforce two additional non-bypassable invariants:

- `is_other_book_path()` blocks writing to any archived book under
  `books/<other_slug>/` (including inside `_rewrite_wikilinks()` during note
  merges).
- `is_protected_lifecycle_path()` blocks raw `bm_write`/`bm_edit` mutations of
  internal book lifecycle files managed by dedicated tools.

## Phase 3: Global Review, Structure, Publishing & Resumption

- **`run_global_review_and_edits` (Stage 3A)**: When `enable_global_review` is
  enabled, inspects the finished manuscript via read-only `bm_*` tools and
  commits a `GlobalReviewReport` (`submit_global_review`). If
  `verdict="revise"`, applies capped targeted revisions via `revise_chapter()`
  (with LaTeX checks), refreshes chapter summaries, updates Basic Memory, and
  runs consolidation before Phase 3B begins.
- **`plan_structure_and_publishing` (Stage 3B)**: Decides whether chapters gain
  named Parts/Acts (`set_book_structure`), harmonises chapter titles, sets
  `copyright_mode` (`fiction`, `non_fiction`, `hybrid`), and resolves `"auto"`
  front/back matter toggles while strictly honouring user `true`/`false`
  overrides (`set_publishing_plan`).
- **Matter, Post-Review Blurb & Emission (Stage 3C)**: Checkpoints each
  front/back matter asset and the post-review marketing blurb in `publishing/`,
  and builds `.docx`, `_Marketing.docx` (including both the **Book Blurb** and
  **Editorial Review**), `.md`, and `_Summary.md`.
- **Crash/Pause Resumption & Re-run Guard**:
  - `reconstruct_book_progress()` resumes from exact stage (`planned`,
    `drafted`, `revising`, `reviewed`, or individual `section` unit).
  - Re-running an already `status: complete` book skips Phases 1–2 and runs
    zero-LLM `assemble_from_vault()`.
