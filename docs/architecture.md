# System Architecture

The application combines a typed domain core (`src/models.py`), a domain-neutral
Basic Memory knowledge graph (`src/memory/`), the Pydantic AI agent execution
stack (`src/llm/`), phase-specialised generators (`src/generators/`), and a
modular Markdown-to-DOCX/Markdown publishing pipeline (`src/processor/` and
`src/emitter/`).

## High-Level Data Flow

```mermaid
flowchart TD
    Entry["main.py / gui.py"] --> Cfg["src/config.py (load & normalise)"]
    Cfg --> Orch["src/orchestrator.py"]
    Orch --> Store["BookMemoryStore + BasicMemoryMcpSession"]
    Orch --> P1["Phase 1: architect.py"]
    Orch --> P2["Phase 2: editorial -> writer -> critic -> continuity"]
    Orch --> P3["Phase 3: publishing.py -> assemble_from_vault"]
    P1 <--> Tools["book_tools.py + memory_tools.py"]
    P2 <--> Tools
    P3 <--> Tools
    Tools <--> API["src/llm/api.py (Pydantic AI Agent)"]
    API <--> Prov["src/llm/provider.py + pydantic-ai-slim"]
    P3 --> Proc["src/processor/html_processor.py"]
    Proc --> Emit["src/emitter/ (docx, marketing, markdown)"]
```

## Module Inventory

| Layer        | Module                                                                | Primary Responsibilities                                                                                                                     |
| ------------ | --------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| Entry        | [main.py](../main.py)                                                 | CLI parser (`--cli`, `--config`, `--memory-dir`, `--assemble-only`), double-`SIGINT` pause/abort, GUI fallback.                              |
| GUI          | [gui.py](../gui.py)                                                   | PySide6 desktop app with **Generation**, **API**, **Style**, **Output & Debug** tabs and background worker `stop_event`.                     |
| Config       | [src/config.py](../src/config.py)                                     | Validates YAML fields, `normalise_matter_toggle`, `effective_max_chapters`, deprecated-key warnings.                                         |
| Constants    | [src/constants.py](../src/constants.py)                               | Default limits, matter key tuples (`FRONT_MATTER_KEYS`, `BACK_MATTER_KEYS`), math sizing defaults.                                           |
| Models       | [src/models.py](../src/models.py)                                     | Frozen dataclasses (`BookBlueprint`, `ChapterPlan`, `SectionPlan`, `ChapterCritique`, `BookStructure`, `PublishingPlan`, `RunTelemetry`).    |
| Orchestrator | [src/orchestrator.py](../src/orchestrator.py)                         | `run_generation_process`, `assemble_from_vault`, checkpoint recovery, completed-book re-run guard.                                           |
| Generators   | [src/generators/architect.py](../src/generators/architect.py)         | Discovers taxonomy (`taxonomy.md`), seeds T=0 notes, commits Master Blueprint & `book.md`.                                                   |
| Generators   | [src/generators/editorial.py](../src/generators/editorial.py)         | Dynamic per-chapter planning (`continuous` or `sectioned`), `scope_boundaries`, and `finish_book`.                                           |
| Generators   | [src/generators/writer.py](../src/generators/writer.py)               | Stage 2B drafting, targeted section revision with prose sanity guard, and Stage 2D chapter summary.                                          |
| Generators   | [src/generators/critic.py](../src/generators/critic.py)               | Pre-critique LaTeX render validation, Critic Agent review, Round 2+ anti-nitpick enforcement.                                                |
| Generators   | [src/generators/publishing.py](../src/generators/publishing.py)       | Stage 3A Part regrouping/harmonisation, publishing plan, front/back matter, copyright page, blurb.                                           |
| Generators   | [src/generators/common.py](../src/generators/common.py)               | `GenerationPausedError`, `check_stop_requested`, heading stripping, language directive, topic/name helpers.                                  |
| LLM          | [src/llm/provider.py](../src/llm/provider.py)                         | Pydantic AI model bundles, built-in provider catalogue, loopback proxy bypass, dynamic `/v1/models` context probing, dynamic budget helpers. |
| LLM          | [src/llm/api.py](../src/llm/api.py)                                   | `Agent` + `BookPipelineCapability` loop, completion nudges, duplicate-call guard, 3-tier context compaction, cache & retries.                |
| LLM          | [src/llm/credentials.py](../src/llm/credentials.py)                   | Atomic `0o600` JSON `FileCredentialStore` for project-local provider API keys.                                                               |
| LLM          | [src/llm/compaction.py](../src/llm/compaction.py)                     | Token estimation, Tier 1 tool-result pruning, and Tier 2 compaction prompts/fallbacks.                                                       |
| LLM          | [src/llm/tool_utils.py](../src/llm/tool_utils.py)                     | `make_flat_tool(...)` helper wrapping flat JSON schemas into `pydantic_ai.Tool`s via `Tool.from_schema(...)`.                                |
| LLM          | [src/llm/memory_tools.py](../src/llm/memory_tools.py)                 | Basic Memory MCP tool wrappers with Temporal Firewall and Create/Archive/Lifecycle guards.                                                   |
| LLM          | [src/llm/book_tools.py](../src/llm/book_tools.py)                     | Flat-schema action tools for Architect, Editorial Director, Critic, and Publishing Planner.                                                  |
| LLM          | [src/llm/telemetry.py](../src/llm/telemetry.py)                       | Per-stage token, cost, timing, and Critic counters (`RunTelemetry`, `StageTelemetry`).                                                       |
| Memory       | [src/memory/backend.py](../src/memory/backend.py)                     | `BasicMemoryMcpSession`, `FakeMemoryBackend`, advisory `VaultLock`, `verify_basic_memory`.                                                   |
| Memory       | [src/memory/book_memory.py](../src/memory/book_memory.py)             | `BookMemoryStore`: taxonomy, checkpoints, Temporal Firewall filters, semantic resolution, archive-safe merges.                               |
| Processor    | [src/processor/html_processor.py](../src/processor/html_processor.py) | `clean_markdown_text`, GFM/MathJax Arithmatex parsing, `lxml` XHTML sanitisation.                                                            |
| Emitter      | [src/emitter/](../src/emitter/__init__.py)                            | `styles.py`, `html_to_docx.py`, `docx_emitter.py` generating `.docx`, `_Marketing.docx`, and `.md`.                                          |
| Utils        | [src/utils.py](../src/utils.py)                                       | `sanitize_filename`, lazy `ensure_latex_renderer_configured`, `render_latex_to_image_with_error`.                                            |

## Two-Tier Basic Memory Vault Layout

Each backing directory uses a single Basic Memory project (`universe`) cleanly
separating shared cross-book canon from per-book lifecycle artefacts:

```text
<vault_dir>/
  taxonomy.md                         # Active category index (folders & note types)
  concepts/                           # Shared universe concepts (or Architect categories)
  entities/                           # Characters, organisations, objects, historical actors
  references/                         # Treatises, archival sources, documents
  books/
    <book_slug>/
      book.md                         # Metadata, status, spoiler_books, telemetry
      overview/
        blueprint.md                  # Director-only master blueprint
        director-secrets.md           # Director-only hidden plotlines / twists
        editorial-notes.md            # Living editorial ledger (bounded rolling window)
        book-structure.md             # Final Parts/Acts & harmonised chapter titles
        publishing-plan.md            # Resolved copyright_mode & matter decisions
        overall-summary.md            # Generated abstract for _Summary.md
      chapters/
        chapter_01_plan.md            # ChapterPlan YAML + checkpoint stage
        chapter_01_critique_r1.md     # ChapterCritique issues & verdict
        chapter_01_<slug>_summary.md  # Chapter summary + graph relations
      manuscript/
        chapter_01_<slug>.md          # Continuous chapter prose
        chapter_02_sec_01_<slug>.md   # Sectioned prose units (individually checkpointed)
      publishing/
        front_matter_<key>.md         # Dedication, Foreword, Preface, Acknowledgements
        back_matter_<key>.md          # Appendix, Glossary, Bibliography, About the Author
        blurb.md                      # Back-cover jacket copy
```

## Output Directory Layout

By default, runtime outputs are written under `output/`, separated into final
deliverables, Basic Memory vaults, LLM/render caches, and logs (all paths are
configurable in [config.yaml](../config.yaml)):

```text
output/
  generated_books/                    # output_dir: final book deliverables
    <Title>.docx                      # Print-ready Word manuscript
    <Title>_Marketing.docx            # Back-cover / marketing copy document
    <Title>.md                        # Assembled Markdown manuscript
    <Title>_Summary.md                # Overall book summary
  memory/                             # api_settings.base_memory_dir
    .fastembed_cache/                 # Shared FastEmbed model cache
    <sanitised_model>/
      <book_slug>/                    # Default per-book <vault_dir>/
  api_cache/                          # api_settings.base_cache_dir
    <sanitised_model>/
      bootstrap/                      # Temporary cache if main_topic is blank
      <sanitised_topic>_<sha1_8>/     # Per-run LLM cache & scratch files
        equation_images/              # Rendered LaTeX/Matplotlib PNG images
        debug_html/                   # Intermediate HTML (save_intermediate_html)
  logs/                               # debug_options.log_output_path
    book.log
```

When `--memory-dir` or `api_settings.memory_dir` is set for a shared-universe
vault, that explicit path is used directly as `<vault_dir>/` instead of
`output/memory/<sanitised_model>/<book_slug>/`.
