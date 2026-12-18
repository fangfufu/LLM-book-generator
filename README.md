# LLM Book Generator

An agentic book generator built around a unified, domain-agnostic pipeline.
Rather than separating fiction and non-fiction into static code paths, an
adaptive agent team (Architect, Editorial Director, Writer/Reviser, Critic, and
Structuring & Publishing Planner) discovers the right taxonomy, voice, chapter
structure, copyright posture, and front/back matter dynamically from your
`main_topic` and `book_instructions`.

## Key Features

- **Unified Agentic Pipeline**: Single pipeline supporting novels, scholarly
  monographs, textbooks with LaTeX and tables, biographies, or hybrid
  fictional-universe treatises — including mixed continuous and multi-section
  chapters within the same book.
- **Persistent Knowledge Graph
  ([Basic Memory](https://github.com/basicmachines-co/basic-memory) >= 1.0)**:
  Uses Basic Memory over MCP (`bm_*` tools) with dynamic universe taxonomies
  (`taxonomy.md`), cross-book shared universes (sequels, prequels, parallel
  arcs, companions), the **Temporal Firewall**, and three-layer semantic entity
  deduplication (`aliases`, Create Gate, and archive-safe note merges).
- **Pydantic AI LLM Stack (`pydantic-ai-slim`)**: Supports local (`llama.cpp`,
  Ollama, LM Studio, vLLM) and cloud providers (OpenAI, Anthropic, Google
  Gemini, OpenRouter, Groq, Mistral, xAI, and more) with dynamic `/v1/models`
  context-window probing, three-tier context compaction, duplicate-call loop
  guards, and per-stage token/cost telemetry.
- **Critic & LaTeX Self-Healing Loop**: Runs deterministic Markdown-to-LaTeX
  render checks before critique, enforces major-only targeted section revisions,
  and auto-approves minor-only nitpicks.
- **Professional Publishing Output**: Emits print-ready `.docx` (customisable
  trim sizes, KDP gutter margins, running headers/footers, optional Part divider
  pages, native Word Table of Contents, embedded 300 DPI LaTeX equations),
  `_Marketing.docx`, `.md`, and `_Summary.md`.
- **Resilient Checkpoints & Zero-LLM Re-assembly**: Resumes cleanly after a
  crash or cooperative `Stop` pause (`SIGINT` in CLI, **Stop** button in GUI) at
  chapter, section, draft, critique, or publishing boundaries, and supports
  instant `--assemble-only` regeneration from Basic Memory.

## Architecture Overview

```mermaid
flowchart LR
    U["User / config.yaml / GUI"] --> O["Orchestrator (src/orchestrator.py)"]
    O --> P1["Phase 1: Book Architect"]
    O --> P2["Phase 2: Editorial -> Writer -> Critic -> Memory"]
    O --> P3["Phase 3: Structure -> Matter -> Emit DOCX/MD"]
    P1 <--> BM["Basic Memory MCP Vault"]
    P2 <--> BM
    P3 <--> BM
    O <--> AGENT["Pydantic AI Agent & Model Providers"]
```

## Quick Start

### Prerequisites

- Python >= 3.13 and [`uv`](https://docs.astral.sh/uv/)
- `basic-memory` (`>= 1.0`) available via `uvx basic-memory` or on `PATH`
- *Optional*: `latex` (TeX Live / MiKTeX) and `dvipng` for TeX-grade equation
  rendering (falls back automatically to Matplotlib mathtext if absent)
- An LLM endpoint (local `llama.cpp` / Ollama server or cloud API key)

### Installation

```bash
uv sync --dev
```

### Usage

- **Launch PySide6 GUI**:

  ```bash
  uv run python main.py
  ```

- **Run in CLI Mode**:

  ```bash
  uv run python main.py --cli --config config.yaml
  ```

- **Continue or Cross-Reference a Shared Universe**:

  ```bash
  uv run python main.py --cli --memory-dir output/shared_universe
  ```

  When `generation_params.main_topic` is left blank and `--memory-dir` holds a
  single in-progress book, its `main_topic` is resolved automatically for
  one-click resumption. Press `Ctrl+C` once for a clean pause at the next safe
  checkpoint, or twice for immediate abort.

- **Zero-LLM Document Re-assembly**:

  ```bash
  uv run python main.py --assemble-only --memory-dir output/shared_universe
  ```

## Documentation

- [Configuration Guide](CONFIG.md) — full reference for `config.yaml`, tri-state
  matter toggles, dynamic context windows, and shared-universe vaults
- [Technical Documentation Index](docs/README.md) — deep-dive architecture,
  pipeline stages, Pydantic AI agent integration, Temporal Firewall, document
  emitter, and developer testing workflows

## Development & Verification

```bash
uv run pytest
uv run prek run --all-files
```
