# LLM Book Generator Documentation

Technical reference for the unified, domain-agnostic agentic pipeline, its Basic
Memory knowledge graph, Pydantic AI agent controls, and document emitter.

## Reading Map

| Document                                               | Scope                                                                                      |
| ------------------------------------------------------ | ------------------------------------------------------------------------------------------ |
| [Project Overview](../README.md)                       | Installation, CLI/GUI quick start, and top-level architecture                              |
| [Configuration Reference](../CONFIG.md)                | Exhaustive reference for `config.yaml` and validation rules                                |
| [System Architecture](architecture.md)                 | Module inventory, data flow, and typed immutable models                                    |
| [Unified Generation Flow](book-generation-flow.md)     | Phase 1–3 lifecycle, targeted section revision, Temporal Firewall, and resumption          |
| [LLM & Agent Layer](llm-and-agent-layer.md)            | Pydantic AI agent, `/v1/models` context detection, 3-tier compaction, tools, and telemetry |
| [Document Processing & Emission](document-pipeline.md) | Markdown/LaTeX preprocessing, `src/emitter/` package, TOC, and Part dividers               |
| [Testing & Development](testing-and-development.md)    | Offline suites, MCP integration tests, `prek` quality gates, and conventions               |

## Core Entry Points

- **[main.py](../main.py)**: Launches the PySide6 GUI or `--cli` /
  `--assemble-only` workflows with cooperative double-`SIGINT` pause/abort.
- **[gui.py](../gui.py)**: Desktop configurator with **Save Config**,
  **Re-assemble DOCX**, **Run Generation**, and **Stop** controls across four
  tabs (**Generation**, **API**, **Style**, **Output & Debug**).
- **[src/orchestrator.py](../src/orchestrator.py)**: Coordinates Phase 1–3 via
  `run_generation_process` and zero-LLM `assemble_from_vault`.
