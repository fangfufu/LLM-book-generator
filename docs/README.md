# LLM Book Generator Documentation

Welcome to the technical documentation for **LLM Book Generator**. These guides
explain how the application is structured, how its components interact, and how
a book progresses from a YAML configuration file to a formatted DOCX manuscript.

For installation instructions and quick-start commands, see the project
[README](../README.md). For the full list of `config.yaml` options, see
[CONFIG.md](../CONFIG.md).

## Documentation Map

| Guide                                                       | What It Covers                                                                                                            |
| ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| [System Architecture](architecture.md)                      | Layered architecture, module dependency graph, CLI vs. GUI execution, and on-disk workspace layout.                       |
| [Book Generation Control Flow](book-generation-flow.md)     | End-to-end orchestration, metadata bootstrap, fiction and non-fiction pipelines, resumption, and error handling.          |
| [LLM, Tau Agent & Scratchpad](llm-and-agent-layer.md)       | Tau provider resolution, credentials, SHA-256 prompt caching, streaming, scratchpad tools, and entity deduplication.      |
| [Document Processing & DOCX Pipeline](document-pipeline.md) | Markdown cleaning, HTML AST parsing, Matplotlib LaTeX math rendering, Word section layout, and output artefacts.          |
| [Testing & Development](testing-and-development.md)         | Offline unit tests with `FakeProvider`, opt-in live integration tests, `prek` quality hooks, and contributor conventions. |

## End-to-End Pipeline Snapshot

At a high level, LLM Book Generator reads configuration and credentials,
orchestrates a sequence of LLM calls (single-turn or tool-assisted via the
Hugging Face Tau framework), persists intermediate state on disk, and compiles
Markdown into styled Word documents with rendered LaTeX equations.

```mermaid
flowchart LR
    cfg["config.yaml"] --> entry["Entry Point\n(main.py CLI / gui.py PySide6)"]
    creds["tau_credentials.json"] --> llm
    entry --> orch["Orchestrator\n(src/orchestrator.py)"]

    orch --> gen["Content Generators\n(common, fiction, non_fiction)"]
    gen <--> llm["LLM & Tau Harness\n(src/llm/)"]
    llm <--> cache[("SHA-256 API Cache\noutput/api_cache/")]
    gen <--> pad[("Continuity Scratchpad\noutput/scratchpad/")]
    llm -. "AgentTool calls\n(fiction mode)" .-> pad

    gen --> proc["Markdown -> HTML\n(src/processor/)"]
    proc --> emit["DOCX Emitter\n(src/emitter/)"]
    emit <--> latex["LaTeX -> PNG\n(src/utils.py + Matplotlib)"]

    emit --> out_book["Main Manuscript\n{Title}.docx"]
    emit --> out_mkt["Marketing Pack\n{Title}_Marketing.docx"]
    gen --> out_sum["Overall Summary\n{Title}_Summary.md"]
```

## Module Quick Reference

| Path                              | Role                                                                                              | Deep Dive                                          |
| --------------------------------- | ------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| `main.py`                         | CLI parser (`--cli`, `--config`), Matplotlib LaTeX setup, GUI launcher.                           | [architecture.md](architecture.md)                 |
| `gui.py`                          | PySide6 configuration editor, credential panel, threaded runner, live log view.                   | [architecture.md](architecture.md)                 |
| `src/config.py`                   | YAML configuration loader (`load_config`, `get_config_path`).                                     | [architecture.md](architecture.md)                 |
| `src/constants.py`                | Default writing tone and math-sizing constants.                                                   | [document-pipeline.md](document-pipeline.md)       |
| `src/orchestrator.py`             | Master pipeline coordinator; dispatches fiction and non-fiction flows.                            | [book-generation-flow.md](book-generation-flow.md) |
| `src/generators/common.py`        | Metadata auto-generation, genre classification, front/back matter, blurb, summaries.              | [book-generation-flow.md](book-generation-flow.md) |
| `src/generators/fiction.py`       | Master plot, location list, fiction outline, single-pass agentic chapters, chapter summarisation. | [book-generation-flow.md](book-generation-flow.md) |
| `src/generators/non_fiction.py`   | Non-fiction outline, cross-chapter section titles, and section prose.                             | [book-generation-flow.md](book-generation-flow.md) |
| `src/generators/scratchpad.py`    | Character/location Markdown dossiers, chapter checkpoints, deduplication, continuity updates.     | [llm-and-agent-layer.md](llm-and-agent-layer.md)   |
| `src/llm/provider.py`             | Tau catalogue and local OpenAI-compatible provider factory, credentials, reachability checks.     | [llm-and-agent-layer.md](llm-and-agent-layer.md)   |
| `src/llm/api.py`                  | `call_llm_api`, SHA-256 prompt cache, retry loop, `AgentHarness` streaming, token cleanup.        | [llm-and-agent-layer.md](llm-and-agent-layer.md)   |
| `src/llm/tools.py`                | Read-only and read-write `AgentTool` factories scoped to the scratchpad directory.                | [llm-and-agent-layer.md](llm-and-agent-layer.md)   |
| `src/processor/html_processor.py` | Markdown normalisation, `pymdownx` HTML conversion, debug HTML dump, `lxml` tree pruning.         | [document-pipeline.md](document-pipeline.md)       |
| `src/emitter/docx_emitter.py`     | HTML AST to `python-docx` converter, 5-section book assembly, marketing DOCX assembly.            | [document-pipeline.md](document-pipeline.md)       |
| `src/utils.py`                    | Filename sanitisation (`sanitize_filename`) and LaTeX-to-PNG rendering (`render_latex_to_image`). | [document-pipeline.md](document-pipeline.md)       |
