# System Architecture & Component Interactions

LLM Book Generator is organised as a layered Python package under `src/` with
two thin entry points (`main.py` and `gui.py`). Every layer has a narrow
responsibility: entry points manage user interaction and process setup, the
orchestrator controls stage ordering, generators assemble prompts and parse
outputs, the LLM package abstracts providers and tools, and the
processor/emitter pipeline turns Markdown into Word manuscripts.

## Layered Architecture

```mermaid
flowchart TB
    subgraph L1["1. Entry Points"]
        main_py["main.py\n(CLI args, Matplotlib/LaTeX init)"]
        gui_py["gui.py\n(PySide6 MainWindow, worker thread,\nQTextEditHandler)"]
    end

    subgraph L2["2. Configuration & Orchestration"]
        config_py["src/config.py\n(YAML loader)"]
        orch_py["src/orchestrator.py\n(run_generation_process,\nfiction & non-fiction pipelines)"]
    end

    subgraph L3["3. Content Generation & Continuity State"]
        gen_common["src/generators/common.py\n(metadata, front/back matter,\nblurb, summaries)"]
        gen_fiction["src/generators/fiction.py\n(story, locations, chapters)"]
        gen_nf["src/generators/non_fiction.py\n(outlines, section titles & prose)"]
        gen_mem["src/memory/\n(BasicMemoryMcpSession, BookMemoryStore,\ntaxonomy, checkpoints, entity resolution)"]
    end

    subgraph L4["4. LLM & Tau Agent Infrastructure"]
        llm_api["src/llm/api.py\n(call_llm_api, AgentHarness,\ncaching, retries, cleanup)"]
        llm_prov["src/llm/provider.py\n(Tau catalogue & local providers,\nFileCredentialStore, probes)"]
        llm_tools["src/llm/memory_tools.py\n(MCP-to-Tau bm_* adapter,\nCreate Gate, merge tool)"]
    end

    subgraph L5["5. Document Processing & Emission"]
        proc_py["src/processor/html_processor.py\n(Markdown -> pymdownx -> lxml)"]
        emit_py["src/emitter/docx_emitter.py\n(HTML AST -> python-docx,\nmain & marketing DOCX)"]
        utils_py["src/utils.py & src/constants.py\n(sanitize_filename,\nrender_latex_to_image)"]
    end

    subgraph EXT["External Services & Disk Storage"]
        fs_cfg[("config.yaml &\ntau_credentials.json")]
        ext_llm(("LLM Server / Cloud API\nvia tau-ai"))
        fs_state[("API Cache &\nBasic Memory Vaults")]
        ext_bm(("basic-memory MCP\n(stdio subprocess)"))
        ext_tex(("Local TeX + Matplotlib\n(Agg backend)"))
        fs_out[("Output DOCX &\nSummary Markdown")]
    end

    main_py --> config_py
    main_py --> orch_py
    main_py -. "launches when no --cli" .-> gui_py
    gui_py --> config_py
    gui_py --> orch_py
    gui_py --> llm_prov

    orch_py --> config_py
    orch_py --> gen_common
    orch_py --> gen_fiction
    orch_py --> gen_nf
    orch_py --> gen_mem
    orch_py --> llm_prov
    orch_py --> emit_py

    gen_common --> llm_api
    gen_fiction --> llm_api
    gen_fiction --> gen_mem
    gen_fiction --> llm_tools
    gen_nf --> llm_api
    gen_mem --> llm_api
    gen_mem -. "lazy import" .-> llm_tools

    llm_api --> llm_prov
    llm_tools --> gen_mem

    emit_py --> proc_py
    emit_py --> utils_py

    config_py --- fs_cfg
    llm_prov --- fs_cfg
    llm_api --- ext_llm
    llm_api --- fs_state
    gen_mem --- ext_bm
    ext_bm --- fs_state
    utils_py --- ext_tex
    emit_py --- fs_out
    gen_common --- fs_out
```

## Module Dependency Graph

Internal imports flow strictly downwards from orchestration to generation,
memory, LLM infrastructure, and document emission. The single cross-layer
interaction between `src/memory/book_memory.py` and `src/llm/memory_tools.py` is
resolved with lazy imports inside `update_book_memory_after_chapter()` and
`run_consolidation_pass()` to prevent a circular import at module load time.

```mermaid
flowchart LR
    main["main.py"] --> config["src.config"]
    main --> orchestrator["src.orchestrator"]
    main -. "GUI mode" .-> gui["gui.py"]

    gui --> config
    gui --> orchestrator
    gui --> llm_pkg["src.llm"]

    orchestrator --> config
    orchestrator --> constants["src.constants"]
    orchestrator --> emitter["src.emitter.docx_emitter"]
    orchestrator --> common["src.generators.common"]
    orchestrator --> fiction["src.generators.fiction"]
    orchestrator --> non_fiction["src.generators.non_fiction"]
    orchestrator --> memory["src.memory"]
    orchestrator --> llm_pkg
    orchestrator --> utils["src.utils"]

    common --> llm_pkg
    common --> utils

    fiction --> memory
    fiction --> llm_pkg
    fiction --> tools["src.llm.memory_tools"]
    fiction --> utils

    non_fiction --> llm_pkg
    non_fiction --> utils

    memory --> api["src.llm.api"]
    memory --> provider["src.llm.provider"]
    memory -. "lazy import" .-> tools
    memory --> utils

    llm_pkg --> api
    llm_pkg --> provider
    llm_pkg --> tools

    api --> provider
    api --> utils
    tools --> memory

    emitter --> constants
    emitter --> processor["src.processor.html_processor"]
    emitter --> utils
    processor --> utils
```

## Entry Points: CLI vs. GUI

Both execution modes start in `main.py:main()`, which first configures
Matplotlib globally before branching:

1. **Matplotlib & LaTeX initialisation (`main.py`)**: Sets
   `matplotlib.rcParams["text.usetex"] = True`, adds
   `\usepackage{amsmath} \usepackage{amssymb}` to the LaTeX preamble, and
   switches Matplotlib to the non-interactive `"Agg"` backend so equation
   rendering works safely in headless CLI sessions and GUI worker threads.
2. **CLI Mode
   (`python main.py --cli [--config path.yaml] [--memory-dir path]`)**:
   - Loads `config.yaml` (or the `--config` override) via
     `src.config.load_config()`.
   - Configures Python's root `logging` with a `StreamHandler(sys.stdout)` and,
     if `debug_options.log_output_path` is set, a `FileHandler` (`mode="w"`).
   - Calls
     `run_generation_process(config_path=config_path, memory_dir_override=...)`
     synchronously.
3. **GUI Mode (`python main.py` without `--cli`, or `python gui.py`)**:
   - Launches the PySide6 `MainWindow` with four configuration tabs:
     **Generation**, **API**, **Style**, and **Output & Debug**.
   - Manages provider API keys directly through `get_credential_store()` on the
     **API** tab (*Project Credentials*), writing to `tau_credentials.json` and
     never storing keys in `config.yaml`.
   - Configures Basic Memory options on the **API** tab (`enable_memory_tools`,
     `memory_semantic_search`, `memory_consolidation_interval`,
     `base_memory_dir`, `memory_dir` with a folder picker button, and
     `basic_memory_command`).
   - Clicking **Run Generation** saves the active form back to `config.yaml`,
     disables the **Save Config** and **Run Generation** buttons, and spawns a
     background `threading.Thread` running `run_generation_process()`.
   - Bridges Python's `logging` records onto the Qt main thread via
     `QTextEditHandler` (an `QObject` + `logging.Handler` subclass emitting a
     `new_log_record` signal) and re-enables buttons on completion by posting a
     custom `QEvent(QEvent.Type.User + 1)` to `MainWindow`.

> **Note:** Launching `gui.py` directly bypasses `main.py`'s Matplotlib
> `text.usetex` and `"Agg"` setup. Running `python main.py` is therefore the
> recommended way to start the GUI when LaTeX math rendering is required.

## On-Disk Workspace & Artefact Layout

During startup, `src/orchestrator.py` derives two deterministic directory names
from the configured model and `main_topic`:

- `<model_slug>`: `sanitize_filename(get_configured_model_name(config), 30)`
- `<topic_slug>`:
  `f"{sanitize_filename(main_topic, 64)}_{sha1(main_topic)[:8]}"`

This isolates API caches, rendered equations, debug HTML, and default per-book
Basic Memory vaults by both model and topic so runs with different models or
books never collide. Setting `api_settings.memory_dir` (or `--memory-dir`)
overrides the vault path directly so multiple books can share one universe vault
while isolating book-specific files under `books/<book_slug>/`.

```text
<project_root>/
├── config.yaml
├── tau_credentials.json                       # Gitignored API keys (FileCredentialStore)
└── output/                                    # Configurable via output_dir & api_settings
    ├── logs/
    │   └── book.log                           # Optional CLI file log (log_output_path)
    ├── generated_books/                       # output_dir
    │   ├── <Book_Title>.docx                  # Main book manuscript
    │   ├── <Book_Title>_Marketing.docx        # Blurb, metadata, plot & author bio
    │   └── <Book_Title>_Summary.md            # Overall summary Markdown
    ├── api_cache/                             # api_settings.base_cache_dir
    │   └── <model_slug>/
    │       └── <topic_slug>/
    │           ├── <prefix>_<sha256>.json     # Cached single-turn LLM prompt/response pairs
    │           ├── equation_images/
    │           │   └── eq_<uuid>.png          # 300 DPI transparent LaTeX math ONGs
    │           └── debug_html/                # When debug_options.save_intermediate_html=true
    │               └── md_to_html_<ctx>_<ts>_<sha1>.html
    └── memory/                                # api_settings.base_memory_dir (or explicit memory_dir)
        ├── .fastembed_cache/                  # Shared local FastEmbed model cache
        └── <model_slug>/
            └── <topic_slug>/                  # Vault root (or explicit shared-universe dir)
                ├── .basic-memory/             # Isolated BASIC_MEMORY_CONFIG_DIR
                │   ├── config.json            # Single project "universe" -> vault root
                │   ├── memory.db              # Private SQLite FTS5 + graph + vector index
                │   └── run.lock               # Advisory lock preventing concurrent writes
                ├── .bmignore                  # Excludes .basic-memory/ and *.lock
                ├── taxonomy.md                # Core + LLM-proposed universe categories
                ├── characters/                # Shared character dossiers (with aliases & tags)
                ├── locations/                 # Shared location dossiers (with aliases & tags)
                ├── <genre_categories>/        # e.g. organisations/, artefacts/, plot-threads/
                └── books/
                    └── <book_slug>/           # Per-book isolated artefacts inside the vault
                        ├── book.md            # Registry, status, overall summary
                        ├── overview/
                        │   ├── overall-story.md
                        │   └── chapter-outline.md
                        ├── chapters/
                        │   └── chapter_01_<Title>_summary.md
                        └── manuscript/
                            └── chapter_01_<Title>.md
```
