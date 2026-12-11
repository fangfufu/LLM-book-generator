# LLM Backend, Tau Agent Loop & Basic Memory

All model interactions pass through `src/llm/`, which wraps the Hugging Face
**Tau** framework (`tau-ai`, `tau-agent`, `tau-coding`). This layer provides
unified access to both local OpenAI-compatible servers and 28+ cloud providers,
deterministic prompt caching, streaming telemetry, and an MCP-to-Tau adapter
connecting fiction generation to an isolated **Basic Memory (`>= 1.0`)**
knowledge graph.

## 1. Provider Resolution & Pre-Flight Verification

`src/llm/provider.py` resolves `api_settings` into a runtime
`ClosableModelProvider` and validates connectivity upfront via
`verify_provider_connection()`.

```mermaid
flowchart TD
    start(["build_model_provider(config)"]) --> norm["Normalise provider alias\n('llama.cpp' -> 'llama_cpp')"]
    norm --> val_think{"thinking_level in\nKNOWN_THINKING_LEVELS\n(or empty)?"}
    val_think -- "No" --> err_think(["Raise ValueError"])
    val_think -- "Yes" --> cred["Open FileCredentialStore\n(resolve api_settings.credentials_file\nrelative to PROJECT_ROOT;\nnever reads ~/.tau/)"]

    cred --> in_cat{"builtin_provider_entry(provider)\nfound in Tau catalogue?"}

    in_cat -- "Yes (Path A: Cloud Catalogue)" --> cat_cfg["provider_config_from_catalog_entry()\napply timeout, retries, optional base_url\n& allow unlisted custom model IDs"]
    cat_cfg --> cat_make["create_model_provider(\nprovider_cfg, credential_store,\nmodel, thinking_level)"]
    cat_make --> ret_a(["Return (runtime_provider, model)"])

    in_cat -- "No" --> is_local{"provider in\n(llama_cpp, ollama,\nopenai_compatible)?"}
    is_local -- "No" --> err_prov(["Raise ValueError:\nUnsupported API provider"])

    is_local -- "Yes (Path B: Local Server)" --> norm_url["normalize_local_base_url()\nappend /v1 unless ending in\n/v1, /chat/completions, or /responses"]
    norm_url --> local_make["Build OpenAICompatibleProvider\n(optional API key, thinking_format,\nreasoning_effort, supportsStore=False)"]
    local_make --> ret_b(["Return (local_provider, model)"])

    ret_b -. "during verify_provider_connection()" .-> probe["Probe local server (5s timeout):\nGET {base_url}/models\nfallback GET {root}/health\n(accept HTTP status below 500)"]
    probe -- "All probes fail" --> err_conn(["Raise RuntimeError:\nServer unreachable"])
    probe -- "Reachable" --> ok(["Connection verified"])
    ret_a -. "during verify_provider_connection()" .-> ok
```

### Credential Isolation & Thinking Configuration

- **Project-local credentials**: `resolve_credentials_path()` resolves relative
  paths against `PROJECT_ROOT` (default `tau_credentials.json`). API keys are
  never stored in `config.yaml`, and `~/.tau/` is never read implicitly.
- **Thinking models**: Local OpenAI-compatible servers accept both
  `thinking_level` (`""`/`"off"`, `"minimal"`, `"low"`, `"medium"`, `"high"`,
  `"xhigh"`, `"max"`) and `thinking_format` (`"openai"`, `"qwen-chat-template"`,
  `"qwen"`, `"deepseek"`, `"zai"`, `"openrouter"`, `"together"`). Using
  `"qwen-chat-template"` sends Qwen `chat_template_kwargs` to `llama-server`.

## 2. `call_llm_api()` Execution, Caching & Retry Flow

Every generator calls `src.llm.api.call_llm_api()`. Single-turn prompts (no
tools attached and `use_cache=True`) are cached on disk keyed by the SHA-256
hash of the exact prompt text; agentic tool runs always hit the live provider.

```mermaid
flowchart TD
    call(["call_llm_api(prompt, config,\ncache_prefix, system_prompt,\ntools, max_turns, use_cache)"]) --> elig{"cache_enabled?\n(use_cache=True\nand not tools)"}

    elig -- "Yes" --> hit{"load_from_cache()\n{prefix}_{sha256}.json\nexists & valid?"}
    hit -- "Hit" --> ret_cache(["Return cached response"])
    hit -- "Miss" --> retry_init
    elig -- "No (Agentic / uncached)" --> retry_init

    retry_init["attempt = 0 .. default_max_retries - 1"] --> run_async["asyncio.run(_run_tau_agent_async())\nbuild provider -> AgentHarness.prompt()"]

    subgraph harness_stream["AgentHarness Event Stream"]
        ev_loop["Consume async event"] --> ev_type{"Event type"}
        ev_type -- "ThinkingDeltaEvent" --> rec_think["Append reasoning_parts;\nstream '[Thinking]' if verbose_debug"]
        ev_type -- "TextDeltaEvent" --> rec_text["Stream '[Response]' if verbose_debug"]
        ev_type -- "ToolExecutionStartEvent" --> log_ts["Log tool name & summarised args"]
        ev_type -- "ToolExecutionEndEvent" --> log_te["Log tool status & result char length"]
        ev_type -- "MessageEndEvent\n(AssistantMessage)" --> log_u["Log native Usage (input/output/\nreasoning/cost) & timing"]
        log_u --> is_err{"stop_reason\n== 'error'?"}
        is_err -- "Yes" --> raise_err["Raise RuntimeError"]
        is_err -- "No" --> keep_msg["Record last_assistant_message"]
    end

    run_async --> ev_loop
    keep_msg --> cleanup["finally: await provider.aclose()\n_clean_response_text(final_text,\nstrip_thinking=True)"]
    cleanup --> non_empty{"Cleaned text\nnon-empty?"}

    non_empty -- "Yes" --> save_chk{"cache_enabled?"}
    save_chk -- "Yes" --> save_c["save_to_cache()\nwrite JSON {prompt, response}"]
    save_c --> ret_ok(["Return response_text"])
    save_chk -- "No" --> ret_ok

    raise_err --> retry_chk
    non_empty -- "No (empty response)" --> retry_chk{"More retry\nattempts left?"}
    retry_chk -- "Yes" --> sleep["sleep(default_retry_delay_seconds)"]
    sleep --> run_async
    retry_chk -- "No" --> term{"terminate_on_api_failure\nis True?"}
    term -- "Yes" --> exit_fail(["Fatal: sys.exit(1)"])
    term -- "No" --> ret_none(["Return None"])
```

### Defensive Response Cleanup

`_clean_response_text()` strips residual reasoning blocks and chat-template
delimiters that local models sometimes leak into regular text deltas:

- `<think>...</think>` blocks and stray `<think>` / `</think>` tags
- `<|channel>thought...<channel|>` and `<|channel|>thought...<|channel|>` blocks
- Leaked template markers (`<end_of_turn>`, `<start_of_turn>`, `<bos>`, `<eos>`,
  and channel tags)

## 3. Agentic Fiction Loop & Basic Memory MCP Tools

When `api_settings.enable_memory_tools` is `true` (default), fiction generation
opens a single per-run `BasicMemoryMcpSession` (over `stdio` via the
MIT-licensed `mcp` client SDK) and runs two agentic Tau sessions per chapter
(plus an optional periodic consolidation pass):

1. **Chapter Writing (`generate_fiction_chapter`)**: Equips `AgentHarness` with
   5 **read-only** `bm_*` tools (`execution_mode="parallel"`), capped at
   `api_settings.max_turns` (default `8`).
2. **Continuity Sync (`BookMemoryStore.update_book_memory_after_chapter`)**:
   Equips `AgentHarness` with the 5 read tools plus 3 **sequential** write tools
   (`bm_write` guarded by the semantic Create Gate, `bm_edit`, and
   `merge_memory_notes`), capped at `max(api_settings.max_turns, 12)` turns.
3. **Periodic Consolidation (`BookMemoryStore.run_consolidation_pass`)**: Every
   `memory_consolidation_interval` chapters (default `10`) and on completion,
   reviews shortlisted near-duplicate pairs surfaced via `bm_search` and merges
   confirmed semantic duplicates via `merge_memory_notes`.

```mermaid
sequenceDiagram
    participant Orch as Orchestrator
    participant Fic as generators/fiction.py
    participant Store as memory/book_memory.py
    participant Harn as tau_agent.AgentHarness
    participant LLM as LLM Provider
    participant Bridge as llm/memory_tools.py
    participant BM as basic-memory MCP (stdio)

    Note over Orch,BM: Phase A — Single-Pass Chapter Writing (Read-Only bm_* Tools)
    Orch->>Fic: generate_fiction_chapter(summaries, outline, book_memory)
    Fic->>Bridge: create_memory_read_tools(book_memory)
    Fic->>Harn: call_llm_api(prompt, tools=read_tools, use_cache=False)
    Harn->>LLM: System + chapter prompt + 5 read bm_* tool schemas
    loop Up to max_turns (default 8)
        LLM-->>Harn: ToolCall (bm_search / bm_context / bm_read / bm_find / bm_list)
        Harn->>Bridge: execute() [parallel, injects project="universe"]
        Bridge->>BM: MCP call_tool over stdio (background loop thread)
        BM-->>Bridge: Markdown / JSON graph result
        Bridge-->>Harn: AgentToolResult
        Harn->>LLM: Tool result message
    end
    LLM-->>Harn: Final chapter Markdown prose
    Harn-->>Fic: Cleaned chapter prose
    Fic-->>Orch: final_content
    Orch->>Store: save_chapter_prose() & save_chapter_summary()

    Note over Orch,BM: Phase B — Post-Chapter Continuity Sync (Read + Guarded Write Tools)
    Orch->>Store: update_book_memory_after_chapter(title, final_content, chapter_num)
    Store->>Bridge: create_memory_read_tools() + create_memory_write_tools()
    Store->>Harn: call_llm_api(prompt, tools=read+write, max_turns>=12, use_cache=False)
    Harn->>LLM: Continuity editor prompt + taxonomy + overviews + chapter text
    loop Up to max(max_turns, 12)
        LLM-->>Harn: ToolCall (bm_edit / bm_write / merge_memory_notes)
        Harn->>Bridge: execute() [sequential, Create Gate & archive guard]
        Bridge->>BM: MCP call_tool over stdio
        BM-->>Bridge: Updated note / JSON confirmation
        Bridge-->>Harn: AgentToolResult (or DUPLICATE_REDIRECT / POSSIBLE_DUPLICATE_FOUND)
        Harn->>LLM: Tool result message
    end
    LLM-->>Harn: One-sentence confirmation
    Harn-->>Store: Final text + stats dict
    alt total mutations == 0 and legacy Markdown markers present
        Store->>Store: Fallback _apply_markdown_updates()
    end
```

### Curated Basic Memory Tool Catalogue

`src/llm/memory_tools.py` discovers tool schemas from MCP `list_tools()`, strips
hidden project-scoping parameters (`project`, `projects`, `all_projects`),
normalises Pydantic `anyOf`/`$defs` unions for local OpenAI-compatible tool
callers (`llama.cpp`), and injects `project="universe"` automatically.
Destructive or administrative MCP tools (`bm_delete`, `bm_move`, `bm_project_*`,
`bm_man`) are never exposed to the LLM.

| Tool Name            | Mode               | Behaviour                                                                                                |
| -------------------- | ------------------ | -------------------------------------------------------------------------------------------------------- |
| `bm_list`            | Parallel (Read)    | Lists subdirectories and notes in one vault folder.                                                      |
| `bm_find`            | Parallel (Read)    | Recursively finds notes by filename glob or YAML frontmatter filters (e.g. `type`, `tags`, `status`).    |
| `bm_search`          | Parallel (Read)    | Ranked hybrid (vector + SQLite FTS5) or text search across the vault with tag/type/path filters.         |
| `bm_read`            | Parallel (Read)    | Reads a note by path, permalink, `memory://` URL, or title (with section/line/token slicing).            |
| `bm_context`         | Parallel (Read)    | Traverses `[[WikiLink]]` relations and observations 1–5 hops outward from a note.                        |
| `bm_write`           | Sequential (Write) | Creates or replaces a note, guarded by cross-book archive protection and the Layer 2 Create Gate.        |
| `bm_edit`            | Sequential (Write) | Incrementally appends, replaces sections, or updates frontmatter (`aliases`, `tags`), archive-protected. |
| `merge_memory_notes` | Sequential (Write) | Deterministically merges duplicate notes (aliases, tags, observations, relations) and rewrites links.    |

### Static Fallback When Tools Are Disabled

If `api_settings.enable_memory_tools` is `false`:

1. `generate_fiction_chapter()` calls
   `BookMemoryStore.retrieve_chapter_context()`, which queries `bm_search` and
   1-hop `bm_context` programmatically and injects the retrieved dossiers into a
   single-turn cached prompt.
2. `update_book_memory_after_chapter()` sends a single-turn cached prompt
   requesting `--- CHARACTERS UPDATE ---` / `--- LOCATIONS UPDATE ---` Markdown
   blocks and persists them via `BookMemoryStore.upsert_entity()`.

## 4. Vault Isolation, Autocategorisation & Three-Layer Entity Resolution

Every backing directory (automatic
`<base_memory_dir>/<model_slug>/<topic_slug>/` or explicit shared-universe
`api_settings.memory_dir`) stores its own `.basic-memory/config.json`,
`memory.db`, and `run.lock` (advisory PID lock) and never reads or modifies
`~/.basic-memory/`.

- **Two-tier vault namespace**: Shared universe concepts (`taxonomy.md`,
  `characters/`, `locations/`, and genre categories) live at the vault root,
  while each book's registry (`book.md`), `overview/`, `chapters/` summaries,
  and `manuscript/` prose checkpoints are isolated under `books/<book_slug>/`.
- **Autocategorisation & faceted tagging**: On a fresh vault,
  `generate_universe_taxonomy()` asks the LLM to propose 2–5 genre-appropriate
  categories beyond core `characters/` and `locations/` and records them in
  `taxonomy.md`. Pre-existing vaults inherit `taxonomy.md` or auto-discover
  their existing folders. Freeform faceted `tags` (affiliations, status, arcs,
  book provenance) are stored in YAML frontmatter and inline `#tags`.
- **Three-layer semantic entity resolution**:
  1. **Layer 1 (`aliases` + search-before-write)**: Every note maintains a YAML
     `aliases` list; the continuity editor searches before creating notes and
     records nicknames/paraphrases under `aliases`.
  2. **Layer 2 (`bm_write` Create Gate)**: New-note writes are intercepted by
     `src/llm/memory_tools.py`. Exact, canonicalised, or alias matches trigger a
     hard `DUPLICATE_REDIRECT` to `bm_edit`. Semantic/FTS near-matches trigger a
     `POSSIBLE_DUPLICATE_FOUND` soft refusal inside the same turn listing
     candidate summaries so the LLM can either edit the existing note or re-call
     `bm_write(..., confirm_new=true)`.
  3. **Layer 3 (`merge_memory_notes` + consolidation)**: Handles mid-story
     identity reveals and multi-book drift by merging aliases, tags,
     observations, and relations, rewriting `[[WikiLinks]]` across referencing
     notes, and removing the superseded file.
