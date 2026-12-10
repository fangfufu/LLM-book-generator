# LLM Backend, Tau Agent Loop & Continuity Scratchpad

All model interactions pass through `src/llm/`, which wraps the Hugging Face
**Tau** framework (`tau-ai`, `tau-agent`, `tau-coding`). This layer provides
unified access to both local OpenAI-compatible servers and 28+ cloud providers,
deterministic prompt caching, streaming telemetry, and scoped scratchpad tools
for fiction continuity.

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

## 3. Agentic Fiction Loop & Scratchpad Tools

When `api_settings.enable_scratchpad_tools` is `true` (default), fiction
generation uses two agentic Tau sessions per chapter:

1. **Chapter Writing (`generate_fiction_chapter`)**: Equips `AgentHarness` with
   6 **read-only** tools (`execution_mode="parallel"`), capped at
   `api_settings.max_turns` (default `8`).
2. **Continuity Update (`update_scratchpad_entities`)**: Equips `AgentHarness`
   with all 6 read tools plus 2 **write** tools (`execution_mode="sequential"`),
   capped at `max(api_settings.max_turns, 12)` turns.

```mermaid
sequenceDiagram
    participant Orch as Orchestrator
    participant Fic as generators/fiction.py
    participant Pad as generators/scratchpad.py
    participant Harn as tau_agent.AgentHarness
    participant LLM as LLM Provider
    participant Tools as Scoped Scratchpad Tools

    Note over Orch,Tools: Phase A — Single-Pass Chapter Writing (Read-Only Tools)
    Orch->>Fic: generate_fiction_chapter(summaries, outline, scratchpad_dir)
    Fic->>Tools: create_scratchpad_read_tools(scratchpad_dir)
    Fic->>Harn: call_llm_api(prompt, tools=read_tools, use_cache=False)
    Harn->>LLM: System + chapter prompt + 6 read tool schemas
    loop Up to max_turns (default 8)
        LLM-->>Harn: ToolCall (e.g. read_character_note / read_location_note)
        Harn->>Tools: execute() [parallel]
        Tools->>Pad: find_existing_*_file() & read markdown
        Pad-->>Tools: Dossier markdown text
        Tools-->>Harn: AgentToolResult
        Harn->>LLM: Tool result message
    end
    LLM-->>Harn: Final chapter Markdown prose
    Harn-->>Fic: Cleaned chapter prose
    Fic-->>Orch: final_content
    Orch->>Pad: save_chapter_content() & save_chapter_summary()

    Note over Orch,Tools: Phase B — Post-Chapter Continuity Sync (Read + Write Tools)
    Orch->>Pad: update_scratchpad_entities(chapter_title, final_content, chapter_num)
    Pad->>Tools: create_scratchpad_read_tools() + create_scratchpad_write_tools()
    Pad->>Harn: call_llm_api(prompt, tools=read+write, max_turns>=12, use_cache=False)
    Harn->>LLM: Continuity editor prompt + chapter text + 8 tool schemas
    loop Up to max(max_turns, 12)
        LLM-->>Harn: ToolCall (upsert_character_note / upsert_location_note)
        Harn->>Tools: execute() [sequential]
        Tools->>Pad: upsert_character_entity() / upsert_location_entity()
        Pad-->>Tools: Updated dossier + synced summary.md (stats++)
        Tools-->>Harn: Confirmation AgentToolResult
        Harn->>LLM: Tool result message
    end
    LLM-->>Harn: One-sentence confirmation
    Harn-->>Pad: Final text + stats dict
    alt stats total == 0 and legacy Markdown markers present
        Pad->>Pad: Fallback _apply_scratchpad_updates()
    end
```

### Scoped Scratchpad Tool Catalogue

All tools created in `src/llm/tools.py` are strictly bound to their
`scratchpad_dir`—there is no arbitrary filesystem access.

| Tool Name                | Mode               | Parameters                            | Behaviour                                                                          |
| ------------------------ | ------------------ | ------------------------------------- | ---------------------------------------------------------------------------------- |
| `list_characters`        | Parallel (Read)    | none                                  | Returns `character/summary.md` (or available filenames).                           |
| `read_character_note`    | Parallel (Read)    | `name: string`                        | Reads one character's full Markdown dossier.                                       |
| `list_locations`         | Parallel (Read)    | none                                  | Returns `location/summary.md` (or available filenames).                            |
| `read_location_note`     | Parallel (Read)    | `name: string`                        | Reads one location's full Markdown dossier.                                        |
| `list_chapter_summaries` | Parallel (Read)    | none                                  | Lists saved chapter numbers and titles from `chapters/`.                           |
| `read_chapter_summary`   | Parallel (Read)    | `chapter_num: integer`                | Reads `chapter_<NN>_*_summary.md` for a prior chapter.                             |
| `upsert_character_note`  | Sequential (Write) | `name`, `summary`, `development_note` | Updates or creates character dossier and syncs `character/summary.md`.             |
| `upsert_location_note`   | Sequential (Write) | `name`, `summary`, `development_note` | Canonicalises name, updates/creates location dossier, syncs `location/summary.md`. |

### Static Fallback When Tools Are Disabled

If `api_settings.enable_scratchpad_tools` is `false`:

1. `generate_fiction_chapter()` runs `detect_relevant_entities()` over the
   chapter title and summary (matching full names, normalised location keys, or
   tokens longer than 3 characters, falling back to the first 4 characters and
   first 3 locations if none match), statically injects those dossiers into a
   single-turn cached prompt, and caches the chapter response.
2. `update_scratchpad_entities()` sends a single-turn cached prompt requesting
   `--- CHARACTERS UPDATE ---` / `--- LOCATIONS UPDATE ---` Markdown blocks and
   applies them via `_apply_scratchpad_updates()`.

## 4. Scratchpad Persistence & Entity Deduplication

`src/generators/scratchpad.py` maintains three subdirectories under
`<base_scratchpad_dir>/<model_slug>/<topic_slug>/`:

- `character/summary.md` + `<Character_Name>.md`: Each dossier stores
  `## Short Summary` (updated in place) and `## Story Developments` (prepended
  with `- **Chapter N:** ...` entries on every update).
- `location/summary.md` + `<Location_Name>.md`: Same structure, with extra
  canonicalisation to prevent duplicates such as `"The Whitehall Bunker"`,
  `"whitehall_bunker"`, and `"Whitehall Bunker (Sub-level)"`.
- `chapters/chapter_<NN>_<Title>.md` + `chapter_<NN>_<Title>_summary.md`:
  Chapter completion checkpoints enabling safe resumption after interruptions.

### 6-Stage Location Matching (`find_existing_location_file`)

To avoid fragmenting a single place across multiple files, location lookups
check existing files in six escalating stages before creating a new dossier:

1. Exact sanitised filename (`<safe_name>.md`).
2. Canonical Title-Case sanitised filename (`title_case_location_name`, which
   strips leading articles `"The"`, `"A"`, `"An"` while preserving uppercase
   acronyms such as `MI6`, `UK`, `HQ`).
3. Normalised key match across existing filename stems
   (`normalize_location_key`).
4. Normalised key match against the `# Heading` inside each Markdown file.
5. Parenthetical suffix stripping on the query (e.g. matching `"Tower (East)"`
   to `"Tower"`).
6. Parenthetical suffix stripping on existing filenames (matching `"Tower"` to
   `"Tower (East)"`).
