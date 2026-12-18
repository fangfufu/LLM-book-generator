# LLM & Agent Layer

The LLM runtime in [src/llm/](../src/llm/__init__.py) wraps `pydantic-ai-slim`
to expose unified streaming, reasoning capture, credentials management, dynamic
context-window budgeting, and MCP tools.

## Provider Setup & Dynamic Context Budgeting

Implemented in [src/llm/provider.py](../src/llm/provider.py):

- **Credential Storage**: Uses the internal `FileCredentialStore`
  ([src/llm/credentials.py](../src/llm/credentials.py)) pointing at
  `api_settings.credentials_file` (default `tau_credentials.json`). Keys are
  written atomically with `0o600` permissions; the user's home directory is
  never read implicitly.
- **Local Loopback Proxy Bypass**: `verify_provider_connection()` and
  `/v1/models` probes bypass ambient `HTTP_PROXY` / `HTTPS_PROXY` environment
  variables (`trust_env=False`) for `localhost`, `127.0.0.1`, and `::1`. Local
  model HTTP calls omit the `Authorization` header entirely when no local API
  key is stored.
- **Dynamic Context-Window Detection**: When `api_settings.context_window == 0`,
  `detect_context_window()` queries:
  1. `/v1/models` or `/api/show` on local OpenAI-compatible servers
     (`llama.cpp`, Ollama, LM Studio, vLLM) with an explicit `5.0s` timeout.
  2. The built-in provider catalogue in `provider.py` (`context_windows`).
  3. Safe fallback `32768` tokens (`DEFAULT_CONTEXT_WINDOW_FALLBACK`).
- **Derived Budgets**: Tool output cap (`~4%` of window, clamped `2000–24000`
  chars), chunking threshold (`~35%` of window in chars), and rolling editorial
  summary window size (`3–8` chapters) scale automatically with the resolved
  context window.

## Agent Loop, Guards & 3-Tier Context Compaction

Implemented in [src/llm/api.py](../src/llm/api.py) (`call_llm_api`,
`_run_pydantic_agent_async`, and `BookPipelineCapability`):

```mermaid
flowchart TD
    Start["Prompt -> pydantic_ai.Agent"] --> Turn["Model request & tool calls"]
    Turn --> Before["wrap_tool_execute guard"]
    Before -- "Same call >= 3 times" --> LoopErr["Return LOOP_DETECTED tool output"]
    Before -- "Read gate active" --> ReadErr["Return CONTEXT_LIMIT_APPROACHING"]
    Before -- "Allowed" --> Exec["Execute flat-schema Tool"]
    Exec --> PH["process_history check (fill = tokens / ctx_window)"]
    PH -- "< 70%" --> Continue["Next request or complete"]
    PH -- ">= 70% (Tier 1)" --> T1["Prune oldest tool outputs to [Compacted ...]"]
    PH -- ">= 85% (Tier 2)" --> T2["Summarise middle history via summariser Agent"]
    PH -- ">= 85% post-compact or >= 2 compactions (Tier 3)" --> T3["Activate read gate + wrap-up notice"]
    Continue --> DoneCheck{"completion_check()"}
    DoneCheck -- "Missing required tool call" --> Nudge["Inject nudge up to max_nudges"]
    DoneCheck -- "OK" --> Return["Return cleaned response"]
```

- **Open-Ended Turn Budgets**: `api_settings.max_turns: 0` passes
  `UsageLimits(request_limit=None)` to the agent (never Pydantic AI's default
  `50`), relying on the duplicate-call loop detector (`LOOP_DETECTED` after 3
  identical tool/argument pairs) and the Tier 3 read gate instead of arbitrary
  turn cutoffs. Guard strings are returned directly as tool outputs from
  `wrap_tool_execute` so no retry counters are burned.
- **Deterministic Tool Completion Nudges**: Stages requiring structured tool
  commits (`Architect`, `Editorial`, `Critic`, `Publishing Planner`) supply a
  `completion_check` closure; omitting the terminal tool triggers up to
  `max_nudges` reminder turns.
- **Channel Tag Stripping**: `_clean_response_text()` removes `<think>` and
  `<|channel|>` blocks while keeping structured reasoning deltas isolated for
  `debug_options.verbose_debug`.

## Agent Tools Inventory

### Basic Memory Tools (`src/llm/memory_tools.py`)

- Wraps `bm_list`, `bm_find`, `bm_search`, `bm_read`, `bm_context` (read-only
  set, parallelisable) plus `bm_write`, `bm_edit`, and `merge_memory_notes`
  (write set, `sequential=True` to protect vault mutations).
- Tools are built as flat-schema `pydantic_ai.Tool`s via `make_flat_tool(...)` /
  `Tool.from_schema(...)` in [src/llm/tool_utils.py](../src/llm/tool_utils.py).
- `normalise_tool_schema()` flattens `$defs`, `$ref`, and nullable `anyOf`
  unions into flat primitive JSON Schema so local models (`llama.cpp`, Ollama)
  emit valid arguments reliably.
- `bm_write` enforces **Layer 2 Create Gate**: deterministic canonical/alias
  redirect (`DUPLICATE_REDIRECT`) followed by semantic overlap soft refusal
  (`SIMILAR_NOTE_FOUND`, bypassable only with `confirm_new: true`).

### Action Tools (`src/llm/book_tools.py`)

- Architect: `define_taxonomy`, `save_book_blueprint`
- Editorial Director: `plan_next_chapter`, `finish_book`
- Critic: `submit_critique` (carries deterministic LaTeX error gate and
  anti-nitpick auto-approval)
- Publishing Planner: `set_book_structure`, `set_publishing_plan`

## Stage Telemetry (`src/llm/telemetry.py`)

Every `call_llm_api()` invocation accumulates `calls`, `input_tokens`,
`output_tokens`, `reasoning_tokens`, `total_tokens`, `cost`, and
`duration_seconds` per stage (`architect`, `editorial`, `writer`, `critic`,
`reviser`, `summary`, `continuity`, `consolidation`, `publishing`, `general`),
plus Critic `approvals`, `revisions`, and `auto_approvals` counters. Summaries
are logged at completion and persisted inside `book.md` and `_Marketing.docx`.
