# Migration Plan: `tau-ai` to `pydantic-ai-slim`

**Status:** Proposal (not executed — for evaluation before committing) **Target
stack:** `pydantic-ai-slim>=2.0.0` (replacing `tau-ai>=0.4.13`) **Blast
radius:** Contained to `src/llm/`, `gui.py` labels, `pyproject.toml`, tests, and
documentation. Zero behavioural changes required in `src/generators/`,
`src/memory/`, `src/orchestrator.py`, `src/emitter/`, or `main.py`.

______________________________________________________________________

## 1. Decision Guide: Advantages vs Disadvantages

Before executing this plan, weigh the concrete trade-offs for this repository.

### Advantages of Migrating to `pydantic-ai-slim`

1. **Larger ecosystem and long-term maintenance velocity**: `pydantic-ai` is
   backed by the Pydantic team with broad adoption, rapid updates when
   OpenAI/Anthropic/Google evolve their APIs, and first-class compatibility with
   OpenTelemetry, `genai-prices`, and MCP. `tau-ai` is a smaller,
   coding-agent-focused stack with higher maintenance risk.
2. **Cleaner agent middleware via Capabilities**: Pydantic AI 2.x provides
   `AbstractCapability`, `ProcessHistory`, and `wrap_tool_execute`. This
   replaces the ad-hoc `finish_turn` + `harness.replace_messages(...)` +
   `needs_continue` restart loop in `src/llm/api.py` with composable pre-request
   history processing and non-throwing tool interception.
3. **Modular provider dependencies**:
   `pydantic-ai-slim[openai,anthropic,google]` installs only the cloud SDKs you
   choose rather than bundling every provider and observability backend.
4. **Optional path to eliminate hand-written tool schemas (Phase 2)**:
   `src/llm/book_tools.py` is currently ~1,288 lines largely because of manual
   JSON Schema dicts and boilerplate argument validation. Phase 1 preserves flat
   schemas via `Tool.from_schema(...)` for zero local-model regression, while
   unlocking an optional Phase 2 refactor to typed Pydantic models with
   `InlineDefsJsonSchemaTransformer`.
5. **First-class offline test primitives**:
   `pydantic_ai.models.function.FunctionModel` supports deterministic multi-turn
   and streaming test scripts without mocking internal HTTP layers.

### Disadvantages and Regressions to Mitigate

1. **Loss of `tau_coding` built-in conveniences (new owned code)**:
   `pydantic-ai-slim` does not ship equivalents for three `tau_coding` modules
   used today:
   - `FileCredentialStore` (`tau_credentials.json` atomic `0o600` JSON store) ->
     must be replaced by an internal `src/llm/credentials.py` (~80 lines).
   - `BUILTIN_PROVIDER_CATALOG` (28 providers, default models, and cloud
     context-window sizes) -> must be replaced by a curated internal provider
     registry in `src/llm/provider.py` (dropping Tau-only OAuth providers such
     as `openai-codex` and `github-copilot` unless implemented separately).
   - `tau_coding.context_window` token estimation and compaction prompts -> must
     be ported into an internal `src/llm/compaction.py` (~140 lines).
2. **Local-model reasoning knobs require explicit porting**: This repository
   heavily targets local `llama.cpp` and Ollama models (for example, `qwen4:Q8`
   with `thinking_format: qwen-chat-template`). `pydantic-ai-slim` does not ship
   Tau's `_apply_chat_reasoning` dialect mapping (`qwen-chat-template`, `qwen`,
   `deepseek`, `zai`, `openrouter`, `together`), so those payload rules must be
   ported to `OpenAIChatModelSettings(extra_body=...)` plus `OpenAIModelProfile`
   (`openai_chat_thinking_field`, `thinking_tags`).
3. **Local-model JSON Schema sensitivity**: Pydantic AI's default schema
   generation emits `$defs`, `$ref`, and nullable `anyOf` unions that smaller
   local models mishandle. Phase 1 must use `Tool.from_schema(...)` with the
   existing flat-primitive schemas to avoid regressions against local
   `llama.cpp` servers.
4. **Heavier transitive dependency tree**: Depending on chosen extras (`openai`,
   `anthropic`, `google`, etc.), `pydantic-ai-slim` pulls official provider
   SDKs, `pydantic-graph`, `genai-prices`, and `opentelemetry-api`, increasing
   lockfile size compared with `tau-ai`.
5. **Non-trivial rewrite and test churn**: Touches `pyproject.toml`, 4 existing
   modules + 2 new modules in `src/llm/`, `gui.py`, 5 test files (over 3,500
   lines of combined LLM/pipeline test code), and 6 documentation files—with no
   immediate user-facing feature gain on day one.

### Go / No-Go Criteria

- **Stay on `tau-ai` (No-Go)** if local `llama.cpp` / Ollama generation works
  reliably, no cloud provider is broken, and you want zero churn.
- **Execute this plan (Go)** if `tau-ai` lags behind a provider/model you need,
  breaks upstream, or you want all your Python LLM projects standardised on
  `pydantic-ai-slim` with a path to typed Pydantic tool schemas.

______________________________________________________________________

## 2. Scope, Invariants, and Non-Goals

An executing agent **must** preserve all of the following invariants:

1. **Public `src/llm` facade unchanged**: All symbols exported by
   `src/llm/__init__.py` remain importable with backward-compatible signatures
   so `src/generators/`, `src/memory/`, `src/orchestrator.py`, `src/emitter/`,
   and `main.py` require **no edits**:
   - `call_llm_api(...)`
   - `create_memory_read_tools(...)`, `create_memory_write_tools(...)`,
     `create_consolidation_tools(...)`
   - `create_architect_tools(...)`, `create_editorial_tools(...)`,
     `create_critic_tools(...)`, `create_publishing_tools(...)`,
     `create_overall_reviewer_tools(...)`, `create_global_review_tools(...)`
   - `verify_provider_connection(...)`, `detect_context_window(...)`,
     `get_available_provider_names()`, `get_configured_model_name(...)`,
     `get_credential_store(...)`, `get_resolved_context_window(...)`,
     `get_bm_tool_output_char_cap(...)`, `get_editorial_summary_window(...)`,
     `get_section_chunking_char_limit(...)`
   - `LOCAL_COMPAT_PROVIDERS`, `THINKING_LEVEL_CHOICES`,
     `THINKING_FORMAT_CHOICES`, `RunTelemetry`, `StageTelemetry`,
     `format_telemetry_summary`
2. **Backward-compatible `config.yaml` and credentials file**:
   - Every existing key under `api_settings` continues to work unchanged,
     including `credentials_file: tau_credentials.json` (keep
     `DEFAULT_CREDENTIALS_FILE = "tau_credentials.json"` or fall back to it
     seamlessly so existing user checkouts do not break).
   - Never read credentials from `~/.tau/` or any implicit home-directory store.
3. **Flat-primitive tool schemas preserved**: Every tool produced by
   `book_tools.py` and `memory_tools.py` must continue to pass
   `_has_forbidden_schema_keys(...)` (no `anyOf`, `oneOf`, `$defs`, or `$ref`).
4. **Runtime safety guarantees preserved**:
   - `max_turns: 0` maps to unlimited requests
     (`UsageLimits(request_limit=None)`, not Pydantic AI's default `50`).
   - Duplicate tool-call loop guard intercepts on the 3rd identical
     `(tool_name, sorted_args_json)` call with `"LOOP_DETECTED: ..."` without
     throwing or burning Pydantic AI retry counters.
   - 3-tier context compaction preserves exact thresholds (`>= 0.70` Tier 1
     pruning keeping last 2 turns, `>= 0.85` Tier 2 middle-history summarisation
     max 2 per run, Tier 3 read-tool gate returning
     `"CONTEXT_LIMIT_APPROACHING: ..."` for `_READ_ONLY_MEMORY_TOOLS` plus a
     single wrap-up notice).
   - Completion-check nudges run up to `max_nudges` times using
     `message_history`.
   - SHA-256 prompt cache applies only when `use_cache=True` and `not tools`.
   - Local loopback probes and local model HTTP calls bypass ambient
     `HTTP_PROXY` / `HTTPS_PROXY` (`trust_env=False`).
   - Empty local API keys omit the `Authorization` header completely.
5. **Repository coding rules**:
   - British English spelling across all new/modified prose, comments, logs, and
     new identifiers (preserve existing external API spellings).
   - Maximum 80-character line length where practical.
   - Conventional Commits with 50/72 formatting if committing step by step.
6. **Non-goals for Phase 1**:
   - Do **not** rewrite `src/memory/backend.py` (`BasicMemoryMcpSession`) onto
     `pydantic-ai-slim[mcp]`. `BookMemoryStore` calls `backend.call_tool()`
     synchronously across orchestration, checkpointing, and tests outside agent
     loops; keep `BasicMemoryMcpSession` as the vault transport.
   - Do **not** rewrite `book_tools.py` schemas into Pydantic `BaseModel`
     classes in Phase 1 (deferred to Optional Phase 2).

______________________________________________________________________

## 3. Target Architecture & Component Mapping

| Current (`tau-ai`)                                                                   | Target (`pydantic-ai-slim`)                                                                                                               | File                                                                              |
| ------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| `tau-ai>=0.4.13`                                                                     | `pydantic-ai-slim[openai,anthropic,google]>=2.0.0` (plus optional `mistral`/`groq`/`huggingface` extras if desired)                       | `pyproject.toml`                                                                  |
| `tau_coding.credentials.FileCredentialStore`                                         | Internal atomic `0o600` JSON `FileCredentialStore`                                                                                        | `src/llm/credentials.py` (new)                                                    |
| `tau_coding.context_window.*`                                                        | `ModelMessage` token estimator, Tier 1 `ToolReturnPart` pruner, and Tier 2 compaction prompt/fallback                                     | `src/llm/compaction.py` (new)                                                     |
| `tau_coding.provider_catalog` + `create_model_provider` + `OpenAICompatibleProvider` | Curated provider registry + `OpenAIChatModel` / `AnthropicModel` / `GoogleModel` + `ModelBundle` + `_apply_chat_reasoning_extra_body`     | `src/llm/provider.py`                                                             |
| `tau_agent.tools.AgentTool` / `AgentToolResult`                                      | `pydantic_ai.Tool.from_schema(...)` via `make_flat_tool(...)` helper                                                                      | `src/llm/tool_utils.py` (new), `src/llm/book_tools.py`, `src/llm/memory_tools.py` |
| `tau_agent.AgentHarness` + `before_tool_call` + `finish_turn`                        | `pydantic_ai.Agent` + `BookPipelineCapability(AbstractCapability)` (`wrap_tool_execute` + `before_model_request`) + `run_stream_events()` | `src/llm/api.py`                                                                  |
| `usage.cost.total`                                                                   | `genai_prices.calc_price(usage, model_ref=...)` with `0.0` fallback for local/unlisted models                                             | `src/llm/api.py`                                                                  |
| `tau_ai.FakeProvider` in tests                                                       | Shared `FunctionModel` scripted test helper                                                                                               | `tests/llm_test_helpers.py` (new) + 5 test modules                                |

______________________________________________________________________

## 4. Detailed Execution Plan

Execute the following steps strictly in order. Do not skip verification gates
between steps.

### Step 1: Dependencies and Standalone Helper Modules

**Files to modify/create:**

- `pyproject.toml`
- `src/llm/credentials.py` (new)
- `src/llm/compaction.py` (new)

**Instructions:**

1. Update `pyproject.toml`:

   - Replace `"tau-ai>=0.4.13"` with:
     ```toml
     "pydantic-ai-slim[openai,anthropic,google]>=2.0.0",
     ```
     *Note on provider extras:* OpenAI-compatible cloud providers (`openrouter`,
     `deepseek`, `xai`, `groq`, `cerebras`, `together`, `nvidia`, `zai`,
     `fireworks`, `moonshotai`, `huggingface`) and all local servers
     (`llama_cpp`, `ollama`, `openai_compatible`) run cleanly over the `openai`
     extra (`OpenAIChatModel` + `OpenAIProvider(base_url=...)`). Add `mistral`
     to extras if native Mistral SDK support is desired instead of Mistral's
     OpenAI-compatible endpoint (`https://api.mistral.ai/v1`).
   - Run `uv sync` to update `.venv` and `uv.lock`. Verify installed versions:
     ```bash
     uv run python -c "import pydantic_ai, genai_prices; print(pydantic_ai.__version__)"
     ```

2. Create `src/llm/credentials.py`:

   - Implement `CredentialStoreError(RuntimeError)` and `FileCredentialStore`:
     - `__init__(self, path: pathlib.Path)` — requires explicit path (never
       defaults to `~/.tau/`).
     - `get(self, name: str) -> str | None` — reads JSON object, supports both
       plain string values and legacy `{"type": "api_key", "key": "..."}` dicts
       for seamless backward compatibility with existing `tau_credentials.json`
       files.
     - `set(self, name: str, value: str) -> None` and alias
       `set_api_key(self, name: str, value: str) -> None` — validates non-empty
       trimmed name and value; writes atomically via `NamedTemporaryFile` in
       `self.path.parent`, `chmod(0o600)`, `replace(self.path)`, `chmod(0o600)`.
     - `delete(self, name: str) -> None` — pops key if present and saves.
     - `names(self, *, prefix: str | None = None) -> tuple[str, ...]`.

3. Create `src/llm/compaction.py`:

   - Define constants matching existing behaviour and tests:
     - `COMPACTION_SUMMARY_PREFIX = "Previous conversation summary:\n"`
     - `SUMMARIZATION_SYSTEM_PROMPT` (concise system prompt instructing the
       model to summarise prior research/tool calls for a book-generation agent
       without continuing the conversation).
     - `_PRUNE_MIN_CHARS = 200`
   - Implement pure functions operating on `Sequence[ModelMessage]` from
     `pydantic_ai.messages`:
     - `estimate_text_tokens(text: str) -> int`: conservative
       `max(1, len(text) // 4)` when non-empty, `0` when empty.
     - `estimate_message_tokens(message: ModelMessage) -> int`: sums overhead
       (`4`) plus token estimates for `UserPromptPart`, `SystemPromptPart`,
       `ToolReturnPart` (`tool_name` + serialised `content`), `RetryPromptPart`,
       `TextPart`, `ThinkingPart`, and `ToolCallPart` (`tool_name` +
       `args_as_json_str()`).
     - `estimate_context_tokens(*, system, messages, tools) -> int`: includes
       system prompt, all messages, and JSON schema sizes of tools.
     - `find_recent_turn_start(messages, *, keep_turns) -> int | None`:
       - Finds indices `idx > 0` where
         `isinstance(messages[idx], ModelResponse)`.
       - Keeps the last `keep_turns` responses **and** preserves message
         integrity: the returned index must be a `ModelResponse` whose preceding
         sliced messages do not leave an unmatched `ToolCallPart` without its
         `ModelRequest` of `ToolReturnPart`s.
       - Specifically, because each tool turn is a pair of
         `ModelResponse(ToolCallPart)` followed by
         `ModelRequest(ToolReturnPart)`, slicing right before a `ModelResponse`
         at `idx` guarantees that `messages[1:idx]` ends on a `ModelRequest`
         (either tool returns or user prompt) and `messages[idx:]` starts
         cleanly on a `ModelResponse`. **Verify** that `messages[0]` is always
         the initial `ModelRequest` containing the original `UserPromptPart`
         (and `SystemPromptPart` if attached).
     - `prune_old_tool_results(messages, *, keep_turns=2)` returning
       `tuple[list[ModelMessage], int, int]`:
       - For every `ModelRequest` with `0 < idx < cutoff`, inspects `parts`.
       - For any `ToolReturnPart` whose stringified `content` exceeds
         `_PRUNE_MIN_CHARS` and does not start with `"[Compacted earlier "`,
         replaces it with `dataclasses.replace(part, content=stub)` where `stub`
         is
         `f"[Compacted earlier {part.tool_name} result — re-read if needed]"`.
       - Preserves `tool_call_id`, `tool_name`, and `timestamp` intact.
       - Returns `(updated_messages, pruned_count, chars_saved)`.
     - `build_compaction_summary_prompt(messages) -> str` and deterministic
       fallback `summarize_messages_for_compaction(messages) -> str`.

**Step 1 verification:**

```bash
uv run python -c "import src.llm.credentials, src.llm.compaction"
```

______________________________________________________________________

### Step 2: Provider Catalogue, Local Reasoning Payloads, and Context Probing

**Files to modify:**

- `src/llm/provider.py`

**Instructions:**

1. Replace all `tau_ai.*` and `tau_coding.*` imports with:

   - `pydantic_ai.models.Model`
   - `pydantic_ai.models.openai.OpenAIChatModel`, `OpenAIChatModelSettings`
   - `pydantic_ai.models.anthropic.AnthropicModel`, `AnthropicModelSettings`
   - `pydantic_ai.models.google.GoogleModel`, `GoogleModelSettings`
   - `pydantic_ai.providers.openai.OpenAIProvider`
   - `pydantic_ai.providers.anthropic.AnthropicProvider`
   - `pydantic_ai.providers.google.GoogleProvider`
   - `pydantic_ai.profiles.openai.OpenAIModelProfile`
   - `pydantic_ai.capabilities.AbstractCapability`, `Thinking`
   - `pydantic_ai.settings.ModelSettings`
   - `src.llm.credentials.FileCredentialStore`

2. Define an internal `ProviderCatalogEntry` frozen dataclass and
   `BUILTIN_PROVIDER_CATALOG: tuple[ProviderCatalogEntry, ...]`:

   - Fields: `name`, `sdk` (`"openai"`, `"anthropic"`, `"google"`, or
     `"openai_compat"`), `default_model`, `base_url` (for OpenAI-compatible
     cloud endpoints), `api_key_env_vars: tuple[str, ...]`,
     `context_windows: Mapping[str, int]`, and
     `default_thinking_format: str = "openai"`.
   - Include at minimum:
     - Native SDK providers: `openai`, `anthropic`, `google`.
     - OpenAI-compatible cloud providers: `openrouter`, `deepseek`, `xai`,
       `groq`, `cerebras`, `nvidia`, `mistral`, `together`, `huggingface`,
       `fireworks`, `zai`, `moonshotai`.
   - Populate `context_windows` for major current models (including `gpt-4.1`:
     `1_047_576`, `gpt-5.4`, Claude 4.x, Gemini 2.5/3.x/4.x, DeepSeek, Qwen,
     Mistral, etc.) so `detect_context_window()` preserves offline catalogue
     lookups without network calls.
   - Keep `LOCAL_COMPAT_PROVIDERS`, `KNOWN_THINKING_LEVELS`,
     `THINKING_LEVEL_CHOICES`, and `THINKING_FORMAT_CHOICES` unchanged.

3. Port `_apply_chat_reasoning_extra_body(...)` (unit-testable pure helper):

   - Given `thinking_level: str`, `thinking_format: str`, return
     `(openai_reasoning_effort: str | None, extra_body: dict[str, Any])`:
     - `reasoning_enabled` is true when `thinking_level` is non-empty and not
       `"off"` or `"none"`.
     - `"qwen-chat-template"`: set `extra_body["chat_template_kwargs"]` to
       `{"enable_thinking": reasoning_enabled, "preserve_thinking": True}`.
     - `"qwen"`: `extra_body["enable_thinking"] = reasoning_enabled`.
     - `"deepseek"` / `"zai"`: set `extra_body["thinking"]` to
       `{"type": "enabled" if reasoning_enabled else "disabled"}`, plus
       `extra_body["reasoning_effort"] = thinking_level` when enabled.
     - `"openrouter"`: `extra_body["reasoning"] = {"effort": thinking_level}`
       when enabled.
     - `"together"`: `extra_body["reasoning"] = {"enabled": reasoning_enabled}`
       plus `extra_body["reasoning_effort"] = thinking_level` when enabled.
     - `"openai"` (default): set `openai_reasoning_effort = thinking_level` when
       enabled (map `"minimal"` / `"xhigh"` / `"max"` cleanly or pass via
       `extra_body` if outside Pydantic AI's literal type).

4. Implement `ModelBundle` dataclass returned by `build_model_provider(config)`:

   - Attributes:
     - `model: Model`
     - `model_name: str`
     - `provider_name: str`
     - `model_settings: ModelSettings`
     - `capabilities: tuple[AbstractCapability[Any], ...]`
     - `http_client: httpx.AsyncClient`
     - `config_snapshot: dict[str, Any]` (for inspecting `base_url`,
       `thinking_format`, `reasoning_effort`, `omit_authorization_header`,
       `max_tokens`, `timeout_seconds` cleanly in unit tests!)
   - Method `async def aclose(self) -> None`: closes `self.http_client`.
   - Keep the return signature of `build_model_provider(config)` as
     `tuple[ModelBundle, str]` (matching `(provider, model)` unpacking across
     callers and tests).

5. Handle local HTTP client edge cases inside `build_model_provider`:

   - Construct
     `httpx.AsyncClient(timeout=timeout_seconds, trust_env=not _is_loopback_url(base_url), event_hooks=...)`.
   - **Critical — omitting `Authorization` when no local API key is stored:**
     `openai.AsyncOpenAI` refuses an empty `api_key` unless given a placeholder,
     which causes it to send `Authorization: Bearer ...`. When
     `provider in LOCAL_COMPAT_PROVIDERS` and no key is stored:
     - Pass a placeholder `api_key="no-key"` to `OpenAIProvider(...)` /
       `AsyncOpenAI(...)`.
     - Attach an async `httpx` request hook on `http_client` that executes
       `request.headers.pop("authorization", None)` so no `Authorization` header
       ever hits `llama.cpp` or Ollama.
   - Configure `OpenAIModelProfile` for local/OpenAI-compatible models:
     ```python
     profile = OpenAIModelProfile(
         openai_chat_thinking_field="reasoning_content",
         openai_chat_send_back_thinking_parts="auto",
         thinking_tags=("<think>", "</think>"),
     )
     ```
     Pass `profile=profile` into `OpenAIChatModel(...)` so `llama.cpp` / Ollama
     / DeepSeek reasoning streams emit native `ThinkingPartDelta` events!
   - For cloud providers (`openai`, `anthropic`, `google`):
     - Resolve API key from `FileCredentialStore.get(provider)` first, then
       provider env vars (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
       `GEMINI_API_KEY` / `GOOGLE_API_KEY`). If missing, raise `RuntimeError`
       containing `"API key"` (preserving existing error assertions).
     - Map `thinking_level` to `Thinking(effort=...)` capability (when supported
       and enabled) or provider-specific `ModelSettings`, and map `max_tokens`
       and `timeout_seconds` into `ModelSettings`.
   - Keep `_probe_llama_cpp_context_window`, `_probe_ollama_context_window`,
     `detect_context_window`, `_check_local_server_reachable`,
     `verify_provider_connection`, and all dynamic budget helpers (`get_bm_*`,
     `get_editorial_summary_window`, `get_section_chunking_char_limit`) intact,
     updating only the catalogue lookup branch in `detect_context_window` to
     read from the new `BUILTIN_PROVIDER_CATALOG` (returning source
     `f"provider catalogue ({provider})"`).

______________________________________________________________________

### Step 3: Flat-Schema Tool Migration

**Files to create/modify:**

- `src/llm/tool_utils.py` (new)
- `src/llm/book_tools.py`
- `src/llm/memory_tools.py`

**Instructions:**

1. Create `src/llm/tool_utils.py`:

   - Provide `make_flat_tool(...) -> pydantic_ai.Tool[None]`:
     ```python
     def make_flat_tool(
         *,
         name: str,
         description: str,
         parameters: dict[str, Any],
         execute_fn: Callable[[Mapping[str, Any]], Awaitable[str]],
         sequential: bool = True,
     ) -> Tool[None]:
     ```
   - Wraps `execute_fn` into an `async def _runner(**kwargs: Any) -> str`
     calling `await execute_fn(kwargs)` and registers it via:
     ```python
     Tool.from_schema(
         function=_runner,
         name=name,
         description=description,
         json_schema=parameters,
         takes_ctx=False,
         sequential=sequential,
     )
     ```
   - Verify with a quick Python snippet that `Tool.from_schema` does **not**
     inject `$defs`, `$ref`, `anyOf`, or `oneOf` into
     `tool.function_schema.json_schema`.
   - Also keep `tool_parameters(tool: Tool[Any]) -> dict[str, Any]` helper
     returning `dict(tool.function_schema.json_schema)` if helpful for tests.

2. Migrate `src/llm/book_tools.py`:

   - Remove `tau_agent.*` imports.
   - Change `_tool_text(text)` and `_tool_error(message)` to return plain `str`
     instead of `AgentToolResult(content=[TextContent(...)])`.
   - Simplify inner async handlers from
     `async def _fn(_call_id, arguments, _signal=None, _on_update=None)` to
     `async def _fn(arguments: Mapping[str, Any]) -> str`.
   - Replace every `AgentTool(...)` construction with
     `make_flat_tool(..., sequential=True)`.
   - Keep every validation rule, lenient parser (`_as_str_list`,
     `_strip_chapter_prefix`), `state` dictionary key, early-finish warning,
     minor-issue auto-approval/escalation gate, and schema definition **100%
     identical**.

3. Migrate `src/llm/memory_tools.py`:

   - Remove `tau_agent.*` imports.
   - Change `MemoryToolCore` return type from `Awaitable[AgentToolResult]` to
     `Awaitable[str]`, and `_text_result` / `_error_result` to return `str`.
   - Update `_make_memory_tool(...)` to call
     `make_flat_tool(..., sequential=(execution_mode == "sequential"))`.
     - Read tools (`bm_list`, `bm_find`, `bm_search`, `bm_read`, `bm_context`)
       keep `sequential=False` (parallelisable).
     - Mutating tools (`bm_write`, `bm_edit`, `merge_memory_notes`) keep
       `sequential=True` to protect Basic Memory vault writes.
   - Keep `normalise_tool_schema`, Temporal Firewall, Layer 2 Create Gate,
     archive/lifecycle path protection, and `merge_memory_notes` untouched.

**Step 3 verification:**

```bash
uv run python -c "import src.llm.book_tools, src.llm.memory_tools"
```

______________________________________________________________________

### Step 4: Agent Runner, Capabilities, Compaction, and Telemetry

**Files to modify:**

- `src/llm/api.py`
- `src/llm/__init__.py`

**Instructions:**

1. Replace all `tau_*` imports in `src/llm/api.py` with:

   - `pydantic_ai.Agent`, `RunContext`, `Tool`, `UsageLimits`
   - `pydantic_ai.capabilities.AbstractCapability`
   - `pydantic_ai.messages` (`AgentRunResultEvent`, `FunctionToolCallEvent`,
     `FunctionToolResultEvent`, `ModelMessage`, `ModelRequest`, `ModelResponse`,
     `PartDeltaEvent`, `TextPartDelta`, `ThinkingPartDelta`, `ToolCallPart`,
     `ToolReturnPart`, `UserPromptPart`)
   - `pydantic_ai.models.Model`
   - `genai_prices.calc_price`
   - `src.llm.compaction.*`
   - `src.llm.provider.ModelBundle`, `build_model_provider`,
     `get_configured_model_name`, `get_resolved_context_window`

2. Implement `BookPipelineCapability(AbstractCapability[None])`:

   - Holds per-run mutable state: `ctx_window`, `system_prompt`, `tools`,
     `model`, `model_settings`, `call_counts`, `read_gate_active`,
     `compactions_done`, `wrap_up_notice_sent`.
   - **`wrap_tool_execute` hook**
     (`self, ctx, *, call, tool_def, args, handler`):
     - **Critical design choice:** Use `wrap_tool_execute` to return blocked
       warning strings directly as tool outputs instead of raising `ModelRetry`
       (raising `ModelRetry` increments Pydantic AI's tool retry counter and
       could raise `UnexpectedModelBehavior` during Tier 3 read gating).
     - If `self.read_gate_active` and
       `call.tool_name in _READ_ONLY_MEMORY_TOOLS`: return
       `"CONTEXT_LIMIT_APPROACHING: ..."` immediately without calling `handler`.
     - Compute `args_key = json.dumps(args, sort_keys=True, default=str)` and
       increment `self.call_counts[(call.tool_name, args_key)]`.
     - If `count >= _DUPLICATE_CALL_LIMIT` (`3`): log warning and return
       `"LOOP_DETECTED: ..."` immediately without calling `handler`.
     - Otherwise `return await handler(args)`.
   - **`before_model_request` hook** (or `ProcessHistory` capability):
     - Inspect `messages = list(request_context.messages)`.
     - Skip on initial single-message turn (`len(messages) <= 1`).
     - Compute `current_tokens`:
       - Find latest `ModelResponse` in `messages`; if its `usage.input_tokens`
         (or `usage.total_tokens`) is `> 0`, add estimated tokens of all
         messages appearing after that `ModelResponse` (the trailing
         `ToolReturnPart`s).
       - Otherwise compute `estimate_context_tokens(...)`.
     - Compute `fill_ratio = current_tokens / max(1, self.ctx_window)`.
     - If `fill_ratio < _TIER1_FILL_RATIO` (`0.70`), return unchanged.
     - **Tier 1 (`>= 0.70`):** run
       `prune_old_tool_results(messages, keep_turns=2)` and log chars saved.
     - **Tier 2 (`post_prune_ratio >= 0.85`):**
       - If `compactions_done < _MAX_COMPACTIONS_PER_SESSION` (`2`), locate
         `recent_start = find_recent_turn_start(messages, keep_turns=2)`
         (falling back to `keep_turns=1`).
       - If `recent_start is not None and recent_start > 1`: summarise
         `messages[1:recent_start]` via a lightweight summariser
         `Agent(model=self.model, instructions=SUMMARIZATION_SYSTEM_PROMPT)`
         with deterministic fallback `summarize_messages_for_compaction(...)`.
       - Replace middle history with:
         ```python
         summary_req = ModelRequest(
             parts=[UserPromptPart(content=f"{COMPACTION_SUMMARY_PREFIX}{summary_text}")]
         )
         messages = [messages[0], summary_req, *messages[recent_start:]]
         ```
       - Increment `compactions_done`. If post-compaction estimated fill ratio
         is still `>= 0.85`, set `self.read_gate_active = True`.
       - Otherwise (no splittable middle or compactions exhausted), set
         `self.read_gate_active = True`.
     - **Wrap-up notice:** If messages changed, `not wrap_up_notice_sent`, and
       the final `ModelRequest` contains a `ToolReturnPart`, append a
       `UserPromptPart` with the existing context notice to that final
       `ModelRequest` (or append a new `ModelRequest`) and set
       `wrap_up_notice_sent = True`.

3. Implement `_run_pydantic_agent_async(...)` (and keep a private compatibility
   name or update tests directly):

   - Signature matches `_run_tau_agent_async(...)`, replacing
     `provider_override: Any = None` with `model_override: Model | None = None`
     (optionally also accepting `provider_override` as a temporary alias if
     useful, though updating tests cleanly is preferred).
   - Build `bundle, model_name = build_model_provider(config)` when
     `model_override is None`; close `await bundle.aclose()` in `finally:`.
   - Construct `Agent[None, str]`:
     ```python
     agent = Agent(
         model=active_model,
         instructions=system_prompt or None,
         tools=tool_list,
         model_settings=bundle_settings,
         capabilities=[*bundle_caps, pipeline_cap],
         output_type=str,
     )
     ```
   - Set `usage_limits = UsageLimits(request_limit=max_turns)` when
     `max_turns is not None and max_turns > 0`, else
     `UsageLimits(request_limit=None)`.
   - Run the outer completion-nudge loop (`nudges_used <= max_nudges`), tracking
     `message_history: list[ModelMessage] | None = None`:
     - Stream events with:
       ```python
       async for event in agent.run_stream_events(
           current_prompt,
           message_history=message_history,
           usage_limits=usage_limits,
       ):
       ```
     - Handle events:
       - `PartDeltaEvent` with `isinstance(event.delta, ThinkingPartDelta)`:
         append `event.delta.content_delta` to `reasoning_parts`, print
         `[Thinking]` stream when `verbose_debug` is enabled.
       - `PartDeltaEvent` with `isinstance(event.delta, TextPartDelta)`: print
         `[Response]` stream when `verbose_debug` is enabled.
       - `FunctionToolCallEvent`: log `"Tool call started: %s (args: %s)"` using
         `_summarize_tool_args(event.part.args_as_dict())`; reset
         `stream_section = None`.
       - `FunctionToolResultEvent`: log `"Tool call %s: %s (result: %d chars)"`.
       - `AgentRunResultEvent`: capture `run_result = event.result`, update
         `message_history = run_result.all_messages()`.
     - After each stream finishes:
       - Record per-request / per-run telemetry from `run_result.usage()`:
         - `input_tokens = usage.input_tokens or 0`
         - `output_tokens = usage.output_tokens or 0`
         - `reasoning_tokens`: read from `usage.details` (`"thinking_tokens"` or
           `"reasoning_tokens"`, defaulting to `0`).
         - `total_tokens = usage.total_tokens or (input_tokens + output_tokens)`
         - Compute `cost` via `calc_price(usage, model_ref=model_name)` inside a
           narrow `try/except` defaulting to `0.0` for local/unlisted models.
       - If `completion_check` is set and returns a non-empty `nudge` and
         `nudges_used < max_nudges`: increment `nudges_used`, set
         `current_prompt = nudge`, and continue the loop.
       - Otherwise break.
   - Clean final text via `_clean_response_text(..., strip_thinking=True)` to
     keep `<think>` and `<|channel|>` stripping as a local-model safety net.
   - Keep `call_llm_api(...)`, prompt cache helpers (`get_cache_path`,
     `load_from_cache`, `save_to_cache`), retry loop, and
     `terminate_on_api_failure` behaviour intact.

4. Update `src/llm/__init__.py` exports if any new helpers should be exposed
   (keep `__all__` backward-compatible).

______________________________________________________________________

### Step 5: GUI & Configuration Polish

**Files to modify:**

- `gui.py`

**Instructions:**

1. Update display-only labels in `gui.py`:
   - Line ~232: `QGroupBox("Tau Backend Settings")` ->
     `QGroupBox("LLM Backend Settings")` (rename local variable `tau_group` /
     `tau_layout` to `llm_group` / `llm_layout`).
   - Line ~283: `QGroupBox("Project Credentials (tau_credentials.json)")` ->
     `QGroupBox("Project Credentials")`.
2. Do **not** alter `config.yaml` key names (`credentials_file`, `provider`,
   `thinking_level`, `thinking_format`, etc.) or `tau_credentials.example.json`
   format so existing configs remain valid.

______________________________________________________________________

### Step 6: Test Suite Migration

**Files to create/modify:**

- `tests/llm_test_helpers.py` (new)
- `tests/test_llm_api.py`
- `tests/test_book_tools.py`
- `tests/test_book_memory.py`
- `tests/test_unified_pipeline.py`
- `tests/test_tau_live_integration.py` -> rename to
  `tests/test_llm_live_integration.py`

**Instructions:**

1. Create `tests/llm_test_helpers.py`:

   - Implement a reusable `ScriptedModel` builder wrapping
     `pydantic_ai.models.function.FunctionModel` (supporting both synchronous
     `function` and streaming `stream_function` callbacks so
     `run_stream_events()` emits real `PartDeltaEvent`s including
     `ThinkingPartDelta` and `TextPartDelta`!).
   - Provide drop-in helpers matching existing test readability:
     - `text_turn(text, reasoning="", *, input_tokens=20, output_tokens=12)`
     - `tool_call_turn(tool_name, arguments, call_id="call_1", ...)` (accepting
       keyword `input_tokens=15, output_tokens=8`)
     - `error_turn(message="simulated failure")`
     - `make_scripted_model(turns)` returning
       `tuple[FunctionModel, list[list[ModelMessage]]]` (recording every
       incoming `messages` list in `calls` so tests can assert exact compaction,
       `LOOP_DETECTED`, `CONTEXT_LIMIT_APPROACHING`, and
       `COMPACTION_SUMMARY_PREFIX` presence).

2. Update `tests/test_book_tools.py`:

   - Replace `_run(self, tool, args)` with: `asyncio.run(tool.function(**args))`
     (returns `str` directly).
   - Replace `dict(tool.parameters)` in
     `test_all_tool_schemas_are_flat_primitives` with
     `dict(tool.function_schema.json_schema)`.
   - Keep every single behavioural assertion identical.

3. Update `tests/test_llm_api.py`:

   - Replace all `tau_*` imports and `FakeProvider` calls with
     `tests.llm_test_helpers`.
   - Port `test_qwen_chat_template_payload_generation` to test
     `src.llm.provider._apply_chat_reasoning_extra_body(...)`.
   - Update `test_get_credential_store_uses_project_file_not_tau_home` to test
     `src.llm.credentials.FileCredentialStore` (and assert atomic `0o600`
     permissions and legacy JSON compatibility).
   - Update `test_max_turns_zero_maps_to_unlimited_none` to assert
     `UsageLimits.request_limit is None` is passed when `max_turns == 0`.
   - Add a dedicated unit test verifying that local providers with no stored API
     key strip the `Authorization` header via the `httpx` request hook.
   - Retain all 3-tier compaction, duplicate-call loop detector, completion
     nudge, cache, retry, context-window probing, and telemetry tests.

4. Update `tests/test_book_memory.py` and `tests/test_unified_pipeline.py`:

   - Replace `FakeProvider` + `_text_stream` + `_tool_call_stream` with
     `tests.llm_test_helpers`.
   - Patch `src.llm.api.build_model_provider` to return a lightweight
     `ModelBundle` wrapping the scripted `FunctionModel`.
   - Do **not** weaken any pipeline, checkpoint, Temporal Firewall, or DOCX
     output assertion.

5. Rename and update `tests/test_tau_live_integration.py` ->
   `tests/test_llm_live_integration.py`:

   - Keep `@pytest.mark.integration` marker and `LLM_BOOK_TEST_BASE_URL` /
     `LLM_BOOK_TEST_MODEL` env vars.
   - Update `test_live_streaming_thinking_text_and_usage` to iterate
     `agent.run_stream_events(...)` and assert `thinking_deltas > 0`,
     `text_deltas > 0`, and `usage.total_tokens > 0` against live `llama.cpp`
     with `thinking_format="qwen-chat-template"`.

______________________________________________________________________

### Step 7: Documentation & Clean-Up

**Files to modify:**

- `README.md`
- `CONFIG.md`
- `docs/README.md`
- `docs/architecture.md`
- `docs/llm-and-agent-layer.md`
- `docs/testing-and-development.md`

**Instructions:**

1. Update all Tau architecture references, Mermaid diagrams, and module tables
   to describe the `pydantic-ai-slim` stack (`Agent`, `BookPipelineCapability`,
   `Tool.from_schema`, `OpenAIChatModel`, `FileCredentialStore`,
   `src/llm/compaction.py`).
2. Update `docs/testing-and-development.md` reference from
   `tests/test_tau_live_integration.py` to `tests/test_llm_live_integration.py`.
3. Verify zero leftover runtime `tau` imports exist:
   ```bash
   grep -rn "tau_ai\|tau_agent\|tau_coding" src/ tests/ gui.py main.py
   ```
   (Expected output: empty, exit code 1.)

______________________________________________________________________

### Step 8: Full Verification Gate

Run all quality gates configured in `prek.toml` and `pyproject.toml`:

```bash
uv run pytest
uv run pyright
uv run prek run --all-files
```

If a local `llama.cpp` server (e.g. `qwen4:Q8` at `http://localhost:11434/v1`)
is running, also execute the opt-in live integration suite to confirm thinking
deltas, flat tool schemas, and Basic Memory edits work end-to-end:

```bash
uv run pytest -m integration -v
```

Confirm specifically during the live integration run that:

1. `chat_template_kwargs` (`enable_thinking=True`, `preserve_thinking=True`)
   reaches `llama.cpp` and produces non-zero `ThinkingPartDelta` events.
2. No `Authorization` header is sent when no local API key is stored.
3. Multi-turn `bm_list` + `bm_edit` tool calls succeed without schema errors.

______________________________________________________________________

## 5. Known Pitfalls for the Executing Agent

1. **Default `request_limit=50` trap**: Pydantic AI defaults
   `UsageLimits(request_limit=50)`. When `api_settings.max_turns == 0`, you
   **must** pass `UsageLimits(request_limit=None)` explicitly, otherwise long
   research or editorial runs will abort with `UsageLimitExceeded`.
2. **Do not raise `ModelRetry` for loop/read-gate guards**: `ModelRetry` counts
   against Pydantic AI's per-tool `max_retries` (default 1) and will crash the
   run if a model attempts two blocked reads under Tier 3 pressure. Intercept
   inside `wrap_tool_execute` and return the warning string directly so it
   behaves identically to Tau's non-throwing tool result.
3. **`ToolCallPart` / `ToolReturnPart` pairing during compaction**: OpenAI,
   Anthropic, and Google reject histories where a `ModelResponse` containing a
   `ToolCallPart` is not immediately followed by a `ModelRequest` containing the
   matching `ToolReturnPart` (same `tool_call_id`), or where an orphaned
   `ToolReturnPart` appears without its `ToolCallPart`. Always keep
   `tool_call_id` intact in Tier 1 pruning, and slice Tier 2 middle history only
   at `ModelResponse` boundaries so every surviving `ModelResponse` retains its
   paired tool returns.
4. **Local `Authorization` header omission**: `openai.AsyncOpenAI` injects
   `Authorization: Bearer <key>` automatically. Use an `httpx.AsyncClient`
   request event hook to strip `authorization` when
   `provider in LOCAL_COMPAT_PROVIDERS` and no key is configured.
5. **Async client teardown inside `asyncio.run()`**: `call_llm_api()` is
   synchronous and calls `asyncio.run(...)` per attempt. Create the
   `httpx.AsyncClient` inside the async coroutine (or close it in `finally:`
   before `asyncio.run()` returns) so connections are not bound to a closed
   event loop across retries.
6. **`genai-prices` unknown local models**: Calling
   `calc_price(usage, model_ref="qwen4:Q8")` will fail to match a cloud pricing
   entry. Wrap `calc_price` in a narrow `try/except` returning `0.0` so local
   runs never fail telemetry recording.
7. **Sequential tool execution for vault writes**: Pass `sequential=True` to
   `Tool.from_schema(...)` for all `book_tools.py` tools and for `bm_write`,
   `bm_edit`, and `merge_memory_notes` in `memory_tools.py` so parallel tool
   calls cannot race on `BookMemoryStore` mutations.

______________________________________________________________________

## 6. Optional Phase 2 (Post-Migration Follow-Up)

Only consider these improvements **after** Phase 1 is merged and verified on
live local models:

1. **Typed Pydantic models in `src/llm/book_tools.py`**: Replace hand-written
   schema dicts with Pydantic `BaseModel` input specs using `BeforeValidator`
   for forgiving string-to-list coercion (preserving `_as_str_list` and
   `"title: brief"` resilience) and configure `InlineDefsJsonSchemaTransformer`
   on local `OpenAIModelProfile` so emitted schemas remain flat for `llama.cpp`
   / Ollama.
2. **Typed `output_type` for terminal-action stages**: Evaluate whether stages
   with a single terminal tool (`Critic`, `Overall Reviewer`, `Global Reviewer`)
   benefit from Pydantic AI's native `output_type` validation instead of
   closure-captured `state` dicts + `completion_check` nudges.
3. **Structured OpenTelemetry export**: Optionally expose an opt-in
   `debug_options.enable_otel` toggle leveraging Pydantic AI's built-in
   `Agent.instrument_all()` instrumentation.
