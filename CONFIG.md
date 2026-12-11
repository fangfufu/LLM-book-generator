# Configuration (`config.yaml`)

The behaviour of AI Book Weaver is primarily controlled by the `config.yaml`
file. Below is an overview of its main sections and common options.

- **`api_settings`**: Configures the LLM provider (via the Tau framework),
  credentials, agentic behaviour, and caching.

  - `provider`: The model provider to use. Local OpenAI-compatible servers use
    `"llama_cpp"` (default), `"ollama"`, or `"openai_compatible"`. Any of the
    28+ built-in Tau catalog providers can also be used (e.g. `"openai"`,
    `"anthropic"`, `"google"`, `"deepseek"`, `"openrouter"`, `"huggingface"`,
    `"mistral"`, `"groq"`, ...).
  - `model`: Model identifier, e.g. `"qwen4:Q8"` for a local llama.cpp server.
    For catalog providers this may be any model ID (unknown IDs are accepted and
    passed through).
  - `credentials_file`: Path to the project credentials JSON file (default:
    `"tau_credentials.json"`). Relative paths resolve against the project root.
    Copy `tau_credentials.example.json` to this file and fill in the keys for
    the cloud providers you want to use. API keys are never stored in
    `config.yaml`, and `~/.tau/` is never read implicitly.
  - `base_url`: Base URL of the OpenAI-compatible server. Required for local
    providers (default: `http://localhost:11434/v1`); bare host URLs such as
    `http://localhost:11434` automatically get `/v1` appended. Optional for
    catalog providers (their catalog default is used unless overridden).
  - `thinking_level`: Reasoning effort for thinking-capable models: `""` or
    `"off"` disables thinking; otherwise one of `"minimal"`, `"low"`,
    `"medium"`, `"high"`, `"xhigh"`.
  - `thinking_format`: How thinking is signalled to the provider. Use
    `"qwen-chat-template"` for llama.cpp-served Qwen models (sends
    `chat_template_kwargs: {"enable_thinking": true, "preserve_thinking": true}`);
    `"openai"` (default) is suitable for most providers. Other supported
    formats: `"qwen"`, `"deepseek"`, `"zai"`, `"openrouter"`, `"together"`.
  - `max_tokens`: (Optional) Maximum response tokens. Omit (or set `0`) to use
    the provider default.
  - `max_turns`: Maximum number of agent turns for agentic (tool-using) runs
    (default: `8`).
  - `enable_memory_tools`: (Boolean, default: `true`) Equips fiction chapter
    generation and post-chapter continuity updates with curated Basic Memory
    `AgentTool`s (`bm_list`, `bm_find`, `bm_search`, `bm_read`, `bm_context`,
    plus `bm_write`, `bm_edit`, and `merge_memory_notes` during updates). Legacy
    `enable_scratchpad_tools` is accepted with a deprecation warning.
  - `timeout_seconds`: Request timeout in seconds (default: `180`).
  - `base_cache_dir`: Path for API call caching (default: `"output/api_cache"`).
  - `base_memory_dir`: Root directory for automatic per-book Basic Memory vaults
    (`<base_memory_dir>/<model_slug>/<topic_slug>/`, default:
    `"output/memory"`). Legacy `base_scratchpad_dir` is accepted with a
    deprecation warning.
  - `memory_dir`: (Optional, default: `""`) Explicit Basic Memory backing
    directory overriding `<base_memory_dir>/<model_slug>/<topic_slug>/`. Set
    this to the same folder across multiple books (or pass `--memory-dir` on the
    CLI) so sequels and companion novels share one evolving universe vault while
    keeping per-book outlines and checkpoints isolated under
    `books/<book_slug>/`.
  - `basic_memory_command`: (Optional, default: `""`) Command used to run Basic
    Memory (`>= 1.0`). When empty, auto-detects `bm` or `basic-memory` on
    `PATH`, falling back to `uvx basic-memory`.
  - `memory_semantic_search`: (Boolean, default: `true`) Enables hybrid vector
    and SQLite FTS5 search in Basic Memory (powering semantic retrieval and the
    Create Gate duplicate check), falling back gracefully to FTS5 offline.
  - `memory_consolidation_interval`: (Integer, default: `10`) Runs a lightweight
    near-duplicate consolidation pass every N chapters and at book completion.
    Set `0` to disable periodic consolidation.
  - `default_max_retries`, `default_retry_delay_seconds`: Global retry defaults
    for API calls.
  - `terminate_on_api_failure`: (Boolean, default: `false`) Exit the program
    instead of continuing after all retries are exhausted.

  > Note: sampling parameters such as temperature, context window, and token
  > limits are configured server-side on `llama-server`, not in this file.

- **`generation_params`**: Controls the content and structure of the book.

  - `main_topic`: (Optional) If empty, a random topic is generated.
  - `random_topic_seed`: (Optional) Seed for random topic generation.
  - `setting`: (Optional) Book's setting. Auto-generated if empty.
  - `author_name`: (Optional) Auto-generated if empty.
  - `author_gender`: (Optional) `male`, `female`, `other`. Determined or
    randomized if empty.
  - `writing_tone`: (Optional) E.g., `"academic, informative, yet engaging"`.
    Auto-generated if empty.
  - `book_title`: (Optional) Auto-generated if empty.
  - `book_subtitle`: (Optional) Auto-generated if empty.
  - `length_modifier`: (Optional) Adverb like `"very"`, `"moderately"` to
    influence summary/outline length.
  - `num_chapters_fallback`: Default number of chapters if outline generation
    fails.
  - `generate_character_list`: (Optional, boolean) `true` to force, `false` to
    disable. If unset, generated for fiction.
  - `generate_foreword`: (Optional, boolean, default: `true`).
  - `generate_acknowledgements`: (Optional, boolean, default: `true`).
  - `generate_appendix`: (Optional, boolean, default: `true`).
  - `include_about_author_in_main_book`: (Optional, boolean, default: `true`).

- **`style_params`**: Defines the appearance of the output DOCX.

  - `font_name`: Default `"Times New Roman"`.
  - `font_size`: Default `12` (points).
  - `page_size_preset`: `"6x9"` (inches) or `"A4"`.
  - `margins_mm`: `top`, `bottom`, `left` (outside), `right` (inside), `gutter`.
  - `inline_math_height_multiplier`: For scaling inline math images (default:
    `1.05`).
  - `display_math_height_inches`: Default height for display math images
    (default: `0.375`).
  - `inline_math_vertical_offset_half_points`: Fine-tunes vertical alignment of
    inline math (default: `-4`).

- **`output_dir`**: Directory for the generated book files (default:
  `"output"`).

- **`debug_options`**:

  - `verbose_debug`: `true` or `false`. Enables detailed LLM call logging and
    streams thinking/response deltas to the console.
  - `save_intermediate_html`: `true` to save the HTML output from Markdown
    conversion (useful for debugging formatting issues).
  - `log_output_path`: (Optional) Path for saving file logs (e.g.,
    `"output/logs/book.log"`).

**Example `config.yaml` Snippet (local llama.cpp with Qwen thinking):**

```yaml
api_settings:
  provider: llama_cpp
  model: qwen4:Q8
  credentials_file: tau_credentials.json
  base_url: http://localhost:11434/v1
  thinking_level: low
  thinking_format: qwen-chat-template
  # max_tokens: 16384
  max_turns: 8
  enable_memory_tools: true
  timeout_seconds: 180
  default_max_retries: 10
  default_retry_delay_seconds: 5
  terminate_on_api_failure: false
  base_cache_dir: output/api_cache   # Cache stored here
  base_memory_dir: output/memory     # Automatic per-book vaults live here
  memory_dir: ''                     # Optional shared-universe backing dir
  basic_memory_command: ''           # Auto-detect bm / basic-memory / uvx
  memory_semantic_search: true
  memory_consolidation_interval: 10

generation_params:
  # main_topic: "The Secret Life of Urban Foxes" # Leave empty to auto-generate
  # author_name: "Willow Whisperwind" # Leave empty to auto-generate
  length_modifier: concise
  generate_character_list: true # Example for a fictional book

style_params:
  font_name: Garamond
  font_size: 11.5
  page_size_preset: 6x9
  margins_mm:
    top: 19
    bottom: 25
    left: 13  # Outside margin
    right: 19 # Inside margin (for binding)
    gutter: 6 # Space for binding

output_dir: my_books   # Output files will go here

debug_options:
  verbose_debug: true
  save_intermediate_html: true
  log_output_path: output/logs/book.log
```

**Example (cloud provider via Tau catalog):**

```yaml
api_settings:
  provider: anthropic
  model: claude-sonnet-4-6
  credentials_file: tau_credentials.json
  thinking_level: medium
```

Store the matching API key in `tau_credentials.json`:

```json
{
  "anthropic": "sk-ant-your-key"
}
```

## Shared-Universe Multi-Book Usage

By default (`memory_dir: ''`), each fiction book receives an isolated Basic
Memory vault at `<base_memory_dir>/<model_slug>/<topic_slug>/`. To generate
sequels or companion books inside one evolving universe:

1. Point `api_settings.memory_dir` to a shared directory (or pass
   `--memory-dir /path/to/universe` on the CLI, or select it with **Browse...**
   in the GUI).
2. Run Book 1, then change `generation_params.main_topic` (and optionally
   `book_title` / `setting`) for Book 2 while keeping `memory_dir` unchanged.
3. Book 2 inherits `taxonomy.md`, `characters/`, `locations/`, genre folders,
   and Book 1's synopsis (`books/<book_1_slug>/book.md`), while storing its own
   outline, chapter summaries, and resumption checkpoints separately under
   `books/<book_2_slug>/`. API prompt caches remain isolated per topic under
   `base_cache_dir`.
