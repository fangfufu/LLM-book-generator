# Configuration Guide

All generation, API, Basic Memory, styling, and diagnostic settings live in
[config.yaml](config.yaml) and are validated on startup by
[src/config.py](src/config.py) (`load_config` /
`normalise_and_validate_config`). Note that there is no static fiction toggle:
domain, narrative/technical voice, chapter layout (`continuous` vs `sectioned`),
and copyright posture are inferred dynamically by the agents from `main_topic`
and `book_instructions`.

## 1. Top-Level & Generation Parameters (`generation_params`)

| Key                          | Type / Default                      | Behaviour                                                                                                            |
| ---------------------------- | ----------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `output_dir`                 | string / `"output/generated_books"` | Base directory for `.docx`, `_Marketing.docx`, `.md`, and `_Summary.md`.                                             |
| `author_name`                | string / `""`                       | Pen/author name. Auto-generated when blank.                                                                          |
| `author_gender`              | string / `""`                       | Used to tailor "About the Author" prose (`male`, `female`, `other`). Inferred when blank.                            |
| `main_topic`                 | string / `""`                       | Core premise or subject. If blank with one in-progress book in `memory_dir`, auto-resumes; otherwise auto-generated. |
| `book_instructions`          | string / `""`                       | Freeform guidance for genre, audience, formatting, Parts, or shared-universe role (for example prequel/sequel).      |
| `book_title`                 | string / `""`                       | Fixed title constraint. Blank lets the Architect choose the title.                                                   |
| `book_subtitle`              | string / `""`                       | Fixed subtitle constraint. Blank lets Stage 3A choose the subtitle.                                                  |
| `setting`                    | string / `""`                       | World, era, or disciplinary context. Blank lets the Architect determine it.                                          |
| `writing_tone`               | string / `""`                       | Prose style/register. Blank lets the Architect tailor the tone.                                                      |
| `random_topic_seed`          | string / `""`                       | Optional keyword biasing auto-topic generation when `main_topic` is blank.                                           |
| `target_chapters`            | int >= 0 / `0`                      | Soft chapter target (`0` lets the Editorial Director pace open-endedly).                                             |
| `max_chapters`               | int >= 1 / `60`                     | Hard safety ceiling (`effective_max_chapters = max(target_chapters, max_chapters)`).                                 |
| `target_words_per_chapter`   | int >= 0 / `2000`                   | Soft per-chapter word budget (`0` lets the agent pace freely).                                                       |
| `max_revision_rounds`        | int >= 0 / `3`                      | Maximum Critic-driven revision passes per chapter (`0` skips Critique).                                              |
| `max_minor_issues`           | int >= 0 / `3`                      | Maximum acceptable minor review points before revision is required.                                                  |
| `enable_global_review`       | bool / `true`                       | Run post-generation Global Manuscript Review before summary, publishing, and marketing blurb.                        |
| `max_global_review_chapters` | int >= 0 / `5`                      | Maximum distinct chapters revised during Global Review (`0` runs review-only without prose edits).                   |

### Tri-State Matter Controls (`front_matter` & `back_matter`)

Every toggle accepts `"auto"` (agent decides in Stage 3A), `true` (always
include; also accepts `"include"`/`"yes"`), or `false` (always exclude; also
accepts `"exclude"`/`"no"`).

- `front_matter`: `table_of_contents`, `dedication`, `foreword`, `preface`,
  `acknowledgements`. (Title page and copyright notice are always included, with
  `copyright_mode` chosen between `fiction`, `non_fiction`, and `hybrid`.)
- `back_matter`: `appendix`, `glossary`, `bibliography`, `about_the_author`.
  When `about_the_author` is `false`, the biography is omitted from the main
  `.docx` and `.md` while still generated for `_Marketing.docx`.

### Deprecated Legacy Keys

Legacy keys from earlier single-mode schemas (`is_fiction`,
`fiction_chapter_count`, `generate_character_list`, `length_modifier`,
`num_chapter_fallback`, `num_chapters_fallback`,
`num_sections_per_chapter_fallback`, `generate_foreword`,
`generate_acknowledgements`, `generate_appendix`,
`include_about_author_in_main_book`, `api_settings.enable_memory_tools`,
`api_settings.enable_scratchpad_tools`, `api_settings.base_scratchpad_dir`,
`api_settings.llama_cpp`) emit startup warnings and are ignored.

## 2. API, Agent & Memory Settings (`api_settings`)

| Key                             | Type / Default                       | Behaviour                                                                                                                    |
| ------------------------------- | ------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------- |
| `provider`                      | string / `"llama_cpp"`               | LLM provider (`llama_cpp`, `ollama`, `lmstudio`, `vllm`, `openai`, `anthropic`, `google`, `openrouter`, `groq`, etc.).       |
| `model`                         | string / `"qwen4:Q8"`                | Model identifier passed to the selected provider.                                                                            |
| `credentials_file`              | string / `"tau_credentials.json"`    | Internal `FileCredentialStore` path managed via CLI or GUI **Save Key**.                                                     |
| `base_url`                      | string / `http://localhost:11434/v1` | OpenAI-compatible base URL for local servers (loopback hosts bypass system HTTP proxies).                                    |
| `thinking_level`                | string / `"low"`                     | Reasoning effort (`none`, `low`, `medium`, `high`).                                                                          |
| `thinking_format`               | string / `"qwen-chat-template"`      | Extra template parameters (`qwen-chat-template`, `deepseek`, etc.).                                                          |
| `max_turns`                     | int >= 0 / `0`                       | Agent loop turn cap (`0` disables artificial cap; duplicate-call loop guard still protects against stalls).                  |
| `context_window`                | int >= 0 / `0`                       | Context budget in tokens (`0` probes `/v1/models` and the built-in provider catalogue dynamically, falling back to `32768`). |
| `max_tokens`                    | int / omitted                        | Optional per-call output token cap.                                                                                          |
| `timeout_seconds`               | number / `180`                       | HTTP request timeout per call.                                                                                               |
| `default_max_retries`           | int / `10`                           | Retry count with backoff on transient failures.                                                                              |
| `default_retry_delay_seconds`   | number / `5`                         | Base delay between retries.                                                                                                  |
| `terminate_on_api_failure`      | bool / `false`                       | Abort generation when an API call exhausts retries instead of continuing.                                                    |
| `base_cache_dir`                | string / `"output/api_cache"`        | Cache directory and per-run `equation_images/` scratch workspace.                                                            |
| `base_memory_dir`               | string / `"output/memory"`           | Root directory for automatic per-book vaults and shared FastEmbed cache.                                                     |
| `memory_dir`                    | string / `""`                        | Explicit Basic Memory vault path to reuse across shared-universe books (overridden by `--memory-dir`).                       |
| `basic_memory_command`          | string / `""`                        | Custom Basic Memory executable override (defaults to `basic-memory` or `uvx basic-memory`).                                  |
| `memory_semantic_search`        | bool / `true`                        | Enables hybrid semantic + lexical search and deduplication via FastEmbed.                                                    |
| `memory_consolidation_interval` | int >= 0 / `10`                      | Chapters between Layer 3 duplicate consolidation passes (`0` disables scheduled passes).                                     |

## 3. Styling & Diagnostics (`style_params`, `debug_options`)

- **`style_params`**: `font_name`, `font_size`, `page_size_preset` (`6x9`,
  `5.5x8.5`, `8.5x11`, `a4`), `margins_mm` (`top`, `bottom`, `right`, `left`,
  `gutter`), `inline_math_height_multiplier`, `display_math_height_inches`,
  `inline_math_vertical_offset_half_points`.
- **`debug_options`**: `verbose_debug` (streams `[Thinking]` / `[Response]` in
  console), `save_intermediate_html` (writes debug HTML to
  `<cache_dir>/debug_html/`), `log_output_path`.
