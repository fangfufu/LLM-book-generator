# Book Generation Control Flow

All book generation is coordinated by `src/orchestrator.py`. Execution begins
with a shared bootstrap phase (`run_generation_process`) that validates the LLM
provider, prepares topic-scoped directories, fills in any omitted metadata, and
classifies the book as fiction or non-fiction before dispatching to one of two
dedicated pipelines:

1. **Fiction pipeline** (`run_generation_process_fiction`): plot-first,
   scratchpad-backed, resumable per chapter, with optional agentic tool use.
2. **Non-fiction pipeline** (`run_generation_process_non_fiction`): two-pass
   structure-first generation where chapter summaries drive auxiliary matter and
   cross-chapter section breakdowns.

## 1. Master Orchestration & Metadata Bootstrap

`run_generation_process(config_path)` resolves configuration defaults and
missing metadata in a strict dependency order (for example, `main_topic` must
exist before `cache_dir`, `setting`, `author_name`, `writing_tone`, and
`book_title` can be derived).

```mermaid
flowchart TD
    start(["Start: run_generation_process(config_path)"]) --> load_cfg["Load config.yaml\n(src.config.load_config)"]
    load_cfg --> verify{"verify_provider_connection()\nvalid config, keys &\nlocal server probe?"}
    verify -- "No (ValueError / RuntimeError)" --> exit_prov(["Fatal: sys.exit(1)"])
    verify -- "Yes" --> mk_out["Create output_dir &\nbase_cache_dir"]

    mk_out --> has_topic{"main_topic\nconfigured?"}
    has_topic -- "No" --> gen_topic["generate_random_topic()\n(uses random_topic_seed or\n15 RandomWords)"]
    gen_topic --> topic_ok{"Topic\ngenerated?"}
    topic_ok -- "No" --> exit_topic(["Fatal: sys.exit(1)"])
    topic_ok -- "Yes" --> dirs
    has_topic -- "Yes" --> dirs

    dirs["Compute topic- & model-scoped dirs:\ncache_dir, scratchpad_dir,\nequation_image_dir"] --> has_set{"setting\nconfigured?"}
    has_set -- "No" --> gen_set["generate_setting()\n(fallback placeholder on failure)"]
    has_set -- "Yes" --> author_check
    gen_set --> author_check

    author_check{"Author name &\ngender provided?"}
    author_check -- "Neither" --> gen_both["generate_random_gender()\n-> generate_random_name()"]
    author_check -- "Gender only" --> gen_name["generate_random_name(gender)"]
    author_check -- "Name only" --> det_gender["determine_gender_from_name()\n(fallback: 'other')"]
    author_check -- "Both" --> author_ok
    gen_both --> author_ok{"Name & gender\nresolved?"}
    gen_name --> author_ok
    det_gender --> author_ok
    author_ok -- "No" --> exit_author(["Fatal: sys.exit(1)"])
    author_ok -- "Yes" --> has_tone

    has_tone{"writing_tone\nconfigured?"}
    has_tone -- "No" --> gen_tone["generate_writing_tone()\n(fallback: DEFAULT_WRITING_TONE)"]
    has_tone -- "Yes" --> has_title
    gen_tone --> has_title

    has_title{"book_title\nconfigured?"}
    has_title -- "No" --> gen_title["generate_book_title()\n(exits on failure)"]
    has_title -- "Yes" --> classify
    gen_title --> classify

    classify["is_book_non_fiction()\nuses cached bool or asks LLM\n-> sets generation_params.is_fiction"]
    classify --> branch{"is_fiction\nis True?"}
    branch -- "Yes" --> fiction["run_generation_process_fiction()"]
    branch -- "No" --> non_fiction["run_generation_process_non_fiction()"]
    fiction --> done(["Log elapsed time & finish"])
    non_fiction --> done
```

### Notable Bootstrap Details

- **Pre-flight fail-fast**: `verify_provider_connection()` validates provider
  settings, checks credentials, and (for local servers) probes `/v1/models` and
  `/health` before creating any output directories or making LLM calls.
- **Directory scoping**: `cache_dir` and `scratchpad_dir` are computed
  immediately after `main_topic` is known, so all subsequent metadata calls
  (`setting`, `writing_tone`, `book_title`, `is_non_fiction`) benefit from the
  topic-specific SHA-256 prompt cache.
- **Genre classification**: If `generation_params.is_fiction` is already a
  boolean in `config.yaml`, `is_book_non_fiction()` reuses it without calling
  the LLM. Otherwise it asks the LLM for `"yes"` or `"no"` and defaults to
  fiction (`is_fiction = True`) on ambiguous or failed responses.

## 2. Fiction Pipeline Control Flow

`run_generation_process_fiction()` builds a master plot, maintains evolving
character and location dossiers in the scratchpad, writes chapters sequentially
with crash/interruption resumption, and generates front matter, back matter, and
marketing material *after* all chapters have been written so summaries reflect
the actual narrative prose rather than initial outline plans.

```mermaid
flowchart TD
    f_start(["Start: run_generation_process_fiction"]) --> story["1. generate_overall_story()\n(~2000-word master plot)"]
    story --> story_ok{"Overall story\ngenerated?"}
    story_ok -- "No" --> f_exit1(["Fatal: sys.exit(1)"])
    story_ok -- "Yes" --> pad_chk{"has_initialized_scratchpad()\ncharacter & location\nsummary.md populated?"}

    pad_chk -- "Yes (Resume)" --> load_pad["Load characters & locations\nfrom scratchpad/"]
    pad_chk -- "No (Fresh)" --> gen_chars["2. generate_character_list()\n(guided by overall_story)"]
    gen_chars --> gen_locs["3. generate_location_list()\n(deduplicated & canonicalised)"]
    gen_locs --> init_pad["init_scratchpad()\nwrite character/, location/,\nsummary.md & chapters/"]

    load_pad --> outline
    init_pad --> outline
    outline["4. generate_fiction_chapter_outline()\n(fiction_chapter_count chapters:\ntitle + initial summary)"] --> out_ok{"Chapters\nparsed?"}
    out_ok -- "No" --> f_exit2(["Fatal: sys.exit(1)"])
    out_ok -- "Yes" --> loop_start

    subgraph ch_loop["5. Sequential Chapter Loop (chapter_num = 1 .. N)"]
        loop_start["Next chapter\n(title, planned summary)"] --> resume{"load_chapter_from_scratchpad()\ncompleted chapter\nexists on disk?"}
        resume -- "Yes" --> reuse["Reuse saved prose & summary;\nappend to body_matter &\nprevious_chapters_summaries"]
        resume -- "No" --> tool_mode{"enable_scratchpad_tools\nand scratchpad_dir?"}

        tool_mode -- "Yes (Agentic)" --> write_agent["generate_fiction_chapter()\nTau AgentHarness with 6 read tools\n(use_cache=False)"]
        tool_mode -- "No (Static)" --> write_static["detect_relevant_entities()\n+ inject specific notes\n-> single-turn cached call"]

        write_agent --> save_ch["save_chapter_content()\nchapters/chapter_NN_{Title}.md\n+ store in body_matter"]
        write_static --> save_ch

        save_ch --> ch_ok{"Chapter content\nvalid?"}
        ch_ok -- "No" --> skip_upd["Log warning;\nskip summary & entity updates"]
        ch_ok -- "Yes" --> summ_ch["summarize_fiction_chapter()\n(fallback to outline summary)"]
        summ_ch --> save_sum["save_chapter_summary()\nchapters/chapter_NN_{Title}_summary.md"]
        save_sum --> upd_ent["update_scratchpad_entities()\nagentic read+write tools\n(or Markdown fallback)"]
        upd_ent --> rec_sum["Append Chapter N summary to\nprevious_chapters_summaries"]
        skip_upd --> rec_sum
        reuse --> more_ch
        rec_sum --> more_ch{"More\nchapters?"}
        more_ch -- "Yes" --> loop_start
    end

    more_ch -- "No" --> build_ctx["Combine final chapter summaries\n-> summary_context"]
    build_ctx --> ov_sum["generate_overall_summary()\n-> save_summary_to_markdown()\n({Title}_Summary.md)"]
    ov_sum --> fm["generate_front_matter()\n(subtitle, title page, copyright,\ndedication, preface, optional\nforeword & acknowledgements)"]
    fm --> bm["generate_back_matter()\n(optional multi-subsection appendix\n& about the author)"]
    bm --> blurb["generate_book_blurb()\n-> assemble_marketing_docx()\n(incl. overall_story &\nchapter_breakdown)"]
    blurb --> main_docx["assemble_docx()\n({Title}.docx)"]
    main_docx --> f_done(["Return to orchestrator"])
```

### Key Fiction Pipeline Behaviours

- **Interruption safety**: Completed chapters are saved under
  `scratchpad/.../chapters/chapter_NN_<Title>.md` alongside their `*_summary.md`
  file. Re-running the application skips already completed chapters (and also
  recognises legacy `*_pass2.md` checkpoints).
- **Rolling narrative memory**: After each chapter is written,
  `summarize_fiction_chapter()` replaces the outline's planned summary with a
  summary of what was *actually* written, and `update_scratchpad_entities()`
  updates character and location dossiers before the next chapter starts.
- **Character list override**: Note that `generate_character_list()` honours
  `generation_params.generate_character_list`. If it is explicitly `false`,
  `character/summary.md` is still initialised as a header-only file, and
  subsequent chapters can still add newly introduced characters via
  `upsert_character_note`.

## 3. Non-Fiction Pipeline Control Flow

`run_generation_process_non_fiction()` uses a two-pass strategy. **Pass 1**
produces sequential summaries for every chapter so the entire book's scope is
known up front. Front matter, back matter, and marketing files are generated
immediately after Pass 1; **Pass 2** then breaks each chapter into
non-overlapping sections and writes each section's Markdown prose.

```mermaid
flowchart TD
    nf_start(["Start: run_generation_process_non_fiction"]) --> opt_chars["generate_character_list()\n(only if explicitly enabled in config)"]
    opt_chars --> nf_outline["generate_chapter_outline()\n(numbered list of chapter titles;\nfalls back to placeholders)"]
    nf_outline --> titles_ok{"Chapter titles\nnon-empty?"}
    titles_ok -- "No" --> nf_exit(["Fatal: sys.exit(1)"])
    titles_ok -- "Yes" --> p1_loop

    subgraph pass1["Pass 1: Sequential Chapter Summaries"]
        p1_loop["Next chapter title (i = 1 .. N)"] --> p1_gen["generate_chapter_summary()\nwith previous_summaries_context\n(avoids repetition)"]
        p1_gen --> p1_valid{"Valid non-placeholder\nsummary?"}
        p1_valid -- "Yes" --> p1_append["Append to\nprevious_summaries_list"]
        p1_valid -- "No" --> p1_more
        p1_append --> p1_more{"More\nchapters?"}
        p1_more -- "Yes" --> p1_loop
    end

    p1_more -- "No" --> nf_ctx["Build summary_context\nfrom valid Pass 1 summaries"]
    nf_ctx --> nf_ov["generate_overall_summary()\n-> save_summary_to_markdown()\n({Title}_Summary.md)"]
    nf_ov --> nf_fm["generate_front_matter()\n(subtitle, copyright, dedication,\npreface, optional foreword &\nacknowledgements)"]
    nf_fm --> nf_bm["generate_back_matter()\n(optional appendix subsections\n& about the author)"]
    nf_bm --> nf_mkt["generate_book_blurb()\n-> assemble_marketing_docx()\n(overall_story=None,\nchapter_breakdown=None)"]
    nf_mkt --> p2_chap

    subgraph pass2["Pass 2: Section Titles & Body Prose"]
        p2_chap["Next chapter (i = 1 .. N)"] --> p2_sec_titles["generate_section_titles()\n(receives current summary +\nALL other chapter titles &\nsummaries to prevent overlap)"]
        p2_sec_titles --> has_secs{"Section titles\ngenerated?"}
        has_secs -- "No" --> sec_fb["Add 'Chapter Overview' using\nchapter_summary as placeholder"]
        has_secs -- "Yes" --> p2_sec_loop["For each section j = 1 .. M:\ngenerate_section_content()\n(~2000 words, Markdown + LaTeX,\ncached by chapter & section)"]
        sec_fb --> p2_more
        p2_sec_loop --> p2_more{"More\nchapters?"}
        p2_more -- "Yes" --> p2_chap
    end

    p2_more -- "No" --> nf_docx["assemble_docx()\n({Title}.docx)"]
    nf_docx --> nf_done(["Return to orchestrator"])
```

> **Implementation note:** `run_generation_process_non_fiction()` still retains
> a defensive `if is_fiction_book:` branch inside Pass 2 that would generate a
> single `"Narrative"` block per chapter if called directly with
> `is_fiction=True`. In normal execution, `run_generation_process()` routes
> fiction books to `run_generation_process_fiction()` before reaching it.

## Fiction vs. Non-Fiction Pipeline Comparison

| Aspect                        | Fiction Pipeline                                                                              | Non-Fiction Pipeline                                                       |
| ----------------------------- | --------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| Master planning artefact      | ~2,000-word `overall_story` + character & location lists                                      | Numbered chapter title outline                                             |
| Chapter structure             | Single continuous narrative block (`title: ""`) per chapter                                   | Multiple named sections (`Heading 2`) per chapter                          |
| Continuity mechanism          | Persistent scratchpad dossiers (`character/`, `location/`) + post-write chapter summaries     | Rolling Pass 1 chapter summaries injected into `generate_section_titles()` |
| Agentic Tau tool use          | Enabled by default (`enable_scratchpad_tools: true`) for chapter writing and entity updates   | Single-turn cached prompts only (`tools=None`)                             |
| Resumption after interruption | Scratchpad chapter checkpoints (`chapters/chapter_NN_*.md`) + API cache for single-turn steps | SHA-256 prompt API cache (`output/api_cache/`)                             |
| Auxiliary matter timing       | Generated **after** all chapters (uses actual post-write chapter summaries)                   | Generated **between** Pass 1 and Pass 2 (uses planned chapter summaries)   |
| Marketing DOCX extras         | Includes *Overall Story* and *Chapter Breakdown* sections                                     | Book Details, Blurb, Book Summary, and About the Author                    |

## Error Handling & Fallback Behaviour

The pipelines distinguish between **fatal structural prerequisites** (which exit
immediately with `sys.exit(1)`) and **recoverable content failures** (which
insert a placeholder or fall back to a safe default so long runs can complete):

| Stage / Failure                                                     | Behaviour                                                                                                            |
| ------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `config.yaml` missing or invalid YAML                               | Prints to `stderr` and calls `sys.exit(1)`.                                                                          |
| `verify_provider_connection()` fails                                | Logs error and calls `sys.exit(1)` before generation starts.                                                         |
| `main_topic`, `author_name`, or `book_title` cannot be resolved     | Logs critical/error message and calls `sys.exit(1)`.                                                                 |
| `overall_story` or chapter outline fails                            | Logs critical/error message and calls `sys.exit(1)`.                                                                 |
| `setting` or `writing_tone` fails                                   | Uses placeholder setting or `DEFAULT_WRITING_TONE`.                                                                  |
| `determine_gender_from_name()` fails                                | Falls back to `"other"`.                                                                                             |
| Single chapter or section fails after retries                       | Inserts a `**Content generation failed ...**` marker (and skips fiction summary/scratchpad update for that chapter). |
| Front/back matter element fails                                     | Inserts `[<Element> content generation failed.]`, which `assemble_docx()` detects and omits from the final book.     |
| Any API call exhausts retries with `terminate_on_api_failure: true` | `call_llm_api()` logs critical error and immediately calls `sys.exit(1)`.                                            |
