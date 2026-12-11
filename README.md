# LLM Book Generator 📚🤖

LLM Book Generator is a powerful Python-based command-line tool that automates
the creation of entire books, from initial concept to a fully formatted DOCX
manuscript. It leverages Large Language Models (LLMs) through the Hugging Face
[Tau](https://github.com/huggingface/tau) agent framework to generate diverse
content, including titles, chapter outlines, detailed section text, front and
back matter, and even marketing materials.

## Features

- **Tau Agent Framework:** Agentic single-pass fiction chapter generation with
  Basic Memory MCP tools, powered by `tau-ai`.
- **Multi-Provider Support:** Local llama.cpp / Ollama servers plus 28+ cloud
  providers (OpenAI, Anthropic, Google, DeepSeek, OpenRouter, Hugging Face,
  Mistral, Groq, ...) via Tau's built-in provider catalogue.
- **Thinking Models:** Native reasoning support (e.g. Qwen
  `chat_template_kwargs` on llama.cpp) with configurable thinking level.
- **Basic Memory Knowledge Graph:** Per-book or shared-universe Obsidian-ready
  Markdown vaults with LLM autocategorisation (`taxonomy.md`), faceted tags,
  semantic search, graph traversal, and three-layer duplicate resolution.
- **Comprehensive Content Generation:** Creates everything from titles and
  chapter outlines to front and back matter.
- **LaTeX Math Rendering:** Converts LaTeX math expressions into high-quality
  images.
- **Advanced DOCX Styling:** Produces professionally formatted DOCX files with
  customisable styles.
- **Intelligent Caching:** Caches LLM responses to speed up subsequent runs.
- **Flexible Configuration:** Uses a `config.yaml` file for easy customisation,
  plus a GUI for non-interactive setup.

## Getting Started

### Prerequisites

- Python 3.12+
- [Basic Memory](https://github.com/basicmachines-co/basic-memory) (`>= 1.0`)
  for fiction continuity (`uv tool install basic-memory`, or auto-invoked via
  `uvx basic-memory`).
- A LaTeX distribution (e.g., [MiKTeX](https://miktex.org/),
  [MacTeX](https://www.tug.org/mactex/),
  [TeX Live](https://www.tug.org/texlive/))
- A running [llama.cpp server](https://github.com/ggerganov/llama.cpp) instance
  (`llama-server`) for the default local setup, or an API key for a cloud
  provider.

### Installation

1. **Clone the repository:**

   ```bash
   git clone <repository-url>
   cd <repository-directory>
   ```

2. **Install dependencies:**

   ```bash
   pip install .
   # Or with uv:
   uv sync
   ```

   For fiction generation, ensure
   [Basic Memory](https://github.com/basicmachines-co/basic-memory) (`>= 1.0`)
   is available on `PATH` (`uv tool install basic-memory`) or let the generator
   invoke it automatically via `uvx basic-memory`.

3. **Set up credentials (Optional — only needed for cloud providers):**

   Copy the example credentials file in the project root and add your API keys:

   ```bash
   cp tau_credentials.example.json tau_credentials.json
   ```

   The file `tau_credentials.json` is gitignored and is the only place API keys
   are stored (never in `config.yaml`). Local llama.cpp / Ollama servers need no
   keys by default.

## How to Run

1. **Configure your book:** Edit the `config.yaml` file to define your book's
   topic, author, style, provider, and other parameters. For a detailed
   explanation of all the available options, see [CONFIG.md](CONFIG.md).

2. **Run the script:**

   ```bash
   # Command-line mode (default config.yaml)
   python main.py --cli

   # Command-line mode with a custom configuration file
   python main.py --cli --config /path/to/my_config.yaml

   # Command-line mode sharing a universe vault across multiple books
   python main.py --cli --memory-dir output/universes/my_universe

   # GUI mode
   python main.py
   ```

   The generated book and marketing materials will be saved in the directory
   specified in `config.yaml` (default is `"output"`). By default, each fiction
   book gets an isolated Basic Memory vault under `output/memory/`; passing
   `--memory-dir` (or setting `api_settings.memory_dir`) lets multiple books
   share one Obsidian-ready universe vault while keeping each book's outline and
   chapters separated under `books/<book_slug>/`.

## Documentation

Detailed technical documentation and architecture diagrams live in
[docs/README.md](docs/README.md):

- [System Architecture](docs/architecture.md) — layered architecture, module
  dependencies, CLI/GUI execution, and workspace layout.
- [Book Generation Control Flow](docs/book-generation-flow.md) — master
  bootstrap, fiction and non-fiction pipelines, resumption, and fallbacks.
- [LLM, Tau Agent & Basic Memory](docs/llm-and-agent-layer.md) — provider
  resolution, caching, retries, Basic Memory MCP tools, autocategorisation, and
  three-layer entity resolution.
- [Document Processing & DOCX Pipeline](docs/document-pipeline.md) — Markdown to
  HTML conversion, LaTeX math rendering, and Word section assembly.
- [Testing & Development](docs/testing-and-development.md) — unit tests with
  `FakeProvider`, live integration tests, `prek` hooks, and conventions.

## Troubleshooting

- **LaTeX Math Rendering Issues:** Ensure your LaTeX distribution is installed
  correctly and accessible from your system's PATH.
- **API Errors:** For local providers, ensure your llama.cpp server is running
  and accessible (default: `http://localhost:11434/v1`). For cloud providers,
  ensure the matching API key is stored in `tau_credentials.json` (the GUI's
  *Project Credentials* panel can save and delete keys).
- **Basic Memory Issues:** Verify `basic-memory --version` reports `1.0.0` or
  newer (or ensure `uvx` is on `PATH`). You can also set
  `api_settings.basic_memory_command` explicitly in `config.yaml`. If a run was
  interrupted abruptly and left a stale `.basic-memory/run.lock`, the next run
  clears dead-PID locks automatically.
- **File Permissions:** Make sure the script has write access to the output,
  memory, and cache directories.

## Contributing

Contributions are welcome! Please feel free to submit a pull request or open an
issue.

## License

This project is licensed under GPLv3. See the [LICENSE](LICENSE) file for
details.
