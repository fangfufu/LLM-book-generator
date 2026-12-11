"""
Per-book and shared-universe Basic Memory store for fiction generation.

Replaces the legacy custom scratchpad with a Basic Memory (>= 1.0) knowledge
graph supporting:

- Automatic per-book vaults (``<base_memory_dir>/<model>/<topic>/``) and
  optional explicit shared-universe backing directories (``memory_dir``).
- Two-tier vault layout separating shared universe concepts (``taxonomy.md``,
  ``characters/``, ``locations/``, and LLM-proposed genre categories) from
  per-book artefacts under ``books/<book_slug>/``.
- Three-layer semantic entity resolution (YAML ``aliases``, semantic candidate
  lookup for the ``bm_write`` Create Gate, and deterministic ``merge_notes``
  consolidation with ``[[WikiLink]]`` rewriting).
"""

from __future__ import annotations

import hashlib
import logging
import pathlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import yaml

from src.llm.api import call_llm_api
from src.llm.provider import get_configured_model_name
from src.memory.backend import (
    CONFIG_DIR_NAME,
    BasicMemoryMcpSession,
    MemoryBackend,
    PROJECT_NAME,
)
from src.utils import sanitize_filename

TAXONOMY_PATH = "taxonomy.md"
DEFAULT_BASE_MEMORY_DIR = "output/memory"
DEFAULT_SIMILARITY_THRESHOLD = 0.55
DEFAULT_CONSOLIDATION_INTERVAL = 10


@dataclass(frozen=True, slots=True)
class CategorySpec:
    """One category in the universe taxonomy (folder + note type)."""

    folder: str
    note_type: str
    description: str
    example_tags: tuple[str, ...] = ()


CORE_CATEGORIES: tuple[CategorySpec, ...] = (
    CategorySpec(
        folder="characters",
        note_type="character",
        description="Named individuals, protagonists, antagonists, and allies.",
        example_tags=("character", "active", "protagonist", "antagonist"),
    ),
    CategorySpec(
        folder="locations",
        note_type="location",
        description="Physical settings, buildings, landmarks, and regions.",
        example_tags=("location", "setting"),
    ),
)


@dataclass(frozen=True, slots=True)
class NoteRecord:
    """Indexed summary of one universe-level note for resolution & overviews."""

    file_path: str
    title: str
    note_type: str
    summary: str
    aliases: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DuplicateCandidate:
    """Potential semantic or lexical duplicate surfaced by the Create Gate."""

    file_path: str
    title: str
    summary: str
    aliases: tuple[str, ...]
    score: float
    reason: str


# ---------------------------------------------------------------------------
# Configuration, slug, and canonical key helpers
# ---------------------------------------------------------------------------


def compute_book_slug(main_topic: str) -> str:
    """Computes a deterministic directory slug from ``main_topic``."""
    topic = str(main_topic or "untitled_topic")
    sanitised = sanitize_filename(topic, 64)
    digest = hashlib.sha1(topic.encode("utf-8")).hexdigest()[:8]
    return f"{sanitised}_{digest}"


def is_memory_tools_enabled(config: Mapping[str, Any]) -> bool:
    """
    Returns whether agentic Basic Memory tools are enabled.

    Falls back to legacy ``enable_scratchpad_tools`` with a deprecation warning
    when ``enable_memory_tools`` is absent.
    """
    api_settings = config.get("api_settings", {})
    if not isinstance(api_settings, Mapping):
        return True
    if "enable_memory_tools" in api_settings:
        return bool(api_settings["enable_memory_tools"])
    if "enable_scratchpad_tools" in api_settings:
        logging.warning(
            "api_settings.enable_scratchpad_tools is deprecated; "
            "use api_settings.enable_memory_tools instead."
        )
        return bool(api_settings["enable_scratchpad_tools"])
    return True


def is_semantic_search_enabled(config: Mapping[str, Any]) -> bool:
    """Returns whether hybrid semantic search is enabled (default ``True``)."""
    api_settings = config.get("api_settings", {})
    if not isinstance(api_settings, Mapping):
        return True
    return bool(api_settings.get("memory_semantic_search", True))


def get_consolidation_interval(config: Mapping[str, Any]) -> int:
    """Returns chapter interval for periodic duplicate consolidation (0=off)."""
    api_settings = config.get("api_settings", {})
    if not isinstance(api_settings, Mapping):
        return DEFAULT_CONSOLIDATION_INTERVAL
    raw = api_settings.get(
        "memory_consolidation_interval", DEFAULT_CONSOLIDATION_INTERVAL
    )
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return DEFAULT_CONSOLIDATION_INTERVAL


def _get_base_memory_dir(config: Mapping[str, Any]) -> pathlib.Path:
    api_settings = config.get("api_settings", {})
    if not isinstance(api_settings, Mapping):
        api_settings = {}

    base = api_settings.get("base_memory_dir") or config.get("base_memory_dir")
    if not base:
        legacy = (
            api_settings.get("base_scratchpad_dir")
            or config.get("base_scratchpad_dir")
            or config.get("scratchpad_dir")
        )
        if legacy:
            logging.warning(
                "base_scratchpad_dir is deprecated; "
                "use api_settings.base_memory_dir instead."
            )
            base = legacy
    return pathlib.Path(str(base or DEFAULT_BASE_MEMORY_DIR)).expanduser()


def resolve_embedding_cache_dir(config: Mapping[str, Any]) -> pathlib.Path:
    """Returns a shared FastEmbed cache directory under ``base_memory_dir``."""
    return _get_base_memory_dir(config).resolve() / ".fastembed_cache"


def resolve_memory_dir(
    config: dict[str, Any],
    *,
    memory_dir_override: str | pathlib.Path | None = None,
) -> pathlib.Path:
    """
    Resolves and creates the Basic Memory backing vault directory.

    Precedence:
    1. Explicit ``memory_dir_override`` (for example ``--memory-dir`` CLI flag)
    2. ``config['memory_dir_resolved']`` (already resolved in this run)
    3. ``api_settings.memory_dir`` (explicit shared-universe backing directory)
    4. Automatic per-book directory:
       ``<base_memory_dir>/<sanitised_model>/<book_slug>``
    """
    if memory_dir_override is not None and str(memory_dir_override).strip():
        resolved = pathlib.Path(str(memory_dir_override).strip()).expanduser().resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        config["memory_dir"] = str(resolved)
        config["memory_dir_resolved"] = resolved
        return resolved

    existing = config.get("memory_dir_resolved")
    if isinstance(existing, pathlib.Path):
        existing.mkdir(parents=True, exist_ok=True)
        return existing

    api_settings = config.get("api_settings", {})
    explicit = (
        str(api_settings.get("memory_dir") or "").strip()
        if isinstance(api_settings, Mapping)
        else ""
    )
    if explicit:
        resolved = pathlib.Path(explicit).expanduser().resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        config["memory_dir"] = str(resolved)
        config["memory_dir_resolved"] = resolved
        return resolved

    generation_params = config.get("generation_params", {})
    main_topic = (
        generation_params.get("main_topic", "untitled_topic")
        if isinstance(generation_params, Mapping)
        else "untitled_topic"
    )
    book_slug = compute_book_slug(str(main_topic))
    model_name = get_configured_model_name(dict(config))
    sanitised_model = sanitize_filename(model_name, 30)

    resolved = (_get_base_memory_dir(config) / sanitised_model / book_slug).resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    config["memory_dir"] = str(resolved)
    config["memory_dir_resolved"] = resolved
    return resolved


def normalise_entity_key(name: str, *, strip_articles: bool = False) -> str:
    """Normalises an entity name or filename stem into a canonical lookup key."""
    if not name:
        return ""
    text = re.sub(r"\.md$", "", str(name).strip(), flags=re.IGNORECASE)
    text = text.strip("*_`'\"")
    text = re.sub(r"[_\-/]+", " ", text)
    text = re.sub(r"[.,;:!?'\"`\(\)\[\]\{\}]", "", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    if strip_articles:
        stripped = re.sub(r"^(?:the|a|an)\s+", "", text)
        if stripped:
            return stripped.strip()
    return text


def normalise_location_key(name: str) -> str:
    """Normalises a location name, stripping leading articles and punctuation."""
    return normalise_entity_key(name, strip_articles=True)


def canonicalise_location_name(name: str) -> str:
    """Returns a clean display name for a location without leading articles."""
    if not name:
        return ""
    text = re.sub(r"\.md$", "", str(name).strip(), flags=re.IGNORECASE)
    text = text.strip("*_`'\"")
    match = re.match(r"^(?:the|a|an)[_\s]+(.+)$", text, flags=re.IGNORECASE)
    if match and match.group(1).strip():
        text = match.group(1).strip()
    text = re.sub(r"_+", " ", text).strip()
    return re.sub(r"\s+", " ", text)


def title_case_location_name(name: str) -> str:
    """Formats a location name into Title Case, preserving acronyms (MI6)."""
    cleaned = canonicalise_location_name(name)
    formatted_words: list[str] = []
    for word in cleaned.split(" "):
        if not word:
            continue
        if word.isupper() and len(word) > 1:
            formatted_words.append(word)
        else:
            formatted_words.append(word[:1].upper() + word[1:])
    return " ".join(formatted_words)


def slugify_category(name: str) -> str:
    """Normalises a category name into a lowercase kebab-case folder slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s\-_]+", "", str(name or "")).strip()
    slug = re.sub(r"[\s_]+", "-", cleaned).strip("-").lower()
    return slug or "misc"


def _singularise_type(folder: str) -> str:
    slug = slugify_category(folder)
    if slug.endswith("ies") and len(slug) > 4:
        return slug[:-3] + "y"
    if slug.endswith("s") and not slug.endswith("ss") and len(slug) > 2:
        return slug[:-1]
    return slug


# ---------------------------------------------------------------------------
# Markdown frontmatter & rendering helpers
# ---------------------------------------------------------------------------


def split_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    """Splits YAML frontmatter and Markdown body from a note string."""
    if raw.startswith("---\n") or raw.startswith("---\r\n"):
        lines = raw.splitlines(keepends=True)
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                fm_text = "".join(lines[1:idx])
                body = "".join(lines[idx + 1 :]).lstrip("\r\n")
                try:
                    parsed = yaml.safe_load(fm_text)
                except yaml.YAMLError:
                    parsed = None
                if isinstance(parsed, dict):
                    return parsed, body
                return {}, body
    return {}, raw


def render_markdown_note(frontmatter: Mapping[str, Any], body: str) -> str:
    """Serialises YAML frontmatter and Markdown body into a complete note."""
    if not frontmatter:
        return body
    fm_yaml = yaml.safe_dump(
        dict(frontmatter), sort_keys=False, allow_unicode=True
    ).strip()
    return f"---\n{fm_yaml}\n---\n\n{body.lstrip()}"


def extract_note_summary(frontmatter: Mapping[str, Any], body: str) -> str:
    """Extracts a concise 1-2 sentence summary from frontmatter or body."""
    fm_summary = str(frontmatter.get("summary") or "").strip()
    if fm_summary:
        return fm_summary
    match = re.search(r"##\s*(?:Short\s+)?Summary\s*\n+([^\n#]+)", body, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    for line in body.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith(("#", "-", "*")):
            return stripped[:240]
    return ""


def _normalise_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [p.strip() for p in value.split(",") if p.strip()]
    return []


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(item.strip())
    return out


def render_entity_note(
    name: str,
    note_type: str,
    summary: str,
    *,
    tags: list[str] | None = None,
    aliases: list[str] | None = None,
    initial_observation: str = "",
    relations: list[str] | None = None,
) -> str:
    """Renders a canonical Basic Memory concept note with observations/links."""
    clean_tags = _dedupe_preserve_order([note_type, *(tags or [])])
    clean_aliases = _dedupe_preserve_order(list(aliases or []))
    frontmatter: dict[str, Any] = {
        "title": name,
        "type": note_type,
        "aliases": clean_aliases,
        "tags": clean_tags,
        "summary": summary,
    }
    obs_lines = [f"- [summary] {summary} #{slugify_category(note_type)}"]
    if initial_observation:
        obs_lines.append(initial_observation)
    rel_lines = [r for r in (relations or []) if r.strip()]
    relations_section = (
        "## Relations\n" + "\n".join(rel_lines) + "\n"
        if rel_lines
        else "## Relations\n"
    )

    body = (
        f"# {name}\n\n"
        f"## Summary\n{summary}\n\n"
        f"## Observations\n" + "\n".join(obs_lines) + "\n\n"
        f"{relations_section}"
    )
    return render_markdown_note(frontmatter, body)


def render_taxonomy_markdown(categories: list[CategorySpec]) -> str:
    """Serialises the universe taxonomy into ``taxonomy.md``."""
    frontmatter: dict[str, Any] = {
        "title": "Universe Taxonomy",
        "type": "taxonomy",
        "tags": ["taxonomy", "meta"],
        "categories": [
            {
                "folder": cat.folder,
                "type": cat.note_type,
                "description": cat.description,
                "example_tags": list(cat.example_tags),
            }
            for cat in categories
        ],
    }
    lines = ["# Universe Taxonomy", "", "## Categories"]
    for cat in categories:
        tag_hint = (
            f" (example tags: {', '.join(cat.example_tags)})"
            if cat.example_tags
            else ""
        )
        lines.append(
            f"- `{cat.folder}/` (`type: {cat.note_type}`) — {cat.description}{tag_hint}"
        )
    lines.extend(
        [
            "",
            "## Tag Conventions",
            "- Use freeform faceted tags in frontmatter `tags` and inline "
            "`#tags` for affiliations, status (`active`, `compromised`, "
            "`deceased`, `resolved`), themes, and book provenance "
            "(`book-<slug>`).",
            "- Record nicknames, titles, and paraphrases in YAML `aliases` "
            "so semantically identical concepts stay in one canonical note.",
        ]
    )
    return render_markdown_note(frontmatter, "\n".join(lines) + "\n")


def parse_taxonomy_markdown(raw: str) -> list[CategorySpec]:
    """Parses ``taxonomy.md`` frontmatter (or bullet fallback) into specs."""
    fm, body = split_frontmatter(raw)
    specs: list[CategorySpec] = []
    seen: set[str] = set()

    raw_cats = fm.get("categories")
    if isinstance(raw_cats, list):
        for entry in raw_cats:
            if not isinstance(entry, Mapping):
                continue
            folder = slugify_category(str(entry.get("folder") or ""))
            if not folder or folder in seen or folder == "books":
                continue
            seen.add(folder)
            note_type = slugify_category(
                str(entry.get("type") or _singularise_type(folder))
            )
            desc = str(entry.get("description") or "").strip()
            ex_tags = tuple(_normalise_str_list(entry.get("example_tags")))
            specs.append(
                CategorySpec(
                    folder=folder,
                    note_type=note_type,
                    description=desc or f"Universe notes for {folder}.",
                    example_tags=ex_tags,
                )
            )

    if not specs:
        pattern = re.compile(
            r"^-\s+`?([a-zA-Z0-9_\-]+)/?`?\s*"
            r"(?:\(`?type:\s*([a-zA-Z0-9_\-]+)`?\))?\s*[—\-:]\s*(.+)$",
            re.MULTILINE,
        )
        for match in pattern.finditer(body):
            folder = slugify_category(match.group(1))
            if not folder or folder in seen or folder == "books":
                continue
            seen.add(folder)
            note_type = slugify_category(match.group(2) or _singularise_type(folder))
            specs.append(
                CategorySpec(
                    folder=folder,
                    note_type=note_type,
                    description=match.group(3).strip(),
                )
            )

    return specs


# ---------------------------------------------------------------------------
# BookMemoryStore
# ---------------------------------------------------------------------------


def _token_overlap_ratio(left: str, right: str) -> float:
    l_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", left.lower())}
    r_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", right.lower())}
    if not l_tokens or not r_tokens:
        return 0.0
    return len(l_tokens & r_tokens) / min(len(l_tokens), len(r_tokens))


class BookMemoryStore:
    """
    High-level continuity, taxonomy, checkpoint, and entity-resolution facade
    over a Basic Memory ``MemoryBackend``.
    """

    def __init__(
        self,
        backend: MemoryBackend,
        book_slug: str,
        *,
        book_title: str = "",
        config: Mapping[str, Any] | None = None,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> None:
        self.backend = backend
        self.book_slug = book_slug
        self.book_title = book_title or book_slug
        self.config = dict(config or {})
        self.similarity_threshold = similarity_threshold
        self._note_index: list[NoteRecord] | None = None

    @classmethod
    def open_mcp(
        cls,
        config: dict[str, Any],
        book_slug: str,
        *,
        book_title: str = "",
        memory_dir_override: str | pathlib.Path | None = None,
    ) -> BookMemoryStore:
        """Creates a store backed by a live ``BasicMemoryMcpSession``."""
        vault_dir = resolve_memory_dir(config, memory_dir_override=memory_dir_override)
        semantic = is_semantic_search_enabled(config)
        embed_cache = resolve_embedding_cache_dir(config) if semantic else None
        session = BasicMemoryMcpSession(
            vault_dir,
            config=config,
            project_name=PROJECT_NAME,
            semantic_search=semantic,
            embedding_cache_dir=embed_cache,
            book_slug=book_slug,
        )
        return cls(
            session,
            book_slug=book_slug,
            book_title=book_title,
            config=config,
        )

    def __enter__(self) -> BookMemoryStore:
        self.backend.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.backend.__exit__(exc_type, exc, tb)

    def close(self) -> None:
        """Closes the underlying backend session and releases the vault lock."""
        self.backend.close()

    # --- Book-scoped path properties ---

    @property
    def book_root(self) -> str:
        return f"books/{self.book_slug}"

    @property
    def book_note_path(self) -> str:
        return f"{self.book_root}/book.md"

    @property
    def overall_story_path(self) -> str:
        return f"{self.book_root}/overview/overall-story.md"

    @property
    def chapter_outline_path(self) -> str:
        return f"{self.book_root}/overview/chapter-outline.md"

    @property
    def chapters_folder(self) -> str:
        return f"{self.book_root}/chapters"

    @property
    def manuscript_folder(self) -> str:
        return f"{self.book_root}/manuscript"

    def is_other_book_path(self, rel_path: str) -> bool:
        """Returns ``True`` if ``rel_path`` lies inside another book's archive."""
        cleaned = str(rel_path or "").strip().lstrip("/")
        if cleaned.startswith(f"{self.backend.project_name}/"):
            cleaned = cleaned[len(self.backend.project_name) + 1 :]
        if not cleaned.startswith("books/"):
            return False
        return not cleaned.startswith(f"{self.book_root}/")

    def invalidate_index(self) -> None:
        """Clears the cached universe note index after mutations."""
        self._note_index = None

    # --- Low-level Basic Memory JSON helpers ---

    def _read_note_json(self, identifier: str) -> dict[str, Any] | None:
        outcome = self.backend.call_tool_sync(
            "bm_read",
            {"identifier": identifier, "output_format": "json"},
        )
        if outcome.is_error or outcome.text.startswith("NOT_FOUND"):
            return None
        data = outcome.json_data()
        return data if isinstance(data, dict) else None

    def _write_note(
        self,
        identifier: str,
        content: str,
        *,
        overwrite: bool = True,
        note_type: str | None = None,
        tags: list[str] | None = None,
    ) -> str:
        args: dict[str, Any] = {
            "identifier": identifier,
            "content": content,
            "overwrite": overwrite,
            "output_format": "json",
        }
        if note_type:
            args["note_type"] = note_type
        if tags:
            args["tags"] = tags
        outcome = self.backend.call_tool_sync("bm_write", args)
        if outcome.is_error:
            raise RuntimeError(f"Failed to write note '{identifier}': {outcome.text}")
        self.invalidate_index()
        data = outcome.json_data()
        if isinstance(data, dict) and data.get("file_path"):
            return str(data["file_path"])
        return identifier

    def _find_files(
        self,
        path: str = "/",
        *,
        name: str | None = None,
        filters: dict[str, Any] | None = None,
        page_size: int = 100,
    ) -> list[dict[str, Any]]:
        args: dict[str, Any] = {
            "path": path,
            "page_size": page_size,
            "output_format": "json",
        }
        if name:
            args["name"] = name
        if filters:
            args["filters"] = filters
        outcome = self.backend.call_tool_sync("bm_find", args)
        if outcome.is_error:
            return []
        data = outcome.json_data()
        if not isinstance(data, dict):
            return []
        nodes = data.get("nodes")
        if not isinstance(nodes, list):
            return []
        return [n for n in nodes if isinstance(n, dict) and n.get("type") == "file"]

    # --- Startup state & taxonomy management ---

    def has_initialised_book(self) -> bool:
        """Checks whether the current book has already been initialised."""
        note = self._read_note_json(self.book_note_path)
        if not note:
            return False
        fm = note.get("frontmatter")
        if isinstance(fm, Mapping) and fm.get("initialised") is True:
            return True
        raw_fm, _ = split_frontmatter(str(note.get("content") or ""))
        return bool(raw_fm.get("initialised"))

    def has_existing_universe(self) -> bool:
        """
        Returns ``True`` when the backing vault already holds universe notes
        or prior books (excluding the current book's folder).
        """
        for node in self._find_files("/"):
            rel = str(node.get("file_path") or "").lstrip("/")
            if not rel:
                continue
            if rel.startswith(f"{self.book_root}/"):
                continue
            return True
        return False

    def load_taxonomy(self) -> list[CategorySpec]:
        """Loads categories from ``taxonomy.md``, falling back to core ones."""
        note = self._read_note_json(TAXONOMY_PATH)
        if not note:
            return list(CORE_CATEGORIES)
        parsed = parse_taxonomy_markdown(str(note.get("content") or ""))
        return self._ensure_core_categories(parsed)

    def _ensure_core_categories(
        self, categories: list[CategorySpec]
    ) -> list[CategorySpec]:
        by_folder = {cat.folder: cat for cat in categories}
        merged: list[CategorySpec] = []
        for core in CORE_CATEGORIES:
            merged.append(by_folder.pop(core.folder, core))
        merged.extend(by_folder.values())
        return merged

    def save_taxonomy(self, categories: list[CategorySpec]) -> str:
        """Writes ``taxonomy.md`` ensuring core categories are included."""
        merged = self._ensure_core_categories(categories)
        rendered = render_taxonomy_markdown(merged)
        return self._write_note(
            TAXONOMY_PATH, rendered, overwrite=True, note_type="taxonomy"
        )

    def discover_or_seed_taxonomy(
        self, proposed: list[CategorySpec] | None = None
    ) -> list[CategorySpec]:
        """
        Loads ``taxonomy.md`` if present; otherwise discovers any pre-existing
        vault folders, combines them with ``CORE_CATEGORIES`` and ``proposed``,
        and saves ``taxonomy.md``.
        """
        existing_note = self._read_note_json(TAXONOMY_PATH)
        if existing_note:
            return self.load_taxonomy()

        discovered: list[CategorySpec] = list(CORE_CATEGORIES)
        seen = {c.folder for c in discovered}

        outcome = self.backend.call_tool_sync(
            "bm_list", {"path": "/", "output_format": "json"}
        )
        data = outcome.json_data()
        if isinstance(data, dict):
            for node in data.get("nodes", []) or []:
                if not isinstance(node, Mapping):
                    continue
                if node.get("type") != "directory":
                    continue
                folder = slugify_category(str(node.get("name") or ""))
                if (
                    not folder
                    or folder in seen
                    or folder in ("books", CONFIG_DIR_NAME.lstrip("."))
                ):
                    continue
                seen.add(folder)
                discovered.append(
                    CategorySpec(
                        folder=folder,
                        note_type=_singularise_type(folder),
                        description=(f"Pre-existing universe folder for {folder}."),
                    )
                )

        for cat in proposed or []:
            folder = slugify_category(cat.folder)
            if not folder or folder in seen or folder == "books":
                continue
            seen.add(folder)
            discovered.append(
                CategorySpec(
                    folder=folder,
                    note_type=slugify_category(
                        cat.note_type or _singularise_type(folder)
                    ),
                    description=cat.description,
                    example_tags=cat.example_tags,
                )
            )

        self.save_taxonomy(discovered)
        return discovered

    def format_taxonomy_for_prompt(self) -> str:
        """Formats the universe taxonomy concisely for LLM continuity prompts."""
        categories = self.load_taxonomy()
        lines = []
        for cat in categories:
            tags_part = (
                f" (tags e.g. {', '.join(cat.example_tags)})"
                if cat.example_tags
                else ""
            )
            lines.append(
                f"- `{cat.folder}/` (type: `{cat.note_type}`): "
                f"{cat.description}{tags_part}"
            )
        return "\n".join(lines)

    # --- Universe index & overviews ---

    def refresh_note_index(self) -> list[NoteRecord]:
        """Builds or returns the cached index of universe-level notes."""
        if self._note_index is not None:
            return list(self._note_index)

        records: list[NoteRecord] = []
        for node in self._find_files("/"):
            rel = str(node.get("file_path") or "").lstrip("/")
            if not rel or rel == TAXONOMY_PATH or rel.startswith("books/"):
                continue
            read_data = self._read_note_json(rel)
            if not read_data:
                continue
            raw_content = str(read_data.get("content") or "")
            fm_from_content, body = split_frontmatter(raw_content)
            fm_api = read_data.get("frontmatter")
            fm: dict[str, Any] = (
                {**fm_from_content, **fm_api}
                if isinstance(fm_api, Mapping)
                else fm_from_content
            )
            title = str(
                fm.get("title") or read_data.get("title") or pathlib.Path(rel).stem
            ).strip()
            note_type = str(
                fm.get("type") or _singularise_type(rel.split("/")[0])
            ).strip()
            summary = extract_note_summary(fm, body)
            aliases = tuple(_normalise_str_list(fm.get("aliases")))
            tags = tuple(_normalise_str_list(fm.get("tags")))
            records.append(
                NoteRecord(
                    file_path=rel,
                    title=title,
                    note_type=note_type,
                    summary=summary,
                    aliases=aliases,
                    tags=tags,
                )
            )

        self._note_index = records
        return list(records)

    def list_category_notes(self, folder: str) -> list[NoteRecord]:
        """Returns indexed universe notes located inside ``folder/``."""
        prefix = f"{folder.strip('/')}/"
        return [
            rec for rec in self.refresh_note_index() if rec.file_path.startswith(prefix)
        ]

    def load_characters(self) -> list[dict[str, str]]:
        """Loads character entries from ``characters/``."""
        return [
            {"name": rec.title, "description": rec.summary}
            for rec in self.list_category_notes("characters")
        ]

    def load_locations(self) -> list[dict[str, str]]:
        """Loads location entries from ``locations/``."""
        return [
            {
                "name": title_case_location_name(rec.title),
                "description": rec.summary,
            }
            for rec in self.list_category_notes("locations")
        ]

    def build_character_overview(self, max_entries: int = 40) -> str:
        """Builds a compact Markdown overview of tracked characters."""
        records = self.list_category_notes("characters")
        if not records:
            return ""
        lines = ["# Characters Overview"]
        for rec in records[:max_entries]:
            alias_note = f" [aliases: {', '.join(rec.aliases)}]" if rec.aliases else ""
            lines.append(
                f"* **{rec.title}** (`{rec.file_path}`){alias_note}: {rec.summary}"
            )
        if len(records) > max_entries:
            lines.append(
                f"* *(+{len(records) - max_entries} more; use bm_search or "
                "bm_list on 'characters')*"
            )
        return "\n".join(lines)

    def build_location_overview(self, max_entries: int = 40) -> str:
        """Builds a compact Markdown overview of tracked locations."""
        records = self.list_category_notes("locations")
        if not records:
            return ""
        lines = ["# Locations Overview"]
        for rec in records[:max_entries]:
            alias_note = f" [aliases: {', '.join(rec.aliases)}]" if rec.aliases else ""
            lines.append(
                f"* **{rec.title}** (`{rec.file_path}`){alias_note}: {rec.summary}"
            )
        if len(records) > max_entries:
            lines.append(
                f"* *(+{len(records) - max_entries} more; use bm_search or "
                "bm_list on 'locations')*"
            )
        return "\n".join(lines)

    def build_other_concepts_overview(self, max_entries: int = 30) -> str:
        """Summarises tracked concepts outside ``characters/`` and ``locations/``."""
        records = [
            rec
            for rec in self.refresh_note_index()
            if not rec.file_path.startswith(("characters/", "locations/"))
        ]
        if not records:
            return ""
        lines = ["# Other Universe Concepts"]
        for rec in records[:max_entries]:
            lines.append(
                f"* **{rec.title}** (`{rec.file_path}`, type: {rec.note_type}): "
                f"{rec.summary}"
            )
        if len(records) > max_entries:
            lines.append(
                f"* *(+{len(records) - max_entries} more; use bm_search or bm_find)*"
            )
        return "\n".join(lines)

    def list_prior_books(self) -> list[dict[str, str]]:
        """Returns metadata and synopses of other books in the same universe."""
        books: list[dict[str, str]] = []
        for node in self._find_files("books", name="book.md"):
            rel = str(node.get("file_path") or "").lstrip("/")
            if not rel or rel == self.book_note_path:
                continue
            read_data = self._read_note_json(rel)
            if not read_data:
                continue
            fm, body = split_frontmatter(str(read_data.get("content") or ""))
            books.append(
                {
                    "book_slug": str(fm.get("book_slug") or ""),
                    "book_title": str(fm.get("book_title") or fm.get("title") or rel),
                    "status": str(fm.get("status") or "unknown"),
                    "summary": extract_note_summary(fm, body),
                }
            )
        return books

    def build_universe_context(self, max_entities: int = 25) -> str:
        """
        Compiles a concise shared-universe brief (prior books, characters,
        locations, and other concepts) for new books sharing a vault.
        """
        sections: list[str] = []
        prior_books = self.list_prior_books()
        if prior_books:
            book_lines = ["## Prior Books in This Universe"]
            for book in prior_books:
                book_lines.append(
                    f"- **{book['book_title']}** ({book['status']}): "
                    f"{book['summary'] or 'No overall summary recorded yet.'}"
                )
            sections.append("\n".join(book_lines))

        char_ov = self.build_character_overview(max_entries=max_entities)
        if char_ov:
            sections.append(char_ov)
        loc_ov = self.build_location_overview(max_entries=max_entities)
        if loc_ov:
            sections.append(loc_ov)
        other_ov = self.build_other_concepts_overview(max_entries=max_entities)
        if other_ov:
            sections.append(other_ov)
        return "\n\n".join(sections).strip()

    # --- Non-destructive seeding & book artefacts ---

    def seed_universe_entities(
        self,
        character_list: list[dict[str, str]] | None,
        location_list: list[dict[str, str]] | None,
    ) -> None:
        """
        Seeds characters and locations into the universe vault without
        overwriting any existing dossiers (preserving shared-universe history).
        """
        if character_list:
            seen_chars: set[str] = set()
            for char in character_list:
                name = str(char.get("name") or "").strip()
                desc = str(char.get("description") or "").strip()
                if not name:
                    continue
                key = normalise_entity_key(name)
                if not key or key in seen_chars:
                    continue
                seen_chars.add(key)

                if self.resolve_canonical_note(name, folder="characters"):
                    logging.info(
                        "Preserving existing universe character dossier: %s",
                        name,
                    )
                    continue

                safe_name = sanitize_filename(name, max_length=60).replace("_", " ")
                rel_path = f"characters/{safe_name}.md"
                content = render_entity_note(
                    name,
                    "character",
                    desc or "Character introduced in the story.",
                    tags=["character", "active", f"book-{self.book_slug}"],
                    initial_observation=(
                        f"- [status] Introduced in {self.book_title} #status"
                    ),
                )
                self._write_note(
                    rel_path, content, overwrite=False, note_type="character"
                )
                logging.info("Created character note in memory: %s", rel_path)

        if location_list:
            seen_locs: set[str] = set()
            for loc in location_list:
                raw_name = str(loc.get("name") or "").strip()
                desc = str(loc.get("description") or "").strip()
                if not raw_name:
                    continue
                key = normalise_location_key(raw_name)
                if not key or key in seen_locs:
                    continue
                seen_locs.add(key)

                if self.resolve_canonical_note(raw_name, folder="locations"):
                    logging.info(
                        "Preserving existing universe location dossier: %s",
                        raw_name,
                    )
                    continue

                canon_name = title_case_location_name(raw_name)
                safe_name = sanitize_filename(canon_name, max_length=60).replace(
                    "_", " "
                )
                rel_path = f"locations/{safe_name}.md"
                content = render_entity_note(
                    canon_name,
                    "location",
                    desc or "Key physical setting in the narrative.",
                    tags=["location", f"book-{self.book_slug}"],
                    initial_observation=(
                        f"- [significance] Featured in {self.book_title} #location"
                    ),
                )
                self._write_note(
                    rel_path, content, overwrite=False, note_type="location"
                )
                logging.info("Created location note in memory: %s", rel_path)

    def save_overall_story(self, overall_story: str) -> str:
        """Persists the current book's master plot under ``books/<slug>/``."""
        fm = {
            "title": f"{self.book_title} — Overall Story",
            "type": "overview",
            "book_slug": self.book_slug,
            "book_title": self.book_title,
            "tags": ["overview", "plot", f"book-{self.book_slug}"],
        }
        body = f"# {self.book_title} — Overall Story\n\n{overall_story.strip()}\n"
        return self._write_note(
            self.overall_story_path,
            render_markdown_note(fm, body),
            overwrite=True,
            note_type="overview",
        )

    def save_chapter_outline(self, chapters: list[dict[str, str]]) -> str:
        """Persists the planned chapter breakdown under ``books/<slug>/``."""
        fm = {
            "title": f"{self.book_title} — Chapter Outline",
            "type": "outline",
            "book_slug": self.book_slug,
            "book_title": self.book_title,
            "chapter_count": len(chapters),
            "tags": ["outline", f"book-{self.book_slug}"],
        }
        lines = [f"# {self.book_title} — Chapter Outline", ""]
        for idx, chap in enumerate(chapters, start=1):
            title = str(chap.get("title") or f"Chapter {idx}").strip()
            summary = str(chap.get("summary") or "").strip()
            lines.append(f"{idx}. **{title}:** {summary}")
        return self._write_note(
            self.chapter_outline_path,
            render_markdown_note(fm, "\n".join(lines) + "\n"),
            overwrite=True,
            note_type="outline",
        )

    def initialise_book_memory(
        self,
        character_list: list[dict[str, str]] | None,
        location_list: list[dict[str, str]] | None,
        *,
        overall_story: str = "",
        proposed_categories: list[CategorySpec] | None = None,
    ) -> None:
        """
        Initialises the universe taxonomy (if missing), non-destructively seeds
        entities, saves ``overall-story.md``, and records ``book.md``.
        """
        self.discover_or_seed_taxonomy(proposed=proposed_categories)
        self.seed_universe_entities(character_list, location_list)
        if overall_story:
            self.save_overall_story(overall_story)

        gen_params = self.config.get("generation_params", {})
        main_topic = (
            str(gen_params.get("main_topic") or "")
            if isinstance(gen_params, Mapping)
            else ""
        )
        author = (
            str(gen_params.get("author_name") or "")
            if isinstance(gen_params, Mapping)
            else ""
        )
        book_fm = {
            "title": self.book_title,
            "type": "book",
            "book_slug": self.book_slug,
            "book_title": self.book_title,
            "main_topic": main_topic,
            "author": author,
            "status": "in_progress",
            "initialised": True,
            "tags": ["book", f"book-{self.book_slug}"],
            "summary": f"Fiction manuscript '{self.book_title}'.",
        }
        book_body = (
            f"# {self.book_title}\n\n"
            f"## Summary\nFiction manuscript '{self.book_title}'.\n\n"
            f"## Observations\n"
            f"- [status] Generation initialised #status\n\n"
            f"## Relations\n"
            f"- has_overview [[{self.overall_story_path.removesuffix('.md')}]]\n"
        )
        self._write_note(
            self.book_note_path,
            render_markdown_note(book_fm, book_body),
            overwrite=True,
            note_type="book",
        )

    def mark_book_complete(self, overall_summary: str) -> str:
        """Marks ``books/<book_slug>/book.md`` complete with its final synopsis."""
        cleaned = (overall_summary or "").strip()
        existing = self._read_note_json(self.book_note_path)
        fm: dict[str, Any] = {}
        if existing:
            fm, _ = split_frontmatter(str(existing.get("content") or ""))
        fm.update(
            {
                "title": self.book_title,
                "type": "book",
                "book_slug": self.book_slug,
                "book_title": self.book_title,
                "status": "complete",
                "initialised": True,
                "summary": cleaned[:400] if cleaned else fm.get("summary", ""),
            }
        )
        body = (
            f"# {self.book_title}\n\n"
            f"## Summary\n{cleaned or 'Completed manuscript.'}\n\n"
            f"## Observations\n"
            f"- [status] Completed manuscript #status\n\n"
            f"## Relations\n"
            f"- has_overview [[{self.overall_story_path.removesuffix('.md')}]]\n"
            f"- has_outline [[{self.chapter_outline_path.removesuffix('.md')}]]\n"
        )
        return self._write_note(
            self.book_note_path,
            render_markdown_note(fm, body),
            overwrite=True,
            note_type="book",
        )

    # --- Per-book chapter checkpoints ---

    def _chapter_prose_path(self, chapter_num: int, chapter_title: str) -> str:
        safe = sanitize_filename(chapter_title, max_length=40)
        return f"{self.manuscript_folder}/chapter_{chapter_num:02d}_{safe}.md"

    def _chapter_summary_path(self, chapter_num: int, chapter_title: str) -> str:
        safe = sanitize_filename(chapter_title, max_length=40)
        return f"{self.chapters_folder}/chapter_{chapter_num:02d}_{safe}_summary.md"

    def save_chapter_prose(
        self, chapter_num: int, chapter_title: str, content: str
    ) -> str:
        """Saves full chapter prose as a per-book checkpoint note."""
        rel_path = self._chapter_prose_path(chapter_num, chapter_title)
        failed = not content or "Content generation failed" in content
        fm = {
            "title": f"{self.book_title} — Chapter {chapter_num}: {chapter_title}",
            "type": "chapter",
            "book_slug": self.book_slug,
            "book_title": self.book_title,
            "chapter_num": chapter_num,
            "chapter_title": chapter_title,
            "status": "failed" if failed else "complete",
            "tags": [
                "manuscript",
                f"book-{self.book_slug}",
                f"chapter-{chapter_num}",
            ],
        }
        rendered = render_markdown_note(fm, content.strip() + "\n")
        saved = self._write_note(
            rel_path, rendered, overwrite=True, note_type="chapter"
        )
        logging.info(
            "Saved Chapter %d prose checkpoint to Basic Memory: %s",
            chapter_num,
            saved,
        )
        return saved

    def save_chapter_summary(
        self,
        chapter_num: int,
        chapter_title: str,
        summary: str,
        *,
        featured_links: list[str] | None = None,
    ) -> str:
        """Saves a chapter's post-write summary with graph relations."""
        rel_path = self._chapter_summary_path(chapter_num, chapter_title)
        fm = {
            "title": (
                f"{self.book_title} — Chapter {chapter_num} Summary: {chapter_title}"
            ),
            "type": "chapter_summary",
            "book_slug": self.book_slug,
            "book_title": self.book_title,
            "chapter_num": chapter_num,
            "chapter_title": chapter_title,
            "summary": summary.strip(),
            "tags": [
                "chapter",
                "summary",
                f"book-{self.book_slug}",
                f"chapter-{chapter_num}",
            ],
        }
        relations = [f"- part_of [[{self.book_note_path.removesuffix('.md')}]]"]
        for link in featured_links or []:
            relations.append(f"- features [[{link}]]")

        body = (
            f"# Chapter {chapter_num}: {chapter_title}\n\n"
            f"## Summary\n{summary.strip()}\n\n"
            f"## Observations\n"
            f"- [event] ({self.book_title}, Ch. {chapter_num}) "
            f"{summary.strip()} #chapter-{chapter_num}\n\n"
            f"## Relations\n" + "\n".join(relations) + "\n"
        )
        saved = self._write_note(
            rel_path,
            render_markdown_note(fm, body),
            overwrite=True,
            note_type="chapter_summary",
        )
        logging.info("Saved Chapter %d summary to Basic Memory: %s", chapter_num, saved)
        return saved

    def load_chapter_checkpoint(self, chapter_num: int) -> dict[str, str] | None:
        """
        Loads a completed chapter checkpoint strictly from ``books/<book_slug>/``.

        Returns ``{"content": ..., "summary": ...}`` or ``None`` if absent or
        marked failed.
        """
        pattern = f"chapter_{chapter_num:02d}_*.md"
        prose_files = sorted(
            self._find_files(self.manuscript_folder, name=pattern),
            key=lambda n: str(n.get("file_path") or ""),
        )
        if not prose_files:
            return None

        prose_path = str(prose_files[0].get("file_path") or "")
        prose_note = self._read_note_json(prose_path)
        if not prose_note:
            return None
        fm, body = split_frontmatter(str(prose_note.get("content") or ""))
        content = body.strip()
        if (
            not content
            or "Content generation failed" in content
            or fm.get("status") == "failed"
        ):
            return None

        summary = ""
        sum_files = sorted(
            self._find_files(
                self.chapters_folder,
                name=f"chapter_{chapter_num:02d}_*_summary.md",
            ),
            key=lambda n: str(n.get("file_path") or ""),
        )
        if sum_files:
            sum_note = self._read_note_json(str(sum_files[0].get("file_path") or ""))
            if sum_note:
                s_fm, s_body = split_frontmatter(str(sum_note.get("content") or ""))
                summary = extract_note_summary(s_fm, s_body)

        return {"content": content, "summary": summary}

    # --- Three-Layer Semantic Entity Resolution ---

    def resolve_canonical_note(
        self, name: str, *, folder: str | None = None
    ) -> NoteRecord | None:
        """
        Layer 1 & 2a deterministic resolver: matches by exact path, normalised
        title, article-stripped location key, parenthetical base, or YAML
        ``aliases``.
        """
        if not name or not name.strip():
            return None
        records = self.refresh_note_index()
        if not records:
            return None

        strip_art = folder == "locations"
        target_key = normalise_entity_key(name, strip_articles=strip_art)
        target_loc_key = normalise_location_key(name)
        query_base = re.sub(r"\s*\([^)]*\)$", "", name).strip()
        query_base_key = normalise_entity_key(query_base, strip_articles=strip_art)

        # Search scoped to folder first (when specified), then across all notes.
        passes: list[list[NoteRecord]] = []
        if folder:
            prefix = f"{folder.strip('/')}/"
            scoped = [r for r in records if r.file_path.startswith(prefix)]
            other = [r for r in records if not r.file_path.startswith(prefix)]
            passes = [scoped, other]
        else:
            passes = [records]

        for pool in passes:
            for rec in pool:
                rec_strip = rec.file_path.startswith("locations/")
                keys = {
                    normalise_entity_key(rec.title, strip_articles=rec_strip),
                    normalise_entity_key(
                        pathlib.Path(rec.file_path).stem,
                        strip_articles=rec_strip,
                    ),
                }
                rec_base = re.sub(r"\s*\([^)]*\)$", "", rec.title).strip()
                if rec_base:
                    keys.add(normalise_entity_key(rec_base, strip_articles=rec_strip))
                for alias in rec.aliases:
                    keys.add(normalise_entity_key(alias, strip_articles=rec_strip))
                keys.discard("")

                if (
                    target_key in keys
                    or (rec_strip and target_loc_key in keys)
                    or (query_base_key and query_base_key in keys)
                ):
                    return rec

        return None

    def find_semantic_candidates(
        self,
        title: str,
        content_excerpt: str = "",
        *,
        exclude_path: str | None = None,
        limit: int = 3,
    ) -> list[DuplicateCandidate]:
        """
        Layer 2b semantic/FTS candidate finder backed by ``bm_search``.

        Surfaces existing universe notes that may represent the same concept so
        the LLM can either edit the canonical file or pass ``confirm_new=true``.
        """
        query = f"{title} {content_excerpt[:240]}".strip()
        if not query:
            return []

        outcome = self.backend.call_tool_sync(
            "bm_search",
            {
                "query": query,
                "page_size": max(limit + 4, 8),
                "output_format": "json",
            },
        )
        if outcome.is_error:
            return []
        data = outcome.json_data()
        if not isinstance(data, dict):
            return []

        records_by_path = {rec.file_path: rec for rec in self.refresh_note_index()}
        excluded = (exclude_path or "").strip().lstrip("/")

        candidates: list[DuplicateCandidate] = []
        seen_paths: set[str] = set()
        for item in data.get("results", []) or []:
            if not isinstance(item, Mapping):
                continue
            rel = str(item.get("file_path") or "").lstrip("/")
            if (
                not rel
                or rel == excluded
                or rel == TAXONOMY_PATH
                or rel.startswith("books/")
                or rel in seen_paths
            ):
                continue
            seen_paths.add(rel)

            raw_score = item.get("score")
            score = float(raw_score) if isinstance(raw_score, (int, float)) else 0.0
            rec = records_by_path.get(rel)
            cand_title = rec.title if rec else str(item.get("title") or rel)
            cand_summary = (
                rec.summary if rec else str(item.get("content") or "").strip()[:200]
            )
            cand_aliases = rec.aliases if rec else ()

            # Basic Memory FTS5 BM25 returns negative scores; hybrid/semantic
            # search returns positive similarity/RRF scores.
            if score > 0:
                if score < self.similarity_threshold:
                    continue
                reason = f"semantic/hybrid similarity ({score:.2f})"
            else:
                overlap = _token_overlap_ratio(
                    f"{title} {content_excerpt}",
                    f"{cand_title} {' '.join(cand_aliases)} {cand_summary}",
                )
                if overlap < 0.4:
                    continue
                score = round(overlap, 2)
                reason = f"text match overlap ({score:.2f})"

            candidates.append(
                DuplicateCandidate(
                    file_path=rel,
                    title=cand_title,
                    summary=cand_summary,
                    aliases=cand_aliases,
                    score=score,
                    reason=reason,
                )
            )
            if len(candidates) >= limit:
                break

        return candidates

    def upsert_entity(
        self,
        name: str,
        summary: str,
        development_note: str,
        chapter_num: int,
        *,
        folder: str = "characters",
        note_type: str = "character",
        tags: list[str] | None = None,
        aliases: list[str] | None = None,
        relations: list[str] | None = None,
    ) -> str:
        """
        Creates or updates one universe entity note, resolving aliases and
        canonical location names and tagging the chapter entry with the book.
        """
        folder_slug = slugify_category(folder)
        is_location = folder_slug == "locations"
        display_name = title_case_location_name(name) if is_location else name.strip()
        book_tag = f"book-{self.book_slug}"
        obs_line = (
            f"- [development] ({self.book_title}, Ch. {chapter_num}) "
            f"{development_note.strip()} #{book_tag} #chapter-{chapter_num}"
        )

        existing_rec = self.resolve_canonical_note(name, folder=folder_slug)
        if existing_rec is not None:
            read_data = self._read_note_json(existing_rec.file_path)
            raw_content = str((read_data or {}).get("content") or "")
            fm, body = split_frontmatter(raw_content)

            merged_aliases = _dedupe_preserve_order(
                [
                    *_normalise_str_list(fm.get("aliases")),
                    *(aliases or []),
                    *(
                        [name.strip()]
                        if normalise_entity_key(name)
                        != normalise_entity_key(existing_rec.title)
                        else []
                    ),
                ]
            )
            merged_tags = _dedupe_preserve_order(
                [
                    *_normalise_str_list(fm.get("tags")),
                    note_type,
                    book_tag,
                    *(tags or []),
                ]
            )
            fm["aliases"] = merged_aliases
            fm["tags"] = merged_tags
            fm["summary"] = summary.strip()

            if re.search(r"^##\s*(?:Short\s+)?Summary\b", body, re.M | re.I):
                body = re.sub(
                    r"(^##\s*(?:Short\s+)?Summary\s*\n).*?(?=\n##|\Z)",
                    rf"\1{summary.strip()}\n",
                    body,
                    flags=re.DOTALL | re.MULTILINE | re.IGNORECASE,
                )
            if re.search(r"^##\s*Observations\b", body, re.M | re.I):
                body = re.sub(
                    r"(^##\s*Observations\s*\n)",
                    rf"\1{obs_line}\n",
                    body,
                    count=1,
                    flags=re.MULTILINE | re.IGNORECASE,
                )
            else:
                body = body.rstrip() + f"\n\n## Observations\n{obs_line}\n"

            if relations:
                rel_block = "\n".join(r for r in relations if r.strip())
                if re.search(r"^##\s*Relations\b", body, re.M | re.I):
                    body = re.sub(
                        r"(^##\s*Relations\s*\n)",
                        rf"\1{rel_block}\n",
                        body,
                        count=1,
                        flags=re.MULTILINE | re.IGNORECASE,
                    )
                else:
                    body = body.rstrip() + f"\n\n## Relations\n{rel_block}\n"

            return self._write_note(
                existing_rec.file_path,
                render_markdown_note(fm, body),
                overwrite=True,
            )

        safe_name = sanitize_filename(display_name, max_length=60).replace("_", " ")
        rel_path = f"{folder_slug}/{safe_name}.md"
        note_text = render_entity_note(
            display_name,
            note_type,
            summary.strip(),
            tags=[book_tag, *(tags or [])],
            aliases=aliases,
            initial_observation=obs_line,
            relations=relations,
        )
        return self._write_note(
            rel_path, note_text, overwrite=True, note_type=note_type
        )

    def merge_notes(self, source_path: str, target_path: str, reason: str = "") -> str:
        """
        Layer 3 deterministic merge: folds ``source_path`` into ``target_path``,
        preserving aliases, tags, observations, relations, and rewriting
        ``[[WikiLinks]]`` across referencing notes before deleting ``source``.
        """
        src_clean = source_path.strip().lstrip("/")
        tgt_clean = target_path.strip().lstrip("/")
        if src_clean == tgt_clean:
            raise ValueError("source_path and target_path must be distinct.")
        for protected in (src_clean, tgt_clean):
            if protected == TAXONOMY_PATH or protected.startswith("books/"):
                raise ValueError(f"Refusing to merge protected note '{protected}'.")

        src_note = self._read_note_json(src_clean)
        tgt_note = self._read_note_json(tgt_clean)
        if not src_note:
            raise ValueError(f"Source note not found: '{src_clean}'.")
        if not tgt_note:
            raise ValueError(f"Target note not found: '{tgt_clean}'.")

        src_file = str(src_note.get("file_path") or src_clean)
        tgt_file = str(tgt_note.get("file_path") or tgt_clean)
        src_fm, src_body = split_frontmatter(str(src_note.get("content") or ""))
        tgt_fm, tgt_body = split_frontmatter(str(tgt_note.get("content") or ""))

        src_title = str(src_fm.get("title") or pathlib.Path(src_file).stem).strip()
        tgt_title = str(tgt_fm.get("title") or pathlib.Path(tgt_file).stem).strip()

        merged_aliases = _dedupe_preserve_order(
            [
                *_normalise_str_list(tgt_fm.get("aliases")),
                *_normalise_str_list(src_fm.get("aliases")),
                src_title,
            ]
        )
        merged_aliases = [a for a in merged_aliases if a.lower() != tgt_title.lower()]
        merged_tags = _dedupe_preserve_order(
            [
                *_normalise_str_list(tgt_fm.get("tags")),
                *_normalise_str_list(src_fm.get("tags")),
            ]
        )
        tgt_fm["aliases"] = merged_aliases
        tgt_fm["tags"] = merged_tags

        src_obs = re.findall(r"^\s*-\s*\[[^\]]+\].+$", src_body, re.MULTILINE)
        src_rels = re.findall(
            r"^\s*-\s*[a-zA-Z0-9_\-]+\s+\[\[[^\]]+\]\].*$",
            src_body,
            re.MULTILINE,
        )
        merge_obs = (
            f"- [merged] Consolidated from '{src_title}'"
            + (f": {reason.strip()}" if reason.strip() else "")
            + " #merged"
        )
        new_obs_lines = [
            line
            for line in [merge_obs, *(o.strip() for o in src_obs)]
            if line not in tgt_body
        ]
        if new_obs_lines:
            obs_block = "\n".join(new_obs_lines)
            if re.search(r"^##\s*Observations\b", tgt_body, re.M | re.I):
                tgt_body = re.sub(
                    r"(^##\s*Observations\s*\n)",
                    rf"\1{obs_block}\n",
                    tgt_body,
                    count=1,
                    flags=re.MULTILINE | re.IGNORECASE,
                )
            else:
                tgt_body = tgt_body.rstrip() + f"\n\n## Observations\n{obs_block}\n"

        new_rel_lines = [
            r.strip()
            for r in src_rels
            if r.strip() not in tgt_body and f"[[{tgt_title}]]" not in r
        ]
        if new_rel_lines:
            rel_block = "\n".join(new_rel_lines)
            if re.search(r"^##\s*Relations\b", tgt_body, re.M | re.I):
                tgt_body = re.sub(
                    r"(^##\s*Relations\s*\n)",
                    rf"\1{rel_block}\n",
                    tgt_body,
                    count=1,
                    flags=re.MULTILINE | re.IGNORECASE,
                )
            else:
                tgt_body = tgt_body.rstrip() + f"\n\n## Relations\n{rel_block}\n"

        self._write_note(
            tgt_file, render_markdown_note(tgt_fm, tgt_body), overwrite=True
        )

        # Rewrite [[Source Title]] wikilinks across referencing notes.
        rewritten_count = self._rewrite_wikilinks(
            old_targets={src_title, pathlib.Path(src_file).stem},
            new_target=tgt_title,
            skip_paths={src_file, tgt_file},
        )

        del_outcome = self.backend.call_tool_sync(
            "bm_delete", {"identifier": src_file, "output_format": "json"}
        )
        if del_outcome.is_error:
            logging.warning(
                "Merged '%s' into '%s' but could not delete source: %s",
                src_file,
                tgt_file,
                del_outcome.text,
            )
        self.invalidate_index()
        return (
            f"Merged '{src_file}' into '{tgt_file}' "
            f"(aliases={merged_aliases}, wikilinks_rewritten={rewritten_count})."
        )

    def _rewrite_wikilinks(
        self,
        old_targets: set[str],
        new_target: str,
        *,
        skip_paths: set[str],
    ) -> int:
        rewritten = 0
        candidates: set[str] = set()
        for needle in old_targets:
            outcome = self.backend.call_tool_sync(
                "bm_search",
                {"query": needle, "page_size": 50, "output_format": "json"},
            )
            data = outcome.json_data()
            if isinstance(data, dict):
                for item in data.get("results", []) or []:
                    rel = str(item.get("file_path") or "").lstrip("/")
                    if rel and rel not in skip_paths:
                        candidates.add(rel)

        for rel in sorted(candidates):
            note = self._read_note_json(rel)
            if not note:
                continue
            raw = str(note.get("content") or "")
            updated = raw
            for old in old_targets:
                if not old:
                    continue
                updated = re.sub(
                    rf"\[\[{re.escape(old)}\]\]",
                    f"[[{new_target}]]",
                    updated,
                    flags=re.IGNORECASE,
                )
            if updated != raw:
                self._write_note(rel, updated, overwrite=True)
                rewritten += 1
        return rewritten

    # --- Static fallback retrieval & post-chapter continuity sync ---

    def retrieve_chapter_context(
        self, chapter_title: str, chapter_summary: str, *, max_notes: int = 8
    ) -> str:
        """
        Programmatically retrieves relevant universe notes via ``bm_search``
        and ``bm_context`` for static-prompt mode (when tools are disabled).
        """
        query = f"{chapter_title} {chapter_summary}".strip()
        selected_paths: list[str] = []
        seen: set[str] = set()

        outcome = self.backend.call_tool_sync(
            "bm_search",
            {"query": query, "page_size": max_notes, "output_format": "json"},
        )
        data = outcome.json_data()
        if isinstance(data, dict):
            for item in data.get("results", []) or []:
                rel = str(item.get("file_path") or "").lstrip("/")
                if (
                    rel
                    and rel not in seen
                    and rel != TAXONOMY_PATH
                    and not rel.startswith("books/")
                ):
                    seen.add(rel)
                    selected_paths.append(rel)

        # Follow 1-hop relations from top hits to pull connected dossiers.
        for seed_path in list(selected_paths[:3]):
            ctx_out = self.backend.call_tool_sync(
                "bm_context",
                {
                    "identifier": seed_path,
                    "depth": 1,
                    "max_related": 5,
                    "output_format": "json",
                },
            )
            ctx_data = ctx_out.json_data()
            if isinstance(ctx_data, dict):
                for entry in ctx_data.get("results", []) or []:
                    for rel_item in entry.get("related_results", []) or []:
                        rel = str(rel_item.get("file_path") or "").lstrip("/")
                        if (
                            rel
                            and rel not in seen
                            and rel != TAXONOMY_PATH
                            and not rel.startswith("books/")
                        ):
                            seen.add(rel)
                            selected_paths.append(rel)

        # Fallback: match names/aliases directly or pick initial characters/locs.
        if not selected_paths:
            corpus = query.lower()
            for rec in self.refresh_note_index():
                names = [rec.title, *rec.aliases]
                if any(
                    n and re.search(rf"\b{re.escape(n.lower())}\b", corpus)
                    for n in names
                ):
                    if rec.file_path not in seen:
                        seen.add(rec.file_path)
                        selected_paths.append(rec.file_path)

        if not selected_paths:
            for rec in self.list_category_notes("characters")[:4]:
                selected_paths.append(rec.file_path)
            for rec in self.list_category_notes("locations")[:3]:
                selected_paths.append(rec.file_path)

        blocks: list[str] = []
        for path in selected_paths[:max_notes]:
            note = self._read_note_json(path)
            if note and note.get("content"):
                blocks.append(str(note["content"]).strip())
        if not blocks:
            return ""
        joined = "\n\n---\n\n".join(blocks)
        return (
            "--- Relevant Universe Notes (from Basic Memory) ---\n"
            f"{joined}\n"
            "--- End Relevant Universe Notes ---"
        )

    def update_book_memory_after_chapter(
        self,
        config: dict[str, Any],
        chapter_title: str,
        chapter_content: str,
        chapter_num: int,
    ) -> dict[str, Any]:
        """
        Updates the Basic Memory knowledge graph after writing a chapter.

        Uses agentic ``bm_*`` tools + ``merge_memory_notes`` when
        ``enable_memory_tools`` is enabled (with legacy Markdown fallback if no
        mutations occur), or a cached single-turn Markdown prompt otherwise.
        """
        from src.llm.memory_tools import (
            create_memory_read_tools,
            create_memory_write_tools,
        )

        taxonomy_text = self.format_taxonomy_for_prompt()
        char_overview = self.build_character_overview()
        loc_overview = self.build_location_overview()
        other_overview = self.build_other_concepts_overview()
        api_settings = config.get("api_settings", {})
        enable_tools = is_memory_tools_enabled(config)

        if enable_tools:
            read_tools = create_memory_read_tools(self)
            write_tools, stats = create_memory_write_tools(
                self, chapter_num=chapter_num
            )
            chapter_summary_link = self._chapter_summary_path(
                chapter_num, chapter_title
            ).removesuffix(".md")

            tool_prompt = f"""
You are the continuity editor for '{self.book_title}' (book slug: `{self.book_slug}`).
Chapter {chapter_num} titled '{chapter_title}' has just been written.

--- Universe Taxonomy (Categories) ---
{taxonomy_text}

--- Current Characters Overview ---
{char_overview or "(None yet)"}

--- Current Locations Overview ---
{loc_overview or "(None yet)"}

--- Other Universe Concepts ---
{other_overview or "(None yet)"}

--- Chapter Content ---
{chapter_content}
--- End Chapter Content ---

Update the Basic Memory knowledge graph to reflect everything significant in Chapter {chapter_num}:
1. Identify EVERY narratively significant character, location, and other concept
   (organisations, operations, artefacts, plot threads, secrets, etc.) from the chapter.
2. Before creating any new note, check the overviews above and search with `bm_search`
   or `bm_find` to see whether a semantically identical concept already exists under
   another name or alias.
3. For EXISTING notes, call `bm_edit` (e.g. `insert_after_section` under `Observations`
   and `Relations`, `replace_section` for `Summary`, or `set_metadata` for `aliases`/`tags`):
   - Never erase prior chapters' or prior books' history.
   - Prefix new observations with `({self.book_title}, Ch. {chapter_num})` and include
     `#book-{self.book_slug} #chapter-{chapter_num}`.
   - Record any new nickname, title, or paraphrase in YAML `aliases`.
   - Link relations using `[[WikiLinks]]` (including `[[{chapter_summary_link}]]`).
4. For GENUINELY NEW concepts, classify them into the best category folder from the
   Universe Taxonomy (or append a new category to `taxonomy.md` only if truly needed)
   and call `bm_write` with YAML frontmatter (`title`, `type`, `aliases`, `tags`,
   `summary`), `## Summary`, `## Observations`, and `## Relations`.
   - If `bm_write` warns about a near-duplicate candidate, inspect it: use `bm_edit`
     if it is the same concept, or re-call `bm_write` with `confirm_new=true` if distinct.
5. If this chapter reveals that two separate notes are actually the same entity or
   concept (e.g. an anonymous villain unmasked), call `merge_memory_notes`.

After all tool calls, confirm in one concise British English sentence which notes you updated.
"""
            system_prompt = (
                "You are a meticulous continuity editor maintaining a Basic "
                "Memory knowledge graph for a fiction universe. Persist every "
                "update via the provided tools, reuse canonical notes and "
                "aliases to avoid duplicates, tag notes richly, and link "
                "concepts with [[WikiLinks]]. Write in British English."
            )
            max_turns = max(int(api_settings.get("max_turns", 8)), 12)
            response = call_llm_api(
                tool_prompt,
                config,
                system_prompt=system_prompt,
                tools=read_tools + write_tools,
                max_turns=max_turns,
                use_cache=False,
            )

            total_mutations = stats["writes"] + stats["edits"] + stats["merges"]
            logging.info(
                "Basic Memory update tool invocations for Chapter %d: %s",
                chapter_num,
                stats,
            )
            if total_mutations == 0:
                if response and (
                    "--- CHARACTERS UPDATE ---" in response
                    or "--- LOCATIONS UPDATE ---" in response
                ):
                    logging.info(
                        "No write-tool calls for Chapter %d; applying "
                        "Markdown update fallback.",
                        chapter_num,
                    )
                    self._apply_markdown_updates(response, chapter_num)
                else:
                    logging.warning(
                        "No Basic Memory updates generated for Chapter %d.",
                        chapter_num,
                    )
            return stats

        prompt = f"""
You are an assistant tracking characters, locations, and continuity for '{self.book_title}'.
Review Chapter {chapter_num} titled '{chapter_title}'.

--- Current Characters Overview ---
{char_overview or "(None yet)"}

--- Current Locations Overview ---
{loc_overview or "(None yet)"}

--- Chapter Content ---
{chapter_content}
--- End Chapter Content ---

Format your response strictly using this Markdown structure:

--- CHARACTERS UPDATE ---
* **Character Name**: Updated 1-2 sentence summary.
  - Notes: What happened to them, their actions, discoveries, or status in Chapter {chapter_num}.

--- LOCATIONS UPDATE ---
* **Location Name**: Updated 1-2 sentence summary.
  - Notes: Key events, description, or changes at this location in Chapter {chapter_num}.
--- END UPDATE ---

Provide only the formatted updates. Output in British English.
"""
        safe_title = sanitize_filename(chapter_title, max_length=30)
        cache_prefix = f"memory_update_ch{chapter_num:02d}_{safe_title}"
        response = call_llm_api(prompt, config, cache_prefix=cache_prefix)
        if not response or not response.strip():
            logging.warning(
                "No Basic Memory updates generated for Chapter %d.", chapter_num
            )
            return {"writes": 0, "edits": 0, "merges": 0, "paths": []}
        return self._apply_markdown_updates(response, chapter_num)

    def _apply_markdown_updates(
        self, update_text: str, chapter_num: int
    ) -> dict[str, Any]:
        char_part = ""
        loc_part = ""
        if "--- CHARACTERS UPDATE ---" in update_text:
            remainder = update_text.split("--- CHARACTERS UPDATE ---", 1)[1]
            if "--- LOCATIONS UPDATE ---" in remainder:
                char_part, loc_part = remainder.split("--- LOCATIONS UPDATE ---", 1)
            else:
                char_part = remainder
        elif "--- LOCATIONS UPDATE ---" in update_text:
            loc_part = update_text.split("--- LOCATIONS UPDATE ---", 1)[1]

        if "--- END UPDATE ---" in loc_part:
            loc_part = loc_part.split("--- END UPDATE ---", 1)[0]
        elif "--- END UPDATE ---" in char_part and not loc_part:
            char_part = char_part.split("--- END UPDATE ---", 1)[0]

        touched: list[str] = []
        for item in _parse_entity_items(char_part):
            notes_str = "; ".join(item["notes"]) if item["notes"] else item["summary"]
            path = self.upsert_entity(
                item["name"],
                item["summary"],
                notes_str,
                chapter_num,
                folder="characters",
                note_type="character",
            )
            touched.append(path)

        for item in _parse_entity_items(loc_part):
            notes_str = "; ".join(item["notes"]) if item["notes"] else item["summary"]
            path = self.upsert_entity(
                item["name"],
                item["summary"],
                notes_str,
                chapter_num,
                folder="locations",
                note_type="location",
            )
            touched.append(path)

        return {
            "writes": len(touched),
            "edits": 0,
            "merges": 0,
            "paths": touched,
        }

    def find_duplicate_pairs(
        self, *, candidate_paths: list[str] | None = None, max_pairs: int = 8
    ) -> list[tuple[NoteRecord, DuplicateCandidate]]:
        """Surfaces plausible near-duplicate note pairs for consolidation."""
        records = self.refresh_note_index()
        if candidate_paths:
            scope_set = {p.strip().lstrip("/") for p in candidate_paths}
            pool = [r for r in records if r.file_path in scope_set]
        else:
            pool = records

        pairs: list[tuple[NoteRecord, DuplicateCandidate]] = []
        seen_pairs: set[frozenset[str]] = set()
        for rec in pool:
            cands = self.find_semantic_candidates(
                rec.title,
                rec.summary,
                exclude_path=rec.file_path,
                limit=2,
            )
            for cand in cands:
                pair_key = frozenset({rec.file_path, cand.file_path})
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                pairs.append((rec, cand))
                if len(pairs) >= max_pairs:
                    return pairs
        return pairs

    def run_consolidation_pass(
        self,
        config: dict[str, Any],
        *,
        candidate_paths: list[str] | None = None,
    ) -> int:
        """
        Optional Layer 3 consolidation pass: asks the LLM to review only
        shortlisted near-duplicate pairs and call ``merge_memory_notes`` on
        confirmed duplicates. Skips any LLM call when no pairs are found.
        """
        if not is_memory_tools_enabled(config):
            return 0
        pairs = self.find_duplicate_pairs(candidate_paths=candidate_paths)
        if not pairs:
            logging.info("Consolidation pass: no near-duplicate candidate pairs found.")
            return 0

        from src.llm.memory_tools import (
            create_consolidation_tools,
            create_memory_read_tools,
        )

        read_tools = create_memory_read_tools(self)
        cons_tools, stats = create_consolidation_tools(self)

        pair_lines = []
        for idx, (rec, cand) in enumerate(pairs, start=1):
            pair_lines.append(
                f"{idx}. `{rec.file_path}` ('{rec.title}': {rec.summary}) "
                f"<-> `{cand.file_path}` ('{cand.title}': {cand.summary}) "
                f"[{cand.reason}]"
            )

        prompt = (
            "Review these candidate near-duplicate note pairs from the "
            f"universe knowledge graph for '{self.book_title}':\n\n"
            + "\n".join(pair_lines)
            + "\n\nUse `bm_read` to inspect any pair if unsure. "
            "ONLY when two notes genuinely describe the exact same entity or "
            "concept, call `merge_memory_notes` (choosing the clearer, richer "
            "note as `target_path`). Do NOT merge distinct characters, places, "
            "or concepts that merely interact. Summarise your actions briefly "
            "in British English."
        )
        call_llm_api(
            prompt,
            config,
            system_prompt=(
                "You are a careful knowledge-graph archivist deduplicating "
                "semantically identical fiction notes without merging distinct "
                "concepts."
            ),
            tools=read_tools + cons_tools,
            max_turns=8,
            use_cache=False,
        )
        logging.info(
            "Consolidation pass finished: %d merge(s) performed.",
            stats["merges"],
        )
        return int(stats["merges"])


def _parse_entity_items(text_block: str) -> list[dict[str, Any]]:
    """Parses '* **Name**: summary' items with nested notes from Markdown."""
    items: list[dict[str, Any]] = []
    current_item: dict[str, Any] | None = None
    for line in text_block.splitlines():
        line_str = line.strip()
        match = re.match(r"^[\*\-]\s*\*\*(.*?)\*\*:\s*(.*)", line_str)
        if match:
            if current_item:
                items.append(current_item)
            current_item = {
                "name": match.group(1).strip(),
                "summary": match.group(2).strip(),
                "notes": [],
            }
        elif current_item and line_str.startswith(("-", "*", "•", "Notes:")):
            cleaned_note = re.sub(r"^[-*•\s]*(?:Notes:\s*)?", "", line_str).strip()
            if cleaned_note:
                current_item["notes"].append(cleaned_note)
        elif current_item and line_str:
            current_item["notes"].append(line_str)

    if current_item:
        items.append(current_item)
    return items
