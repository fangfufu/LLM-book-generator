"""
Domain-agnostic per-book and shared-universe Basic Memory store.

Manages an isolated or shared Basic Memory (>= 1.0) knowledge graph with:

- Automatic per-book vaults (``<base_memory_dir>/<model>/<topic>/``) and
  optional explicit shared-universe backing directories (``memory_dir``).
- Domain-neutral two-tier vault layout separating shared universe concepts
  (``taxonomy.md`` and Architect-chosen folders) from per-book artefacts
  under ``books/<book_slug>/``.
- Three-layer semantic entity resolution (YAML ``aliases``, semantic candidate
  lookup for the ``bm_write`` Create Gate, and deterministic ``merge_notes``
  consolidation with archive-safe ``[[WikiLink]]`` rewriting).
- Granular crash-recovery checkpoints for blueprints, editorial notes,
  chapter plans, continuous/sectioned prose, critiques, book structure, and
  publishing assets.
"""

from __future__ import annotations

import hashlib
import logging
import pathlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import yaml

from src.memory.backend import (
    CONFIG_DIR_NAME,
    BasicMemoryMcpSession,
    MemoryBackend,
    PROJECT_NAME,
)
from src.models import (
    BookBlueprint,
    BookStructure,
    ChapterCritique,
    ChapterPlan,
    ChapterStage,
    CompletedChapter,
    CopyrightMode,
    CritiqueIssue,
    CritiqueSeverity,
    CritiqueVerdict,
    GlobalReviewChangeRequest,
    GlobalReviewReport,
    GlobalReviewStatus,
    PartPlan,
    PublishingPlan,
    RunTelemetry,
    SectionContent,
    SectionPlan,
    StructureMode,
    UniverseRelation,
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


FALLBACK_CATEGORIES: tuple[CategorySpec, ...] = (
    CategorySpec(
        folder="concepts",
        note_type="concept",
        description="Core ideas, principles, themes, and domain abstractions.",
        example_tags=("concept", "foundational"),
    ),
    CategorySpec(
        folder="entities",
        note_type="entity",
        description="Named people, organisations, places, or key subjects.",
        example_tags=("entity", "active"),
    ),
    CategorySpec(
        folder="references",
        note_type="reference",
        description="Sources, canonical documents, artefacts, and evidence.",
        example_tags=("reference", "source"),
    ),
)


@dataclass(frozen=True, slots=True)
class NoteRecord:
    """Indexed summary of one universe-level note for resolution."""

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


def is_semantic_search_enabled(config: Mapping[str, Any]) -> bool:
    """Returns whether hybrid semantic search is enabled (default ``True``)."""
    api_settings = config.get("api_settings", {})
    if not isinstance(api_settings, Mapping):
        return True
    return bool(api_settings.get("memory_semantic_search", True))


def get_consolidation_interval(config: Mapping[str, Any]) -> int:
    """Returns chapter interval for periodic duplicate consolidation."""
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
    3. ``api_settings.memory_dir`` (explicit shared-universe backing dir)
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
    from src.llm.provider import get_configured_model_name

    book_slug = compute_book_slug(str(main_topic))
    model_name = get_configured_model_name(dict(config))
    sanitised_model = sanitize_filename(model_name, 30)

    resolved = (_get_base_memory_dir(config) / sanitised_model / book_slug).resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    config["memory_dir"] = str(resolved)
    config["memory_dir_resolved"] = resolved
    return resolved


def find_single_in_progress_book_topic(
    vault_dir: pathlib.Path,
) -> str | None:
    """
    Inspects an existing vault and returns ``main_topic`` when exactly one
    non-complete book exists (used to resume when ``main_topic`` is blank).
    """
    books_dir = pathlib.Path(vault_dir) / "books"
    if not books_dir.is_dir():
        return None
    candidates: list[str] = []
    for book_md in sorted(books_dir.glob("*/book.md")):
        try:
            fm, _ = split_frontmatter(book_md.read_text(encoding="utf-8"))
        except Exception:
            continue
        status = str(fm.get("status") or "")
        topic = str(fm.get("main_topic") or "").strip()
        if status in ("in_progress", "manuscript_complete") and topic:
            candidates.append(topic)
    if len(candidates) == 1:
        return candidates[0]
    return None


def normalise_entity_key(name: str, *, strip_articles: bool = False) -> str:
    """Normalises an entity name or stem into a canonical lookup key."""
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
    """Normalises a location name, stripping leading articles."""
    return normalise_entity_key(name, strip_articles=True)


def canonicalise_location_name(name: str) -> str:
    """Returns a clean display name without leading articles."""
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
    """Formats a name into Title Case, preserving acronyms like ``MI6``."""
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
    """Renders a canonical Basic Memory concept note."""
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


def _chunk_prose_paragraphs(text: str, max_chars: int) -> list[str]:
    """Splits long prose cleanly on paragraph boundaries."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []
    paragraphs = re.split(r"\n\s*\n", cleaned)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for para in paragraphs:
        p_str = para.strip()
        if not p_str:
            continue
        if current and current_len + len(p_str) + 2 > max_chars:
            chunks.append("\n\n".join(current))
            current = [p_str]
            current_len = len(p_str)
        else:
            current.append(p_str)
            current_len += len(p_str) + 2
    if current:
        chunks.append("\n\n".join(current))
    return chunks


class BookMemoryStore:
    """
    Domain-neutral continuity, taxonomy, checkpoint, and entity-resolution
    facade over a Basic Memory ``MemoryBackend``.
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
        """Closes the underlying backend session and releases the lock."""
        self.backend.close()

    # --- Book-scoped path properties ---

    @property
    def book_root(self) -> str:
        return f"books/{self.book_slug}"

    @property
    def book_note_path(self) -> str:
        return f"{self.book_root}/book.md"

    @property
    def overview_folder(self) -> str:
        return f"{self.book_root}/overview"

    @property
    def blueprint_path(self) -> str:
        return f"{self.overview_folder}/blueprint.md"

    @property
    def director_secrets_path(self) -> str:
        return f"{self.overview_folder}/director-secrets.md"

    @property
    def editorial_notes_path(self) -> str:
        return f"{self.overview_folder}/editorial-notes.md"

    @property
    def book_structure_path(self) -> str:
        return f"{self.overview_folder}/book-structure.md"

    @property
    def publishing_plan_path(self) -> str:
        return f"{self.overview_folder}/publishing-plan.md"

    @property
    def overall_summary_path(self) -> str:
        return f"{self.overview_folder}/overall-summary.md"

    @property
    def chapters_folder(self) -> str:
        return f"{self.book_root}/chapters"

    @property
    def manuscript_folder(self) -> str:
        return f"{self.book_root}/manuscript"

    @property
    def publishing_folder(self) -> str:
        return f"{self.book_root}/publishing"

    def is_other_book_path(self, rel_path: str) -> bool:
        """Returns ``True`` if ``rel_path`` lies in another book's archive."""
        cleaned = str(rel_path or "").strip().lstrip("/")
        if cleaned.startswith(f"{self.backend.project_name}/"):
            cleaned = cleaned[len(self.backend.project_name) + 1 :]
        if not cleaned.startswith("books/"):
            return False
        return not cleaned.startswith(f"{self.book_root}/")

    def is_protected_lifecycle_path(self, rel_path: str) -> bool:
        """
        Returns ``True`` if ``rel_path`` is an internal book-lifecycle file
        that must not be mutated via generic ``bm_write`` / ``bm_edit``.
        """
        cleaned = str(rel_path or "").strip().lstrip("/")
        if cleaned.startswith(f"{self.backend.project_name}/"):
            cleaned = cleaned[len(self.backend.project_name) + 1 :]
        lowered = cleaned.lower()
        if not lowered.startswith("books/"):
            return False
        parts = lowered.split("/")
        if len(parts) < 3:
            return False
        sub = "/".join(parts[2:])
        if sub == "book.md":
            return True
        if sub.startswith(("overview/", "manuscript/", "publishing/")):
            return True
        if sub in ("overview", "manuscript", "publishing"):
            return True
        if sub.startswith("chapters/"):
            name = parts[-1]
            if name.endswith("_plan.md") or "_critique_" in name:
                return True
        return False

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

    # --- Startup state, chronology, & domain-neutral taxonomy ---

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

    def load_book_metadata(self) -> dict[str, Any]:
        """Loads YAML frontmatter from ``books/<book_slug>/book.md``."""
        note = self._read_note_json(self.book_note_path)
        if not note:
            return {}
        fm, _ = split_frontmatter(str(note.get("content") or ""))
        fm_api = note.get("frontmatter")
        if isinstance(fm_api, Mapping):
            return {**fm, **dict(fm_api)}
        return fm

    def is_manuscript_complete(self) -> bool:
        """Returns ``True`` when Phase 2 manuscript drafting is finished."""
        status = str(self.load_book_metadata().get("status") or "")
        return status in ("manuscript_complete", "complete")

    def is_book_complete(self) -> bool:
        """Returns ``True`` when Phase 1–3 are completely finished."""
        return str(self.load_book_metadata().get("status") or "") == "complete"

    def get_future_book_slugs(self) -> tuple[str, ...]:
        """Returns chronologically later ``spoiler_books`` slugs for prequels."""
        meta = self.load_book_metadata()
        raw = meta.get("spoiler_books")
        if not raw:
            bp = self.load_book_blueprint()
            if bp is not None:
                return bp.spoiler_books
            return ()
        return tuple(_normalise_str_list(raw))

    def has_existing_universe(self) -> bool:
        """
        Returns ``True`` when the vault already holds universe notes or prior
        books (excluding the current book's folder).
        """
        for node in self._find_files("/"):
            rel = str(node.get("file_path") or "").lstrip("/")
            if not rel or rel.startswith(f"{self.book_root}/"):
                continue
            return True
        return False

    def load_taxonomy(self) -> list[CategorySpec]:
        """Loads categories from ``taxonomy.md``, falling back if empty."""
        note = self._read_note_json(TAXONOMY_PATH)
        if not note:
            return list(FALLBACK_CATEGORIES)
        parsed = parse_taxonomy_markdown(str(note.get("content") or ""))
        return parsed if parsed else list(FALLBACK_CATEGORIES)

    def save_taxonomy(self, categories: Sequence[CategorySpec]) -> str:
        """Writes ``taxonomy.md`` with deduplicated category specs."""
        deduped: list[CategorySpec] = []
        seen: set[str] = set()
        for cat in categories:
            folder = slugify_category(cat.folder)
            if not folder or folder in seen or folder == "books":
                continue
            seen.add(folder)
            deduped.append(
                CategorySpec(
                    folder=folder,
                    note_type=slugify_category(
                        cat.note_type or _singularise_type(folder)
                    ),
                    description=cat.description or f"Universe notes for {folder}.",
                    example_tags=cat.example_tags,
                )
            )
        if not deduped:
            deduped = list(FALLBACK_CATEGORIES)
        rendered = render_taxonomy_markdown(deduped)
        return self._write_note(
            TAXONOMY_PATH, rendered, overwrite=True, note_type="taxonomy"
        )

    def discover_or_seed_taxonomy(
        self, proposed: Sequence[CategorySpec] | None = None
    ) -> list[CategorySpec]:
        """
        Loads ``taxonomy.md`` (merging any newly proposed categories
        non-destructively in shared universes), or discovers pre-existing
        vault folders and writes ``taxonomy.md``.
        """
        existing_note = self._read_note_json(TAXONOMY_PATH)
        if existing_note:
            existing = parse_taxonomy_markdown(str(existing_note.get("content") or ""))
            if not proposed:
                return existing if existing else list(FALLBACK_CATEGORIES)
            seen = {c.folder for c in existing}
            merged = list(existing)
            changed = False
            for cat in proposed:
                folder = slugify_category(cat.folder)
                if not folder or folder in seen or folder == "books":
                    continue
                seen.add(folder)
                changed = True
                merged.append(
                    CategorySpec(
                        folder=folder,
                        note_type=slugify_category(
                            cat.note_type or _singularise_type(folder)
                        ),
                        description=cat.description or f"Universe notes for {folder}.",
                        example_tags=cat.example_tags,
                    )
                )
            if changed:
                self.save_taxonomy(merged)
            return merged if merged else list(FALLBACK_CATEGORIES)

        discovered: list[CategorySpec] = []
        seen = set()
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
                    description=cat.description or f"Universe notes for {folder}.",
                    example_tags=cat.example_tags,
                )
            )

        if not discovered:
            discovered = list(FALLBACK_CATEGORIES)

        self.save_taxonomy(discovered)
        return discovered

    def format_taxonomy_for_prompt(self) -> str:
        """Formats the universe taxonomy concisely for LLM prompts."""
        categories = self.load_taxonomy()
        lines: list[str] = []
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

    # --- Universe index, Temporal Firewall filters & dynamic overviews ---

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

    def is_future_only_note_content(
        self,
        file_path: str,
        frontmatter: Mapping[str, Any] | None,
        raw_content: str,
        future_slugs: Sequence[str],
    ) -> bool:
        """
        Returns ``True`` when a note's provenance belongs exclusively to one or
        more chronologically later ``future_slugs``.
        """
        future_set = {str(s).strip().lower() for s in future_slugs if str(s).strip()}
        if not future_set:
            return False

        cleaned = file_path.strip().lstrip("/").lower()
        for slug in future_set:
            if cleaned == f"books/{slug}" or cleaned.startswith(f"books/{slug}/"):
                return True

        fm = dict(frontmatter or {})
        if not fm and raw_content:
            fm, body = split_frontmatter(raw_content)
        else:
            _, body = split_frontmatter(raw_content)

        book_tags: set[str] = set()
        for tag in _normalise_str_list(fm.get("tags")):
            low = tag.lower().lstrip("#")
            if low.startswith("book-"):
                book_tags.add(low[len("book-") :])
        for match in re.finditer(r"#book-([a-zA-Z0-9_\-]+)", body):
            book_tags.add(match.group(1).lower())
        book_slug_fm = str(fm.get("book_slug") or "").strip().lower()
        if book_slug_fm:
            book_tags.add(book_slug_fm)

        if not book_tags:
            return False
        return book_tags.issubset(future_set)

    def is_future_only_note(self, file_path: str, future_slugs: Sequence[str]) -> bool:
        """Reads a note if needed and checks ``is_future_only_note_content``."""
        future_set = {str(s).strip().lower() for s in future_slugs if str(s).strip()}
        if not future_set:
            return False
        cleaned = file_path.strip().lstrip("/").lower()
        for slug in future_set:
            if cleaned == f"books/{slug}" or cleaned.startswith(f"books/{slug}/"):
                return True
        if cleaned == TAXONOMY_PATH or cleaned.startswith("books/"):
            return False
        data = self._read_note_json(file_path)
        if not data:
            return False
        fm = data.get("frontmatter")
        raw = str(data.get("content") or "")
        return self.is_future_only_note_content(
            file_path,
            fm if isinstance(fm, Mapping) else None,
            raw,
            future_slugs,
        )

    def list_category_notes(self, folder: str) -> list[NoteRecord]:
        """Returns indexed universe notes located inside ``folder/``."""
        prefix = f"{folder.strip('/')}/"
        return [
            rec for rec in self.refresh_note_index() if rec.file_path.startswith(prefix)
        ]

    def build_vault_overview(
        self,
        *,
        max_per_category: int = 15,
        max_total: int = 60,
        exclude_future_books: Sequence[str] = (),
    ) -> str:
        """
        Builds a compact Markdown overview grouped dynamically by
        ``taxonomy.md`` categories, prioritising active-book notes first and
        filtering future-book-only notes when ``exclude_future_books`` is set.
        """
        records = self.refresh_note_index()
        if not records:
            return ""

        future_tuple = tuple(exclude_future_books)
        if future_tuple:
            records = [
                rec
                for rec in records
                if not self.is_future_only_note(rec.file_path, future_tuple)
            ]
        if not records:
            return ""

        active_tag = f"book-{self.book_slug}".lower()

        def _priority_key(rec: NoteRecord) -> tuple[int, str]:
            has_active = any(t.lower() == active_tag for t in rec.tags)
            return (0 if has_active else 1, rec.title.lower())

        by_folder: dict[str, list[NoteRecord]] = {}
        for rec in records:
            folder = rec.file_path.split("/", 1)[0] if "/" in rec.file_path else "root"
            by_folder.setdefault(folder, []).append(rec)

        ordered_folders: list[str] = [
            cat.folder for cat in self.load_taxonomy() if cat.folder in by_folder
        ]
        for folder in sorted(by_folder):
            if folder not in ordered_folders:
                ordered_folders.append(folder)

        sections: list[str] = []
        total_emitted = 0
        for folder in ordered_folders:
            if total_emitted >= max_total:
                remaining_folders = [
                    f for f in ordered_folders[ordered_folders.index(folder) :]
                ]
                sections.append(
                    f"*(Additional folders omitted for brevity: "
                    f"{', '.join(remaining_folders)}; use bm_search/bm_list)*"
                )
                break
            items = sorted(by_folder[folder], key=_priority_key)
            budget = min(max_per_category, max_total - total_emitted)
            heading = folder.replace("-", " ").title()
            lines = [f"### {heading}"]
            for rec in items[:budget]:
                alias_note = (
                    f" [aliases: {', '.join(rec.aliases)}]" if rec.aliases else ""
                )
                lines.append(
                    f"* **{rec.title}** (`{rec.file_path}`){alias_note}: {rec.summary}"
                )
                total_emitted += 1
            if len(items) > budget:
                lines.append(
                    f"* *(+{len(items) - budget} more; use bm_search or "
                    f"bm_list on '{folder}')*"
                )
            sections.append("\n".join(lines))
        return "\n\n".join(sections)

    def list_prior_books(
        self, *, exclude_slugs: Sequence[str] = ()
    ) -> list[dict[str, str]]:
        """Returns enriched metadata & synopses of other books in the vault."""
        excluded = {s.strip().lower() for s in exclude_slugs if s.strip()}
        books: list[dict[str, str]] = []
        for node in self._find_files("books", name="book.md"):
            rel = str(node.get("file_path") or "").lstrip("/")
            if not rel or rel == self.book_note_path:
                continue
            read_data = self._read_note_json(rel)
            if not read_data:
                continue
            fm, body = split_frontmatter(str(read_data.get("content") or ""))
            slug = str(fm.get("book_slug") or "")
            if slug.lower() in excluded:
                continue
            books.append(
                {
                    "book_slug": slug,
                    "book_title": str(fm.get("book_title") or fm.get("title") or rel),
                    "book_form": str(fm.get("book_form") or "book"),
                    "universe_relation": str(
                        fm.get("universe_relation") or "standalone"
                    ),
                    "timeline_position": str(fm.get("timeline_position") or ""),
                    "spoiler_books": ", ".join(
                        _normalise_str_list(fm.get("spoiler_books"))
                    ),
                    "status": str(fm.get("status") or "unknown"),
                    "summary": extract_note_summary(fm, body),
                }
            )
        return books

    def build_universe_context(
        self,
        *,
        max_per_category: int = 12,
        max_total: int = 50,
        exclude_future_books: Sequence[str] = (),
    ) -> str:
        """
        Compiles a domain-neutral shared-universe brief (prior books and
        grouped vault overview) for books sharing a vault.
        """
        sections: list[str] = []
        prior_books = self.list_prior_books(exclude_slugs=exclude_future_books)
        if prior_books:
            book_lines = ["## Prior Books in This Universe"]
            for book in prior_books:
                rel_meta = book["universe_relation"]
                era = (
                    f", timeline: {book['timeline_position']}"
                    if book["timeline_position"]
                    else ""
                )
                book_lines.append(
                    f"- **{book['book_title']}** (`{book['book_slug']}`, "
                    f"{book['book_form']}, {rel_meta}{era}, "
                    f"status={book['status']}): "
                    f"{book['summary'] or 'No overall summary recorded yet.'}"
                )
            sections.append("\n".join(book_lines))

        vault_ov = self.build_vault_overview(
            max_per_category=max_per_category,
            max_total=max_total,
            exclude_future_books=exclude_future_books,
        )
        if vault_ov:
            sections.append(f"## Shared Knowledge Graph\n\n{vault_ov}")
        return "\n\n".join(sections).strip()

    # --- Phase 1, 2, 3 Checkpoint Persistence & Reconstruction ---

    def save_book_blueprint(self, blueprint: BookBlueprint) -> str:
        """
        Persists Director-only ``blueprint.md``, optional
        ``director-secrets.md``, initial ``editorial-notes.md``, and updates
        ``book.md`` (``initialised: true``, ``status: in_progress``).
        """
        self.book_title = blueprint.book_title
        bp_fm: dict[str, Any] = {
            "title": f"{blueprint.book_title} — Blueprint",
            "type": "blueprint",
            "book_slug": self.book_slug,
            "book_title": blueprint.book_title,
            "book_form": blueprint.book_form,
            "writing_tone": blueprint.writing_tone,
            "setting": blueprint.setting,
            "target_scope": blueprint.target_scope,
            "estimated_chapter_range": blueprint.estimated_chapter_range,
            "pacing_milestones": list(blueprint.pacing_milestones),
            "universe_relation": blueprint.universe_relation,
            "timeline_position": blueprint.timeline_position,
            "spoiler_books": list(blueprint.spoiler_books),
            "tags": ["overview", "director-only", f"book-{self.book_slug}"],
        }
        milestones_md = (
            "\n".join(f"- [ ] {m}" for m in blueprint.pacing_milestones)
            or "- (Open-ended)"
        )
        bp_body = (
            f"# {blueprint.book_title} — Master Blueprint\n\n"
            f"**Form:** {blueprint.book_form}\n"
            f"**Writing Tone:** {blueprint.writing_tone}\n"
            f"**Setting:** {blueprint.setting}\n"
            f"**Estimated Chapter Range:** "
            f"{blueprint.estimated_chapter_range or 'Open-ended'}\n\n"
            f"## Blueprint\n{blueprint.blueprint.strip()}\n\n"
            f"## Initial Direction\n{blueprint.initial_direction.strip()}\n\n"
            f"## Pacing Milestones\n{milestones_md}\n"
        )
        self._write_note(
            self.blueprint_path,
            render_markdown_note(bp_fm, bp_body),
            overwrite=True,
            note_type="blueprint",
        )

        if blueprint.director_secrets.strip():
            sec_fm = {
                "title": f"{blueprint.book_title} — Director Secrets",
                "type": "director_secrets",
                "book_slug": self.book_slug,
                "tags": [
                    "overview",
                    "director-only",
                    f"book-{self.book_slug}",
                ],
            }
            sec_body = (
                f"# {blueprint.book_title} — Director Secrets\n\n"
                f"{blueprint.director_secrets.strip()}\n"
            )
            self._write_note(
                self.director_secrets_path,
                render_markdown_note(sec_fm, sec_body),
                overwrite=True,
                note_type="director_secrets",
            )

        initial_notes = (
            f"## Milestone Progress\n{milestones_md}\n\n"
            f"## Active Threads & Decisions\n"
            f"- Initial direction: {blueprint.initial_direction.strip()}\n"
        )
        self.save_editorial_notes(initial_notes)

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
        book_fm: dict[str, Any] = {
            "title": blueprint.book_title,
            "type": "book",
            "book_slug": self.book_slug,
            "book_title": blueprint.book_title,
            "book_form": blueprint.book_form,
            "writing_tone": blueprint.writing_tone,
            "setting": blueprint.setting,
            "main_topic": main_topic,
            "author": author,
            "universe_relation": blueprint.universe_relation,
            "timeline_position": blueprint.timeline_position,
            "spoiler_books": list(blueprint.spoiler_books),
            "status": "in_progress",
            "initialised": True,
            "tags": ["book", f"book-{self.book_slug}"],
            "summary": (f"{blueprint.book_form.title()} '{blueprint.book_title}'."),
        }
        book_body = (
            f"# {blueprint.book_title}\n\n"
            f"## Summary\n{book_fm['summary']}\n\n"
            f"## Observations\n"
            f"- [status] Book Architect initialised blueprint #status\n\n"
            f"## Relations\n"
            f"- has_blueprint [[{self.blueprint_path.removesuffix('.md')}]]\n"
        )
        return self._write_note(
            self.book_note_path,
            render_markdown_note(book_fm, book_body),
            overwrite=True,
            note_type="book",
        )

    def load_book_blueprint(self) -> BookBlueprint | None:
        """Loads ``BookBlueprint`` from ``overview/blueprint.md``."""
        note = self._read_note_json(self.blueprint_path)
        if not note:
            return None
        fm, body = split_frontmatter(str(note.get("content") or ""))
        bp_match = re.search(
            r"##\s*Blueprint\s*\n(.*?)(?=\n##\s+Initial Direction|\Z)",
            body,
            re.DOTALL,
        )
        dir_match = re.search(
            r"##\s*Initial Direction\s*\n(.*?)(?=\n##\s+Pacing Milestones|\Z)",
            body,
            re.DOTALL,
        )
        director_secrets = ""
        sec_note = self._read_note_json(self.director_secrets_path)
        if sec_note:
            _, sec_body = split_frontmatter(str(sec_note.get("content") or ""))
            sec_lines = sec_body.strip().splitlines()
            if sec_lines and sec_lines[0].startswith("# "):
                sec_body = "\n".join(sec_lines[1:]).strip()
            director_secrets = sec_body.strip()

        raw_rel = str(fm.get("universe_relation") or "standalone")
        valid_rels = {
            "standalone",
            "sequel",
            "prequel",
            "parallel",
            "companion",
        }
        rel_val = cast(
            UniverseRelation,
            raw_rel if raw_rel in valid_rels else "standalone",
        )
        return BookBlueprint(
            book_title=str(fm.get("book_title") or self.book_title),
            writing_tone=str(fm.get("writing_tone") or ""),
            book_form=str(fm.get("book_form") or "book"),
            blueprint=bp_match.group(1).strip() if bp_match else body.strip(),
            initial_direction=dir_match.group(1).strip() if dir_match else "",
            pacing_milestones=tuple(_normalise_str_list(fm.get("pacing_milestones"))),
            estimated_chapter_range=str(fm.get("estimated_chapter_range") or ""),
            director_secrets=director_secrets,
            setting=str(fm.get("setting") or ""),
            target_scope=str(fm.get("target_scope") or ""),
            universe_relation=rel_val,
            timeline_position=str(fm.get("timeline_position") or ""),
            spoiler_books=tuple(_normalise_str_list(fm.get("spoiler_books"))),
        )

    def save_editorial_notes(self, notes: str) -> str:
        """Persists Director-only ``overview/editorial-notes.md``."""
        fm = {
            "title": f"{self.book_title} — Editorial Notes",
            "type": "editorial_notes",
            "book_slug": self.book_slug,
            "tags": ["overview", "director-only", f"book-{self.book_slug}"],
        }
        body = f"# {self.book_title} — Editorial Notes\n\n{notes.strip()}\n"
        return self._write_note(
            self.editorial_notes_path,
            render_markdown_note(fm, body),
            overwrite=True,
            note_type="editorial_notes",
        )

    def load_editorial_notes(self) -> str:
        """Loads ``overview/editorial-notes.md`` body text."""
        note = self._read_note_json(self.editorial_notes_path)
        if not note:
            return ""
        _, body = split_frontmatter(str(note.get("content") or ""))
        lines = body.strip().splitlines()
        if lines and lines[0].startswith("# "):
            body = "\n".join(lines[1:]).strip()
        return body.strip()

    def append_editorial_notes(
        self,
        update: str,
        *,
        chapter_num: int | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> str:
        """
        Appends an editorial note and compacts older resolved entries if the
        document grows beyond ~5% of ``resolved_context_window``.
        """
        cleaned = (update or "").strip()
        if not cleaned:
            return self.load_editorial_notes()
        existing = self.load_editorial_notes()
        prefix = f"[Ch. {chapter_num}] " if chapter_num is not None else ""
        new_entry = f"- {prefix}{cleaned}"
        combined = f"{existing}\n{new_entry}".strip() if existing else new_entry

        from src.llm.provider import get_resolved_context_window

        cfg = config if config is not None else self.config
        ctx_tokens = get_resolved_context_window(cfg)
        char_budget = max(2_000, int(ctx_tokens * 4 * 0.05))
        if len(combined) > char_budget:
            lines = combined.splitlines()
            milestone_lines = [
                ln for ln in lines if ln.strip().startswith(("## ", "- ["))
            ]
            other_lines = [
                ln for ln in lines if ln not in milestone_lines and ln.strip()
            ]
            kept_tail = other_lines[-15:]
            sections = []
            if milestone_lines:
                sections.append("\n".join(milestone_lines))
            if kept_tail:
                sections.append("## Recent Editorial Notes\n" + "\n".join(kept_tail))
            combined = "\n\n".join(sections).strip()
        self.save_editorial_notes(combined)
        return combined

    def mark_manuscript_complete(self, closing_rationale: str = "") -> str:
        """Marks ``book.md`` ``status: manuscript_complete`` after Phase 2."""
        fm = self.load_book_metadata()
        fm.update(
            {
                "title": self.book_title,
                "type": "book",
                "book_slug": self.book_slug,
                "book_title": self.book_title,
                "status": "manuscript_complete",
                "initialised": True,
            }
        )
        note = closing_rationale.strip() or "Manuscript chapters completed."
        body = (
            f"# {self.book_title}\n\n"
            f"## Summary\n{fm.get('summary') or note}\n\n"
            f"## Observations\n"
            f"- [status] Manuscript complete: {note} #status\n\n"
            f"## Relations\n"
            f"- has_blueprint [[{self.blueprint_path.removesuffix('.md')}]]\n"
        )
        return self._write_note(
            self.book_note_path,
            render_markdown_note(fm, body),
            overwrite=True,
            note_type="book",
        )

    def mark_book_complete(
        self,
        overall_summary: str,
        *,
        telemetry: RunTelemetry | None = None,
    ) -> str:
        """Marks ``book.md`` ``status: complete`` with final synopsis."""
        cleaned = (overall_summary or "").strip()
        fm = self.load_book_metadata()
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
        if telemetry is not None:
            fm["telemetry"] = telemetry.to_dict()
        body = (
            f"# {self.book_title}\n\n"
            f"## Summary\n{cleaned or 'Completed manuscript.'}\n\n"
            f"## Observations\n"
            f"- [status] Completed book and publishing assembly #status\n\n"
            f"## Relations\n"
            f"- has_blueprint [[{self.blueprint_path.removesuffix('.md')}]]\n"
        )
        return self._write_note(
            self.book_note_path,
            render_markdown_note(fm, body),
            overwrite=True,
            note_type="book",
        )

    # --- Chapter plans, prose, critiques & summaries ---

    def chapter_plan_path(self, chapter_num: int) -> str:
        return f"{self.chapters_folder}/chapter_{chapter_num:02d}_plan.md"

    def chapter_critique_path(self, chapter_num: int, round_num: int) -> str:
        return (
            f"{self.chapters_folder}/chapter_{chapter_num:02d}_critique_r{round_num}.md"
        )

    def _chapter_prose_path(self, chapter_num: int, chapter_title: str) -> str:
        safe = sanitize_filename(chapter_title, max_length=40)
        return f"{self.manuscript_folder}/chapter_{chapter_num:02d}_{safe}.md"

    def _section_prose_path(
        self, chapter_num: int, section_num: int, section_title: str
    ) -> str:
        safe = sanitize_filename(section_title, max_length=40)
        return (
            f"{self.manuscript_folder}/"
            f"chapter_{chapter_num:02d}_sec_{section_num:02d}_{safe}.md"
        )

    def _chapter_summary_path(self, chapter_num: int, chapter_title: str) -> str:
        safe = sanitize_filename(chapter_title, max_length=40)
        return f"{self.chapters_folder}/chapter_{chapter_num:02d}_{safe}_summary.md"

    def save_chapter_plan(self, plan: ChapterPlan) -> str:
        """Persists ``ChapterPlan`` to ``chapters/chapter_NN_plan.md``."""
        fm: dict[str, Any] = {
            "title": (
                f"{self.book_title} — Chapter {plan.chapter_num} Plan: {plan.title}"
            ),
            "type": "chapter_plan",
            "book_slug": self.book_slug,
            "chapter_num": plan.chapter_num,
            "chapter_title": plan.title,
            "objective": plan.objective,
            "structure_mode": plan.structure_mode,
            "sections": [
                {
                    "title": sec.title,
                    "brief": sec.brief,
                    "target_words": sec.target_words,
                }
                for sec in plan.sections
            ],
            "target_words": plan.target_words,
            "formatting_notes": plan.formatting_notes,
            "scope_boundaries": plan.scope_boundaries,
            "relevant_memory_hints": list(plan.relevant_memory_hints),
            "stage": plan.stage,
            "revision_round": plan.revision_round,
            "tags": [
                "chapter_plan",
                f"book-{self.book_slug}",
                f"chapter-{plan.chapter_num}",
            ],
        }
        sec_lines = [
            f"{idx}. **{sec.title}**: {sec.brief}"
            for idx, sec in enumerate(plan.sections, start=1)
        ]
        body = (
            f"# Chapter {plan.chapter_num} Plan: {plan.title}\n\n"
            f"**Structure Mode:** {plan.structure_mode}\n"
            f"**Stage:** {plan.stage} (revision_round={plan.revision_round})\n\n"
            f"## Objective\n{plan.objective}\n\n"
            f"## Scope Boundaries\n"
            f"{plan.scope_boundaries or '(None specified)'}\n\n"
            f"## Formatting Notes\n"
            f"{plan.formatting_notes or '(Standard Markdown)'}\n"
        )
        if sec_lines:
            body += "\n## Planned Sections\n" + "\n".join(sec_lines) + "\n"
        return self._write_note(
            self.chapter_plan_path(plan.chapter_num),
            render_markdown_note(fm, body),
            overwrite=True,
            note_type="chapter_plan",
        )

    def load_chapter_plan(self, chapter_num: int) -> ChapterPlan | None:
        """Loads ``ChapterPlan`` from ``chapters/chapter_NN_plan.md``."""
        note = self._read_note_json(self.chapter_plan_path(chapter_num))
        if not note:
            return None
        fm, _ = split_frontmatter(str(note.get("content") or ""))
        fm_api = note.get("frontmatter")
        if isinstance(fm_api, Mapping):
            fm = {**fm, **dict(fm_api)}
        raw_secs = fm.get("sections") or []
        sections: list[SectionPlan] = []
        if isinstance(raw_secs, list):
            for entry in raw_secs:
                if isinstance(entry, Mapping):
                    t = str(entry.get("title") or "").strip()
                    b = str(entry.get("brief") or "").strip()
                    tw = int(entry.get("target_words") or 0)
                    if t:
                        sections.append(SectionPlan(title=t, brief=b, target_words=tw))
        mode_raw = str(fm.get("structure_mode") or "continuous")
        mode: StructureMode = "sectioned" if mode_raw == "sectioned" else "continuous"
        stage_raw = str(fm.get("stage") or "planned")
        valid_stages = {"planned", "drafted", "revising", "reviewed", "complete"}
        stage: ChapterStage = cast(
            ChapterStage, stage_raw if stage_raw in valid_stages else "planned"
        )
        return ChapterPlan(
            chapter_num=int(fm.get("chapter_num") or chapter_num),
            title=str(fm.get("chapter_title") or f"Chapter {chapter_num}"),
            objective=str(fm.get("objective") or ""),
            structure_mode=mode,
            sections=tuple(sections),
            target_words=int(fm.get("target_words") or 2000),
            formatting_notes=str(fm.get("formatting_notes") or ""),
            scope_boundaries=str(fm.get("scope_boundaries") or ""),
            relevant_memory_hints=tuple(
                _normalise_str_list(fm.get("relevant_memory_hints"))
            ),
            stage=stage,
            revision_round=int(fm.get("revision_round") or 0),
        )

    def update_chapter_plan_stage(
        self,
        chapter_num: int,
        stage: ChapterStage,
        *,
        revision_round: int | None = None,
    ) -> ChapterPlan:
        """Updates and persists ``stage`` (and optional ``revision_round``)."""
        plan = self.load_chapter_plan(chapter_num)
        if plan is None:
            raise ValueError(
                f"Cannot update stage: plan for Chapter {chapter_num} missing."
            )
        updated = ChapterPlan(
            chapter_num=plan.chapter_num,
            title=plan.title,
            objective=plan.objective,
            structure_mode=plan.structure_mode,
            sections=plan.sections,
            target_words=plan.target_words,
            formatting_notes=plan.formatting_notes,
            scope_boundaries=plan.scope_boundaries,
            relevant_memory_hints=plan.relevant_memory_hints,
            stage=stage,
            revision_round=(
                revision_round if revision_round is not None else plan.revision_round
            ),
        )
        self.save_chapter_plan(updated)
        return updated

    def save_chapter_prose(
        self, chapter_num: int, chapter_title: str, content: str
    ) -> str:
        """Saves full continuous chapter prose as a checkpoint note."""
        rel_path = self._chapter_prose_path(chapter_num, chapter_title)
        failed = not content or "Content generation failed" in content
        fm = {
            "title": (f"{self.book_title} — Chapter {chapter_num}: {chapter_title}"),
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

    def save_section_prose(
        self,
        chapter_num: int,
        section_num: int,
        section_title: str,
        content: str,
        *,
        chapter_title: str = "",
    ) -> str:
        """Saves one sectioned-chapter unit prose as a checkpoint note."""
        rel_path = self._section_prose_path(chapter_num, section_num, section_title)
        failed = not content or "Content generation failed" in content
        fm = {
            "title": (
                f"{self.book_title} — Ch. {chapter_num} Sec. {section_num}: "
                f"{section_title}"
            ),
            "type": "chapter_section",
            "book_slug": self.book_slug,
            "book_title": self.book_title,
            "chapter_num": chapter_num,
            "chapter_title": chapter_title,
            "section_num": section_num,
            "section_title": section_title,
            "status": "failed" if failed else "complete",
            "tags": [
                "manuscript",
                f"book-{self.book_slug}",
                f"chapter-{chapter_num}",
                f"section-{section_num}",
            ],
        }
        rendered = render_markdown_note(fm, content.strip() + "\n")
        saved = self._write_note(
            rel_path, rendered, overwrite=True, note_type="chapter_section"
        )
        logging.info(
            "Saved Chapter %d Section %d prose checkpoint: %s",
            chapter_num,
            section_num,
            saved,
        )
        return saved

    def load_chapter_sections_prose(self, plan: ChapterPlan) -> dict[int, str]:
        """
        Loads valid saved prose units for ``plan``: key ``1`` for continuous
        chapters, or ``1..M`` for sectioned chapters.
        """
        loaded: dict[int, str] = {}
        if plan.structure_mode == "sectioned" and plan.sections:
            for idx in range(1, len(plan.sections) + 1):
                matches = sorted(
                    self._find_files(
                        self.manuscript_folder,
                        name=f"chapter_{plan.chapter_num:02d}_sec_{idx:02d}_*.md",
                    ),
                    key=lambda n: str(n.get("file_path") or ""),
                )
                if not matches:
                    continue
                note = self._read_note_json(str(matches[0].get("file_path") or ""))
                if not note:
                    continue
                fm, body = split_frontmatter(str(note.get("content") or ""))
                text = body.strip()
                if (
                    text
                    and "Content generation failed" not in text
                    and fm.get("status") != "failed"
                ):
                    loaded[idx] = text
        else:
            matches = [
                n
                for n in sorted(
                    self._find_files(
                        self.manuscript_folder,
                        name=f"chapter_{plan.chapter_num:02d}_*.md",
                    ),
                    key=lambda n: str(n.get("file_path") or ""),
                )
                if "_sec_" not in str(n.get("file_path") or "")
            ]
            if matches:
                note = self._read_note_json(str(matches[0].get("file_path") or ""))
                if note:
                    fm, body = split_frontmatter(str(note.get("content") or ""))
                    text = body.strip()
                    if (
                        text
                        and "Content generation failed" not in text
                        and fm.get("status") != "failed"
                    ):
                        loaded[1] = text
        return loaded

    def save_chapter_critique(self, chapter_num: int, critique: ChapterCritique) -> str:
        """Persists Critic review to ``chapters/chapter_NN_critique_rR.md``."""
        fm: dict[str, Any] = {
            "title": (
                f"{self.book_title} — Chapter {chapter_num} Critique "
                f"(Round {critique.round_num})"
            ),
            "type": "chapter_critique",
            "book_slug": self.book_slug,
            "chapter_num": chapter_num,
            "round_num": critique.round_num,
            "verdict": critique.verdict,
            "overall_assessment": critique.overall_assessment,
            "affected_sections": list(critique.affected_sections),
            "auto_approved_minor_only": critique.auto_approved_minor_only,
            "latex_errors": list(critique.latex_errors),
            "issues": [
                {
                    "severity": iss.severity,
                    "category": iss.category,
                    "section": iss.section,
                    "description": iss.description,
                    "suggestion": iss.suggestion,
                }
                for iss in critique.issues
            ],
            "tags": [
                "critique",
                f"book-{self.book_slug}",
                f"chapter-{chapter_num}",
            ],
        }
        issue_lines = [
            f"- **[{iss.severity.upper()}] ({iss.category})** "
            f"{f'[{iss.section}] ' if iss.section else ''}"
            f"{iss.description}"
            + (f" — Suggestion: {iss.suggestion}" if iss.suggestion else "")
            for iss in critique.issues
        ]
        body = (
            f"# Chapter {chapter_num} Critique — Round {critique.round_num}\n\n"
            f"**Verdict:** {critique.verdict}\n"
            f"**Assessment:** {critique.overall_assessment}\n\n"
            f"## Issues\n" + ("\n".join(issue_lines) or "- None") + "\n"
        )
        return self._write_note(
            self.chapter_critique_path(chapter_num, critique.round_num),
            render_markdown_note(fm, body),
            overwrite=True,
            note_type="chapter_critique",
        )

    def load_latest_critique(self, chapter_num: int) -> ChapterCritique | None:
        """Loads the highest-round critique saved for ``chapter_num``."""
        matches = sorted(
            self._find_files(
                self.chapters_folder,
                name=f"chapter_{chapter_num:02d}_critique_r*.md",
            ),
            key=lambda n: str(n.get("file_path") or ""),
        )
        if not matches:
            return None
        note = self._read_note_json(str(matches[-1].get("file_path") or ""))
        if not note:
            return None
        fm, _ = split_frontmatter(str(note.get("content") or ""))
        fm_api = note.get("frontmatter")
        if isinstance(fm_api, Mapping):
            fm = {**fm, **dict(fm_api)}
        issues: list[CritiqueIssue] = []
        for entry in fm.get("issues") or []:
            if not isinstance(entry, Mapping):
                continue
            sev_raw = str(entry.get("severity") or "minor").lower()
            sev: CritiqueSeverity = "major" if sev_raw == "major" else "minor"
            issues.append(
                CritiqueIssue(
                    severity=sev,
                    category=str(entry.get("category") or "general"),
                    section=str(entry.get("section") or ""),
                    description=str(entry.get("description") or ""),
                    suggestion=str(entry.get("suggestion") or ""),
                )
            )
        verdict_raw = str(fm.get("verdict") or "approve").lower()
        verdict: CritiqueVerdict = "revise" if verdict_raw == "revise" else "approve"
        return ChapterCritique(
            round_num=int(fm.get("round_num") or 1),
            verdict=verdict,
            overall_assessment=str(fm.get("overall_assessment") or ""),
            affected_sections=tuple(_normalise_str_list(fm.get("affected_sections"))),
            issues=tuple(issues),
            latex_errors=tuple(_normalise_str_list(fm.get("latex_errors"))),
            auto_approved_minor_only=bool(fm.get("auto_approved_minor_only", False)),
        )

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
        logging.info(
            "Saved Chapter %d summary to Basic Memory: %s",
            chapter_num,
            saved,
        )
        return saved

    def _load_chapter_summary_text(self, chapter_num: int) -> str:
        sum_files = sorted(
            self._find_files(
                self.chapters_folder,
                name=f"chapter_{chapter_num:02d}_*_summary.md",
            ),
            key=lambda n: str(n.get("file_path") or ""),
        )
        if not sum_files:
            return ""
        sum_note = self._read_note_json(str(sum_files[0].get("file_path") or ""))
        if not sum_note:
            return ""
        s_fm, s_body = split_frontmatter(str(sum_note.get("content") or ""))
        return extract_note_summary(s_fm, s_body)

    def load_chapter_checkpoint(self, chapter_num: int) -> dict[str, str] | None:
        """
        Loads a chapter checkpoint strictly from ``books/<book_slug>/``.

        Returns ``{"content": ..., "summary": ...}`` or ``None`` if absent or
        marked failed.
        """
        plan = self.load_chapter_plan(chapter_num)
        if plan is not None:
            units = self.load_chapter_sections_prose(plan)
            if not units:
                return None
            if plan.structure_mode == "sectioned" and plan.sections:
                if len(units) < len(plan.sections):
                    return None
                parts: list[str] = []
                for idx, sec in enumerate(plan.sections, start=1):
                    parts.append(f"## {sec.title}\n\n{units[idx]}")
                content = "\n\n".join(parts)
            else:
                content = units.get(1, "")
            if not content:
                return None
            return {
                "content": content,
                "summary": self._load_chapter_summary_text(chapter_num),
            }

        prose_files = [
            n
            for n in sorted(
                self._find_files(
                    self.manuscript_folder,
                    name=f"chapter_{chapter_num:02d}_*.md",
                ),
                key=lambda n: str(n.get("file_path") or ""),
            )
            if "_sec_" not in str(n.get("file_path") or "")
        ]
        if not prose_files:
            return None
        prose_note = self._read_note_json(str(prose_files[0].get("file_path") or ""))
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
        return {
            "content": content,
            "summary": self._load_chapter_summary_text(chapter_num),
        }

    def reconstruct_book_progress(
        self,
    ) -> tuple[list[CompletedChapter], ChapterPlan | None]:
        """
        Reconstructs completed chapters and any in-progress ``ChapterPlan``
        for exact crash/pause resumption at stage or section boundaries.
        """
        plan_files = sorted(
            self._find_files(self.chapters_folder, name="chapter_*_plan.md"),
            key=lambda n: str(n.get("file_path") or ""),
        )
        completed: list[CompletedChapter] = []
        in_progress: ChapterPlan | None = None

        for node in plan_files:
            rel = str(node.get("file_path") or "")
            match = re.search(r"chapter_(\d+)_plan\.md$", rel)
            if not match:
                continue
            ch_num = int(match.group(1))
            plan = self.load_chapter_plan(ch_num)
            if plan is None:
                continue
            if plan.stage == "complete":
                units = self.load_chapter_sections_prose(plan)
                if plan.structure_mode == "sectioned" and plan.sections:
                    sec_objs = tuple(
                        SectionContent(
                            title=sec.title,
                            content=units.get(idx, ""),
                        )
                        for idx, sec in enumerate(plan.sections, start=1)
                    )
                else:
                    sec_objs = (SectionContent(title="", content=units.get(1, "")),)
                completed.append(
                    CompletedChapter(
                        chapter_num=plan.chapter_num,
                        title=plan.title,
                        structure_mode=plan.structure_mode,
                        sections=sec_objs,
                        summary=self._load_chapter_summary_text(ch_num),
                        objective=plan.objective,
                    )
                )
            elif in_progress is None:
                in_progress = plan

        return completed, in_progress

    # --- Phase 3 Structure, Publishing Plan & Matter Checkpoints ---

    def save_book_structure(self, structure: BookStructure) -> str:
        """Persists ``overview/book-structure.md``."""
        fm: dict[str, Any] = {
            "title": f"{self.book_title} — Book Structure",
            "type": "book_structure",
            "book_slug": self.book_slug,
            "use_parts": structure.use_parts,
            "parts": [
                {
                    "title": p.title,
                    "subtitle": p.subtitle,
                    "epigraph": p.epigraph,
                    "start_chapter": p.start_chapter,
                    "end_chapter": p.end_chapter,
                }
                for p in structure.parts
            ],
            "chapter_title_overrides": [
                {"chapter_num": num, "title": title}
                for num, title in structure.chapter_title_overrides
            ],
            "tags": ["publishing", f"book-{self.book_slug}"],
        }
        lines = [f"# {self.book_title} — Structure", ""]
        if structure.use_parts and structure.parts:
            for idx, part in enumerate(structure.parts, start=1):
                lines.append(
                    f"- **Part {idx}: {part.title}** "
                    f"(Chapters {part.start_chapter}–{part.end_chapter})"
                )
        else:
            lines.append("- Continuous chapter sequence (no Parts).")
        return self._write_note(
            self.book_structure_path,
            render_markdown_note(fm, "\n".join(lines) + "\n"),
            overwrite=True,
            note_type="book_structure",
        )

    def load_book_structure(self) -> BookStructure | None:
        """Loads ``BookStructure`` from ``overview/book-structure.md``."""
        note = self._read_note_json(self.book_structure_path)
        if not note:
            return None
        fm, _ = split_frontmatter(str(note.get("content") or ""))
        fm_api = note.get("frontmatter")
        if isinstance(fm_api, Mapping):
            fm = {**fm, **dict(fm_api)}
        parts: list[PartPlan] = []
        for entry in fm.get("parts") or []:
            if not isinstance(entry, Mapping):
                continue
            title = str(entry.get("title") or "").strip()
            if not title:
                continue
            parts.append(
                PartPlan(
                    title=title,
                    subtitle=str(entry.get("subtitle") or "").strip(),
                    epigraph=str(entry.get("epigraph") or "").strip(),
                    start_chapter=int(entry.get("start_chapter") or 1),
                    end_chapter=int(entry.get("end_chapter") or 1),
                )
            )
        overrides: list[tuple[int, str]] = []
        for entry in fm.get("chapter_title_overrides") or []:
            if not isinstance(entry, Mapping):
                continue
            num = int(entry.get("chapter_num") or 0)
            title = str(entry.get("title") or "").strip()
            if num > 0 and title:
                overrides.append((num, title))
        return BookStructure(
            use_parts=bool(fm.get("use_parts", False)),
            parts=tuple(parts),
            chapter_title_overrides=tuple(overrides),
        )

    def save_publishing_plan(self, plan: PublishingPlan) -> str:
        """Persists ``overview/publishing-plan.md``."""
        fm: dict[str, Any] = {
            "title": f"{self.book_title} — Publishing Plan",
            "type": "publishing_plan",
            "book_slug": self.book_slug,
            "book_subtitle": plan.book_subtitle,
            "copyright_mode": plan.copyright_mode,
            "include_table_of_contents": plan.include_table_of_contents,
            "include_dedication": plan.include_dedication,
            "include_foreword": plan.include_foreword,
            "include_preface": plan.include_preface,
            "include_acknowledgements": plan.include_acknowledgements,
            "include_appendix": plan.include_appendix,
            "include_glossary": plan.include_glossary,
            "include_bibliography": plan.include_bibliography,
            "include_about_the_author": plan.include_about_the_author,
            "appendix_subsections": list(plan.appendix_subsections),
            "matter_notes": plan.matter_notes,
            "tags": ["publishing", f"book-{self.book_slug}"],
        }
        body = (
            f"# {self.book_title} — Publishing Plan\n\n"
            f"**Subtitle:** {plan.book_subtitle or '(None)'}\n"
            f"**Copyright Mode:** {plan.copyright_mode}\n"
            f"**Notes:** {plan.matter_notes or '(None)'}\n"
        )
        return self._write_note(
            self.publishing_plan_path,
            render_markdown_note(fm, body),
            overwrite=True,
            note_type="publishing_plan",
        )

    def load_publishing_plan(self) -> PublishingPlan | None:
        """Loads ``PublishingPlan`` from ``overview/publishing-plan.md``."""
        note = self._read_note_json(self.publishing_plan_path)
        if not note:
            return None
        fm, _ = split_frontmatter(str(note.get("content") or ""))
        fm_api = note.get("frontmatter")
        if isinstance(fm_api, Mapping):
            fm = {**fm, **dict(fm_api)}
        mode_raw = str(fm.get("copyright_mode") or "non_fiction")
        valid_modes = {"fiction", "non_fiction", "hybrid"}
        mode: CopyrightMode = cast(
            CopyrightMode,
            mode_raw if mode_raw in valid_modes else "non_fiction",
        )
        return PublishingPlan(
            book_subtitle=str(fm.get("book_subtitle") or ""),
            copyright_mode=mode,
            include_table_of_contents=bool(fm.get("include_table_of_contents", True)),
            include_dedication=bool(fm.get("include_dedication", True)),
            include_foreword=bool(fm.get("include_foreword", True)),
            include_preface=bool(fm.get("include_preface", True)),
            include_acknowledgements=bool(fm.get("include_acknowledgements", True)),
            include_appendix=bool(fm.get("include_appendix", False)),
            include_glossary=bool(fm.get("include_glossary", False)),
            include_bibliography=bool(fm.get("include_bibliography", False)),
            include_about_the_author=bool(fm.get("include_about_the_author", True)),
            appendix_subsections=tuple(
                _normalise_str_list(fm.get("appendix_subsections"))
            ),
            matter_notes=str(fm.get("matter_notes") or ""),
        )

    def _matter_path(
        self,
        kind: Literal["front_matter", "back_matter", "blurb"],
        key: str,
    ) -> str:
        safe = sanitize_filename(key, max_length=40)
        if kind == "blurb":
            return f"{self.publishing_folder}/blurb.md"
        return f"{self.publishing_folder}/{kind}_{safe}.md"

    def save_matter_item(
        self,
        kind: Literal["front_matter", "back_matter", "blurb"],
        key: str,
        content: Any,
    ) -> str:
        """Persists one generated front-matter, back-matter, or blurb item."""
        rel_path = self._matter_path(kind, key)
        fm: dict[str, Any] = {
            "title": f"{self.book_title} — {key.replace('_', ' ').title()}",
            "type": kind,
            "key": key,
            "book_slug": self.book_slug,
            "tags": ["publishing", kind, f"book-{self.book_slug}"],
        }
        if isinstance(content, list):
            fm["subsections"] = content
            body_parts = [
                f"## {item.get('title', 'Section')}\n\n{item.get('content', '')}"
                for item in content
                if isinstance(item, Mapping)
            ]
            body = "\n\n".join(body_parts)
        else:
            body = str(content or "").strip()
        return self._write_note(
            rel_path,
            render_markdown_note(fm, body + "\n"),
            overwrite=True,
            note_type=kind,
        )

    def load_matter_item(
        self,
        kind: Literal["front_matter", "back_matter", "blurb"],
        key: str,
    ) -> Any | None:
        """Loads a checkpointed front-matter, back-matter, or blurb item."""
        note = self._read_note_json(self._matter_path(kind, key))
        if not note:
            return None
        fm, body = split_frontmatter(str(note.get("content") or ""))
        fm_api = note.get("frontmatter")
        if isinstance(fm_api, Mapping):
            fm = {**fm, **dict(fm_api)}
        subsections = fm.get("subsections")
        if isinstance(subsections, list) and subsections:
            return subsections
        text = body.strip()
        return text if text else None

    def save_overall_summary_note(self, summary_text: str) -> str:
        """Persists the overall book summary under ``overview/``."""
        fm = {
            "title": f"{self.book_title} — Overall Summary",
            "type": "overall_summary",
            "book_slug": self.book_slug,
            "tags": ["publishing", f"book-{self.book_slug}"],
        }
        body = f"# {self.book_title} — Overall Summary\n\n{summary_text.strip()}\n"
        return self._write_note(
            self.overall_summary_path,
            render_markdown_note(fm, body),
            overwrite=True,
            note_type="overall_summary",
        )

    def load_overall_summary_note(self) -> str | None:
        """Loads persisted overall book summary from ``overview/``."""
        note = self._read_note_json(self.overall_summary_path)
        if not note:
            return None
        _, body = split_frontmatter(str(note.get("content") or ""))
        lines = body.strip().splitlines()
        if lines and lines[0].startswith("# "):
            body = "\n".join(lines[1:]).strip()
        return body.strip() or None

    @property
    def global_review_path(self) -> str:
        """Relative vault path for the Phase 3A global review checkpoint."""
        return f"{self.publishing_folder}/global_review.md"

    def save_global_review(self, report: GlobalReviewReport) -> str:
        """Persists the Phase 3A global manuscript review checkpoint."""
        req_dicts = [
            {
                "chapter_num": int(req.chapter_num),
                "affected_sections": list(req.affected_sections),
                "category": req.category,
                "description": req.description,
                "suggestion": req.suggestion,
            }
            for req in report.change_requests
        ]
        fm: dict[str, Any] = {
            "title": f"{self.book_title} — Global Review",
            "type": "global_review",
            "book_slug": self.book_slug,
            "verdict": report.verdict,
            "status": report.status,
            "strengths": list(report.strengths),
            "applied_chapters": [int(n) for n in report.applied_chapters],
            "change_requests": req_dicts,
            "tags": ["publishing", "global_review", f"book-{self.book_slug}"],
        }
        lines = [
            f"# {self.book_title} — Global Manuscript Review",
            "",
            f"- **Verdict**: {report.verdict}",
            f"- **Status**: {report.status}",
            "",
            "## Overall Assessment",
            "",
            report.overall_assessment.strip(),
        ]
        if report.strengths:
            lines.extend(["", "## Key Strengths", ""])
            lines.extend(f"- {s}" for s in report.strengths)
        if report.change_requests:
            lines.extend(["", "## Change Requests", ""])
            for req in report.change_requests:
                sec = (
                    f" [{', '.join(req.affected_sections)}]"
                    if req.affected_sections
                    else ""
                )
                lines.append(
                    f"- **Chapter {req.chapter_num}{sec}** ({req.category}): "
                    f"{req.description}"
                )
                if req.suggestion:
                    lines.append(f"  - Suggestion: {req.suggestion}")
        body = "\n".join(lines).strip() + "\n"
        return self._write_note(
            self.global_review_path,
            render_markdown_note(fm, body),
            overwrite=True,
            note_type="global_review",
        )

    def load_global_review(self) -> GlobalReviewReport | None:
        """Loads persisted Phase 3A global review report if present."""
        note = self._read_note_json(self.global_review_path)
        if not note:
            return None
        fm, body = split_frontmatter(str(note.get("content") or ""))
        fm_api = note.get("frontmatter")
        if isinstance(fm_api, Mapping):
            fm = {**fm, **dict(fm_api)}
        raw_verdict = str(fm.get("verdict") or "approve").strip().lower()
        verdict: CritiqueVerdict = "revise" if raw_verdict == "revise" else "approve"
        raw_status = str(fm.get("status") or "pending").strip().lower()
        status: GlobalReviewStatus = (
            cast(GlobalReviewStatus, raw_status)
            if raw_status in ("pending", "in_progress", "complete")
            else "pending"
        )
        assessment = ""
        m = re.search(
            r"##\s+Overall Assessment\s+(.*?)(?=\n##\s+|\Z)",
            body,
            flags=re.DOTALL,
        )
        if m:
            assessment = m.group(1).strip()
        if not assessment:
            assessment = str(fm.get("overall_assessment") or "").strip()

        strengths = tuple(_normalise_str_list(fm.get("strengths")))
        applied_raw = fm.get("applied_chapters")
        applied: list[int] = []
        if isinstance(applied_raw, list):
            for val in applied_raw:
                try:
                    num = int(val)
                except (TypeError, ValueError):
                    continue
                if num not in applied:
                    applied.append(num)

        reqs: list[GlobalReviewChangeRequest] = []
        raw_reqs = fm.get("change_requests")
        if isinstance(raw_reqs, list):
            for entry in raw_reqs:
                if not isinstance(entry, Mapping):
                    continue
                try:
                    ch_num = int(entry.get("chapter_num") or 0)
                except (TypeError, ValueError):
                    continue
                if ch_num <= 0:
                    continue
                reqs.append(
                    GlobalReviewChangeRequest(
                        chapter_num=ch_num,
                        affected_sections=tuple(
                            _normalise_str_list(entry.get("affected_sections"))
                        ),
                        category=str(entry.get("category") or "coherence").strip(),
                        description=str(entry.get("description") or "").strip(),
                        suggestion=str(entry.get("suggestion") or "").strip(),
                    )
                )

        return GlobalReviewReport(
            verdict=verdict,
            overall_assessment=assessment,
            strengths=strengths,
            change_requests=tuple(reqs),
            applied_chapters=tuple(applied),
            status=status,
        )

    def mark_global_review_chapter_applied(
        self, chapter_num: int
    ) -> GlobalReviewReport:
        """Records ``chapter_num`` as revised during Phase 3A."""
        report = self.load_global_review()
        if report is None:
            raise RuntimeError(
                "Cannot mark global review chapter before saving report."
            )
        applied = list(report.applied_chapters)
        if chapter_num not in applied:
            applied.append(int(chapter_num))
        updated = GlobalReviewReport(
            verdict=report.verdict,
            overall_assessment=report.overall_assessment,
            strengths=report.strengths,
            change_requests=report.change_requests,
            applied_chapters=tuple(applied),
            status="in_progress",
        )
        self.save_global_review(updated)
        return updated

    def mark_global_review_complete(self) -> GlobalReviewReport:
        """Marks the Phase 3A global review pass as complete."""
        report = self.load_global_review()
        if report is None:
            raise RuntimeError("Cannot complete global review before saving report.")
        updated = GlobalReviewReport(
            verdict=report.verdict,
            overall_assessment=report.overall_assessment,
            strengths=report.strengths,
            change_requests=report.change_requests,
            applied_chapters=report.applied_chapters,
            status="complete",
        )
        self.save_global_review(updated)
        return updated

    # --- Three-Layer Semantic Entity Resolution ---

    def resolve_canonical_note(
        self, name: str, *, folder: str | None = None
    ) -> NoteRecord | None:
        """
        Layer 1 & 2a deterministic resolver: matches by exact path, normalised
        title, article-stripped key, parenthetical base, or YAML ``aliases``.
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

        passes: list[list[NoteRecord]]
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
        folder: str = "entities",
        note_type: str = "entity",
        tags: list[str] | None = None,
        aliases: list[str] | None = None,
        relations: list[str] | None = None,
    ) -> str:
        """
        Creates or updates one universe concept note, resolving aliases and
        tagging the chapter observation with ``#book-<slug> #chapter-N``.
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
        Layer 3 deterministic merge: folds ``source_path`` into
        ``target_path``, preserving aliases, tags, observations, relations, and
        rewriting ``[[WikiLinks]]`` safely (never modifying archived books).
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

        src_no_ext = src_file.removesuffix(".md")
        tgt_no_ext = tgt_file.removesuffix(".md")
        target_replacements = {
            src_no_ext: tgt_no_ext,
            src_title: tgt_title,
            pathlib.Path(src_file).stem: tgt_title,
        }
        rewritten_count = self._rewrite_wikilinks(
            target_replacements=target_replacements,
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
        *,
        target_replacements: Mapping[str, str],
        skip_paths: set[str],
    ) -> int:
        rewritten = 0
        candidates: set[str] = set()
        for needle in target_replacements:
            if not needle:
                continue
            outcome = self.backend.call_tool_sync(
                "bm_search",
                {"query": needle, "page_size": 50, "output_format": "json"},
            )
            data = outcome.json_data()
            if isinstance(data, dict):
                for item in data.get("results", []) or []:
                    rel = str(item.get("file_path") or "").lstrip("/")
                    if (
                        rel
                        and rel not in skip_paths
                        and not self.is_other_book_path(rel)
                    ):
                        candidates.add(rel)

        # Replace longer path-qualified targets before bare stem/title matches.
        ordered_pairs = sorted(
            ((k, v) for k, v in target_replacements.items() if k and v),
            key=lambda kv: len(kv[0]),
            reverse=True,
        )
        for rel in sorted(candidates):
            if self.is_other_book_path(rel):
                continue
            note = self._read_note_json(rel)
            if not note:
                continue
            raw = str(note.get("content") or "")
            updated = raw
            for old, new in ordered_pairs:
                updated = re.sub(
                    rf"\[\[{re.escape(old)}\]\]",
                    f"[[{new}]]",
                    updated,
                    flags=re.IGNORECASE,
                )
            if updated != raw:
                self._write_note(rel, updated, overwrite=True)
                rewritten += 1
        return rewritten

    # --- Domain-universal Continuity Editor & Consolidation ---

    def update_book_memory_after_chapter(
        self,
        config: dict[str, Any],
        chapter_title: str,
        chapter_content: str,
        chapter_num: int,
        *,
        sections: Sequence[SectionContent] = (),
        telemetry: RunTelemetry | None = None,
    ) -> dict[str, Any]:
        """
        Updates the Basic Memory knowledge graph after finalising a chapter.

        Uses agentic ``bm_*`` tools + ``merge_memory_notes``. Automatically
        chunks chapters exceeding ~35% of ``resolved_context_window`` so local
        context limits never overflow.
        """
        from src.llm.api import call_llm_api
        from src.llm.memory_tools import (
            create_memory_read_tools,
            create_memory_write_tools,
        )

        meta = self.load_book_metadata()
        book_form = str(meta.get("book_form") or "book")
        future_slugs = self.get_future_book_slugs()
        is_prequel = bool(future_slugs)

        from src.llm.provider import get_section_chunking_char_limit

        chunk_limit = get_section_chunking_char_limit(config)
        chunks: list[tuple[str, str]] = []
        if len(chapter_content) > chunk_limit:
            if len(sections) > 1:
                chunks = [
                    (sec.title or f"Part {idx}", sec.content)
                    for idx, sec in enumerate(sections, start=1)
                    if sec.content.strip()
                ]
            else:
                split_parts = _chunk_prose_paragraphs(chapter_content, chunk_limit)
                chunks = [
                    (f"Part {idx}/{len(split_parts)}", text)
                    for idx, text in enumerate(split_parts, start=1)
                ]
        if not chunks:
            chunks = [("", chapter_content)]

        prequel_rule = ""
        if is_prequel:
            prequel_rule = (
                "\nPREQUEL CHRONOLOGY RULE (CRITICAL):\n"
                "This book is set earlier in the universe's timeline than "
                f"later book(s): {', '.join(future_slugs)}.\n"
                "- Do NOT overwrite or erase later-era `Summary` paragraphs or "
                "later-era status tags (`deceased`, `destroyed`, etc.) on "
                "shared entities.\n"
                f"- Append era-tagged observations with `#book-{self.book_slug}` "
                "and preserve established future canon.\n"
            )

        chapter_summary_link = self._chapter_summary_path(
            chapter_num, chapter_title
        ).removesuffix(".md")

        totals: dict[str, Any] = {
            "writes": 0,
            "edits": 0,
            "merges": 0,
            "paths": [],
        }

        for chunk_label, chunk_text in chunks:
            taxonomy_text = self.format_taxonomy_for_prompt()
            vault_overview = self.build_vault_overview()
            read_tools = create_memory_read_tools(self)
            write_tools, stats = create_memory_write_tools(
                self, chapter_num=chapter_num
            )
            chunk_note = f" ({chunk_label})" if chunk_label else ""
            tool_prompt = (
                f"You are the continuity editor for the {book_form} "
                f"'{self.book_title}' (book slug: `{self.book_slug}`).\n"
                f"Chapter {chapter_num} titled '{chapter_title}'{chunk_note} "
                "has been approved.\n\n"
                f"--- Universe Taxonomy (Categories) ---\n{taxonomy_text}\n\n"
                "--- Current Knowledge Graph Overview ---\n"
                f"{vault_overview or '(None yet)'}\n\n"
                f"--- Chapter Content{chunk_note} ---\n{chunk_text}\n"
                "--- End Chapter Content ---\n\n"
                "Update the Basic Memory knowledge graph to reflect all "
                f"significant concepts, entities, facts, or developments in "
                f"Chapter {chapter_num}:\n"
                "1. Identify key entities, characters, locations, theorems, "
                "concepts, institutions, or threads introduced or evolved.\n"
                "2. Before creating a note, search with `bm_search` or "
                "`bm_find` so semantically identical concepts share one file.\n"
                "3. For EXISTING notes, use `bm_edit` (`insert_after_section` "
                "under `Observations` and `Relations`, `replace_section` for "
                "`Summary`, or `set_metadata` for `aliases`/`tags`): never "
                "erase prior chapters' or prior books' history. Tag new "
                f"observations `({self.book_title}, Ch. {chapter_num}) ... "
                f"#book-{self.book_slug} #chapter-{chapter_num}` and link "
                f"`[[{chapter_summary_link}]]`.\n"
                "4. For GENUINELY NEW concepts, choose the best folder from "
                "the Universe Taxonomy (or update `taxonomy.md` only if truly "
                "necessary) and call `bm_write` with YAML frontmatter "
                "(`title`, `type`, `aliases`, `tags`, `summary`), `## Summary`, "
                "`## Observations`, and `## Relations`.\n"
                "5. If two separate notes turn out to represent the exact same "
                "concept or identity, call `merge_memory_notes`.\n"
                f"{prequel_rule}\n"
                "After your tool calls, confirm in one concise British English "
                "sentence which notes you updated."
            )
            system_prompt = (
                f"You are a meticulous continuity editor maintaining a Basic "
                f"Memory knowledge graph for a {book_form}. Persist every "
                "update via the provided tools, reuse canonical notes and "
                "aliases to avoid duplicates, link concepts with [[WikiLinks]], "
                "and write in British English."
            )
            call_llm_api(
                tool_prompt,
                config,
                system_prompt=system_prompt,
                tools=read_tools + write_tools,
                use_cache=False,
                telemetry=telemetry,
                stage="continuity",
            )
            totals["writes"] += stats["writes"]
            totals["edits"] += stats["edits"]
            totals["merges"] += stats["merges"]
            totals["paths"].extend(stats["paths"])

        logging.info(
            "Basic Memory update stats for Chapter %d: %s",
            chapter_num,
            totals,
        )
        return totals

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
        telemetry: RunTelemetry | None = None,
    ) -> int:
        """
        Layer 3 consolidation pass: asks the LLM to review shortlisted
        near-duplicate pairs and call ``merge_memory_notes`` on confirmed
        duplicates. Skips any LLM call when no pairs are found.
        """
        pairs = self.find_duplicate_pairs(candidate_paths=candidate_paths)
        if not pairs:
            logging.info("Consolidation pass: no near-duplicate candidate pairs found.")
            return 0

        from src.llm.api import call_llm_api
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
            f"knowledge graph for '{self.book_title}':\n\n"
            + "\n".join(pair_lines)
            + "\n\nUse `bm_read` to inspect any pair if unsure. "
            "ONLY when two notes genuinely describe the exact same entity or "
            "concept, call `merge_memory_notes` (choosing the clearer, richer "
            "note as `target_path`). Do NOT merge distinct subjects that "
            "merely relate to each other. Summarise your actions briefly in "
            "British English."
        )
        call_llm_api(
            prompt,
            config,
            system_prompt=(
                "You are a careful knowledge-graph archivist deduplicating "
                "semantically identical notes without merging distinct "
                "concepts."
            ),
            tools=read_tools + cons_tools,
            use_cache=False,
            telemetry=telemetry,
            stage="consolidation",
        )
        logging.info(
            "Consolidation pass finished: %d merge(s) performed.",
            stats["merges"],
        )
        return int(stats["merges"])
