"""Utility helpers for filename sanitisation and LaTeX math rendering."""

from __future__ import annotations

import logging
import pathlib
import re
import shutil
import unicodedata
import uuid

import matplotlib
import matplotlib.pyplot as plt

_LATEX_CONFIGURED: bool | None = None


def ensure_latex_renderer_configured(*, force: bool = False) -> bool:
    """
    Idempotently configures Matplotlib for headless LaTeX rendering.

    Uses ``text.usetex = True`` with ``amsmath`` and ``amssymb`` when both
    ``latex`` and ``dvipng`` are on ``PATH``; otherwise falls back gracefully
    to Matplotlib's built-in mathtext engine. Returns ``True`` when external
    TeX is active, ``False`` for mathtext fallback.
    """
    global _LATEX_CONFIGURED
    if _LATEX_CONFIGURED is not None and not force:
        return _LATEX_CONFIGURED

    plt.switch_backend("Agg")
    has_tex = bool(shutil.which("latex") and shutil.which("dvipng"))
    if has_tex:
        matplotlib.rcParams["text.usetex"] = True
        matplotlib.rcParams["text.latex.preamble"] = (
            r"\usepackage{amsmath} \usepackage{amssymb}"
        )
        _LATEX_CONFIGURED = True
        logging.info(
            "Configured Matplotlib LaTeX renderer (Agg backend, text.usetex=True)."
        )
    else:
        matplotlib.rcParams["text.usetex"] = False
        _LATEX_CONFIGURED = False
        logging.warning(
            "TeX binary ('latex'/'dvipng') not found on PATH; falling back "
            "to Matplotlib mathtext renderer."
        )
    return _LATEX_CONFIGURED


def sanitize_filename(filename_base: str, max_length: int = 200) -> str:
    """Converts a string into a safe filename stem (without extension)."""
    filename_base = str(filename_base)
    filename_base = (
        unicodedata.normalize("NFKD", filename_base)
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    filename_base = re.sub(r"[\s/\\:?*\"<>|]+", "_", filename_base)
    filename_base = re.sub(r"[^\w\-_\.]", "", filename_base)
    filename_base = filename_base.strip("._-")
    filename_base = filename_base[:max_length]
    if not filename_base:
        return "sanitized_empty"
    filename_base = filename_base.rstrip(".")
    if not filename_base:
        return "sanitized_empty_final"
    return filename_base


def _strip_latex_delimiters(latex_string_with_delimiters: str) -> str:
    raw = latex_string_with_delimiters.strip()
    cleaned = True
    while cleaned:
        cleaned = False
        original_length = len(raw)
        if raw.startswith(r"\(") and raw.endswith(r"\)"):
            raw = raw[2:-2].strip()
        elif raw.startswith(r"\[") and raw.endswith(r"\]"):
            raw = raw[2:-2].strip()
        elif raw.startswith("$$") and raw.endswith("$$"):
            raw = raw[2:-2].strip()
        elif raw.startswith("$") and raw.endswith("$") and not raw.startswith("$$"):
            raw = raw[1:-1].strip()
        if len(raw) < original_length:
            cleaned = True
    return raw


def render_latex_to_image_with_error(
    latex_string_with_delimiters: str,
    equation_image_dir: pathlib.Path,
    is_display_style: bool = False,
) -> tuple[str | None, str | None]:
    """
    Renders a LaTeX math expression to a transparent 300 DPI PNG image.

    Returns ``(image_path, None)`` on success or ``(None, error_message)`` on
    failure so callers such as the Critic pre-check can report exact errors.
    """
    ensure_latex_renderer_configured()
    original_input = latex_string_with_delimiters.strip()
    raw_latex_code = _strip_latex_delimiters(original_input)
    if not raw_latex_code:
        msg = (
            "LaTeX string became empty after removing delimiters. "
            f"Original: '{original_input}'"
        )
        logging.error(msg)
        return None, msg

    mathtext_string = f"${raw_latex_code}$"
    logging.debug("Attempting to render math: %s", mathtext_string)

    filename = f"eq_{uuid.uuid4().hex}.png"
    filepath = pathlib.Path(equation_image_dir) / filename

    fig = plt.figure()
    try:
        fontsize = 12 if not is_display_style else 14
        fig.text(
            0,
            0,
            mathtext_string,
            fontsize=fontsize,
            va="bottom",
            math_fontfamily="cm",
        )

        renderer = fig.canvas.get_renderer()
        try:
            bbox = fig.texts[0].get_window_extent(renderer=renderer)
            if bbox.width <= 1 or bbox.height <= 1:
                raise ValueError(
                    f"Rendered bounding box is too small "
                    f"({bbox.width}x{bbox.height}), likely render error."
                )
        except IndexError as exc:
            raise ValueError(
                "Matplotlib fig.text failed to render (no text objects found)."
            ) from exc

        dpi = fig.get_dpi()
        base_width = (bbox.width / dpi) + 0.01
        base_height = (bbox.height / dpi) + 0.01

        if is_display_style:
            figure_padding = 0.1
            save_pad_inches = 0.05
        else:
            figure_padding = 0.0
            save_pad_inches = 0.0

        final_width = base_width + figure_padding
        final_height = base_height + figure_padding
        fig.set_size_inches(final_width, final_height)

        text_x = (figure_padding / 2) / final_width if final_width > 0 else 0
        text_y = (figure_padding / 2) / final_height if final_height > 0 else 0
        fig.texts[0].set_position((text_x, text_y))

        pathlib.Path(equation_image_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(
            filepath,
            dpi=300,
            bbox_inches="tight",
            pad_inches=save_pad_inches,
            transparent=True,
        )
        plt.close(fig)
        logging.debug("Rendered LaTeX to %s", filepath)
        return str(filepath), None
    except Exception as exc:
        err_msg = (
            f"Failed to render LaTeX '{original_input}' "
            f"(processed: '{mathtext_string}'): {exc}"
        )
        logging.error(err_msg)
        plt.close(fig)
        return None, str(exc)


def render_latex_to_image(
    latex_string_with_delimiters: str,
    equation_image_dir: pathlib.Path,
    is_display_style: bool = False,
) -> str | None:
    """Renders a LaTeX math string to a PNG image, returning its path."""
    image_path, _ = render_latex_to_image_with_error(
        latex_string_with_delimiters,
        equation_image_dir,
        is_display_style=is_display_style,
    )
    return image_path
