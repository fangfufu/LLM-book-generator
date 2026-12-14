"""PySide6 desktop configuration and runner GUI for LLM Book Generator."""

from __future__ import annotations

import logging
import sys
import threading
from typing import Any

import yaml
from PySide6.QtCore import QEvent, QObject, Signal, Slot
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.config import (
    get_config_path,
    load_config,
    normalise_matter_toggle,
)
from src.constants import BACK_MATTER_KEYS, FRONT_MATTER_KEYS
from src.llm import (
    LOCAL_COMPAT_PROVIDERS,
    THINKING_FORMAT_CHOICES,
    THINKING_LEVEL_CHOICES,
    get_available_provider_names,
    get_credential_store,
)
from src.orchestrator import run_generation_process

_DONE_EVENT_TYPE = QEvent.Type(QEvent.Type.User + 1)
_MATTER_CHOICES = ["auto", "include", "exclude"]


class QTextEditHandler(QObject, logging.Handler):
    """Bridges Python logging records into a Qt text widget via signals."""

    new_log_record = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        logging.Handler.__init__(self)
        self.setFormatter(
            logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        )

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        self.new_log_record.emit(msg)


def _toggle_to_combo_text(val: Any) -> str:
    norm = normalise_matter_toggle(val)
    if norm is True:
        return "include"
    if norm is False:
        return "exclude"
    return "auto"


def _combo_text_to_config_val(text: str) -> str | bool:
    if text == "include":
        return True
    if text == "exclude":
        return False
    return "auto"


class MainWindow(QMainWindow):
    """Main configuration, run control, and live log window."""

    topic_updated = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("LLM Book Generator Configuration")
        self.setGeometry(100, 100, 860, 760)

        self.config_path = get_config_path()
        self.config = load_config()
        self.widgets: dict[str, Any] = {}
        self.stop_event: threading.Event | None = None

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)

        self.tabs = QTabWidget()
        self.main_layout.addWidget(self.tabs)

        self._create_generation_tab()
        self._create_api_tab()
        self._create_style_tab()
        self._create_output_debug_tab()

        self._create_log_area()
        self._create_buttons()

        self.topic_updated.connect(self._on_topic_updated)
        self.load_config_to_gui()

    def _create_generation_tab(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        tab = QWidget()
        layout = QFormLayout(tab)
        scroll.setWidget(tab)
        self.tabs.addTab(scroll, "Generation")

        gen_w: dict[str, Any] = {}
        self.widgets["generation_params"] = gen_w

        gen_w["main_topic"] = QTextEdit()
        gen_w["main_topic"].setMaximumHeight(65)
        layout.addRow("Main Topic:", gen_w["main_topic"])

        gen_w["book_instructions"] = QTextEdit()
        gen_w["book_instructions"].setMaximumHeight(75)
        gen_w["book_instructions"].setPlaceholderText(
            "Optional guidance (genre, form, language, constraints)"
        )
        layout.addRow("Book Instructions:", gen_w["book_instructions"])

        author_layout = QHBoxLayout()
        gen_w["author_name"] = QLineEdit()
        gen_w["author_gender"] = QComboBox()
        gen_w["author_gender"].addItems(["", "male", "female", "other"])
        author_layout.addWidget(gen_w["author_name"])
        author_layout.addWidget(QLabel("Gender:"))
        author_layout.addWidget(gen_w["author_gender"])
        layout.addRow("Author:", author_layout)

        gen_w["book_title"] = QLineEdit()
        layout.addRow("Book Title:", gen_w["book_title"])

        gen_w["book_subtitle"] = QLineEdit()
        layout.addRow("Book Subtitle:", gen_w["book_subtitle"])

        gen_w["setting"] = QTextEdit()
        gen_w["setting"].setMaximumHeight(55)
        layout.addRow("Setting / Scope:", gen_w["setting"])

        gen_w["writing_tone"] = QLineEdit()
        layout.addRow("Writing Tone:", gen_w["writing_tone"])

        gen_w["random_topic_seed"] = QLineEdit()
        layout.addRow("Random Topic Seed:", gen_w["random_topic_seed"])

        pacing_row = QHBoxLayout()
        gen_w["target_chapters"] = QSpinBox()
        gen_w["target_chapters"].setRange(0, 200)
        gen_w["target_chapters"].setSpecialValueText("0 (Auto)")
        gen_w["max_chapters"] = QSpinBox()
        gen_w["max_chapters"].setRange(1, 200)
        pacing_row.addWidget(QLabel("Target:"))
        pacing_row.addWidget(gen_w["target_chapters"])
        pacing_row.addWidget(QLabel("Max Ceiling:"))
        pacing_row.addWidget(gen_w["max_chapters"])
        layout.addRow("Chapters:", pacing_row)

        quality_row = QHBoxLayout()
        gen_w["target_words_per_chapter"] = QSpinBox()
        gen_w["target_words_per_chapter"].setRange(0, 20_000)
        gen_w["target_words_per_chapter"].setSingleStep(250)
        gen_w["max_revision_rounds"] = QSpinBox()
        gen_w["max_revision_rounds"].setRange(0, 10)
        gen_w["max_minor_issues"] = QSpinBox()
        gen_w["max_minor_issues"].setRange(0, 100)
        quality_row.addWidget(QLabel("Words / Chapter:"))
        quality_row.addWidget(gen_w["target_words_per_chapter"])
        quality_row.addWidget(QLabel("Max Revision Rounds:"))
        quality_row.addWidget(gen_w["max_revision_rounds"])
        quality_row.addWidget(QLabel("Max Minor Issues:"))
        quality_row.addWidget(gen_w["max_minor_issues"])
        layout.addRow("Length & Critique:", quality_row)

        global_row = QHBoxLayout()
        gen_w["enable_global_review"] = QCheckBox("Enable Global Review")
        gen_w["enable_global_review"].setChecked(True)
        gen_w["max_global_review_chapters"] = QSpinBox()
        gen_w["max_global_review_chapters"].setRange(0, 60)
        global_row.addWidget(gen_w["enable_global_review"])
        global_row.addWidget(QLabel("Max Chapters to Edit:"))
        global_row.addWidget(gen_w["max_global_review_chapters"])
        layout.addRow("Global Review:", global_row)

        fm_group = QGroupBox("Front Matter (auto / include / exclude)")
        fm_layout = QFormLayout(fm_group)
        gen_w["front_matter"] = {}
        for key in FRONT_MATTER_KEYS:
            combo = QComboBox()
            combo.addItems(_MATTER_CHOICES)
            gen_w["front_matter"][key] = combo
            fm_layout.addRow(key.replace("_", " ").title() + ":", combo)
        layout.addRow(fm_group)

        bm_group = QGroupBox("Back Matter (auto / include / exclude)")
        bm_layout = QFormLayout(bm_group)
        gen_w["back_matter"] = {}
        for key in BACK_MATTER_KEYS:
            combo = QComboBox()
            combo.addItems(_MATTER_CHOICES)
            gen_w["back_matter"][key] = combo
            bm_layout.addRow(key.replace("_", " ").title() + ":", combo)
        layout.addRow(bm_group)

    def _create_api_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.tabs.addTab(tab, "API")

        api_w: dict[str, Any] = {}
        self.widgets["api_settings"] = api_w

        tau_group = QGroupBox("Tau Backend Settings")
        tau_layout = QFormLayout(tau_group)
        api_w["provider"] = QComboBox()
        api_w["provider"].addItems(get_available_provider_names())
        tau_layout.addRow("Provider:", api_w["provider"])

        api_w["model"] = QLineEdit()
        tau_layout.addRow("Model:", api_w["model"])

        api_w["base_url"] = QLineEdit()
        tau_layout.addRow("Base URL (local providers):", api_w["base_url"])

        api_w["thinking_level"] = QComboBox()
        api_w["thinking_level"].addItems([c for c in THINKING_LEVEL_CHOICES if c])
        tau_layout.addRow("Thinking Level:", api_w["thinking_level"])

        api_w["thinking_format"] = QComboBox()
        api_w["thinking_format"].addItems([c for c in THINKING_FORMAT_CHOICES if c])
        tau_layout.addRow("Thinking Format:", api_w["thinking_format"])

        api_w["max_tokens"] = QSpinBox()
        api_w["max_tokens"].setMaximum(10_000_000)
        tau_layout.addRow("Max Tokens (0 = provider default):", api_w["max_tokens"])

        api_w["max_turns"] = QSpinBox()
        api_w["max_turns"].setRange(0, 100)
        api_w["max_turns"].setSpecialValueText("0 (Unlimited)")
        tau_layout.addRow("Max Turns:", api_w["max_turns"])

        api_w["context_window"] = QSpinBox()
        api_w["context_window"].setRange(0, 2_000_000)
        api_w["context_window"].setSpecialValueText("0 (Auto-detect)")
        tau_layout.addRow("Context Window (tokens):", api_w["context_window"])

        api_w["memory_semantic_search"] = QCheckBox(
            "Enable Basic Memory semantic search (hybrid FTS + embeddings)"
        )
        tau_layout.addRow(api_w["memory_semantic_search"])

        api_w["memory_consolidation_interval"] = QSpinBox()
        api_w["memory_consolidation_interval"].setRange(0, 100)
        tau_layout.addRow(
            "Consolidation Interval (chapters, 0 = off):",
            api_w["memory_consolidation_interval"],
        )

        api_w["timeout_seconds"] = QSpinBox()
        api_w["timeout_seconds"].setRange(5, 3600)
        tau_layout.addRow("Timeout (s):", api_w["timeout_seconds"])
        layout.addWidget(tau_group)

        cred_group = QGroupBox("Project Credentials (tau_credentials.json)")
        cred_layout = QFormLayout(cred_group)
        api_w["credentials_file"] = QLineEdit()
        cred_layout.addRow("Credentials File:", api_w["credentials_file"])
        self.credential_status_label = QLabel("No credential stored.")
        self.credential_status_label.setWordWrap(True)
        cred_layout.addRow("Status:", self.credential_status_label)

        key_row = QHBoxLayout()
        api_w["api_key_input"] = QLineEdit()
        api_w["api_key_input"].setEchoMode(QLineEdit.EchoMode.Password)
        api_w["api_key_input"].setPlaceholderText("API key for the selected provider")
        save_key_btn = QPushButton("Save Key")
        save_key_btn.clicked.connect(self._save_provider_api_key)
        del_key_btn = QPushButton("Delete Key")
        del_key_btn.clicked.connect(self._delete_provider_api_key)
        key_row.addWidget(api_w["api_key_input"])
        key_row.addWidget(save_key_btn)
        key_row.addWidget(del_key_btn)
        cred_layout.addRow("API Key:", key_row)
        layout.addWidget(cred_group)

        common_group = QGroupBox("Common API & Memory Settings")
        common_layout = QFormLayout(common_group)
        api_w["base_cache_dir"] = QLineEdit()
        common_layout.addRow("Cache Directory:", api_w["base_cache_dir"])
        api_w["base_memory_dir"] = QLineEdit()
        common_layout.addRow("Base Memory Directory:", api_w["base_memory_dir"])

        mem_row = QHBoxLayout()
        api_w["memory_dir"] = QLineEdit()
        api_w["memory_dir"].setPlaceholderText(
            "Leave blank for automatic per-book directory"
        )
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_memory_dir)
        mem_row.addWidget(api_w["memory_dir"])
        mem_row.addWidget(browse_btn)
        common_layout.addRow("Memory Backing Directory (shared universe):", mem_row)

        api_w["basic_memory_command"] = QLineEdit()
        api_w["basic_memory_command"].setPlaceholderText(
            "Auto-detect bm / basic-memory / uvx basic-memory"
        )
        common_layout.addRow("Basic Memory Command:", api_w["basic_memory_command"])
        api_w["default_max_retries"] = QSpinBox()
        common_layout.addRow("Default Max Retries:", api_w["default_max_retries"])
        api_w["default_retry_delay_seconds"] = QSpinBox()
        common_layout.addRow(
            "Default Retry Delay (s):", api_w["default_retry_delay_seconds"]
        )
        layout.addWidget(common_group)

        api_w["provider"].currentTextChanged.connect(self._update_credential_status)
        api_w["credentials_file"].editingFinished.connect(
            self._update_credential_status
        )

    def _browse_memory_dir(self) -> None:
        current = self.widgets["api_settings"]["memory_dir"].text().strip()
        selected = QFileDialog.getExistingDirectory(
            self, "Select Basic Memory Backing Directory", current
        )
        if selected:
            self.widgets["api_settings"]["memory_dir"].setText(selected)

    def _current_api_config(self) -> dict[str, Any]:
        return {
            "api_settings": {
                "credentials_file": self.widgets["api_settings"][
                    "credentials_file"
                ].text()
            }
        }

    def _update_credential_status(self) -> None:
        provider = self.widgets["api_settings"]["provider"].currentText()
        try:
            store = get_credential_store(self._current_api_config())
            has_key = bool(store.get(provider))
        except Exception as exc:
            self.credential_status_label.setText(f"Could not read credentials: {exc}")
            return
        if has_key:
            self.credential_status_label.setText(
                f"A credential is stored for '{provider}'."
            )
        elif provider in LOCAL_COMPAT_PROVIDERS:
            self.credential_status_label.setText(
                f"No key stored for '{provider}' (optional for local servers)."
            )
        else:
            self.credential_status_label.setText(
                f"No credential stored for '{provider}'."
            )

    def _save_provider_api_key(self) -> None:
        provider = self.widgets["api_settings"]["provider"].currentText()
        api_key = self.widgets["api_settings"]["api_key_input"].text().strip()
        if not api_key:
            self.log_text_area.append("No API key entered; nothing saved.")
            return
        try:
            get_credential_store(self._current_api_config()).set(provider, api_key)
            self.widgets["api_settings"]["api_key_input"].clear()
            self.log_text_area.append(f"Saved API key for provider '{provider}'.")
        except Exception as exc:
            self.log_text_area.append(f"Error saving API key: {exc}")
        self._update_credential_status()

    def _delete_provider_api_key(self) -> None:
        provider = self.widgets["api_settings"]["provider"].currentText()
        try:
            get_credential_store(self._current_api_config()).delete(provider)
            self.widgets["api_settings"]["api_key_input"].clear()
            self.log_text_area.append(
                f"Deleted stored API key for provider '{provider}'."
            )
        except Exception as exc:
            self.log_text_area.append(f"Error deleting API key: {exc}")
        self._update_credential_status()

    def _create_style_tab(self) -> None:
        tab = QWidget()
        layout = QFormLayout(tab)
        self.tabs.addTab(tab, "Style")
        self.widgets["style_params"] = {"margins_mm": {}}

        self.widgets["style_params"]["font_name"] = QLineEdit()
        layout.addRow("Font Name:", self.widgets["style_params"]["font_name"])
        self.widgets["style_params"]["font_size"] = QDoubleSpinBox()
        layout.addRow("Font Size (pt):", self.widgets["style_params"]["font_size"])
        self.widgets["style_params"]["page_size_preset"] = QComboBox()
        self.widgets["style_params"]["page_size_preset"].addItems(["6x9", "A4"])
        layout.addRow("Page Size:", self.widgets["style_params"]["page_size_preset"])

        margins_group = QGroupBox("Margins (mm)")
        margins_layout = QFormLayout(margins_group)
        for key, label in (
            ("top", "Top:"),
            ("bottom", "Bottom:"),
            ("left", "Left (Outside):"),
            ("right", "Right (Inside):"),
            ("gutter", "Gutter:"),
        ):
            spin = QSpinBox()
            self.widgets["style_params"]["margins_mm"][key] = spin
            margins_layout.addRow(label, spin)
        layout.addRow(margins_group)

        math_group = QGroupBox("Math Rendering")
        math_layout = QFormLayout(math_group)
        self.widgets["style_params"]["inline_math_height_multiplier"] = QDoubleSpinBox()
        math_layout.addRow(
            "Inline Math Height Multiplier:",
            self.widgets["style_params"]["inline_math_height_multiplier"],
        )
        self.widgets["style_params"]["display_math_height_inches"] = QDoubleSpinBox()
        math_layout.addRow(
            "Display Math Height (in):",
            self.widgets["style_params"]["display_math_height_inches"],
        )
        self.widgets["style_params"]["inline_math_vertical_offset_half_points"] = (
            QSpinBox()
        )
        self.widgets["style_params"][
            "inline_math_vertical_offset_half_points"
        ].setRange(-100, 100)
        math_layout.addRow(
            "Inline Math Vertical Offset (half-points):",
            self.widgets["style_params"]["inline_math_vertical_offset_half_points"],
        )
        layout.addRow(math_group)

    def _create_output_debug_tab(self) -> None:
        tab = QWidget()
        layout = QFormLayout(tab)
        self.tabs.addTab(tab, "Output & Debug")
        self.widgets["debug_options"] = {}

        self.widgets["output_dir"] = QLineEdit()
        layout.addRow("Output Directory:", self.widgets["output_dir"])

        self.widgets["debug_options"]["verbose_debug"] = QCheckBox(
            "Enable Verbose Debug Logging"
        )
        layout.addRow(self.widgets["debug_options"]["verbose_debug"])
        self.widgets["debug_options"]["save_intermediate_html"] = QCheckBox(
            "Save Intermediate HTML"
        )
        layout.addRow(self.widgets["debug_options"]["save_intermediate_html"])
        self.widgets["debug_options"]["log_output_path"] = QLineEdit()
        layout.addRow(
            "Log File Path:", self.widgets["debug_options"]["log_output_path"]
        )

    def _create_log_area(self) -> None:
        log_group = QGroupBox("Logs")
        log_layout = QVBoxLayout(log_group)
        self.log_text_area = QTextEdit()
        self.log_text_area.setReadOnly(True)
        log_layout.addWidget(self.log_text_area)
        self.main_layout.addWidget(log_group)

        self.log_handler = QTextEditHandler()
        self.log_handler.new_log_record.connect(self.append_log_message)
        logging.getLogger().addHandler(self.log_handler)
        logging.getLogger().setLevel(logging.INFO)

    def _create_buttons(self) -> None:
        button_layout = QHBoxLayout()
        self.save_button = QPushButton("Save Config")
        self.save_button.clicked.connect(self.save_config_from_gui)
        self.reassemble_button = QPushButton("Re-assemble DOCX")
        self.reassemble_button.clicked.connect(self.reassemble_docx)
        self.run_button = QPushButton("Run Generation")
        self.run_button.clicked.connect(self.run_generation)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.request_stop)
        button_layout.addStretch()
        button_layout.addWidget(self.save_button)
        button_layout.addWidget(self.reassemble_button)
        button_layout.addWidget(self.run_button)
        button_layout.addWidget(self.stop_button)
        self.main_layout.addLayout(button_layout)

    def load_config_to_gui(self) -> None:
        gen_params = self.config.get("generation_params", {})
        gen_w = self.widgets["generation_params"]
        for key in (
            "main_topic",
            "book_instructions",
            "author_name",
            "book_title",
            "book_subtitle",
            "setting",
            "writing_tone",
            "random_topic_seed",
        ):
            val = gen_params.get(key)
            if val is not None:
                gen_w[key].setText(str(val))
        gen_w["author_gender"].setCurrentText(
            str(gen_params.get("author_gender") or "")
        )
        for key in (
            "target_chapters",
            "max_chapters",
            "target_words_per_chapter",
            "max_revision_rounds",
            "max_minor_issues",
            "max_global_review_chapters",
        ):
            if gen_params.get(key) is not None:
                gen_w[key].setValue(int(gen_params[key]))
        gen_w["enable_global_review"].setChecked(
            bool(gen_params.get("enable_global_review", True))
        )

        fm_cfg = gen_params.get("front_matter", {})
        for key, combo in gen_w["front_matter"].items():
            combo.setCurrentText(_toggle_to_combo_text(fm_cfg.get(key, "auto")))

        bm_cfg = gen_params.get("back_matter", {})
        for key, combo in gen_w["back_matter"].items():
            combo.setCurrentText(_toggle_to_combo_text(bm_cfg.get(key, "auto")))

        api_settings = self.config.get("api_settings", {})
        api_w = self.widgets["api_settings"]
        available = get_available_provider_names()
        provider = str(api_settings.get("provider") or "llama_cpp")
        if provider not in available:
            provider = "llama_cpp"
        api_w["provider"].setCurrentText(provider)
        for key in ("model", "base_url", "credentials_file"):
            if api_settings.get(key) is not None:
                api_w[key].setText(str(api_settings[key]))

        tl = str(api_settings.get("thinking_level") or "")
        if tl in THINKING_LEVEL_CHOICES:
            api_w["thinking_level"].setCurrentText(tl)
        tf = str(api_settings.get("thinking_format") or "")
        if tf in THINKING_FORMAT_CHOICES:
            api_w["thinking_format"].setCurrentText(tf)

        api_w["max_tokens"].setValue(int(api_settings.get("max_tokens") or 0))
        api_w["max_turns"].setValue(int(api_settings.get("max_turns") or 0))
        api_w["context_window"].setValue(int(api_settings.get("context_window") or 0))
        api_w["memory_semantic_search"].setChecked(
            bool(api_settings.get("memory_semantic_search", True))
        )
        api_w["memory_consolidation_interval"].setValue(
            int(api_settings.get("memory_consolidation_interval", 10))
        )
        api_w["timeout_seconds"].setValue(
            int(api_settings.get("timeout_seconds") or 180)
        )
        api_w["base_cache_dir"].setText(
            str(api_settings.get("base_cache_dir") or "output/api_cache")
        )
        api_w["base_memory_dir"].setText(
            str(api_settings.get("base_memory_dir") or "output/memory")
        )
        api_w["memory_dir"].setText(str(api_settings.get("memory_dir") or ""))
        api_w["basic_memory_command"].setText(
            str(api_settings.get("basic_memory_command") or "")
        )
        api_w["default_max_retries"].setValue(
            int(api_settings.get("default_max_retries") or 10)
        )
        api_w["default_retry_delay_seconds"].setValue(
            int(api_settings.get("default_retry_delay_seconds") or 5)
        )
        self._update_credential_status()

        style_params = self.config.get("style_params", {})
        for key, widget in self.widgets["style_params"].items():
            if key == "margins_mm":
                continue
            val = style_params.get(key)
            if val is not None:
                if isinstance(widget, QLineEdit):
                    widget.setText(str(val))
                elif isinstance(widget, QComboBox):
                    widget.setCurrentText(str(val))
                else:
                    widget.setValue(val)
        margins = style_params.get("margins_mm", {})
        for key, widget in self.widgets["style_params"]["margins_mm"].items():
            widget.setValue(int(margins.get(key, 15)))

        self.widgets["output_dir"].setText(
            str(self.config.get("output_dir") or "output/generated_books")
        )
        debug_opts = self.config.get("debug_options", {})
        self.widgets["debug_options"]["verbose_debug"].setChecked(
            bool(debug_opts.get("verbose_debug", False))
        )
        self.widgets["debug_options"]["save_intermediate_html"].setChecked(
            bool(debug_opts.get("save_intermediate_html", False))
        )
        self.widgets["debug_options"]["log_output_path"].setText(
            str(debug_opts.get("log_output_path") or "")
        )

    def save_config_from_gui(self) -> None:
        gen_w = self.widgets["generation_params"]
        gen_out: dict[str, Any] = {
            "author_name": gen_w["author_name"].text().strip(),
            "author_gender": gen_w["author_gender"].currentText(),
            "main_topic": gen_w["main_topic"].toPlainText().strip(),
            "book_instructions": gen_w["book_instructions"].toPlainText().strip(),
            "book_title": gen_w["book_title"].text().strip(),
            "book_subtitle": gen_w["book_subtitle"].text().strip(),
            "setting": gen_w["setting"].toPlainText().strip(),
            "writing_tone": gen_w["writing_tone"].text().strip(),
            "random_topic_seed": gen_w["random_topic_seed"].text().strip(),
            "target_chapters": gen_w["target_chapters"].value(),
            "max_chapters": gen_w["max_chapters"].value(),
            "target_words_per_chapter": gen_w["target_words_per_chapter"].value(),
            "max_revision_rounds": gen_w["max_revision_rounds"].value(),
            "max_minor_issues": gen_w["max_minor_issues"].value(),
            "enable_global_review": gen_w["enable_global_review"].isChecked(),
            "max_global_review_chapters": gen_w["max_global_review_chapters"].value(),
            "front_matter": {
                k: _combo_text_to_config_val(c.currentText())
                for k, c in gen_w["front_matter"].items()
            },
            "back_matter": {
                k: _combo_text_to_config_val(c.currentText())
                for k, c in gen_w["back_matter"].items()
            },
        }
        self.config["generation_params"] = gen_out

        api_settings = self.config.setdefault("api_settings", {})
        api_w = self.widgets["api_settings"]
        api_settings["provider"] = api_w["provider"].currentText()
        for key in ("model", "base_url", "credentials_file"):
            api_settings[key] = api_w[key].text().strip()
        api_settings["thinking_level"] = api_w["thinking_level"].currentText()
        api_settings["thinking_format"] = api_w["thinking_format"].currentText()

        max_tokens = api_w["max_tokens"].value()
        if max_tokens > 0:
            api_settings["max_tokens"] = max_tokens
        else:
            api_settings.pop("max_tokens", None)

        api_settings["max_turns"] = api_w["max_turns"].value()
        api_settings["context_window"] = api_w["context_window"].value()
        api_settings["memory_semantic_search"] = api_w[
            "memory_semantic_search"
        ].isChecked()
        api_settings["memory_consolidation_interval"] = api_w[
            "memory_consolidation_interval"
        ].value()
        api_settings["timeout_seconds"] = api_w["timeout_seconds"].value()
        api_settings["base_cache_dir"] = api_w["base_cache_dir"].text().strip()
        api_settings["base_memory_dir"] = api_w["base_memory_dir"].text().strip()
        api_settings["memory_dir"] = api_w["memory_dir"].text().strip()
        api_settings["basic_memory_command"] = (
            api_w["basic_memory_command"].text().strip()
        )
        api_settings["default_max_retries"] = api_w["default_max_retries"].value()
        api_settings["default_retry_delay_seconds"] = api_w[
            "default_retry_delay_seconds"
        ].value()
        for legacy in (
            "llama_cpp",
            "llama.cpp",
            "enable_memory_tools",
            "enable_scratchpad_tools",
            "base_scratchpad_dir",
        ):
            api_settings.pop(legacy, None)

        style_params = self.config.setdefault("style_params", {})
        for key, widget in self.widgets["style_params"].items():
            if key == "margins_mm":
                continue
            style_params[key] = (
                widget.text()
                if isinstance(widget, QLineEdit)
                else widget.currentText()
                if isinstance(widget, QComboBox)
                else widget.value()
            )
        style_params.setdefault("margins_mm", {})
        for key, widget in self.widgets["style_params"]["margins_mm"].items():
            style_params["margins_mm"][key] = widget.value()

        self.config["output_dir"] = self.widgets["output_dir"].text().strip()
        debug_opts = self.config.setdefault("debug_options", {})
        debug_opts["verbose_debug"] = self.widgets["debug_options"][
            "verbose_debug"
        ].isChecked()
        debug_opts["save_intermediate_html"] = self.widgets["debug_options"][
            "save_intermediate_html"
        ].isChecked()
        debug_opts["log_output_path"] = (
            self.widgets["debug_options"]["log_output_path"].text().strip()
        )

        try:
            with open(self.config_path, "w", encoding="utf-8") as handle:
                yaml.dump(
                    self.config,
                    handle,
                    default_flow_style=False,
                    sort_keys=False,
                )
            self.log_text_area.append("Configuration saved successfully.")
        except Exception as exc:
            self.log_text_area.append(f"Error saving configuration: {exc}")

    def _set_running_ui_state(self, running: bool) -> None:
        self.run_button.setEnabled(not running)
        self.reassemble_button.setEnabled(not running)
        self.save_button.setEnabled(not running)
        self.stop_button.setEnabled(running)

    def run_generation(self) -> None:
        self._start_worker(assemble_only=False)

    def reassemble_docx(self) -> None:
        self._start_worker(assemble_only=True)

    def request_stop(self) -> None:
        if self.stop_event is not None:
            self.stop_event.set()
            self.stop_button.setEnabled(False)
            self.log_text_area.append(
                "Pause requested: will stop cleanly at the next checkpoint..."
            )

    def _start_worker(self, *, assemble_only: bool) -> None:
        self.save_config_from_gui()
        self.stop_event = threading.Event()
        self._set_running_ui_state(True)
        self.log_text_area.append(
            "Starting DOCX/Markdown re-assembly..."
            if assemble_only
            else "Starting book generation process..."
        )
        thread = threading.Thread(
            target=self._run_process_in_thread,
            kwargs={"assemble_only": assemble_only},
            daemon=True,
        )
        thread.start()

    def _run_process_in_thread(self, *, assemble_only: bool) -> None:
        try:
            result = run_generation_process(
                assemble_only=assemble_only,
                stop_event=self.stop_event,
                topic_callback=lambda topic: self.topic_updated.emit(topic),
            )
            status = result.get("status", "complete")
            self.log_handler.new_log_record.emit(
                f"Worker finished with status: {status}."
            )
        except Exception as exc:
            self.log_handler.new_log_record.emit(
                f"An error occurred during execution: {exc}"
            )
        finally:
            app = QApplication.instance()
            if app is not None:
                app.postEvent(self, QEvent(_DONE_EVENT_TYPE))

    @Slot(str)  # type: ignore[untyped-decorator]
    def _on_topic_updated(self, topic: str) -> None:
        widget = self.widgets["generation_params"]["main_topic"]
        if not widget.toPlainText().strip() and topic.strip():
            widget.setText(topic)

    def event(self, event: QEvent) -> bool:
        if event.type() == _DONE_EVENT_TYPE:
            self._set_running_ui_state(False)
            self.stop_event = None
            return True
        return super().event(event)

    @Slot(str)  # type: ignore[untyped-decorator]
    def append_log_message(self, message: str) -> None:
        self.log_text_area.append(message)


def main() -> None:
    """Launches the PySide6 GUI."""
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
