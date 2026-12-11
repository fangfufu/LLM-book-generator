import logging
import sys
import threading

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
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.config import get_config_path, load_config
from src.llm import (
    LOCAL_COMPAT_PROVIDERS,
    THINKING_FORMAT_CHOICES,
    THINKING_LEVEL_CHOICES,
    get_available_provider_names,
    get_credential_store,
)
from src.orchestrator import run_generation_process


# Custom logging handler to emit signals
class QTextEditHandler(QObject, logging.Handler):
    new_log_record = Signal(str)

    def __init__(self):
        # The original code called QObject.__init__ twice, causing a RuntimeError.
        # The first call is implicit via super(), and the second was likely a typo.
        super().__init__()
        logging.Handler.__init__(self)
        self.setFormatter(
            logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        )

    def emit(self, record):
        msg = self.format(record)
        self.new_log_record.emit(msg)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Book Generator Configuration")
        self.setGeometry(100, 100, 800, 700)

        self.config_path = get_config_path()
        self.config = load_config()
        self.widgets = {}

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

        self.load_config_to_gui()

    def _create_generation_tab(self):
        tab = QWidget()
        layout = QFormLayout(tab)
        self.tabs.addTab(tab, "Generation")

        self.widgets["generation_params"] = {}

        # main_topic
        self.widgets["generation_params"]["main_topic"] = QTextEdit()
        layout.addRow("Main Topic:", self.widgets["generation_params"]["main_topic"])

        # author_name, author_gender
        author_layout = QHBoxLayout()
        self.widgets["generation_params"]["author_name"] = QLineEdit()
        self.widgets["generation_params"]["author_gender"] = QComboBox()
        self.widgets["generation_params"]["author_gender"].addItems(
            ["", "male", "female", "other"]
        )
        author_layout.addWidget(self.widgets["generation_params"]["author_name"])
        author_layout.addWidget(QLabel("Gender:"))
        author_layout.addWidget(self.widgets["generation_params"]["author_gender"])
        layout.addRow("Author:", author_layout)

        # is_fiction, fiction_chapter_count
        fiction_layout = QHBoxLayout()
        self.widgets["generation_params"]["is_fiction"] = QCheckBox("Is Fiction")
        self.widgets["generation_params"]["fiction_chapter_count"] = QSpinBox()
        self.widgets["generation_params"]["fiction_chapter_count"].setRange(1, 200)
        fiction_layout.addWidget(self.widgets["generation_params"]["is_fiction"])
        fiction_layout.addWidget(QLabel("Chapters:"))
        fiction_layout.addWidget(
            self.widgets["generation_params"]["fiction_chapter_count"]
        )
        layout.addRow(fiction_layout)

        # Other fields
        self.widgets["generation_params"]["book_title"] = QLineEdit()
        layout.addRow("Book Title:", self.widgets["generation_params"]["book_title"])
        self.widgets["generation_params"]["book_subtitle"] = QLineEdit()
        layout.addRow(
            "Book Subtitle:", self.widgets["generation_params"]["book_subtitle"]
        )
        self.widgets["generation_params"]["setting"] = QTextEdit()
        layout.addRow("Setting:", self.widgets["generation_params"]["setting"])
        self.widgets["generation_params"]["writing_tone"] = QLineEdit()
        layout.addRow(
            "Writing Tone:", self.widgets["generation_params"]["writing_tone"]
        )
        self.widgets["generation_params"]["random_topic_seed"] = QLineEdit()
        layout.addRow(
            "Random Topic Seed:", self.widgets["generation_params"]["random_topic_seed"]
        )
        self.widgets["generation_params"]["length_modifier"] = QLineEdit()
        layout.addRow(
            "Length Modifier:", self.widgets["generation_params"]["length_modifier"]
        )

        # Booleans
        self.widgets["generation_params"]["generate_character_list"] = QCheckBox(
            "Generate Character List"
        )
        layout.addRow(self.widgets["generation_params"]["generate_character_list"])
        self.widgets["generation_params"]["generate_foreword"] = QCheckBox(
            "Generate Foreword"
        )
        layout.addRow(self.widgets["generation_params"]["generate_foreword"])
        self.widgets["generation_params"]["generate_acknowledgements"] = QCheckBox(
            "Generate Acknowledgements"
        )
        layout.addRow(self.widgets["generation_params"]["generate_acknowledgements"])
        self.widgets["generation_params"]["generate_appendix"] = QCheckBox(
            "Generate Appendix"
        )
        layout.addRow(self.widgets["generation_params"]["generate_appendix"])
        self.widgets["generation_params"]["include_about_author_in_main_book"] = (
            QCheckBox("Include 'About Author' in book")
        )
        layout.addRow(
            self.widgets["generation_params"]["include_about_author_in_main_book"]
        )

    def _create_api_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.tabs.addTab(tab, "API")

        self.widgets["api_settings"] = {}

        # Tau backend settings
        tau_group = QGroupBox("Tau Backend Settings")
        tau_layout = QFormLayout(tau_group)
        self.widgets["api_settings"]["provider"] = QComboBox()
        self.widgets["api_settings"]["provider"].addItems(
            get_available_provider_names()
        )
        tau_layout.addRow("Provider:", self.widgets["api_settings"]["provider"])
        self.widgets["api_settings"]["model"] = QLineEdit()
        tau_layout.addRow("Model:", self.widgets["api_settings"]["model"])
        self.widgets["api_settings"]["base_url"] = QLineEdit()
        tau_layout.addRow(
            "Base URL (local providers):", self.widgets["api_settings"]["base_url"]
        )
        self.widgets["api_settings"]["thinking_level"] = QComboBox()
        self.widgets["api_settings"]["thinking_level"].addItems(
            [choice for choice in THINKING_LEVEL_CHOICES if choice]
        )
        tau_layout.addRow(
            "Thinking Level:", self.widgets["api_settings"]["thinking_level"]
        )
        self.widgets["api_settings"]["thinking_format"] = QComboBox()
        self.widgets["api_settings"]["thinking_format"].addItems(
            [choice for choice in THINKING_FORMAT_CHOICES if choice]
        )
        tau_layout.addRow(
            "Thinking Format:", self.widgets["api_settings"]["thinking_format"]
        )
        self.widgets["api_settings"]["max_tokens"] = QSpinBox()
        self.widgets["api_settings"]["max_tokens"].setMaximum(10_000_000)
        tau_layout.addRow(
            "Max Tokens (0 = provider default):",
            self.widgets["api_settings"]["max_tokens"],
        )
        self.widgets["api_settings"]["max_turns"] = QSpinBox()
        self.widgets["api_settings"]["max_turns"].setRange(1, 50)
        tau_layout.addRow("Max Turns:", self.widgets["api_settings"]["max_turns"])
        self.widgets["api_settings"]["enable_memory_tools"] = QCheckBox(
            "Enable Basic Memory tools for fiction chapters"
        )
        tau_layout.addRow(self.widgets["api_settings"]["enable_memory_tools"])
        self.widgets["api_settings"]["memory_semantic_search"] = QCheckBox(
            "Enable Basic Memory semantic search (hybrid FTS + embeddings)"
        )
        tau_layout.addRow(self.widgets["api_settings"]["memory_semantic_search"])
        self.widgets["api_settings"]["memory_consolidation_interval"] = QSpinBox()
        self.widgets["api_settings"]["memory_consolidation_interval"].setRange(0, 100)
        tau_layout.addRow(
            "Consolidation Interval (chapters, 0 = off):",
            self.widgets["api_settings"]["memory_consolidation_interval"],
        )
        self.widgets["api_settings"]["timeout_seconds"] = QSpinBox()
        self.widgets["api_settings"]["timeout_seconds"].setRange(5, 3600)
        tau_layout.addRow(
            "Timeout (s):", self.widgets["api_settings"]["timeout_seconds"]
        )
        layout.addWidget(tau_group)

        # Project credentials (tau_credentials.json)
        credentials_group = QGroupBox("Project Credentials (tau_credentials.json)")
        credentials_layout = QFormLayout(credentials_group)
        self.widgets["api_settings"]["credentials_file"] = QLineEdit()
        credentials_layout.addRow(
            "Credentials File:", self.widgets["api_settings"]["credentials_file"]
        )
        self.credential_status_label = QLabel("No credential stored.")
        self.credential_status_label.setWordWrap(True)
        credentials_layout.addRow("Status:", self.credential_status_label)
        key_input_layout = QHBoxLayout()
        self.widgets["api_settings"]["api_key_input"] = QLineEdit()
        self.widgets["api_settings"]["api_key_input"].setEchoMode(
            QLineEdit.EchoMode.Password
        )
        self.widgets["api_settings"]["api_key_input"].setPlaceholderText(
            "API key for the selected provider"
        )
        save_key_button = QPushButton("Save Key")
        save_key_button.clicked.connect(self._save_provider_api_key)
        delete_key_button = QPushButton("Delete Key")
        delete_key_button.clicked.connect(self._delete_provider_api_key)
        key_input_layout.addWidget(self.widgets["api_settings"]["api_key_input"])
        key_input_layout.addWidget(save_key_button)
        key_input_layout.addWidget(delete_key_button)
        credentials_layout.addRow("API Key:", key_input_layout)
        layout.addWidget(credentials_group)

        # Common API settings
        common_group = QGroupBox("Common API Settings")
        common_layout = QFormLayout(common_group)
        self.widgets["api_settings"]["base_cache_dir"] = QLineEdit()
        common_layout.addRow(
            "Cache Directory:", self.widgets["api_settings"]["base_cache_dir"]
        )
        self.widgets["api_settings"]["base_memory_dir"] = QLineEdit()
        common_layout.addRow(
            "Base Memory Directory:",
            self.widgets["api_settings"]["base_memory_dir"],
        )
        memory_dir_layout = QHBoxLayout()
        self.widgets["api_settings"]["memory_dir"] = QLineEdit()
        self.widgets["api_settings"]["memory_dir"].setPlaceholderText(
            "Leave blank for automatic per-book directory"
        )
        browse_memory_btn = QPushButton("Browse...")
        browse_memory_btn.clicked.connect(self._browse_memory_dir)
        memory_dir_layout.addWidget(self.widgets["api_settings"]["memory_dir"])
        memory_dir_layout.addWidget(browse_memory_btn)
        common_layout.addRow(
            "Memory Backing Directory (shared universe):",
            memory_dir_layout,
        )
        self.widgets["api_settings"]["basic_memory_command"] = QLineEdit()
        self.widgets["api_settings"]["basic_memory_command"].setPlaceholderText(
            "Auto-detect bm / basic-memory / uvx basic-memory"
        )
        common_layout.addRow(
            "Basic Memory Command:",
            self.widgets["api_settings"]["basic_memory_command"],
        )
        self.widgets["api_settings"]["default_max_retries"] = QSpinBox()
        common_layout.addRow(
            "Default Max Retries:", self.widgets["api_settings"]["default_max_retries"]
        )
        self.widgets["api_settings"]["default_retry_delay_seconds"] = QSpinBox()
        common_layout.addRow(
            "Default Retry Delay (s):",
            self.widgets["api_settings"]["default_retry_delay_seconds"],
        )
        layout.addWidget(common_group)

        self.widgets["api_settings"]["provider"].currentTextChanged.connect(
            self._update_credential_status
        )
        self.widgets["api_settings"]["credentials_file"].editingFinished.connect(
            self._update_credential_status
        )

    def _browse_memory_dir(self):
        """Opens a directory picker for the optional shared-universe vault."""
        current = self.widgets["api_settings"]["memory_dir"].text().strip()
        selected = QFileDialog.getExistingDirectory(
            self, "Select Basic Memory Backing Directory", current
        )
        if selected:
            self.widgets["api_settings"]["memory_dir"].setText(selected)

    def _current_api_config(self) -> dict:
        """Builds a minimal config dict for credential-store lookups from the GUI."""
        return {
            "api_settings": {
                "credentials_file": self.widgets["api_settings"][
                    "credentials_file"
                ].text()
            }
        }

    def _update_credential_status(self):
        """Refreshes the live credential status label for the selected provider."""
        provider = self.widgets["api_settings"]["provider"].currentText()
        try:
            store = get_credential_store(self._current_api_config())
            has_key = bool(store.get(provider))
        except Exception as e:
            self.credential_status_label.setText(f"Could not read credentials: {e}")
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

    def _save_provider_api_key(self):
        """Stores the entered API key for the selected provider in the credentials file."""
        provider = self.widgets["api_settings"]["provider"].currentText()
        api_key = self.widgets["api_settings"]["api_key_input"].text().strip()
        if not api_key:
            self.log_text_area.append("No API key entered; nothing saved.")
            return
        try:
            get_credential_store(self._current_api_config()).set(provider, api_key)
            self.widgets["api_settings"]["api_key_input"].clear()
            self.log_text_area.append(
                f"Saved API key for provider '{provider}' to the credentials file."
            )
        except Exception as e:
            self.log_text_area.append(f"Error saving API key: {e}")
        self._update_credential_status()

    def _delete_provider_api_key(self):
        """Deletes the stored API key for the selected provider."""
        provider = self.widgets["api_settings"]["provider"].currentText()
        try:
            get_credential_store(self._current_api_config()).delete(provider)
            self.widgets["api_settings"]["api_key_input"].clear()
            self.log_text_area.append(
                f"Deleted stored API key for provider '{provider}'."
            )
        except Exception as e:
            self.log_text_area.append(f"Error deleting API key: {e}")
        self._update_credential_status()

    def _create_style_tab(self):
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
        self.widgets["style_params"]["margins_mm"]["top"] = QSpinBox()
        margins_layout.addRow("Top:", self.widgets["style_params"]["margins_mm"]["top"])
        self.widgets["style_params"]["margins_mm"]["bottom"] = QSpinBox()
        margins_layout.addRow(
            "Bottom:", self.widgets["style_params"]["margins_mm"]["bottom"]
        )
        self.widgets["style_params"]["margins_mm"]["left"] = QSpinBox()
        margins_layout.addRow(
            "Left (Outside):", self.widgets["style_params"]["margins_mm"]["left"]
        )
        self.widgets["style_params"]["margins_mm"]["right"] = QSpinBox()
        margins_layout.addRow(
            "Right (Inside):", self.widgets["style_params"]["margins_mm"]["right"]
        )
        self.widgets["style_params"]["margins_mm"]["gutter"] = QSpinBox()
        margins_layout.addRow(
            "Gutter:", self.widgets["style_params"]["margins_mm"]["gutter"]
        )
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

    def _create_output_debug_tab(self):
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

    def _create_log_area(self):
        log_group = QGroupBox("Logs")
        log_layout = QVBoxLayout(log_group)
        self.log_text_area = QTextEdit()
        self.log_text_area.setReadOnly(True)
        log_layout.addWidget(self.log_text_area)
        self.main_layout.addWidget(log_group)

        # Setup logging handler
        self.log_handler = QTextEditHandler()
        self.log_handler.new_log_record.connect(self.append_log_message)
        logging.getLogger().addHandler(self.log_handler)
        logging.getLogger().setLevel(logging.INFO)

    def _create_buttons(self):
        button_layout = QHBoxLayout()
        self.save_button = QPushButton("Save Config")
        self.save_button.clicked.connect(self.save_config_from_gui)
        self.run_button = QPushButton("Run Generation")
        self.run_button.clicked.connect(self.run_generation)
        button_layout.addStretch()
        button_layout.addWidget(self.save_button)
        button_layout.addWidget(self.run_button)
        self.main_layout.addLayout(button_layout)

    def load_config_to_gui(self):
        # Generation Params
        gen_params = self.config.get("generation_params", {})
        for key, widget in self.widgets["generation_params"].items():
            value = gen_params.get(key)
            if value is not None:
                if isinstance(widget, QLineEdit) or isinstance(widget, QTextEdit):
                    widget.setText(str(value))
                elif isinstance(widget, QCheckBox):
                    widget.setChecked(bool(value))
                elif isinstance(widget, QSpinBox) or isinstance(widget, QDoubleSpinBox):
                    widget.setValue(value)
                elif isinstance(widget, QComboBox):
                    widget.setCurrentText(str(value))

        # API Settings
        api_settings = self.config.get("api_settings", {})
        available_providers = get_available_provider_names()
        current_provider = api_settings.get("provider", "llama_cpp")
        if current_provider not in available_providers:
            current_provider = "llama_cpp"
        self.widgets["api_settings"]["provider"].setCurrentText(current_provider)
        for key in (
            "model",
            "base_url",
            "credentials_file",
        ):
            value = api_settings.get(key)
            if value is not None:
                self.widgets["api_settings"][key].setText(str(value))
        thinking_level = str(api_settings.get("thinking_level") or "")
        if thinking_level in THINKING_LEVEL_CHOICES:
            self.widgets["api_settings"]["thinking_level"].setCurrentText(
                thinking_level
            )
        thinking_format = str(api_settings.get("thinking_format") or "")
        if thinking_format in THINKING_FORMAT_CHOICES:
            self.widgets["api_settings"]["thinking_format"].setCurrentText(
                thinking_format
            )
        self.widgets["api_settings"]["max_tokens"].setValue(
            int(api_settings.get("max_tokens") or 0)
        )
        self.widgets["api_settings"]["max_turns"].setValue(
            int(api_settings.get("max_turns") or 8)
        )
        enable_mem = api_settings.get(
            "enable_memory_tools",
            api_settings.get("enable_scratchpad_tools", True),
        )
        self.widgets["api_settings"]["enable_memory_tools"].setChecked(bool(enable_mem))
        self.widgets["api_settings"]["memory_semantic_search"].setChecked(
            bool(api_settings.get("memory_semantic_search", True))
        )
        self.widgets["api_settings"]["memory_consolidation_interval"].setValue(
            int(api_settings.get("memory_consolidation_interval", 10))
        )
        self.widgets["api_settings"]["timeout_seconds"].setValue(
            int(api_settings.get("timeout_seconds") or 180)
        )

        self.widgets["api_settings"]["base_cache_dir"].setText(
            api_settings.get("base_cache_dir", "output/api_cache")
        )
        self.widgets["api_settings"]["base_memory_dir"].setText(
            api_settings.get(
                "base_memory_dir",
                api_settings.get("base_scratchpad_dir", "output/memory"),
            )
        )
        self.widgets["api_settings"]["memory_dir"].setText(
            str(api_settings.get("memory_dir") or "")
        )
        self.widgets["api_settings"]["basic_memory_command"].setText(
            str(api_settings.get("basic_memory_command") or "")
        )
        self.widgets["api_settings"]["default_max_retries"].setValue(
            api_settings.get("default_max_retries", 10)
        )
        self.widgets["api_settings"]["default_retry_delay_seconds"].setValue(
            api_settings.get("default_retry_delay_seconds", 30)
        )
        self._update_credential_status()

        # Style Params
        style_params = self.config.get("style_params", {})
        for key, widget in self.widgets["style_params"].items():
            if key == "margins_mm":
                continue
            value = style_params.get(key)
            if value is not None:
                if isinstance(widget, QLineEdit):
                    widget.setText(str(value))
                elif isinstance(widget, QComboBox):
                    widget.setCurrentText(str(value))
                else:
                    widget.setValue(value)

        margins = style_params.get("margins_mm", {})
        for key, widget in self.widgets["style_params"]["margins_mm"].items():
            widget.setValue(margins.get(key, 15))

        # Output & Debug
        self.widgets["output_dir"].setText(
            self.config.get("output_dir", "output/generated_books")
        )
        debug_options = self.config.get("debug_options", {})
        self.widgets["debug_options"]["verbose_debug"].setChecked(
            debug_options.get("verbose_debug", False)
        )
        self.widgets["debug_options"]["save_intermediate_html"].setChecked(
            debug_options.get("save_intermediate_html", False)
        )
        self.widgets["debug_options"]["log_output_path"].setText(
            debug_options.get("log_output_path", "")
        )

    def save_config_from_gui(self):
        # Generation Params
        for key, widget in self.widgets["generation_params"].items():
            if isinstance(widget, QLineEdit) or isinstance(widget, QTextEdit):
                self.config["generation_params"][key] = (
                    widget.toPlainText()
                    if isinstance(widget, QTextEdit)
                    else widget.text()
                )
            elif isinstance(widget, QCheckBox):
                self.config["generation_params"][key] = widget.isChecked()
            elif isinstance(widget, QSpinBox) or isinstance(widget, QDoubleSpinBox):
                self.config["generation_params"][key] = widget.value()
            elif isinstance(widget, QComboBox):
                self.config["generation_params"][key] = widget.currentText()

        # API Settings
        api_settings = self.config.setdefault("api_settings", {})
        api_settings["provider"] = self.widgets["api_settings"][
            "provider"
        ].currentText()
        for key in (
            "model",
            "base_url",
            "thinking_level",
            "thinking_format",
            "credentials_file",
        ):
            api_settings[key] = self.widgets["api_settings"][key].text().strip()
        max_tokens = self.widgets["api_settings"]["max_tokens"].value()
        if max_tokens > 0:
            api_settings["max_tokens"] = max_tokens
        else:
            api_settings.pop("max_tokens", None)
        api_settings["max_turns"] = self.widgets["api_settings"]["max_turns"].value()
        api_settings["enable_memory_tools"] = self.widgets["api_settings"][
            "enable_memory_tools"
        ].isChecked()
        api_settings["memory_semantic_search"] = self.widgets["api_settings"][
            "memory_semantic_search"
        ].isChecked()
        api_settings["memory_consolidation_interval"] = self.widgets["api_settings"][
            "memory_consolidation_interval"
        ].value()
        api_settings["timeout_seconds"] = self.widgets["api_settings"][
            "timeout_seconds"
        ].value()
        # Remove legacy keys if present
        api_settings.pop("llama_cpp", None)
        api_settings.pop("llama.cpp", None)
        api_settings.pop("enable_scratchpad_tools", None)
        api_settings.pop("base_scratchpad_dir", None)

        api_settings["base_cache_dir"] = self.widgets["api_settings"][
            "base_cache_dir"
        ].text()
        api_settings["base_memory_dir"] = self.widgets["api_settings"][
            "base_memory_dir"
        ].text()
        api_settings["memory_dir"] = (
            self.widgets["api_settings"]["memory_dir"].text().strip()
        )
        api_settings["basic_memory_command"] = (
            self.widgets["api_settings"]["basic_memory_command"].text().strip()
        )
        api_settings["default_max_retries"] = self.widgets["api_settings"][
            "default_max_retries"
        ].value()
        api_settings["default_retry_delay_seconds"] = self.widgets["api_settings"][
            "default_retry_delay_seconds"
        ].value()

        # Style Params
        style_params = self.config["style_params"]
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

        for key, widget in self.widgets["style_params"]["margins_mm"].items():
            style_params["margins_mm"][key] = widget.value()

        # Output & Debug
        self.config["output_dir"] = self.widgets["output_dir"].text()
        debug_options = self.config["debug_options"]
        debug_options["verbose_debug"] = self.widgets["debug_options"][
            "verbose_debug"
        ].isChecked()
        debug_options["save_intermediate_html"] = self.widgets["debug_options"][
            "save_intermediate_html"
        ].isChecked()
        debug_options["log_output_path"] = self.widgets["debug_options"][
            "log_output_path"
        ].text()

        try:
            with open(self.config_path, "w") as f:
                yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)
            self.log_text_area.append("Configuration saved successfully.")
        except Exception as e:
            self.log_text_area.append(f"Error saving configuration: {e}")

    def run_generation(self):
        self.save_config_from_gui()
        self.log_text_area.append("Starting book generation process...")
        self.run_button.setEnabled(False)
        self.save_button.setEnabled(False)

        # Run in a separate thread
        thread = threading.Thread(target=self._run_process_in_thread)
        thread.start()

    def _run_process_in_thread(self):
        try:
            run_generation_process()
            self.log_handler.new_log_record.emit(
                "Generation process completed successfully."
            )
        except Exception as e:
            self.log_handler.new_log_record.emit(
                f"An error occurred during generation: {e}"
            )
        finally:
            # Re-enable buttons on the main thread
            QApplication.instance().postEvent(self, QEvent(QEvent.Type.User + 1))

    def event(self, event):
        if event.type() == QEvent.Type.User + 1:
            self.run_button.setEnabled(True)
            self.save_button.setEnabled(True)
            return True
        return super().event(event)

    @Slot(str)
    def append_log_message(self, message):
        self.log_text_area.append(message)


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
