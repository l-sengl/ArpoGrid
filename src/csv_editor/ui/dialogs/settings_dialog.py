"""Central persistent user settings dialog ('Standard-Konfiguration')."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine.dates import DATE_FORMAT_PRESETS
from csv_editor.engine.types import (
    ConcreteLineTerminator,
    MemoryMode,
    NumberDisplayFormat,
)
from csv_editor.engine.user_config import (
    UserConfig,
    default_config_path,
    save_user_config,
)
from csv_editor.i18n import t
from csv_editor.ui._text_safety import safe_plain_dialog_text
from csv_editor.ui.dialogs._widgets import (
    EXPORT_ENCODINGS,
    get_delimiter_presets,
    get_export_eol_options,
    get_export_quote_options,
    get_import_date_target_formats,
    is_valid_text_encoding,
)


def _get_memory_mode_options() -> tuple[tuple[str, MemoryMode], ...]:
    return (
        (t("common.memory_modes.auto"), "auto"),
        (t("common.memory_modes.eco"), "eco"),
        (t("common.memory_modes.turbo"), "turbo"),
    )


def _get_number_format_options() -> tuple[tuple[str, NumberDisplayFormat], ...]:
    return (
        (t("common.number_formats.international"), "international"),
        (t("common.number_formats.german"), "german"),
        (t("common.number_formats.dot_only"), "dot_only"),
        (t("common.number_formats.comma_only"), "comma_only"),
    )


def _get_locale_options() -> tuple[tuple[str, Literal["de", "en"]], ...]:
    return (
        (t("common.date_locales.de"), "de"),
        (t("common.date_locales.en"), "en"),
    )


class SettingsDialog(QDialog):
    """Central dialog to view, edit, reset, and import/export persistent `UserConfig`."""

    def __init__(
        self,
        current_config: UserConfig,
        config_path: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._config_path = config_path if config_path is not None else default_config_path()
        self._last_open_dir: str = ""
        self._prompt_formula_wizard_on_equals: bool = True

        self.setWindowTitle(t("dialogs.settings.title"))
        self.resize(820, 520)

        self._build_ui()
        self.apply_config_to_controls(current_config)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        grid = QGridLayout()
        grid.setSpacing(10)

        # --- 1. Import-Präferenzen ---
        import_group = QGroupBox(t("dialogs.settings.group_import"), self)
        import_layout = QVBoxLayout(import_group)

        self.import_sniffer_hint_label = QLabel(
            t("dialogs.settings.sniffer_hint"),
            import_group,
        )
        self.import_sniffer_hint_label.setWordWrap(True)
        self.import_sniffer_hint_label.setStyleSheet(
            "QLabel { color: #1c4e80; background: #e8f1fa; padding: 6px; border-radius: 4px; }"
        )
        import_layout.addWidget(self.import_sniffer_hint_label)

        import_form = QFormLayout()
        self.import_all_as_text_check = QCheckBox(
            t("dialogs.settings.import_all_as_text"), import_group
        )
        import_form.addRow("", self.import_all_as_text_check)

        self.import_trim_whitespace_check = QCheckBox(
            t("dialogs.settings.import_trim_whitespace"), import_group
        )
        import_form.addRow("", self.import_trim_whitespace_check)

        self.import_has_header_check = QCheckBox(
            t("dialogs.settings.import_has_header"), import_group
        )
        import_form.addRow("", self.import_has_header_check)

        self.warn_jagged_rows_check = QCheckBox(
            t("dialogs.settings.warn_jagged_rows"), import_group
        )
        import_form.addRow("", self.warn_jagged_rows_check)

        self.import_date_target_combo = QComboBox(import_group)
        for label, fmt in get_import_date_target_formats():
            self.import_date_target_combo.addItem(label, fmt)
        import_form.addRow(t("dialogs.settings.import_date_target"), self.import_date_target_combo)

        import_layout.addLayout(import_form)
        import_layout.addStretch(1)
        grid.addWidget(import_group, 0, 0)

        # --- 2. Export-Standards ---
        export_group = QGroupBox(t("dialogs.settings.group_export"), self)
        export_form = QFormLayout(export_group)

        delim_row = QHBoxLayout()
        self.export_delimiter_combo = QComboBox(export_group)
        for label, value in get_delimiter_presets():
            self.export_delimiter_combo.addItem(label, value)
        self.export_custom_delimiter_edit = QLineEdit(export_group)
        self.export_custom_delimiter_edit.setMaxLength(1)
        self.export_custom_delimiter_edit.setFixedWidth(48)
        self.export_custom_delimiter_edit.setEnabled(False)
        self.export_delimiter_combo.currentIndexChanged.connect(self._on_export_delim_changed)
        delim_row.addWidget(self.export_delimiter_combo, 1)
        delim_row.addWidget(self.export_custom_delimiter_edit)
        export_form.addRow(t("dialogs.settings.export_delimiter"), delim_row)

        self.export_encoding_combo = QComboBox(export_group)
        self.export_encoding_combo.setEditable(True)
        self.export_encoding_combo.addItems(EXPORT_ENCODINGS)
        export_form.addRow(t("dialogs.settings.export_encoding"), self.export_encoding_combo)

        self.export_quote_combo = QComboBox(export_group)
        for label, value in get_export_quote_options():
            self.export_quote_combo.addItem(label, value)
        export_form.addRow(t("dialogs.settings.export_quote"), self.export_quote_combo)

        self.export_eol_combo = QComboBox(export_group)
        for label, value in get_export_eol_options():
            self.export_eol_combo.addItem(label, value)
        export_form.addRow(t("dialogs.settings.export_eol"), self.export_eol_combo)

        self.export_include_header_check = QCheckBox(
            t("dialogs.settings.export_include_header"), export_group
        )
        export_form.addRow("", self.export_include_header_check)

        grid.addWidget(export_group, 0, 1)

        # --- 3. Ansicht & Speicher ---
        view_group = QGroupBox(t("dialogs.settings.group_view"), self)
        view_form = QFormLayout(view_group)

        self.memory_mode_combo = QComboBox(view_group)
        for label, mode in _get_memory_mode_options():
            self.memory_mode_combo.addItem(label, mode)
        self.memory_mode_combo.currentIndexChanged.connect(self._on_memory_mode_changed)
        view_form.addRow(t("dialogs.settings.memory_mode"), self.memory_mode_combo)

        self.memory_budget_spin = QSpinBox(view_group)
        self.memory_budget_spin.setRange(256, 65_536)
        self.memory_budget_spin.setSingleStep(256)
        self.memory_budget_spin.setSuffix(" MB")
        self.memory_budget_spin.setValue(4096)
        self.memory_budget_spin.setEnabled(False)
        view_form.addRow(t("dialogs.settings.turbo_budget"), self.memory_budget_spin)

        self.number_format_combo = QComboBox(view_group)
        for label, fmt in _get_number_format_options():
            self.number_format_combo.addItem(label, fmt)
        view_form.addRow(t("dialogs.settings.number_format"), self.number_format_combo)

        grid.addWidget(view_group, 1, 0)

        # --- 4. Werkzeuge ---
        tools_group = QGroupBox(t("dialogs.settings.group_tools"), self)
        tools_form = QFormLayout(tools_group)

        self.text_to_cols_trim_check = QCheckBox(
            t("dialogs.settings.text_to_cols_trim"), tools_group
        )
        tools_form.addRow("", self.text_to_cols_trim_check)

        self.date_target_format_combo = QComboBox(tools_group)
        self.date_target_format_combo.setEditable(True)
        seen_patterns: set[str] = set()
        for _label, pattern in DATE_FORMAT_PRESETS:
            if pattern not in seen_patterns:
                seen_patterns.add(pattern)
                self.date_target_format_combo.addItem(pattern, pattern)
        tools_form.addRow(t("dialogs.settings.date_dialog_target"), self.date_target_format_combo)

        self.date_locale_combo = QComboBox(tools_group)
        for label, loc in _get_locale_options():
            self.date_locale_combo.addItem(label, loc)
        tools_form.addRow(t("dialogs.settings.date_dialog_locale"), self.date_locale_combo)

        self.enable_python_code_check = QCheckBox(
            t("dialogs.settings.enable_python_code"), tools_group
        )
        tools_form.addRow("", self.enable_python_code_check)

        self.reset_hints_button = QPushButton(
            t("dialogs.settings.reset_hints_btn"), tools_group
        )
        self.reset_hints_button.clicked.connect(self.reset_dismissed_hints)
        tools_form.addRow("", self.reset_hints_button)

        grid.addWidget(tools_group, 1, 1)

        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        root.addLayout(grid, 1)

        # Config path + status line
        info_row = QHBoxLayout()
        self.config_path_label = QLabel(
            t("dialogs.settings.config_file", path=self._config_path), self
        )
        self.config_path_label.setTextFormat(Qt.TextFormat.PlainText)
        self.config_path_label.setWordWrap(True)
        self.status_label = QLabel("", self)
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        info_row.addWidget(self.config_path_label, 1)
        info_row.addWidget(self.status_label)
        root.addLayout(info_row)

        # Bottom action buttons
        btn_row = QHBoxLayout()
        self.reset_button = QPushButton(t("dialogs.settings.reset_btn"), self)
        self.reset_button.clicked.connect(self.reset_to_defaults)

        self.import_json_button = QPushButton(t("dialogs.settings.import_json_btn"), self)
        self.import_json_button.clicked.connect(self._browse_import_json)

        self.export_json_button = QPushButton(t("dialogs.settings.export_json_btn"), self)
        self.export_json_button.clicked.connect(self._browse_export_json)

        btn_row.addWidget(self.reset_button)
        btn_row.addWidget(self.import_json_button)
        btn_row.addWidget(self.export_json_button)
        btn_row.addStretch(1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setText(t("common.save"))
        cancel_btn = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel_btn is not None:
            cancel_btn.setText(t("common.cancel"))
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        btn_row.addWidget(buttons)
        root.addLayout(btn_row)

    def _on_export_delim_changed(self) -> None:
        is_custom = self.export_delimiter_combo.currentData() == "__custom__"
        self.export_custom_delimiter_edit.setEnabled(is_custom)
        if is_custom:
            self.export_custom_delimiter_edit.setFocus()

    def _on_memory_mode_changed(self) -> None:
        is_turbo = self.memory_mode_combo.currentData() == "turbo"
        self.memory_budget_spin.setEnabled(is_turbo)

    def apply_config_to_controls(self, cfg: UserConfig) -> None:
        """Populate all dialog widgets from `cfg`."""
        # Import preferences
        self.import_all_as_text_check.setChecked(cfg.import_all_as_text)
        self.import_trim_whitespace_check.setChecked(cfg.import_trim_whitespace)
        self.import_has_header_check.setChecked(cfg.import_has_header)
        self.warn_jagged_rows_check.setChecked(cfg.warn_jagged_rows_on_import)
        fmt_idx = self.import_date_target_combo.findData(cfg.import_date_target_format)
        if fmt_idx >= 0:
            self.import_date_target_combo.setCurrentIndex(fmt_idx)
        elif cfg.import_date_target_format:
            self.import_date_target_combo.addItem(
                cfg.import_date_target_format, cfg.import_date_target_format
            )
            self.import_date_target_combo.setCurrentIndex(
                self.import_date_target_combo.count() - 1
            )

        # Export standards
        delim_idx = self.export_delimiter_combo.findData(cfg.export_delimiter)
        if delim_idx >= 0:
            self.export_delimiter_combo.setCurrentIndex(delim_idx)
            self.export_custom_delimiter_edit.setEnabled(False)
            self.export_custom_delimiter_edit.clear()
        else:
            custom_idx = self.export_delimiter_combo.findData("__custom__")
            if custom_idx >= 0:
                self.export_delimiter_combo.setCurrentIndex(custom_idx)
            self.export_custom_delimiter_edit.setEnabled(True)
            self.export_custom_delimiter_edit.setText(cfg.export_delimiter[:1])

        enc_idx = self.export_encoding_combo.findText(cfg.export_encoding)
        if enc_idx >= 0:
            self.export_encoding_combo.setCurrentIndex(enc_idx)
        else:
            self.export_encoding_combo.setCurrentText(cfg.export_encoding)

        q_idx = self.export_quote_combo.findData(cfg.export_quote_char)
        if q_idx >= 0:
            self.export_quote_combo.setCurrentIndex(q_idx)

        eol_idx = self.export_eol_combo.findData(cfg.export_line_terminator)
        if eol_idx >= 0:
            self.export_eol_combo.setCurrentIndex(eol_idx)

        self.export_include_header_check.setChecked(cfg.export_include_header)

        # View & memory
        mem_idx = self.memory_mode_combo.findData(cfg.memory_mode)
        if mem_idx >= 0:
            self.memory_mode_combo.setCurrentIndex(mem_idx)
        self.memory_budget_spin.setEnabled(cfg.memory_mode == "turbo")
        self.memory_budget_spin.setValue(
            cfg.memory_custom_budget_mb
            if cfg.memory_custom_budget_mb is not None
            and 256 <= cfg.memory_custom_budget_mb <= 65_536
            else 4096
        )

        num_idx = self.number_format_combo.findData(cfg.number_display_format)
        if num_idx >= 0:
            self.number_format_combo.setCurrentIndex(num_idx)

        # Tools
        self.text_to_cols_trim_check.setChecked(cfg.text_to_cols_trim_whitespace)
        dt_idx = self.date_target_format_combo.findText(cfg.date_dialog_target_format)
        if dt_idx >= 0:
            self.date_target_format_combo.setCurrentIndex(dt_idx)
        else:
            self.date_target_format_combo.setCurrentText(cfg.date_dialog_target_format)

        loc_idx = self.date_locale_combo.findData(cfg.date_dialog_locale)
        if loc_idx >= 0:
            self.date_locale_combo.setCurrentIndex(loc_idx)
        self.enable_python_code_check.setChecked(cfg.enable_python_code_expressions)
        self._prompt_formula_wizard_on_equals = bool(cfg.prompt_formula_wizard_on_equals)
        self._last_open_dir = str(cfg.last_open_dir or "")

    def reset_dismissed_hints(self) -> None:
        """Re-enable all previously dismissed one-time UI hint dialogs."""
        self._prompt_formula_wizard_on_equals = True
        self.status_label.setText(t("dialogs.settings.reset_hints_status"))

    def reset_to_defaults(self) -> UserConfig:
        """Reset all controls in the dialog to factory `UserConfig` defaults."""
        defaults = UserConfig()
        self.apply_config_to_controls(defaults)
        self.status_label.setText(t("dialogs.settings.reset_status"))
        return defaults

    def import_from_json(self, path: Path) -> bool:
        """Load a `UserConfig` JSON file into the dialog controls."""
        try:
            with open(path, encoding="utf-8") as fh:
                raw = json.loads(fh.read(1_048_576))
            if not isinstance(raw, dict):
                raise ValueError(t("dialogs.settings.json_root_error"))
            cfg = UserConfig.from_dict(raw)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(
                self,
                t("dialogs.settings.import_failed_title"),
                safe_plain_dialog_text(t("dialogs.settings.import_failed_msg", error=exc)),
            )
            return False

        self.apply_config_to_controls(cfg)
        self.status_label.setText(t("dialogs.settings.imported_status", name=path.name))
        return True

    def export_to_json(self, path: Path) -> bool:
        """Save the current dialog settings to `path` as JSON."""
        if not self._validate_controls():
            return False
        try:
            save_user_config(self.get_config(), path=path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(
                self,
                t("dialogs.settings.export_failed_title"),
                safe_plain_dialog_text(t("dialogs.settings.export_failed_msg", error=exc)),
            )
            return False

        self.status_label.setText(t("dialogs.settings.exported_status", name=path.name))
        return True

    def _browse_import_json(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            t("dialogs.settings.import_dialog_title"),
            str(self._config_path.parent),
            t("common.file_filters.json"),
        )
        if filename:
            self.import_from_json(Path(filename))

    def _browse_export_json(self) -> None:
        filename, _ = QFileDialog.getSaveFileName(
            self,
            t("dialogs.settings.export_dialog_title"),
            str(self._config_path.with_name("arpogrid_config.json")),
            t("common.file_filters.json"),
        )
        if filename:
            self.export_to_json(Path(filename))

    def _validate_controls(self) -> bool:
        delim_data = self.export_delimiter_combo.currentData()
        if delim_data == "__custom__":
            delimiter = self.export_custom_delimiter_edit.text()
            if len(delimiter) != 1 or delimiter in ("\r", "\n"):
                QMessageBox.warning(
                    self,
                    t("common.invalid_delimiter_title"),
                    t("common.invalid_export_delimiter_msg"),
                )
                return False
        else:
            delimiter = str(delim_data)

        quote_char = str(self.export_quote_combo.currentData() or "")
        if quote_char and quote_char == delimiter:
            QMessageBox.warning(
                self,
                t("common.invalid_delimiter_title"),
                t("common.delimiter_equals_quote_msg"),
            )
            return False

        enc = self.export_encoding_combo.currentText().strip() or "utf-8"
        if not is_valid_text_encoding(enc):
            QMessageBox.warning(
                self,
                t("dialogs.settings.invalid_encoding_title"),
                safe_plain_dialog_text(t("dialogs.settings.invalid_encoding_msg", encoding=enc)),
            )
            return False
        return True

    def _validate_and_accept(self) -> None:
        if not self._validate_controls():
            return
        self.accept()

    def get_config(self) -> UserConfig:
        """Build a `UserConfig` from the current dialog widget state."""
        delim_data = self.export_delimiter_combo.currentData()
        export_delimiter = (
            self.export_custom_delimiter_edit.text()
            if delim_data == "__custom__"
            else str(delim_data)
        ) or ";"

        memory_mode: MemoryMode = self.memory_mode_combo.currentData() or "auto"
        budget_mb: int | None = (
            self.memory_budget_spin.value() if memory_mode == "turbo" else None
        )
        number_fmt: NumberDisplayFormat = self.number_format_combo.currentData() or "dot_only"
        date_locale: Literal["de", "en"] = self.date_locale_combo.currentData() or "de"
        date_target = self.date_target_format_combo.currentText().strip() or "TT.MM.JJJJ"
        import_date_fmt = str(self.import_date_target_combo.currentData() or "YYYY-MM-DD")
        export_eol: ConcreteLineTerminator = self.export_eol_combo.currentData() or "\r\n"

        return UserConfig(
            import_all_as_text=self.import_all_as_text_check.isChecked(),
            import_trim_whitespace=self.import_trim_whitespace_check.isChecked(),
            import_has_header=self.import_has_header_check.isChecked(),
            import_date_target_format=import_date_fmt,
            warn_jagged_rows_on_import=self.warn_jagged_rows_check.isChecked(),
            export_delimiter=export_delimiter,
            export_encoding=self.export_encoding_combo.currentText().strip() or "utf-8",
            export_quote_char=str(self.export_quote_combo.currentData()),
            export_line_terminator=export_eol,
            export_include_header=self.export_include_header_check.isChecked(),
            memory_mode=memory_mode,
            memory_custom_budget_mb=budget_mb,
            number_display_format=number_fmt,
            text_to_cols_trim_whitespace=self.text_to_cols_trim_check.isChecked(),
            date_dialog_target_format=date_target,
            date_dialog_locale=date_locale,
            enable_python_code_expressions=self.enable_python_code_check.isChecked(),
            prompt_formula_wizard_on_equals=self._prompt_formula_wizard_on_equals,
            last_open_dir=self._last_open_dir,
        )
