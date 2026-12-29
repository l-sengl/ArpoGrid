"""CSV Export configuration dialog."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine.types import ConcreteLineTerminator, CsvExportConfig
from csv_editor.engine.user_config import UserConfig, load_user_config, save_user_config
from csv_editor.i18n import t
from csv_editor.ui._text_safety import safe_plain_dialog_text
from csv_editor.ui.dialogs._widgets import (
    EXPORT_ENCODINGS,
    get_delimiter_presets,
    get_export_eol_options,
    get_export_quote_options,
    is_valid_text_encoding,
)


class ExportDialog(QDialog):
    """Dialog for configuring streaming CSV export parameters."""

    defaults_saved = Signal(object)

    def __init__(
        self,
        default_path: Path | None = None,
        has_active_filters: bool = False,
        parent: QWidget | None = None,
        initial_config: CsvExportConfig | None = None,
        user_config: UserConfig | None = None,
        config_path: Path | None = None,
        *,
        default_only_visible: bool = False,
    ) -> None:
        super().__init__(parent)
        self._config_path = config_path
        self._user_config = (
            user_config if user_config is not None else load_user_config(config_path)
        )
        self.setWindowTitle(t("dialogs.export.title"))
        self.setMinimumWidth(520)

        root = QVBoxLayout(self)
        form = QFormLayout()

        # Target path
        path_row = QHBoxLayout()
        self.path_edit = QLineEdit(self)
        if default_path is not None:
            self.path_edit.setText(str(default_path))
        self.browse_button = QPushButton(t("common.browse"), self)
        self.browse_button.clicked.connect(self._browse_target)
        path_row.addWidget(self.path_edit, 1)
        path_row.addWidget(self.browse_button)
        form.addRow(t("dialogs.export.target_file"), path_row)

        # Encoding
        self.encoding_combo = QComboBox(self)
        self.encoding_combo.setEditable(True)
        self.encoding_combo.addItems(EXPORT_ENCODINGS)
        form.addRow(t("dialogs.export.encoding"), self.encoding_combo)

        # Delimiter
        delim_row = QHBoxLayout()
        self.delimiter_combo = QComboBox(self)
        for label, value in get_delimiter_presets():
            self.delimiter_combo.addItem(label, value)
        self.custom_delimiter_edit = QLineEdit(self)
        self.custom_delimiter_edit.setMaxLength(1)
        self.custom_delimiter_edit.setFixedWidth(48)
        self.custom_delimiter_edit.setEnabled(False)
        self.delimiter_combo.currentIndexChanged.connect(self._on_delim_changed)
        delim_row.addWidget(self.delimiter_combo, 1)
        delim_row.addWidget(self.custom_delimiter_edit)
        form.addRow(t("dialogs.export.delimiter"), delim_row)

        # Quote char
        self.quote_combo = QComboBox(self)
        for label, value in get_export_quote_options():
            self.quote_combo.addItem(label, value)
        form.addRow(t("dialogs.export.quote"), self.quote_combo)

        # Line terminator
        self.eol_combo = QComboBox(self)
        for label, value in get_export_eol_options():
            self.eol_combo.addItem(label, value)
        form.addRow(t("dialogs.export.eol"), self.eol_combo)

        # Header & visible-only checkboxes
        self.include_header_check = QCheckBox(t("dialogs.export.include_header"), self)
        self.include_header_check.setChecked(True)
        form.addRow("", self.include_header_check)

        self.only_visible_check = QCheckBox(
            t("dialogs.export.only_visible"), self
        )
        self.only_visible_check.setChecked(bool(default_only_visible and has_active_filters))
        form.addRow("", self.only_visible_check)

        # Opt-in formula neutralization (unchecked by default -> 100% raw data fidelity)
        self.sanitize_formulas_check = QCheckBox(
            t("dialogs.export.sanitize_formulas"), self
        )
        self.sanitize_formulas_check.setToolTip(t("dialogs.export.sanitize_formulas_tooltip"))
        self.sanitize_formulas_check.setChecked(False)
        form.addRow("", self.sanitize_formulas_check)

        root.addLayout(form)

        bottom_row = QHBoxLayout()
        self.save_default_button = QPushButton(t("common.save_as_default"), self)
        self.save_default_button.setToolTip(t("dialogs.export.save_default_tooltip"))
        self.save_default_button.clicked.connect(self.save_as_default)
        self.save_default_status_label = QLabel("", self)
        bottom_row.addWidget(self.save_default_button)
        bottom_row.addWidget(self.save_default_status_label)
        bottom_row.addStretch(1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setText(t("dialogs.export.export_btn"))
        cancel_btn = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel_btn is not None:
            cancel_btn.setText(t("common.cancel"))
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        bottom_row.addWidget(buttons)
        root.addLayout(bottom_row)

        if initial_config is not None:
            self._apply_initial_config(initial_config)
        else:
            fallback_path = (
                default_path if default_path is not None else Path(t("common.untitled_csv"))
            )
            self._apply_initial_config(self._user_config.to_export_config(fallback_path))

    def _apply_initial_config(self, cfg: CsvExportConfig) -> None:
        enc_idx = self.encoding_combo.findText(cfg.encoding)
        if enc_idx >= 0:
            self.encoding_combo.setCurrentIndex(enc_idx)
        elif cfg.encoding:
            self.encoding_combo.setCurrentText(cfg.encoding)

        delim_idx = self.delimiter_combo.findData(cfg.delimiter)
        if delim_idx >= 0:
            self.delimiter_combo.setCurrentIndex(delim_idx)
            self.custom_delimiter_edit.setEnabled(False)
        elif cfg.delimiter:
            custom_idx = self.delimiter_combo.findData("__custom__")
            if custom_idx >= 0:
                self.delimiter_combo.setCurrentIndex(custom_idx)
            self.custom_delimiter_edit.setEnabled(True)
            self.custom_delimiter_edit.setText(cfg.delimiter[:1])

        q_val = cfg.quote_char or ""
        q_idx = self.quote_combo.findData(q_val)
        if q_idx >= 0:
            self.quote_combo.setCurrentIndex(q_idx)

        eol_idx = self.eol_combo.findData(cfg.line_terminator)
        if eol_idx >= 0:
            self.eol_combo.setCurrentIndex(eol_idx)

        self.include_header_check.setChecked(cfg.include_header)
        self.sanitize_formulas_check.setChecked(bool(cfg.sanitize_formulas))

    def _on_delim_changed(self) -> None:
        is_custom = self.delimiter_combo.currentData() == "__custom__"
        self.custom_delimiter_edit.setEnabled(is_custom)
        if is_custom:
            self.custom_delimiter_edit.setFocus()

    def _browse_target(self) -> None:
        start_dir = self.path_edit.text().strip() or str(Path.home())
        filename, _ = QFileDialog.getSaveFileName(
            self,
            t("dialogs.export.browse_title"),
            start_dir,
            t("common.file_filters.csv_save"),
        )
        if filename:
            self.path_edit.setText(filename)

    def _validate_format_controls(self) -> bool:
        delim_data = self.delimiter_combo.currentData()
        if delim_data == "__custom__":
            delimiter = self.custom_delimiter_edit.text()
            if len(delimiter) != 1 or delimiter in ("\r", "\n"):
                QMessageBox.warning(
                    self,
                    t("common.invalid_delimiter_title"),
                    t("common.invalid_delimiter_msg"),
                )
                return False
        else:
            delimiter = str(delim_data)

        quote_char = str(self.quote_combo.currentData() or "")
        if quote_char and quote_char == delimiter:
            QMessageBox.warning(
                self,
                t("common.invalid_delimiter_title"),
                t("common.delimiter_equals_quote_msg"),
            )
            return False

        enc = self.encoding_combo.currentText().strip() or "utf-8"
        if not is_valid_text_encoding(enc):
            QMessageBox.warning(
                self,
                t("dialogs.settings.invalid_encoding_title"),
                safe_plain_dialog_text(t("dialogs.settings.invalid_encoding_msg", encoding=enc)),
            )
            return False
        return True

    def _validate_and_accept(self) -> None:
        raw_path = self.path_edit.text().strip()
        if not raw_path:
            QMessageBox.warning(
                self,
                t("dialogs.export.missing_target_title"),
                t("dialogs.export.missing_target_msg"),
            )
            return
        if not self._validate_format_controls():
            return
        target_path = Path(raw_path)
        if target_path.is_dir():
            QMessageBox.warning(
                self,
                t("dialogs.export.target_is_dir_title"),
                safe_plain_dialog_text(
                    t("dialogs.export.target_is_dir_msg", name=target_path.name or str(target_path))
                ),
            )
            return
        if target_path.exists():
            reply = QMessageBox.question(
                self,
                t("dialogs.export.overwrite_title"),
                safe_plain_dialog_text(t("dialogs.export.overwrite_msg", name=target_path.name)),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        self.accept()

    def save_as_default(self) -> UserConfig:
        """Persist current export format settings as defaults in `UserConfig`."""
        if not self._validate_format_controls():
            return self._user_config

        delim_data = self.delimiter_combo.currentData()
        delimiter = (
            self.custom_delimiter_edit.text() if delim_data == "__custom__" else str(delim_data)
        ) or ";"
        encoding = self.encoding_combo.currentText().strip() or "utf-8"
        quote_char = str(self.quote_combo.currentData())
        line_terminator: ConcreteLineTerminator = self.eol_combo.currentData()

        cfg = load_user_config(self._config_path)
        cfg.export_delimiter = delimiter
        cfg.export_encoding = encoding
        cfg.export_quote_char = quote_char
        cfg.export_line_terminator = line_terminator
        cfg.export_include_header = self.include_header_check.isChecked()
        save_user_config(cfg, path=self._config_path)
        self._user_config = cfg
        self.save_default_status_label.setText(t("dialogs.export.save_default_done"))
        self.defaults_saved.emit(cfg)
        return cfg

    def only_visible(self) -> bool:
        return self.only_visible_check.isChecked()

    def get_config(self) -> CsvExportConfig:
        delim_data = self.delimiter_combo.currentData()
        if delim_data == "__custom__":
            delimiter = self.custom_delimiter_edit.text() or ";"
        else:
            delimiter = str(delim_data)

        encoding = self.encoding_combo.currentText().strip() or "utf-8"
        quote_char = str(self.quote_combo.currentData())
        line_terminator: ConcreteLineTerminator = self.eol_combo.currentData()

        return CsvExportConfig(
            path=Path(self.path_edit.text().strip()),
            encoding=encoding,
            delimiter=delimiter,
            quote_char=quote_char,
            line_terminator=line_terminator,
            include_header=self.include_header_check.isChecked(),
            sanitize_formulas=self.sanitize_formulas_check.isChecked(),
        )
