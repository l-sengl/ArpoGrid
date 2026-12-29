"""Non-modal Find & Replace dialog (Ctrl+F / Ctrl+H) with Regex and column scope."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import ColumnRef, excel_col_name
from csv_editor.i18n import t


class FindReplaceDialog(QDialog):
    """Non-modal Find & Replace dialog emitting signals to the host window."""

    # (query, col_ids_or_none, regex, case_sensitive)
    find_next_requested = Signal(str, object, bool, bool)
    # (query, replacement, col_ids_or_none, regex, case_sensitive)
    replace_all_requested = Signal(str, str, object, bool, bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._regex_error: str | None = None
        self._regex_warning: str | None = None
        self.setWindowTitle(t("dialogs.find_replace.title"))
        self.setModal(False)
        self.setMinimumWidth(440)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)

        root = QVBoxLayout(self)
        root.setSpacing(8)

        form = QFormLayout()
        self.find_edit = QLineEdit(self)
        self.find_edit.setPlaceholderText(t("dialogs.find_replace.find_placeholder"))
        self.find_edit.textChanged.connect(self._validate_regex_input)
        self.find_edit.returnPressed.connect(self._emit_find_next)

        self.replace_edit = QLineEdit(self)
        self.replace_edit.setPlaceholderText(t("dialogs.find_replace.replace_placeholder"))

        self.scope_combo = QComboBox(self)
        self.scope_combo.addItem(t("dialogs.find_replace.all_columns"), None)

        form.addRow(t("dialogs.find_replace.find_label"), self.find_edit)
        form.addRow(t("dialogs.find_replace.replace_label"), self.replace_edit)
        form.addRow(t("dialogs.find_replace.scope_label"), self.scope_combo)
        root.addLayout(form)

        opts_row = QHBoxLayout()
        self.case_check = QCheckBox(t("dialogs.find_replace.case_sensitive"), self)
        self.case_check.toggled.connect(self._validate_regex_input)
        self.regex_check = QCheckBox(t("dialogs.find_replace.regex"), self)
        self.regex_check.toggled.connect(self._validate_regex_input)
        opts_row.addWidget(self.case_check)
        opts_row.addWidget(self.regex_check)
        opts_row.addStretch(1)
        root.addLayout(opts_row)

        self.regex_error_label = QLabel("", self)
        self.regex_error_label.setTextFormat(Qt.TextFormat.PlainText)
        self.regex_error_label.setWordWrap(True)
        self.regex_error_label.setStyleSheet(
            "QLabel { color: #FFFFFF; background-color: #B71C1C; "
            "padding: 4px 6px; border-radius: 3px; font-size: 11px; }"
        )
        self.regex_error_label.setVisible(False)
        root.addWidget(self.regex_error_label)

        self.regex_warning_label = QLabel("", self)
        self.regex_warning_label.setTextFormat(Qt.TextFormat.PlainText)
        self.regex_warning_label.setWordWrap(True)
        self.regex_warning_label.setStyleSheet(
            "QLabel { color: #FFFFFF; background-color: #B45309; "
            "padding: 4px 6px; border-radius: 3px; font-size: 11px; }"
        )
        self.regex_warning_label.setVisible(False)
        root.addWidget(self.regex_warning_label)

        self.selection_only_check = QCheckBox(t("dialogs.find_replace.selection_only"), self)
        self.selection_only_check.setToolTip(t("dialogs.find_replace.selection_only_tooltip"))
        self.selection_only_check.toggled.connect(self._on_selection_only_toggled)
        root.addWidget(self.selection_only_check)

        self.status_label = QLabel("", self)
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        root.addWidget(self.status_label)

        btn_row = QHBoxLayout()
        self.find_next_btn = QPushButton(t("dialogs.find_replace.find_next"), self)
        self.find_next_btn.setDefault(True)
        self.find_next_btn.clicked.connect(self._emit_find_next)

        self.replace_all_btn = QPushButton(t("dialogs.find_replace.replace_all"), self)
        self.replace_all_btn.clicked.connect(self._emit_replace_all)

        close_btn = QPushButton(t("common.close"), self)
        close_btn.clicked.connect(self.close)

        btn_row.addWidget(self.find_next_btn)
        btn_row.addWidget(self.replace_all_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(close_btn)
        root.addLayout(btn_row)

    def set_columns(self, columns: Sequence[ColumnRef]) -> None:
        """Refresh the column scope dropdown while preserving the current selection if possible."""
        prev_data = self.scope_combo.currentData()
        self.scope_combo.clear()
        self.scope_combo.addItem(t("dialogs.find_replace.all_columns"), None)
        restore_idx = 0
        for idx, col in enumerate(columns):
            self.scope_combo.addItem(f"{excel_col_name(idx)}: {col.name}", col.col_id)
            if col.col_id == prev_data:
                restore_idx = idx + 1
        self.scope_combo.setCurrentIndex(restore_idx)

    def is_selection_only(self) -> bool:
        return self.selection_only_check.isChecked()

    def set_selection_only(self, enabled: bool) -> None:
        self.selection_only_check.setChecked(enabled)

    def _on_selection_only_toggled(self, checked: bool) -> None:
        self.scope_combo.setEnabled(not checked)

    def focus_find(self) -> None:
        self.find_edit.setFocus()
        self.find_edit.selectAll()

    def focus_replace(self) -> None:
        self.replace_edit.setFocus()
        self.replace_edit.selectAll()

    def set_status(self, message: str) -> None:
        self.status_label.setText(message)

    def _selected_col_ids(self) -> list[str] | None:
        cid = self.scope_combo.currentData()
        return [str(cid)] if cid is not None else None

    @property
    def regex_error(self) -> str | None:
        return self._regex_error

    @property
    def regex_warning(self) -> str | None:
        return self._regex_warning

    @property
    def is_regex_valid(self) -> bool:
        return self._regex_error is None

    def _validate_regex_input(self) -> None:
        pattern = self.find_edit.text()
        if self.regex_check.isChecked() and pattern != "":
            cs = self.case_check.isChecked()
            err = CsvEngine.validate_regex_pattern(pattern, case_sensitive=cs)
            if err is not None:
                self._regex_error = err
                self._regex_warning = None
                self.find_edit.setStyleSheet("QLineEdit { border: 1.5px solid #D32F2F; }")
                self.regex_error_label.setText(err)
                self.regex_error_label.setVisible(True)
                self.regex_warning_label.setText("")
                self.regex_warning_label.setVisible(False)
                self.find_next_btn.setEnabled(False)
                self.replace_all_btn.setEnabled(False)
                return

            warn = CsvEngine.get_regex_fallback_warning(pattern, case_sensitive=cs)
            if warn is not None:
                self._regex_error = None
                self._regex_warning = warn
                self.find_edit.setStyleSheet("QLineEdit { border: 1.5px solid #F57C00; }")
                self.regex_error_label.setText("")
                self.regex_error_label.setVisible(False)
                self.regex_warning_label.setText(warn)
                self.regex_warning_label.setVisible(True)
                self.find_next_btn.setEnabled(True)
                self.replace_all_btn.setEnabled(True)
                return

        self._regex_error = None
        self._regex_warning = None
        self.find_edit.setStyleSheet("")
        self.regex_error_label.setText("")
        self.regex_error_label.setVisible(False)
        self.regex_warning_label.setText("")
        self.regex_warning_label.setVisible(False)
        self.find_next_btn.setEnabled(True)
        self.replace_all_btn.setEnabled(True)

    def _emit_find_next(self) -> None:
        query = self.find_edit.text()
        if not query:
            self.set_status(t("dialogs.find_replace.enter_query"))
            return
        if self.regex_check.isChecked():
            self._validate_regex_input()
            if self._regex_error is not None:
                self.set_status(self._regex_error)
                return
        self.find_next_requested.emit(
            query,
            self._selected_col_ids(),
            self.regex_check.isChecked(),
            self.case_check.isChecked(),
        )

    def _emit_replace_all(self) -> None:
        query = self.find_edit.text()
        if not query:
            self.set_status(t("dialogs.find_replace.enter_query"))
            return
        if self.regex_check.isChecked():
            self._validate_regex_input()
            if self._regex_error is not None:
                self.set_status(self._regex_error)
                return
        self.replace_all_requested.emit(
            query,
            self.replace_edit.text(),
            self._selected_col_ids(),
            self.regex_check.isChecked(),
            self.case_check.isChecked(),
        )
