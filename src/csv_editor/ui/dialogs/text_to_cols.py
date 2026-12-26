"""Text-to-Columns assistant dialog with instant 20-row live preview."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.operations import split_cell_text
from csv_editor.engine.types import ColumnRef, excel_col_name
from csv_editor.engine.user_config import UserConfig, load_user_config
from csv_editor.i18n import t
from csv_editor.ui.dialogs._widgets import (
    get_export_quote_options,
    get_text_to_cols_delimiter_presets,
)

PREVIEW_ROW_LIMIT: int = 20


class TextToColumnsDialog(QDialog):
    """Dialog to split one column by a delimiter with a 20-row live preview table."""

    def __init__(
        self,
        engine: CsvEngine,
        columns: Sequence[ColumnRef],
        initial_col_idx: int = 0,
        parent: QWidget | None = None,
        user_config: UserConfig | None = None,
        config_path: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._columns = list(columns)
        self._user_config = (
            user_config if user_config is not None else load_user_config(config_path)
        )
        self._sample_cache: dict[str, list[str]] = {}

        self.setWindowTitle(t("dialogs.text_to_cols.title"))
        self.setMinimumWidth(620)
        self.setMinimumHeight(460)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)

        root = QVBoxLayout(self)
        root.setSpacing(8)

        form = QFormLayout()

        self.col_combo = QComboBox(self)
        for idx, col in enumerate(self._columns):
            self.col_combo.addItem(f"{excel_col_name(idx)}: {col.name}", col.col_id)
        if 0 <= initial_col_idx < len(self._columns):
            self.col_combo.setCurrentIndex(initial_col_idx)
        self.col_combo.currentIndexChanged.connect(self._refresh_preview)

        delim_row = QHBoxLayout()
        self.delim_combo = QComboBox(self)
        for label, delim in get_text_to_cols_delimiter_presets():
            self.delim_combo.addItem(label, delim)
        self.delim_combo.currentIndexChanged.connect(self._on_delim_preset_changed)

        self.custom_delim_edit = QLineEdit(self)
        self.custom_delim_edit.setPlaceholderText(t("dialogs.text_to_cols.custom_placeholder"))
        self.custom_delim_edit.setVisible(False)
        self.custom_delim_edit.textChanged.connect(self._refresh_preview)

        delim_row.addWidget(self.delim_combo, 1)
        delim_row.addWidget(self.custom_delim_edit, 1)

        self.quote_combo = QComboBox(self)
        for label, qchar in get_export_quote_options():
            self.quote_combo.addItem(label, qchar)
        none_idx = self.quote_combo.findData("")
        if none_idx >= 0:
            self.quote_combo.setCurrentIndex(none_idx)
        self.quote_combo.setToolTip(t("dialogs.text_to_cols.quote_char_tooltip"))
        self.quote_combo.currentIndexChanged.connect(self._refresh_preview)

        self.max_splits_spin = QSpinBox(self)
        self.max_splits_spin.setRange(0, 255)
        self.max_splits_spin.setValue(0)
        self.max_splits_spin.setSpecialValueText(t("dialogs.text_to_cols.max_splits_auto"))
        self.max_splits_spin.valueChanged.connect(self._refresh_preview)

        self.trim_whitespace_check = QCheckBox(t("dialogs.text_to_cols.trim_whitespace"), self)
        self.trim_whitespace_check.setChecked(self._user_config.text_to_cols_trim_whitespace)
        self.trim_whitespace_check.setToolTip(
            t("dialogs.text_to_cols.trim_whitespace_tooltip")
        )
        self.trim_whitespace_check.toggled.connect(self._refresh_preview)

        form.addRow(t("dialogs.text_to_cols.source_col"), self.col_combo)
        form.addRow(t("dialogs.text_to_cols.delimiter"), delim_row)
        form.addRow(t("dialogs.text_to_cols.quote_char"), self.quote_combo)
        form.addRow(t("dialogs.text_to_cols.max_splits"), self.max_splits_spin)
        form.addRow("", self.trim_whitespace_check)
        root.addLayout(form)

        root.addWidget(
            QLabel(t("dialogs.text_to_cols.preview_label", rows=PREVIEW_ROW_LIMIT), self)
        )

        self.preview_table = QTableWidget(self)
        self.preview_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.preview_table.verticalHeader().setDefaultSectionSize(22)
        self.preview_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive
        )
        root.addWidget(self.preview_table, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton(t("common.cancel"), self)
        cancel_btn.clicked.connect(self.reject)
        self.apply_btn = QPushButton(t("dialogs.text_to_cols.split_btn"), self)
        self.apply_btn.setDefault(True)
        self.apply_btn.clicked.connect(self.accept)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self.apply_btn)
        root.addLayout(btn_row)

        self._refresh_preview()

    def _on_delim_preset_changed(self) -> None:
        is_custom = self.delim_combo.currentData() is None
        self.custom_delim_edit.setVisible(is_custom)
        if is_custom:
            self.custom_delim_edit.setFocus()
        self._refresh_preview()

    def _current_delimiter(self) -> str:
        preset = self.delim_combo.currentData()
        if preset is not None:
            return str(preset)
        return self.custom_delim_edit.text()

    def _get_sample_values(self, col_id: str) -> list[str]:
        cached = self._sample_cache.get(col_id)
        if cached is not None:
            return cached
        page = self._engine.fetch_page(0, PREVIEW_ROW_LIMIT, col_ids=[col_id])
        raw = page.get(col_id, [])
        vals = ["" if v is None else (v if isinstance(v, str) else str(v)) for v in raw]
        self._sample_cache[col_id] = vals
        return vals

    def _refresh_preview(self) -> None:
        col_id = self.col_combo.currentData()
        delim = self._current_delimiter()
        self.apply_btn.setEnabled(bool(col_id) and bool(delim))

        if not col_id or not delim:
            self.preview_table.setRowCount(0)
            self.preview_table.setColumnCount(0)
            return

        samples = self._get_sample_values(str(col_id))
        max_splits = self.max_splits_spin.value()
        trim_ws = self.trim_whitespace_check.isChecked()
        qchar = self.quote_char()

        split_rows: list[list[str]] = []
        max_cols = 1
        for txt in samples:
            parts = split_cell_text(
                txt,
                delim,
                max_splits=max_splits,
                quote_char=qchar,
                trim_whitespace=trim_ws,
            )
            split_rows.append(parts)
            if len(parts) > max_cols:
                max_cols = len(parts)

        if max_splits > 0:
            max_cols = max_splits + 1

        src_name = next(
            (c.name for c in self._columns if c.col_id == col_id),
            t("common.column_prefix"),
        )
        headers = [f"{src_name}_{i + 1}" for i in range(max_cols)]

        self.preview_table.setRowCount(len(split_rows))
        self.preview_table.setColumnCount(max_cols)
        self.preview_table.setHorizontalHeaderLabels(headers)
        for r_idx, parts in enumerate(split_rows):
            for c_idx in range(max_cols):
                val = parts[c_idx] if c_idx < len(parts) else ""
                self.preview_table.setItem(r_idx, c_idx, QTableWidgetItem(val))

    def get_params(self) -> tuple[str, str, int]:
        """Return `(col_id, delimiter, max_splits)`."""
        return (
            str(self.col_combo.currentData()),
            self._current_delimiter(),
            self.max_splits_spin.value(),
        )

    def trim_whitespace(self) -> bool:
        """Return whether leading/trailing whitespace should be stripped from split columns."""
        return self.trim_whitespace_check.isChecked()

    def quote_char(self) -> str:
        """Return selected text qualifier (`\"`, `'`, or `\"\"` for none)."""
        data = self.quote_combo.currentData()
        return "" if data is None else str(data)
