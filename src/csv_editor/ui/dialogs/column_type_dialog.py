"""LibreOffice Calc-inspired 'Spaltentyp ändern (Text / Zahl)' dialog."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QRadioButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.numbers import (
    get_column_target_type_options,
    get_decimal_separator_options,
)
from csv_editor.engine.types import (
    ColumnRef,
    ColumnTargetType,
    ColumnTypeConversionConfig,
    DecimalSeparatorMode,
    UnparsableNumberPolicy,
    excel_col_name,
)
from csv_editor.i18n import t
from csv_editor.ui._text_safety import escape_html


def _dtype_badge(col: ColumnRef) -> str:
    dtype_s = str(col.dtype)
    if "Int" in dtype_s:
        return t("dialogs.column_type.dtype_int")
    if "Float" in dtype_s:
        return t("dialogs.column_type.dtype_float")
    if "Bool" in dtype_s:
        return t("dialogs.column_type.dtype_bool")
    return t("dialogs.column_type.dtype_string")


def _is_numeric_col(col: ColumnRef) -> bool:
    dtype_s = str(col.dtype)
    return "Int" in dtype_s or "Float" in dtype_s


def _scalar_type_label(val: object) -> str:
    if val is None:
        return t("common.empty")
    if isinstance(val, bool):
        return t("dialogs.column_type.scalar_bool")
    if isinstance(val, int):
        return t("dialogs.column_type.scalar_int")
    if isinstance(val, float):
        return t("dialogs.column_type.scalar_float")
    return t("dialogs.column_type.scalar_text")


class ColumnTypeDialog(QDialog):
    """Dialog for converting column data types between Text and Number with 20-row preview."""

    def __init__(
        self,
        engine: CsvEngine,
        columns: tuple[ColumnRef, ...],
        initial_col_ids: list[str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._columns = columns
        self._col_by_id = {c.col_id: c for c in columns}
        self._initial_col_ids = [
            cid for cid in (initial_col_ids or []) if cid in self._col_by_id
        ]
        if not self._initial_col_ids and columns:
            self._initial_col_ids = [columns[0].col_id]
        self._samples_cache: dict[str, list[object]] = {}

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(150)
        self._preview_timer.timeout.connect(self._refresh_preview)

        self.setWindowTitle(t("dialogs.column_type.title"))
        self.resize(820, 520)

        self._build_ui()
        self._sync_default_target_for_selection()
        self._update_numeric_controls_enabled()
        self._refresh_preview()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)

        # --- Left pane: Column, Target Type, Numeric Parsing & Output Options ---
        left_widget = QWidget(self)
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_layout.setSpacing(8)

        src_group = QGroupBox(t("dialogs.column_type.group_source"), left_widget)
        src_form = QFormLayout(src_group)

        self.column_combo = QComboBox(src_group)
        if len(self._initial_col_ids) > 1:
            self.column_combo.addItem(
                t("dialogs.column_type.all_selected_cols", count=len(self._initial_col_ids)),
                "__multi__",
            )
        for idx, col in enumerate(self._columns):
            self.column_combo.addItem(
                f"{excel_col_name(idx)}: {col.name} [{_dtype_badge(col)}]",
                col.col_id,
            )

        if len(self._initial_col_ids) == 1:
            found = self.column_combo.findData(self._initial_col_ids[0])
            if found >= 0:
                self.column_combo.setCurrentIndex(found)
        src_form.addRow(t("dialogs.column_type.column_label"), self.column_combo)

        self.target_type_combo = QComboBox(src_group)
        for label, t_val in get_column_target_type_options():
            self.target_type_combo.addItem(label, t_val)
        src_form.addRow(t("dialogs.column_type.new_dtype_label"), self.target_type_combo)

        hint_lbl = QLabel(
            t("dialogs.column_type.sort_hint"),
            src_group,
        )
        hint_lbl.setWordWrap(True)
        hint_lbl.setStyleSheet("font-size: 11px; color: #555;")
        src_form.addRow("", hint_lbl)
        left_layout.addWidget(src_group)

        num_group = QGroupBox(t("dialogs.column_type.group_parsing"), left_widget)
        num_form = QFormLayout(num_group)

        self.decimal_combo = QComboBox(num_group)
        for label, sep_mode in get_decimal_separator_options():
            self.decimal_combo.addItem(label, sep_mode)
        num_form.addRow(t("dialogs.column_type.decimal_sep"), self.decimal_combo)

        self.unparsable_combo = QComboBox(num_group)
        self.unparsable_combo.addItem(t("dialogs.column_type.unparsable_null"), "null")
        self.unparsable_combo.addItem(t("dialogs.column_type.unparsable_keep_text"), "keep_text")
        num_form.addRow(t("dialogs.column_type.unparsable_label"), self.unparsable_combo)
        left_layout.addWidget(num_group)

        opt_group = QGroupBox(t("dialogs.column_type.group_output"), left_widget)
        opt_layout = QVBoxLayout(opt_group)
        mode_row = QHBoxLayout()
        self.in_place_radio = QRadioButton(t("dialogs.column_type.overwrite_col"), opt_group)
        self.new_col_radio = QRadioButton(t("dialogs.column_type.new_col"), opt_group)
        self.in_place_radio.setChecked(True)
        self.new_col_name_edit = QLineEdit(opt_group)
        self.new_col_name_edit.setPlaceholderText(t("dialogs.column_type.new_col_placeholder"))
        self.new_col_name_edit.setEnabled(False)
        mode_row.addWidget(self.in_place_radio)
        mode_row.addWidget(self.new_col_radio)
        mode_row.addWidget(self.new_col_name_edit, 1)
        opt_layout.addLayout(mode_row)
        left_layout.addWidget(opt_group)
        left_layout.addStretch(1)

        splitter.addWidget(left_widget)

        # --- Right pane: Live 20-Row Preview ---
        right_widget = QWidget(self)
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(6, 0, 0, 0)

        self.preview_info_label = QLabel(
            t("dialogs.column_type.preview_initial"), right_widget
        )
        right_layout.addWidget(self.preview_info_label)

        self.preview_table = QTableWidget(right_widget)
        self.preview_table.setColumnCount(3)
        self.preview_table.setHorizontalHeaderLabels(
            [
                t("common.original"),
                t("dialogs.column_type.col_converted"),
                t("dialogs.column_type.col_target_type"),
            ]
        )
        self.preview_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.preview_table.setAlternatingRowColors(True)
        self.preview_table.setWordWrap(False)
        vh = self.preview_table.verticalHeader()
        vh.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        vh.setDefaultSectionSize(22)
        hh = self.preview_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        right_layout.addWidget(self.preview_table, 1)

        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 3)
        root.addWidget(splitter, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setText(t("common.apply"))
        cancel_btn = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel_btn is not None:
            cancel_btn.setText(t("common.cancel"))
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.column_combo.currentIndexChanged.connect(self._on_column_changed)
        self.target_type_combo.currentIndexChanged.connect(self._on_target_type_changed)
        self.decimal_combo.currentIndexChanged.connect(self._schedule_preview)
        self.unparsable_combo.currentIndexChanged.connect(self._schedule_preview)
        self.new_col_radio.toggled.connect(self.new_col_name_edit.setEnabled)

    def _schedule_preview(self, *_args: object) -> None:
        if self.isVisible():
            self._preview_timer.start()
        else:
            self._refresh_preview()

    def _sync_default_target_for_selection(self) -> None:
        cids = self._selected_col_ids()
        if not cids:
            return
        first_col = self._col_by_id.get(cids[0])
        if first_col is None:
            return
        preferred: ColumnTargetType = "text" if _is_numeric_col(first_col) else "number"
        idx = self.target_type_combo.findData(preferred)
        if idx >= 0:
            self.target_type_combo.blockSignals(True)
            try:
                self.target_type_combo.setCurrentIndex(idx)
            finally:
                self.target_type_combo.blockSignals(False)

    def _on_column_changed(self) -> None:
        self._sync_default_target_for_selection()
        self._update_numeric_controls_enabled()
        self._schedule_preview()

    def _on_target_type_changed(self) -> None:
        self._update_numeric_controls_enabled()
        self._schedule_preview()

    def _update_numeric_controls_enabled(self) -> None:
        is_num = self.target_type_combo.currentData() != "text"
        self.decimal_combo.setEnabled(is_num)
        self.unparsable_combo.setEnabled(is_num)

    def _selected_col_ids(self) -> list[str]:
        data = self.column_combo.currentData()
        if data == "__multi__":
            return list(self._initial_col_ids)
        if data:
            return [str(data)]
        return []

    def get_config(self) -> ColumnTypeConversionConfig:
        """Build a `ColumnTypeConversionConfig` from the current dialog controls."""
        target_type: ColumnTargetType = self.target_type_combo.currentData() or "number"
        decimal_sep: DecimalSeparatorMode = self.decimal_combo.currentData() or "auto"
        on_unparsable: UnparsableNumberPolicy = self.unparsable_combo.currentData() or "null"
        in_place = self.in_place_radio.isChecked()
        new_name = self.new_col_name_edit.text().strip() or None
        return ColumnTypeConversionConfig(
            col_ids=self._selected_col_ids(),
            target_type=target_type,
            decimal_separator=decimal_sep,
            on_unparsable=on_unparsable,
            in_place=in_place,
            new_col_name=None if in_place else new_name,
        )

    def _refresh_preview(self) -> None:
        self._preview_timer.stop()
        cfg = self.get_config()
        if not cfg.col_ids:
            self.preview_table.setRowCount(0)
            return

        try:
            pairs = self._engine.preview_column_type_conversion(
                cfg, max_samples=20, samples_cache=self._samples_cache
            )
        except Exception as exc:  # noqa: BLE001
            self.preview_info_label.setTextFormat(Qt.TextFormat.RichText)
            self.preview_info_label.setText(
                t("dialogs.column_type.preview_error", error=escape_html(exc))
            )
            self.preview_table.setRowCount(0)
            return

        self.preview_info_label.setTextFormat(Qt.TextFormat.PlainText)
        self.preview_info_label.setText(
            t("dialogs.column_type.preview_count", count=len(pairs))
        )
        self.preview_table.setRowCount(len(pairs))
        bold_font = QFont(self.preview_table.font())
        bold_font.setBold(True)

        for row_idx, (orig, conv) in enumerate(pairs):
            orig_str = "" if orig is None else str(orig)
            conv_str = "" if conv is None else str(conv)
            orig_item = QTableWidgetItem(orig_str)
            conv_item = QTableWidgetItem(conv_str)
            type_item = QTableWidgetItem(_scalar_type_label(conv))
            if type(orig) is not type(conv) or conv_str != orig_str:
                conv_item.setFont(bold_font)
            self.preview_table.setItem(row_idx, 0, orig_item)
            self.preview_table.setItem(row_idx, 1, conv_item)
            self.preview_table.setItem(row_idx, 2, type_item)

    def _validate_and_accept(self) -> None:
        cfg = self.get_config()
        if not cfg.col_ids:
            QMessageBox.warning(
                self,
                t("dialogs.column_type.no_col_title"),
                t("dialogs.column_type.no_col_msg"),
            )
            return
        self.accept()

    def done(self, result: int) -> None:
        self._preview_timer.stop()
        super().done(result)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._preview_timer.stop()
        super().closeEvent(event)
