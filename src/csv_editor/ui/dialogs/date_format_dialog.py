"""LibreOffice Calc-inspired 'Datumsformat umstellen' dialog (Shortcut: Ctrl+1)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QFont, QMouseEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QRadioButton,
    QScrollBar,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.dates import get_date_format_presets, get_source_mode_options
from csv_editor.engine.types import (
    ColumnRef,
    DateConversionConfig,
    DateOrderMode,
    excel_col_name,
)
from csv_editor.engine.user_config import UserConfig, load_user_config
from csv_editor.i18n import t
from csv_editor.ui._text_safety import escape_html


class _NoSnapBackScrollBar(QScrollBar):
    """QScrollBar that clamps drag coordinates inside its bounds to prevent Windows snap-back."""

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self.isSliderDown():
            pos = event.position()
            max_x = float(max(0, self.width() - 1))
            max_y = float(max(0, self.height() - 1))
            cx = max(0.0, min(max_x, pos.x()))
            cy = max(0.0, min(max_y, pos.y()))
            if cx != pos.x() or cy != pos.y():
                clamped = QPointF(cx, cy)
                clamped_event = QMouseEvent(
                    event.type(),
                    clamped,
                    self.mapToGlobal(clamped),
                    event.button(),
                    event.buttons(),
                    event.modifiers(),
                )
                super().mouseMoveEvent(clamped_event)
                return
        super().mouseMoveEvent(event)


class DateFormatDialog(QDialog):
    """Dialog for converting column date/datetime formats with live 20-row preview."""

    def __init__(
        self,
        engine: CsvEngine,
        columns: tuple[ColumnRef, ...],
        initial_col_ids: list[str] | None = None,
        parent: QWidget | None = None,
        user_config: UserConfig | None = None,
        config_path: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._columns = columns
        self._user_config = (
            user_config if user_config is not None else load_user_config(config_path)
        )
        self._initial_col_ids = [
            cid for cid in (initial_col_ids or []) if any(c.col_id == cid for c in columns)
        ]
        if not self._initial_col_ids and columns:
            self._initial_col_ids = [columns[0].col_id]
        self._syncing_preset = False
        self._samples_cache: dict[str, list[object]] = {}

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(150)
        self._preview_timer.timeout.connect(self._refresh_preview)

        self.setWindowTitle(t("dialogs.date_format.title"))
        self.resize(820, 560)

        self._build_ui()
        self._refresh_preview()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)

        # --- Left pane: Source & Target Format Controls ---
        left_widget = QWidget(self)
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_layout.setSpacing(8)

        # Column & Source Interpretation
        src_group = QGroupBox(t("dialogs.date_format.group_source"), left_widget)
        src_form = QFormLayout(src_group)

        self.column_combo = QComboBox(src_group)
        if len(self._initial_col_ids) > 1:
            self.column_combo.addItem(
                t("dialogs.date_format.all_selected_cols", count=len(self._initial_col_ids)),
                "__multi__",
            )
        for idx, col in enumerate(self._columns):
            self.column_combo.addItem(f"{excel_col_name(idx)}: {col.name}", col.col_id)

        if len(self._initial_col_ids) == 1:
            found = self.column_combo.findData(self._initial_col_ids[0])
            if found >= 0:
                self.column_combo.setCurrentIndex(found)
        src_form.addRow(t("dialogs.date_format.column_label"), self.column_combo)

        self.source_mode_combo = QComboBox(src_group)
        for label, mode in get_source_mode_options():
            self.source_mode_combo.addItem(label, mode)
        src_form.addRow(t("dialogs.date_format.source_format"), self.source_mode_combo)

        self.custom_source_edit = QLineEdit(src_group)
        self.custom_source_edit.setPlaceholderText(
            t("dialogs.date_format.custom_source_placeholder")
        )
        self.custom_source_edit.setEnabled(False)
        src_form.addRow(t("dialogs.date_format.custom_source"), self.custom_source_edit)

        left_layout.addWidget(src_group)

        # Target Format Presets + Code
        tgt_group = QGroupBox(t("dialogs.date_format.group_target"), left_widget)
        tgt_layout = QVBoxLayout(tgt_group)

        self.preset_list = QListWidget(tgt_group)
        self.preset_list.setMinimumHeight(140)
        self.preset_list.setVerticalScrollBar(
            _NoSnapBackScrollBar(Qt.Orientation.Vertical, self.preset_list)
        )
        self.preset_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.preset_list.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.preset_list.setUniformItemSizes(True)
        self.preset_list.setWrapping(False)
        presets = get_date_format_presets()
        for label, pattern in presets:
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, pattern)
            self.preset_list.addItem(item)
        self.preset_list.verticalScrollBar().setSingleStep(24)
        matched_preset_row = next(
            (
                idx
                for idx, (_lbl, pat) in enumerate(presets)
                if pat == self._user_config.date_dialog_target_format
            ),
            -1,
        )
        if matched_preset_row >= 0:
            self.preset_list.setCurrentRow(matched_preset_row)
        tgt_layout.addWidget(self.preset_list, 1)

        code_form = QFormLayout()
        self.target_format_edit = QLineEdit(tgt_group)
        self.target_format_edit.setText(self._user_config.date_dialog_target_format)
        self.target_format_edit.setPlaceholderText(
            t("dialogs.date_format.format_code_placeholder")
        )
        code_form.addRow(t("dialogs.date_format.format_code"), self.target_format_edit)

        self.locale_combo = QComboBox(tgt_group)
        self.locale_combo.addItem(t("common.date_locales.de"), "de")
        self.locale_combo.addItem(t("common.date_locales.en"), "en")
        loc_idx = self.locale_combo.findData(self._user_config.date_dialog_locale)
        if loc_idx >= 0:
            self.locale_combo.setCurrentIndex(loc_idx)
        code_form.addRow(t("dialogs.date_format.month_names"), self.locale_combo)
        tgt_layout.addLayout(code_form)

        left_layout.addWidget(tgt_group, 1)

        # Options: keep unparsed & overwrite vs new column
        opt_group = QGroupBox(t("dialogs.date_format.group_options"), left_widget)
        opt_layout = QVBoxLayout(opt_group)

        self.keep_unparsed_check = QCheckBox(
            t("dialogs.date_format.keep_unparsed"), opt_group
        )
        self.keep_unparsed_check.setChecked(True)
        opt_layout.addWidget(self.keep_unparsed_check)

        mode_row = QHBoxLayout()
        self.in_place_radio = QRadioButton(t("dialogs.date_format.overwrite_col"), opt_group)
        self.new_col_radio = QRadioButton(t("dialogs.date_format.new_col"), opt_group)
        self.in_place_radio.setChecked(True)
        self.new_col_name_edit = QLineEdit(opt_group)
        self.new_col_name_edit.setPlaceholderText(t("dialogs.date_format.new_col_placeholder"))
        self.new_col_name_edit.setEnabled(False)
        mode_row.addWidget(self.in_place_radio)
        mode_row.addWidget(self.new_col_radio)
        mode_row.addWidget(self.new_col_name_edit, 1)
        opt_layout.addLayout(mode_row)

        left_layout.addWidget(opt_group)
        splitter.addWidget(left_widget)

        # --- Right pane: Live 20-Row Preview ---
        right_widget = QWidget(self)
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(6, 0, 0, 0)

        self.preview_info_label = QLabel(
            t("dialogs.date_format.preview_initial"), right_widget
        )
        right_layout.addWidget(self.preview_info_label)

        self.preview_table = QTableWidget(right_widget)
        self.preview_table.setColumnCount(2)
        self.preview_table.setHorizontalHeaderLabels(
            [t("common.original"), t("dialogs.date_format.col_formatted")]
        )
        self.preview_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.preview_table.setAlternatingRowColors(True)
        self.preview_table.setWordWrap(False)
        self.preview_table.setVerticalScrollBar(
            _NoSnapBackScrollBar(Qt.Orientation.Vertical, self.preview_table)
        )
        self.preview_table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.preview_table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.preview_table.verticalScrollBar().setSingleStep(22)
        vh = self.preview_table.verticalHeader()
        vh.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        vh.setDefaultSectionSize(22)
        hh = self.preview_table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        right_layout.addWidget(self.preview_table, 1)

        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        root.addWidget(splitter, 1)

        # Dialog buttons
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

        # Signals
        self.column_combo.currentIndexChanged.connect(self._refresh_preview)
        self.source_mode_combo.currentIndexChanged.connect(self._on_source_mode_changed)
        self.custom_source_edit.textChanged.connect(self._schedule_preview)
        self.preset_list.currentItemChanged.connect(self._on_preset_selected)
        self.target_format_edit.textChanged.connect(self._on_target_format_changed)
        self.locale_combo.currentIndexChanged.connect(self._refresh_preview)
        self.keep_unparsed_check.toggled.connect(self._refresh_preview)
        self.new_col_radio.toggled.connect(self.new_col_name_edit.setEnabled)

    def _schedule_preview(self, *_args: object) -> None:
        if self.isVisible():
            self._preview_timer.start()
        else:
            self._refresh_preview()

    def _on_source_mode_changed(self) -> None:
        is_custom = self.source_mode_combo.currentData() == "custom"
        self.custom_source_edit.setEnabled(is_custom)
        if is_custom:
            self.custom_source_edit.setFocus()
        self._refresh_preview()

    def _on_target_format_changed(self) -> None:
        if self._syncing_preset:
            return
        self._schedule_preview()

    def _on_preset_selected(
        self, current: QListWidgetItem | None, _previous: QListWidgetItem | None
    ) -> None:
        if current is None:
            return
        pattern = str(current.data(Qt.ItemDataRole.UserRole) or "")
        if not pattern:
            return
        self._syncing_preset = True
        try:
            self.target_format_edit.setText(pattern)
        finally:
            self._syncing_preset = False
        self._refresh_preview()

    def _selected_col_ids(self) -> list[str]:
        data = self.column_combo.currentData()
        if data == "__multi__":
            return list(self._initial_col_ids)
        if data:
            return [str(data)]
        return []

    def get_config(self) -> DateConversionConfig:
        """Build a `DateConversionConfig` from the current dialog controls."""
        source_mode: DateOrderMode = self.source_mode_combo.currentData() or "auto_dmy"
        locale: Literal["de", "en"] = self.locale_combo.currentData() or "de"
        in_place = self.in_place_radio.isChecked()
        new_name = self.new_col_name_edit.text().strip() or None
        return DateConversionConfig(
            col_ids=self._selected_col_ids(),
            source_mode=source_mode,
            custom_source_format=self.custom_source_edit.text().strip(),
            target_format=self.target_format_edit.text().strip() or "TT.MM.JJJJ",
            locale=locale,
            keep_unparsed=self.keep_unparsed_check.isChecked(),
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
            pairs = self._engine.preview_date_conversion(
                cfg, max_samples=20, samples_cache=self._samples_cache
            )
        except Exception as exc:  # noqa: BLE001
            self.preview_info_label.setTextFormat(Qt.TextFormat.RichText)
            self.preview_info_label.setText(
                t("dialogs.date_format.preview_error", error=escape_html(exc))
            )
            self.preview_table.setRowCount(0)
            return

        changed = sum(
            1
            for orig, conv in pairs
            if ("" if orig is None else str(orig)) != ("" if conv is None else str(conv))
        )
        self.preview_info_label.setTextFormat(Qt.TextFormat.PlainText)
        self.preview_info_label.setText(
            t("dialogs.date_format.preview_changed", changed=changed, total=len(pairs))
        )
        self.preview_table.setRowCount(len(pairs))
        bold_font = QFont(self.preview_table.font())
        bold_font.setBold(True)

        for row_idx, (orig, conv) in enumerate(pairs):
            orig_str = "" if orig is None else str(orig)
            conv_str = "" if conv is None else str(conv)
            orig_item = QTableWidgetItem(orig_str)
            conv_item = QTableWidgetItem(conv_str)
            if conv_str != orig_str:
                conv_item.setFont(bold_font)
            self.preview_table.setItem(row_idx, 0, orig_item)
            self.preview_table.setItem(row_idx, 1, conv_item)

    def _validate_and_accept(self) -> None:
        cfg = self.get_config()
        if not cfg.col_ids:
            QMessageBox.warning(
                self,
                t("dialogs.date_format.no_col_title"),
                t("dialogs.date_format.no_col_msg"),
            )
            return
        if cfg.source_mode == "custom" and not cfg.custom_source_format:
            QMessageBox.warning(
                self,
                t("dialogs.date_format.missing_pattern_title"),
                t("dialogs.date_format.missing_pattern_msg"),
            )
            return
        if not self.target_format_edit.text().strip():
            QMessageBox.warning(
                self,
                t("dialogs.date_format.missing_target_title"),
                t("dialogs.date_format.missing_target_msg"),
            )
            return
        self.accept()

    def done(self, result: int) -> None:
        self._preview_timer.stop()
        super().done(result)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._preview_timer.stop()
        super().closeEvent(event)
