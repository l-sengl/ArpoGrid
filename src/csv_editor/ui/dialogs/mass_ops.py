"""Compact dialogs for Phase 5 mass operations: Every N-th row, Deduplicate, and Text Transform."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine.types import ColumnRef, TextTransformMode, excel_col_name
from csv_editor.i18n import t


class DeleteEveryNthDialog(QDialog):
    """Dialog for deleting every n-th row with a live preview of affected row numbers."""

    def __init__(
        self,
        total_rows: int,
        visible_rows: int,
        has_active_filters: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._total_rows = total_rows
        self._visible_rows = visible_rows

        self.setWindowTitle(t("dialogs.mass_ops.delete_nth_title"))
        self.setMinimumWidth(400)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)

        root = QVBoxLayout(self)
        root.setSpacing(8)

        form = QFormLayout()
        self.n_spin = QSpinBox(self)
        self.n_spin.setRange(2, 1_000_000)
        self.n_spin.setValue(2)
        self.n_spin.valueChanged.connect(self._update_preview)

        self.start_row_spin = QSpinBox(self)
        self.start_row_spin.setRange(1, max(1, total_rows))
        self.start_row_spin.setValue(1)
        self.start_row_spin.valueChanged.connect(self._update_preview)

        form.addRow(t("dialogs.mass_ops.delete_nth_n"), self.n_spin)
        form.addRow(t("dialogs.mass_ops.delete_nth_start"), self.start_row_spin)
        root.addLayout(form)

        self.visible_only_check = QCheckBox(
            t("dialogs.mass_ops.delete_nth_visible_only"), self
        )
        self.visible_only_check.setChecked(has_active_filters)
        self.visible_only_check.setEnabled(has_active_filters)
        self.visible_only_check.toggled.connect(self._update_preview)
        root.addWidget(self.visible_only_check)

        self.preview_label = QLabel("", self)
        self.preview_label.setWordWrap(True)
        self.preview_label.setStyleSheet("padding: 4px 0;")
        root.addWidget(self.preview_label)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton(t("common.cancel"), self)
        cancel_btn.clicked.connect(self.reject)
        ok_btn = QPushButton(t("common.delete"), self)
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self.accept)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(ok_btn)
        root.addLayout(btn_row)

        self._update_preview()

    def _update_preview(self) -> None:
        n = self.n_spin.value()
        start_1 = self.start_row_spin.value()
        target_total = (
            self._visible_rows if self.visible_only_check.isChecked() else self._total_rows
        )
        if target_total < start_1:
            self.preview_label.setText(t("dialogs.mass_ops.delete_nth_none"))
            return
        total_affected = ((target_total - start_1) // n) + 1
        samples = [str(start_1 + i * n) for i in range(min(8, total_affected))]
        suffix = ", ..." if total_affected > 8 else ""
        self.preview_label.setText(
            t(
                "dialogs.mass_ops.delete_nth_preview",
                affected=total_affected,
                total=target_total,
                samples=", ".join(samples),
                suffix=suffix,
            )
        )

    def get_params(self) -> tuple[int, int, bool]:
        """Return `(n, zero_based_offset, on_visible_only)`."""
        return (
            self.n_spin.value(),
            self.start_row_spin.value() - 1,
            self.visible_only_check.isChecked(),
        )


def _populate_column_checklist(
    list_widget: QListWidget,
    columns: Sequence[ColumnRef],
    checked_by_default: bool = True,
) -> None:
    list_widget.clear()
    state = Qt.CheckState.Checked if checked_by_default else Qt.CheckState.Unchecked
    for idx, col in enumerate(columns):
        item = QListWidgetItem(f"{excel_col_name(idx)}: {col.name}", list_widget)
        item.setData(Qt.ItemDataRole.UserRole, col.col_id)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(state)


def _set_all_checked(list_widget: QListWidget, checked: bool) -> None:
    state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
    for i in range(list_widget.count()):
        list_widget.item(i).setCheckState(state)


def _checked_col_ids(list_widget: QListWidget) -> list[str]:
    result: list[str] = []
    for i in range(list_widget.count()):
        item = list_widget.item(i)
        if item.checkState() == Qt.CheckState.Checked:
            result.append(str(item.data(Qt.ItemDataRole.UserRole)))
    return result


class DeduplicateDialog(QDialog):
    """Dialog for selecting key columns and keep policy (`first` / `last`) to remove duplicates."""

    def __init__(
        self,
        columns: Sequence[ColumnRef],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("dialogs.mass_ops.dedup_title"))
        self.setMinimumWidth(400)
        self.setMinimumHeight(380)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)

        root = QVBoxLayout(self)
        root.setSpacing(8)

        root.addWidget(QLabel(t("dialogs.mass_ops.dedup_key_cols"), self))

        self.col_list = QListWidget(self)
        _populate_column_checklist(self.col_list, columns, checked_by_default=True)

        quick_row = QHBoxLayout()
        sel_all_btn = QPushButton(t("common.select_all"), self)
        sel_all_btn.clicked.connect(lambda: _set_all_checked(self.col_list, True))
        sel_none_btn = QPushButton(t("common.deselect_all"), self)
        sel_none_btn.clicked.connect(lambda: _set_all_checked(self.col_list, False))
        quick_row.addWidget(sel_all_btn)
        quick_row.addWidget(sel_none_btn)
        quick_row.addStretch(1)
        root.addLayout(quick_row)

        root.addWidget(self.col_list, 1)

        form = QFormLayout()
        self.keep_combo = QComboBox(self)
        self.keep_combo.addItem(t("dialogs.mass_ops.dedup_keep_first"), "first")
        self.keep_combo.addItem(t("dialogs.mass_ops.dedup_keep_last"), "last")
        form.addRow(t("dialogs.mass_ops.dedup_on_dup"), self.keep_combo)
        root.addLayout(form)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton(t("common.cancel"), self)
        cancel_btn.clicked.connect(self.reject)
        self._ok_btn = QPushButton(t("dialogs.mass_ops.dedup_ok"), self)
        self._ok_btn.setDefault(True)
        self._ok_btn.clicked.connect(self.accept)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self._ok_btn)
        root.addLayout(btn_row)

        self.col_list.itemChanged.connect(lambda _item: self._update_ok_enabled())
        self._update_ok_enabled()

    def _update_ok_enabled(self) -> None:
        self._ok_btn.setEnabled(bool(_checked_col_ids(self.col_list)))

    def accept(self) -> None:
        if not _checked_col_ids(self.col_list):
            return
        super().accept()

    def get_params(self) -> tuple[list[str], Literal["first", "last"]]:
        keep_val = str(self.keep_combo.currentData())
        keep: Literal["first", "last"] = "last" if keep_val == "last" else "first"
        return _checked_col_ids(self.col_list), keep


class TextTransformDialog(QDialog):
    """Dialog for bulk text cleanup (trim, upper, lower, title) across selected columns."""

    def __init__(
        self,
        columns: Sequence[ColumnRef],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("dialogs.mass_ops.text_transform_title"))
        self.setMinimumWidth(400)
        self.setMinimumHeight(380)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)

        root = QVBoxLayout(self)
        root.setSpacing(8)

        form = QFormLayout()
        self.mode_combo = QComboBox(self)
        self.mode_combo.addItem(t("dialogs.mass_ops.text_transform_trim"), "trim")
        self.mode_combo.addItem(t("dialogs.mass_ops.text_transform_upper"), "upper")
        self.mode_combo.addItem(t("dialogs.mass_ops.text_transform_lower"), "lower")
        self.mode_combo.addItem(t("dialogs.mass_ops.text_transform_title_case"), "title")
        form.addRow(t("dialogs.mass_ops.text_transform_action"), self.mode_combo)
        root.addLayout(form)

        root.addWidget(QLabel(t("dialogs.mass_ops.text_transform_target_cols"), self))

        self.col_list = QListWidget(self)
        _populate_column_checklist(self.col_list, columns, checked_by_default=True)

        quick_row = QHBoxLayout()
        sel_all_btn = QPushButton(t("common.select_all"), self)
        sel_all_btn.clicked.connect(lambda: _set_all_checked(self.col_list, True))
        sel_none_btn = QPushButton(t("common.deselect_all"), self)
        sel_none_btn.clicked.connect(lambda: _set_all_checked(self.col_list, False))
        quick_row.addWidget(sel_all_btn)
        quick_row.addWidget(sel_none_btn)
        quick_row.addStretch(1)
        root.addLayout(quick_row)

        root.addWidget(self.col_list, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton(t("common.cancel"), self)
        cancel_btn.clicked.connect(self.reject)
        self._ok_btn = QPushButton(t("common.apply"), self)
        self._ok_btn.setDefault(True)
        self._ok_btn.clicked.connect(self.accept)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self._ok_btn)
        root.addLayout(btn_row)

        self.col_list.itemChanged.connect(lambda _item: self._update_ok_enabled())
        self._update_ok_enabled()

    def _update_ok_enabled(self) -> None:
        self._ok_btn.setEnabled(bool(_checked_col_ids(self.col_list)))

    def accept(self) -> None:
        if not _checked_col_ids(self.col_list):
            return
        super().accept()

    def get_params(self) -> tuple[list[str], TextTransformMode]:
        mode: TextTransformMode = self.mode_combo.currentData()
        return _checked_col_ids(self.col_list), mode
