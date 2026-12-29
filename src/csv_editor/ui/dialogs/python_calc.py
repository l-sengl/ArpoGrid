"""Calculated Column & Python/Polars Transformation dialog (Ctrl+E) with 20-row live preview."""

from __future__ import annotations

from collections.abc import Sequence

import shiboken6
from PySide6.QtCore import Qt, QThreadPool, QTimer
from PySide6.QtGui import QCloseEvent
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
    QRadioButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import CancelToken, ColumnRef, ExpressionMode, excel_col_name
from csv_editor.i18n import t
from csv_editor.ui.workers import TaskWorker

PREVIEW_ROWS: int = 20
_SHARED_CALC_PREVIEW_POOL: QThreadPool | None = None
_ACTIVE_CALC_PREVIEW_TOKENS: dict[int, CancelToken] = {}


def _get_calc_preview_pool() -> QThreadPool:
    """Return a shared 1-thread pool whose lifetime outlives transient dialog instances."""
    global _SHARED_CALC_PREVIEW_POOL
    if _SHARED_CALC_PREVIEW_POOL is None or not shiboken6.isValid(_SHARED_CALC_PREVIEW_POOL):
        pool = QThreadPool()
        pool.setMaxThreadCount(1)
        _SHARED_CALC_PREVIEW_POOL = pool
    return _SHARED_CALC_PREVIEW_POOL


def wait_for_calc_preview_pool(timeout_ms: int = 2000) -> None:
    """Cancel and drain queued/running Calc preview tasks before closing the engine."""
    for tok in list(_ACTIVE_CALC_PREVIEW_TOKENS.values()):
        tok.cancel()
    if _SHARED_CALC_PREVIEW_POOL is not None and shiboken6.isValid(_SHARED_CALC_PREVIEW_POOL):
        _SHARED_CALC_PREVIEW_POOL.clear()
        _SHARED_CALC_PREVIEW_POOL.waitForDone(timeout_ms)


class PythonCalcDialog(QDialog):
    """Dialog for Calc / Polars / Python column expressions with live 20-row Before -> After."""

    def __init__(
        self,
        engine: CsvEngine,
        columns: Sequence[ColumnRef],
        has_active_filters: bool = False,
        initial_mode: ExpressionMode = "polars",
        initial_expr: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._columns = list(columns)
        self._preview_valid = False

        self.setWindowTitle(t("dialogs.python_calc.title"))
        self.setMinimumWidth(680)
        self.setMinimumHeight(520)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)

        root = QVBoxLayout(self)
        root.setSpacing(8)

        # --- Mode & Expression ---
        form = QFormLayout()
        self.mode_combo = QComboBox(self)
        self.mode_combo.addItem(t("dialogs.python_calc.mode_polars"), "polars")
        self.mode_combo.addItem(t("dialogs.python_calc.mode_calc"), "calc")
        self.mode_combo.addItem(t("dialogs.python_calc.mode_python"), "python")
        for idx in range(self.mode_combo.count()):
            if self.mode_combo.itemData(idx) == initial_mode:
                self.mode_combo.setCurrentIndex(idx)
                break
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)

        self.expr_edit = QLineEdit(self)
        self.expr_edit.setText(initial_expr)
        self.expr_edit.setPlaceholderText(t("dialogs.python_calc.expr_placeholder"))
        self.expr_edit.textChanged.connect(self._schedule_preview)

        form.addRow(t("dialogs.python_calc.mode_label"), self.mode_combo)
        form.addRow(t("dialogs.python_calc.expr_label"), self.expr_edit)
        root.addLayout(form)

        # Compact Calc function quick-reference (visible when Calc mode is active)
        self.calc_help_label = QLabel(t("dialogs.python_calc.calc_help_label"), self)
        self.calc_help_label.setWordWrap(True)
        self.calc_help_label.setTextFormat(Qt.TextFormat.RichText)
        self.calc_help_label.setStyleSheet(
            "QLabel { font-size: 11px; color: palette(window-text); "
            "background-color: palette(alternate-base); border: 1px solid palette(mid); "
            "border-radius: 3px; padding: 5px 7px; }"
        )
        self.calc_help_label.setVisible(self.mode_combo.currentData() == "calc")
        root.addWidget(self.calc_help_label)

        # --- Target column choice ---
        target_row = QHBoxLayout()
        self.new_col_radio = QRadioButton(t("dialogs.python_calc.new_col"), self)
        self.new_col_radio.setChecked(True)
        self.new_col_name_edit = QLineEdit(self)
        self.new_col_name_edit.setText(
            f"{t('common.calculated_prefix')}_{len(self._columns) + 1}"
        )

        self.overwrite_radio = QRadioButton(t("dialogs.python_calc.overwrite_col"), self)
        self.overwrite_combo = QComboBox(self)
        for idx, col in enumerate(self._columns):
            self.overwrite_combo.addItem(f"{excel_col_name(idx)}: {col.name}", col.col_id)
        self.overwrite_combo.setEnabled(False)
        self.overwrite_combo.currentIndexChanged.connect(self._schedule_preview)

        self.new_col_radio.toggled.connect(self._on_target_toggled)
        target_row.addWidget(self.new_col_radio)
        target_row.addWidget(self.new_col_name_edit, 1)
        target_row.addWidget(self.overwrite_radio)
        target_row.addWidget(self.overwrite_combo, 1)
        root.addLayout(target_row)

        self.only_visible_check = QCheckBox(
            t("dialogs.python_calc.only_visible"), self
        )
        self.only_visible_check.setEnabled(has_active_filters)
        self.only_visible_check.setChecked(False)
        root.addWidget(self.only_visible_check)

        # --- Status / Error feedback ---
        self.error_label = QLabel("", self)
        self.error_label.setTextFormat(Qt.TextFormat.PlainText)
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(
            "color: #FFFFFF; background-color: #B71C1C; padding: 4px 6px; "
            "border-radius: 3px; font-weight: bold;"
        )
        root.addWidget(self.error_label)

        # --- 20-row live preview table ---
        root.addWidget(
            QLabel(t("dialogs.python_calc.preview_label", rows=PREVIEW_ROWS), self)
        )
        self.preview_table = QTableWidget(self)
        self.preview_table.setColumnCount(2)
        self.preview_table.setHorizontalHeaderLabels(
            [t("dialogs.python_calc.col_before"), t("dialogs.python_calc.col_after")]
        )
        self.preview_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.preview_table.verticalHeader().setDefaultSectionSize(22)
        self.preview_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        root.addWidget(self.preview_table, 1)

        # --- Buttons ---
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton(t("common.cancel"), self)
        cancel_btn.clicked.connect(self.reject)
        self.apply_btn = QPushButton(t("dialogs.python_calc.apply_btn"), self)
        self.apply_btn.setDefault(True)
        self.apply_btn.setEnabled(False)
        self.apply_btn.clicked.connect(self.accept)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self.apply_btn)
        root.addLayout(btn_row)

        self._preview_pool = _get_calc_preview_pool()
        self._preview_generation: int = 0
        self._preview_workers: set[TaskWorker] = set()
        self._active_cancel_tokens: list[CancelToken] = []
        self._closed: bool = False

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(120)
        self._preview_timer.timeout.connect(self.start_async_preview)

        if initial_expr:
            self.start_async_preview()

    def _cancel_active_previews(self) -> None:
        self._preview_timer.stop()
        self._preview_generation += 1
        for tok in list(self._active_cancel_tokens):
            tok.cancel()

    def _on_target_toggled(self, new_checked: bool) -> None:
        self.new_col_name_edit.setEnabled(new_checked)
        self.overwrite_combo.setEnabled(not new_checked)
        self._schedule_preview()

    def _on_mode_changed(self, *_args: object) -> None:
        self.calc_help_label.setVisible(self.mode_combo.currentData() == "calc")
        self._schedule_preview()

    def _schedule_preview(self, *_args: object) -> None:
        self._preview_valid = False
        self.apply_btn.setEnabled(False)
        for tok in list(self._active_cancel_tokens):
            tok.cancel()
        self._preview_timer.start()

    def _apply_preview_pairs(self, pairs: list[tuple[object, object]]) -> None:
        self.error_label.setText("")
        self.preview_table.setUpdatesEnabled(False)
        try:
            self.preview_table.setRowCount(len(pairs))
            for r_idx, (before, after) in enumerate(pairs):
                b_str = "" if before is None else str(before)
                a_str = "" if after is None else str(after)
                self.preview_table.setItem(r_idx, 0, QTableWidgetItem(b_str))
                self.preview_table.setItem(r_idx, 1, QTableWidgetItem(a_str))
        finally:
            self.preview_table.setUpdatesEnabled(True)
        self._preview_valid = True
        self.apply_btn.setEnabled(True)

    def _apply_preview_error(self, error_msg: str) -> None:
        self.error_label.setText(t("dialogs.python_calc.expr_error", error=error_msg))
        self.preview_table.setRowCount(0)
        self._preview_valid = False
        self.apply_btn.setEnabled(False)

    def start_async_preview(self) -> None:
        """Evaluate the current expression off the main thread in a dedicated 1-thread pool."""
        self._preview_generation += 1
        gen = self._preview_generation
        for tok in list(self._active_cancel_tokens):
            tok.cancel()

        expr = self.expr_edit.text().strip()
        if not expr:
            self.error_label.setText("")
            self.preview_table.setRowCount(0)
            self._preview_valid = False
            self.apply_btn.setEnabled(False)
            return

        mode: ExpressionMode = self.mode_combo.currentData()
        src_col_id = (
            str(self.overwrite_combo.currentData())
            if self.overwrite_radio.isChecked() and self.overwrite_combo.count() > 0
            else None
        )

        tok = CancelToken()
        self._active_cancel_tokens.append(tok)
        _ACTIVE_CALC_PREVIEW_TOKENS[id(tok)] = tok

        def _eval_preview(cancel: CancelToken, _prog: object) -> list[tuple[object, object]]:
            cancel.raise_if_cancelled()
            return self._engine.preview_expression(
                expr_text=expr,
                mode=mode,
                source_col_id=src_col_id,
                sample_rows=PREVIEW_ROWS,
                cancel=cancel,
            )

        worker = TaskWorker(_eval_preview, cancel_token=tok)
        self._preview_workers.add(worker)

        def _cleanup_worker() -> None:
            self._preview_workers.discard(worker)
            _ACTIVE_CALC_PREVIEW_TOKENS.pop(id(tok), None)
            if tok in self._active_cancel_tokens:
                self._active_cancel_tokens.remove(tok)

        def _on_ok(pairs: object) -> None:
            _cleanup_worker()
            if not shiboken6.isValid(self) or self._closed or gen != self._preview_generation:
                return
            if isinstance(pairs, list):
                self._apply_preview_pairs(pairs)

        def _on_fail(err: str) -> None:
            _cleanup_worker()
            if not shiboken6.isValid(self) or self._closed or gen != self._preview_generation:
                return
            self._apply_preview_error(err)

        def _on_cancel() -> None:
            _cleanup_worker()

        worker.signals.finished.connect(_on_ok, Qt.ConnectionType.QueuedConnection)
        worker.signals.failed.connect(_on_fail, Qt.ConnectionType.QueuedConnection)
        worker.signals.cancelled.connect(_on_cancel, Qt.ConnectionType.QueuedConnection)
        self._preview_pool.start(worker)

    def refresh_preview(self) -> None:
        """Synchronously evaluate the current expression on the first 20 rows (for direct calls)."""
        self._preview_timer.stop()
        self._preview_generation += 1
        expr = self.expr_edit.text().strip()
        if not expr:
            self.error_label.setText("")
            self.preview_table.setRowCount(0)
            self._preview_valid = False
            self.apply_btn.setEnabled(False)
            return

        mode: ExpressionMode = self.mode_combo.currentData()
        src_col_id = (
            str(self.overwrite_combo.currentData())
            if self.overwrite_radio.isChecked() and self.overwrite_combo.count() > 0
            else None
        )

        try:
            pairs = self._engine.preview_expression(
                expr_text=expr,
                mode=mode,
                source_col_id=src_col_id,
                sample_rows=PREVIEW_ROWS,
            )
        except Exception as exc:  # noqa: BLE001
            self._apply_preview_error(str(exc))
            return

        self._apply_preview_pairs(pairs)

    def accept(self) -> None:
        if not self._preview_valid:
            return
        super().accept()

    def done(self, result: int) -> None:
        self._closed = True
        self._cancel_active_previews()
        super().done(result)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._closed = True
        self._cancel_active_previews()
        super().closeEvent(event)

    def get_params(self) -> tuple[str, str | None, str, ExpressionMode, bool]:
        """Return `(target_col_name, overwrite_col_id, expr_text, mode, only_visible)`."""
        mode: ExpressionMode = self.mode_combo.currentData()
        expr = self.expr_edit.text().strip()
        only_vis = self.only_visible_check.isChecked()
        if self.overwrite_radio.isChecked() and self.overwrite_combo.count() > 0:
            ov_id = str(self.overwrite_combo.currentData())
            ov_name = next((c.name for c in self._columns if c.col_id == ov_id), "")
            return ov_name, ov_id, expr, mode, only_vis
        name = (
            self.new_col_name_edit.text().strip()
            or f"{t('common.calculated_prefix')}_{len(self._columns) + 1}"
        )
        return name, None, expr, mode, only_vis
