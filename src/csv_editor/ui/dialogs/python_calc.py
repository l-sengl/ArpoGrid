"""Formula Assistant & Calculated Column dialog (Ctrl+E) with hybrid 20-row live preview."""

from __future__ import annotations

from collections.abc import Sequence

import shiboken6
from PySide6.QtCore import Qt, QThreadPool, QTimer
from PySide6.QtGui import QCloseEvent, QColor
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
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine._formula_wizard_helpers import (
    LARGE_TABLE_PREVIEW_THRESHOLD,
    ExpressionPreviewResult,
    FormulaInspection,
    build_localized_formula_templates,
    inspect_expression_live,
)
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import (
    CancelToken,
    ColumnRef,
    ExpressionErrorPolicy,
    ExpressionMode,
    excel_col_name,
)
from csv_editor.i18n import get_language, t
from csv_editor.ui.workers import TaskWorker

PREVIEW_ROWS: int = 20
_AUTO_PREVIEW_DEBOUNCE_MS: int = 250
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
    """Formula Assistant (Calc default; optional Polars/Python when enabled) with hybrid preview."""

    def __init__(
        self,
        engine: CsvEngine,
        columns: Sequence[ColumnRef],
        has_active_filters: bool = False,
        initial_mode: ExpressionMode = "calc",
        initial_expr: str = "",
        parent: QWidget | None = None,
        *,
        allow_code_modes: bool = True,
        selected_col_idx: int = 0,
        initial_preset: str | None = None,
        initial_error_policy: ExpressionErrorPolicy = "null",
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._columns = list(columns)
        self._col_id_to_idx: dict[str, int] = {
            c.col_id: i for i, c in enumerate(self._columns)
        }
        self._has_active_filters = bool(has_active_filters)
        self._allow_code_modes = bool(allow_code_modes)
        self._selected_col_idx = (
            max(0, min(int(selected_col_idx), len(self._columns) - 1))
            if self._columns
            else 0
        )
        snap = self._engine.current_snapshot
        self._total_rows: int = snap.total_rows if snap is not None else 0
        self._expr_valid: bool = False
        self._last_inspection: FormulaInspection = FormulaInspection(valid=False)

        eff_initial_mode: ExpressionMode = (
            initial_mode if self._allow_code_modes else "calc"
        )

        self.setWindowTitle(
            t("dialogs.formula_wizard.title_with_code")
            if self._allow_code_modes
            else t("dialogs.formula_wizard.title")
        )
        self.setMinimumWidth(740)
        self.setMinimumHeight(600)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)

        root = QVBoxLayout(self)
        root.setSpacing(8)

        # --- Mode & Expression ---
        form = QFormLayout()
        self.mode_label = QLabel(t("dialogs.python_calc.mode_label"), self)
        self.mode_combo = QComboBox(self)
        if self._allow_code_modes:
            self.mode_combo.addItem(t("dialogs.python_calc.mode_polars"), "polars")
            self.mode_combo.addItem(t("dialogs.python_calc.mode_calc"), "calc")
            self.mode_combo.addItem(t("dialogs.python_calc.mode_python"), "python")
        else:
            self.mode_combo.addItem(t("dialogs.python_calc.mode_calc"), "calc")
        for idx in range(self.mode_combo.count()):
            if self.mode_combo.itemData(idx) == eff_initial_mode:
                self.mode_combo.setCurrentIndex(idx)
                break
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)

        self.expr_edit = QLineEdit(self)
        self.expr_edit.setPlaceholderText(t("dialogs.python_calc.expr_placeholder"))
        self.expr_edit.returnPressed.connect(self._on_expr_return_pressed)

        if self._allow_code_modes:
            form.addRow(self.mode_label, self.mode_combo)
        else:
            self.mode_label.setVisible(False)
            self.mode_combo.setVisible(False)
        form.addRow(t("dialogs.python_calc.expr_label"), self.expr_edit)
        root.addLayout(form)

        # --- Clickable column reference bar (NoFocus so typing stays uninterrupted) ---
        cols_box = QVBoxLayout()
        cols_box.setSpacing(3)
        self.columns_label = QLabel(t("dialogs.formula_wizard.columns_label"), self)
        cols_box.addWidget(self.columns_label)

        col_scroll = QScrollArea(self)
        col_scroll.setWidgetResizable(True)
        col_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        col_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        col_scroll.setFixedHeight(36)
        col_scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        col_container = QWidget(col_scroll)
        col_row = QHBoxLayout(col_container)
        col_row.setContentsMargins(0, 0, 0, 0)
        col_row.setSpacing(4)
        self.column_buttons: list[QPushButton] = []
        for idx, col in enumerate(self._columns):
            letter = excel_col_name(idx)
            short_name = col.name if len(col.name) <= 18 else f"{col.name[:17]}…"
            btn = QPushButton(f"{letter}1: {short_name}", col_container)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setToolTip(f"{letter}1: {col.name}")
            btn.clicked.connect(
                lambda _checked=False, c_idx=idx: self._insert_column_ref(c_idx)
            )
            col_row.addWidget(btn)
            self.column_buttons.append(btn)
        col_row.addStretch(1)
        col_scroll.setWidget(col_container)
        cols_box.addWidget(col_scroll)
        root.addLayout(cols_box)

        # --- Localized 1-click formula templates (Calc mode) ---
        self.templates_widget = QWidget(self)
        tpl_outer = QVBoxLayout(self.templates_widget)
        tpl_outer.setContentsMargins(0, 0, 0, 0)
        tpl_outer.setSpacing(4)

        tpl_header_row = QHBoxLayout()
        tpl_header_row.setContentsMargins(0, 0, 0, 0)
        tpl_header_row.setSpacing(6)
        tpl_header_row.addWidget(QLabel(t("dialogs.formula_wizard.templates_label"), self))

        self.template_buttons: dict[str, QPushButton] = {}
        self._template_formulas: dict[str, str] = {}
        templates = build_localized_formula_templates(
            get_language(), self._selected_col_idx, len(self._columns)
        )
        for tpl_id, label, tip, formula_str in templates:
            t_btn = QPushButton(label, self.templates_widget)
            t_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            t_btn.setToolTip(f"{tip}\n{formula_str}")
            t_btn.clicked.connect(
                lambda _checked=False, tid=tpl_id: self._apply_template(tid)
            )
            tpl_header_row.addWidget(t_btn)
            self.template_buttons[tpl_id] = t_btn
            self._template_formulas[tpl_id] = formula_str
        tpl_header_row.addStretch(1)
        tpl_outer.addLayout(tpl_header_row)

        # --- 2-column lookup picker (shown when 'Match another column' is chosen) ---
        self.lookup_picker_widget = QWidget(self.templates_widget)
        lookup_row = QHBoxLayout(self.lookup_picker_widget)
        lookup_row.setContentsMargins(0, 2, 0, 2)
        lookup_row.setSpacing(6)
        lookup_row.addWidget(QLabel(t("dialogs.formula_wizard.lookup_source_label"), self))
        self.lookup_source_combo = QComboBox(self.lookup_picker_widget)
        lookup_row.addWidget(self.lookup_source_combo, 1)
        lookup_row.addWidget(QLabel(t("dialogs.formula_wizard.lookup_target_label"), self))
        self.lookup_target_combo = QComboBox(self.lookup_picker_widget)
        lookup_row.addWidget(self.lookup_target_combo, 1)

        for idx, col in enumerate(self._columns):
            item_text = f"{excel_col_name(idx)}: {col.name}"
            self.lookup_source_combo.addItem(item_text, idx)
            self.lookup_target_combo.addItem(item_text, idx)
        if self._columns:
            self.lookup_source_combo.setCurrentIndex(self._selected_col_idx)
            default_target_idx = (
                (1 if self._selected_col_idx == 0 else 0)
                if len(self._columns) >= 2
                else self._selected_col_idx
            )
            self.lookup_target_combo.setCurrentIndex(default_target_idx)
        self.lookup_source_combo.currentIndexChanged.connect(self._sync_lookup_template_expr)
        self.lookup_target_combo.currentIndexChanged.connect(self._sync_lookup_template_expr)
        self.lookup_picker_widget.setVisible(False)
        tpl_outer.addWidget(self.lookup_picker_widget)

        self.templates_widget.setVisible(self.mode_combo.currentData() == "calc")
        root.addWidget(self.templates_widget)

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
        if self._columns:
            self.overwrite_combo.setCurrentIndex(self._selected_col_idx)
        self.overwrite_combo.setEnabled(False)
        self.overwrite_combo.currentIndexChanged.connect(self._on_expr_or_options_changed)

        self.new_col_radio.toggled.connect(self._on_target_toggled)
        target_row.addWidget(self.new_col_radio)
        target_row.addWidget(self.new_col_name_edit, 1)
        target_row.addWidget(self.overwrite_radio)
        target_row.addWidget(self.overwrite_combo, 1)
        root.addLayout(target_row)

        # --- Error policy & only-visible options ---
        opts_row = QHBoxLayout()
        opts_row.addWidget(QLabel(t("dialogs.formula_wizard.error_policy_label"), self))
        self.error_policy_combo = QComboBox(self)
        self.error_policy_combo.addItem(
            t("dialogs.formula_wizard.error_policy_null"), "null"
        )
        self.error_policy_combo.addItem(
            t("dialogs.formula_wizard.error_policy_code"), "error_code"
        )
        for idx in range(self.error_policy_combo.count()):
            if self.error_policy_combo.itemData(idx) == initial_error_policy:
                self.error_policy_combo.setCurrentIndex(idx)
                break
        self.error_policy_combo.currentIndexChanged.connect(self._on_expr_or_options_changed)
        opts_row.addWidget(self.error_policy_combo, 1)

        self.only_visible_check = QCheckBox(
            t("dialogs.python_calc.only_visible"), self
        )
        self.only_visible_check.setEnabled(self._has_active_filters)
        self.only_visible_check.setChecked(False)
        opts_row.addWidget(self.only_visible_check)
        root.addLayout(opts_row)

        # --- Contextual hint banners (filter unfiltered note / large table manual preview) ---
        self.filter_hint_label = QLabel(
            t("dialogs.formula_wizard.filter_unfiltered_hint"), self
        )
        self.filter_hint_label.setTextFormat(Qt.TextFormat.PlainText)
        self.filter_hint_label.setWordWrap(True)
        self.filter_hint_label.setStyleSheet(
            "QLabel { font-size: 11px; color: #1c4e80; background: #e8f1fa; "
            "padding: 4px 7px; border-radius: 3px; }"
        )
        self.filter_hint_label.setVisible(False)
        root.addWidget(self.filter_hint_label)

        self.large_table_hint_row = QWidget(self)
        lt_layout = QHBoxLayout(self.large_table_hint_row)
        lt_layout.setContentsMargins(0, 0, 0, 0)
        lt_layout.setSpacing(8)
        self.large_table_hint_label = QLabel(
            t(
                "dialogs.formula_wizard.large_table_preview_hint",
                rows=f"{self._total_rows:,}".replace(",", "."),
            ),
            self.large_table_hint_row,
        )
        self.large_table_hint_label.setTextFormat(Qt.TextFormat.PlainText)
        self.large_table_hint_label.setWordWrap(True)
        self.large_table_hint_label.setStyleSheet(
            "QLabel { font-size: 11px; color: #5c4400; background: #fff8e1; "
            "border: 1px solid #f0c36d; padding: 4px 7px; border-radius: 3px; }"
        )
        self.preview_btn = QPushButton(
            t("dialogs.formula_wizard.preview_btn"), self.large_table_hint_row
        )
        self.preview_btn.clicked.connect(self.start_async_preview)
        lt_layout.addWidget(self.large_table_hint_label, 1)
        lt_layout.addWidget(self.preview_btn)
        self.large_table_hint_row.setVisible(False)
        root.addWidget(self.large_table_hint_row)

        # --- Constant / Global aggregate summary card ---
        self.constant_agg_card = QLabel("", self)
        self.constant_agg_card.setTextFormat(Qt.TextFormat.PlainText)
        self.constant_agg_card.setWordWrap(True)
        self.constant_agg_card.setStyleSheet(
            "QLabel { font-size: 12px; font-weight: bold; color: #1b5e20; "
            "background: #e8f5e9; border: 1px solid #81c784; padding: 6px 8px; "
            "border-radius: 4px; }"
        )
        self.constant_agg_card.setVisible(False)
        root.addWidget(self.constant_agg_card)

        # --- Status / Error feedback ---
        self.error_label = QLabel("", self)
        self.error_label.setTextFormat(Qt.TextFormat.PlainText)
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(
            "color: #FFFFFF; background-color: #B71C1C; padding: 4px 6px; "
            "border-radius: 3px; font-weight: bold;"
        )
        self.error_label.setVisible(False)
        root.addWidget(self.error_label)

        # --- 20-row live preview table ---
        preview_hdr_row = QHBoxLayout()
        preview_hdr_row.addWidget(
            QLabel(t("dialogs.python_calc.preview_label", rows=PREVIEW_ROWS), self)
        )
        self.preview_status_label = QLabel("", self)
        self.preview_status_label.setStyleSheet("QLabel { color: palette(mid); font-size: 11px; }")
        preview_hdr_row.addStretch(1)
        preview_hdr_row.addWidget(self.preview_status_label)
        root.addLayout(preview_hdr_row)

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
        cancel_btn.setAutoDefault(False)
        cancel_btn.clicked.connect(self.reject)
        self.apply_btn = QPushButton(t("dialogs.python_calc.apply_btn"), self)
        self.apply_btn.setAutoDefault(False)
        self.apply_btn.setDefault(False)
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
        self._preview_timer.setInterval(_AUTO_PREVIEW_DEBOUNCE_MS)
        self._preview_timer.timeout.connect(self.start_async_preview)

        self.expr_edit.textChanged.connect(self._on_expr_or_options_changed)

        # Apply initial preset or initial expression
        if initial_preset and eff_initial_mode == "calc":
            self._apply_template(initial_preset)
        elif initial_expr:
            self.expr_edit.setText(initial_expr)

    @property
    def last_inspection(self) -> FormulaInspection:
        return self._last_inspection

    def get_error_policy(self) -> ExpressionErrorPolicy:
        val = self.error_policy_combo.currentData()
        return "error_code" if val == "error_code" else "null"

    def _insert_column_ref(self, col_idx: int) -> None:
        if not (0 <= col_idx < len(self._columns)):
            return
        mode: ExpressionMode = self.mode_combo.currentData()
        letter = excel_col_name(col_idx)
        if mode == "polars":
            col_name_escaped = self._columns[col_idx].name.replace("\\", "\\\\").replace('"', '\\"')
            snippet = f'c("{col_name_escaped}")'
        elif mode == "python":
            snippet = letter
        else:
            snippet = f"{letter}1"
        if mode == "calc" and not self.expr_edit.text().strip():
            self.expr_edit.setText(f"={snippet}")
            self.expr_edit.setCursorPosition(len(self.expr_edit.text()))
        else:
            self.expr_edit.insert(snippet)
        self.expr_edit.setFocus()

    def _apply_template(self, template_id: str) -> None:
        self.lookup_picker_widget.setVisible(template_id == "lookup")
        if template_id == "lookup":
            self._sync_lookup_template_expr()
        else:
            formula_str = self._template_formulas.get(template_id, "")
            if formula_str:
                self.expr_edit.setText(formula_str)
        self.expr_edit.setFocus()

    def _sync_lookup_template_expr(self, *_args: object) -> None:
        if self.lookup_picker_widget.isHidden() or not self._columns:
            return
        src_idx = int(self.lookup_source_combo.currentData() or 0)
        tgt_idx = int(self.lookup_target_combo.currentData() or 0)
        templates = build_localized_formula_templates(
            get_language(), src_idx, len(self._columns), lookup_col_idx=tgt_idx
        )
        for tid, _lbl, _tip, f_str in templates:
            if tid == "lookup":
                self.expr_edit.setText(f_str)
                break

    def _cancel_active_previews(self) -> None:
        self._preview_timer.stop()
        self._preview_generation += 1
        for tok in list(self._active_cancel_tokens):
            tok.cancel()

    def _on_target_toggled(self, new_checked: bool) -> None:
        self.new_col_name_edit.setEnabled(new_checked)
        self.overwrite_combo.setEnabled(not new_checked)
        self._on_expr_or_options_changed()

    def _on_mode_changed(self, *_args: object) -> None:
        is_calc = self.mode_combo.currentData() == "calc"
        self.calc_help_label.setVisible(is_calc)
        self.templates_widget.setVisible(is_calc)
        self._on_expr_or_options_changed()

    def _needs_manual_preview_trigger(self, inspection: FormulaInspection) -> bool:
        return (
            inspection.valid
            and inspection.uses_whole_column_or_agg
            and self._total_rows > LARGE_TABLE_PREVIEW_THRESHOLD
        )

    def _on_expr_return_pressed(self) -> None:
        if self._expr_valid:
            self.start_async_preview()

    def _on_expr_or_options_changed(self, *_args: object) -> None:
        """Instant (< 1 ms, 0 data reads) live syntax check + hybrid preview scheduling."""
        self._preview_timer.stop()
        for tok in list(self._active_cancel_tokens):
            tok.cancel()
        self.preview_status_label.setText("")

        expr = self.expr_edit.text().strip()
        mode: ExpressionMode = self.mode_combo.currentData()
        inspection = inspect_expression_live(
            expr, mode, self._columns, total_rows=self._total_rows
        )
        self._last_inspection = inspection

        self.filter_hint_label.setVisible(
            self._has_active_filters
            and inspection.valid
            and inspection.uses_whole_column_or_agg
        )

        if not expr:
            self._expr_valid = False
            self.apply_btn.setEnabled(False)
            self.error_label.setText("")
            self.error_label.setVisible(False)
            self.large_table_hint_row.setVisible(False)
            self.constant_agg_card.setVisible(False)
            self.preview_table.setRowCount(0)
            return

        if not inspection.valid:
            self._expr_valid = False
            self.apply_btn.setEnabled(False)
            self.large_table_hint_row.setVisible(False)
            self.constant_agg_card.setVisible(False)
            self.error_label.setText(
                t("dialogs.python_calc.expr_error", error=inspection.error_message or "")
            )
            self.error_label.setVisible(True)
            self.preview_table.setRowCount(0)
            return

        # Syntax & rules passed in < 1 ms -> enable [Apply] immediately!
        self._expr_valid = True
        self.apply_btn.setEnabled(True)
        self.error_label.setText("")
        self.error_label.setVisible(False)

        if self._needs_manual_preview_trigger(inspection):
            self.large_table_hint_row.setVisible(True)
            self.constant_agg_card.setVisible(False)
            self.preview_table.setRowCount(0)
            return

        self.large_table_hint_row.setVisible(False)
        self._preview_timer.start()

    def _apply_preview_result(self, res: ExpressionPreviewResult) -> None:
        self.preview_status_label.setText("")
        self.error_label.setText("")
        self.error_label.setVisible(False)

        error_policy = self.get_error_policy()
        is_overwrite = self.overwrite_radio.isChecked() and self.overwrite_combo.count() > 0

        headers: list[str] = []
        if is_overwrite and len(res.input_col_ids) == 1:
            headers.append(t("dialogs.python_calc.col_before"))
        else:
            for cid in res.input_col_ids:
                c_idx = self._col_id_to_idx.get(cid, -1)
                if c_idx >= 0:
                    headers.append(f"{excel_col_name(c_idx)}: {self._columns[c_idx].name}")
                else:
                    headers.append(cid)
        headers.append(
            t("dialogs.python_calc.col_after")
            if is_overwrite
            else t("dialogs.formula_wizard.preview_col_result")
        )

        n_input_cols = len(res.input_col_ids)
        n_rows = len(res.result_values)
        err_color = QColor("#B71C1C")

        self.preview_table.setUpdatesEnabled(False)
        try:
            self.preview_table.setColumnCount(len(headers))
            self.preview_table.setHorizontalHeaderLabels(headers)
            self.preview_table.setRowCount(n_rows)
            for r_idx in range(n_rows):
                in_row = res.input_rows[r_idx] if r_idx < len(res.input_rows) else []
                for c_off in range(n_input_cols):
                    v_in = in_row[c_off] if c_off < len(in_row) else None
                    self.preview_table.setItem(
                        r_idx, c_off, QTableWidgetItem("" if v_in is None else str(v_in))
                    )
                val = res.result_values[r_idx]
                row_err = res.row_errors[r_idx] if r_idx < len(res.row_errors) else None
                if row_err is not None:
                    if error_policy == "null":
                        disp = t("dialogs.formula_wizard.preview_row_null_err", reason=row_err)
                    else:
                        v_txt = "" if val is None else str(val)
                        disp = f"{v_txt} — {row_err}"
                    item = QTableWidgetItem(disp)
                    item.setForeground(err_color)
                    item.setToolTip(row_err)
                else:
                    item = QTableWidgetItem("" if val is None else str(val))
                self.preview_table.setItem(r_idx, n_input_cols, item)
        finally:
            self.preview_table.setUpdatesEnabled(True)

        if self._last_inspection.is_constant_or_global_agg and res.result_values:
            first_err = res.row_errors[0] if res.row_errors else None
            first_val = res.result_values[0]
            val_display = (
                first_err
                if first_err is not None
                else ("" if first_val is None else str(first_val))
            )
            self.constant_agg_card.setText(
                t("dialogs.formula_wizard.constant_agg_card", value=val_display)
            )
            self.constant_agg_card.setVisible(True)
        else:
            self.constant_agg_card.setVisible(False)

        self._expr_valid = True
        self.apply_btn.setEnabled(True)

    def _apply_preview_error(self, error_msg: str) -> None:
        self.preview_status_label.setText("")
        self.error_label.setText(t("dialogs.python_calc.expr_error", error=error_msg))
        self.error_label.setVisible(True)
        self.constant_agg_card.setVisible(False)
        self.preview_table.setRowCount(0)
        self._expr_valid = False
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
            self.error_label.setVisible(False)
            self.constant_agg_card.setVisible(False)
            self.preview_table.setRowCount(0)
            self._expr_valid = False
            self.apply_btn.setEnabled(False)
            return

        mode: ExpressionMode = self.mode_combo.currentData()
        error_policy = self.get_error_policy()
        src_col_id = (
            str(self.overwrite_combo.currentData())
            if self.overwrite_radio.isChecked() and self.overwrite_combo.count() > 0
            else None
        )

        self.preview_status_label.setText(t("dialogs.formula_wizard.preview_loading"))
        tok = CancelToken()
        self._active_cancel_tokens.append(tok)
        _ACTIVE_CALC_PREVIEW_TOKENS[id(tok)] = tok

        def _eval_preview(cancel: CancelToken, _prog: object) -> ExpressionPreviewResult:
            cancel.raise_if_cancelled()
            return self._engine.preview_expression_detailed(
                expr_text=expr,
                mode=mode,
                source_col_id=src_col_id,
                sample_rows=PREVIEW_ROWS,
                cancel=cancel,
                error_policy=error_policy,
            )

        worker = TaskWorker(_eval_preview, cancel_token=tok)
        self._preview_workers.add(worker)

        def _cleanup_worker() -> None:
            self._preview_workers.discard(worker)
            _ACTIVE_CALC_PREVIEW_TOKENS.pop(id(tok), None)
            if tok in self._active_cancel_tokens:
                self._active_cancel_tokens.remove(tok)

        def _on_ok(res: object) -> None:
            _cleanup_worker()
            if not shiboken6.isValid(self) or self._closed or gen != self._preview_generation:
                return
            if isinstance(res, ExpressionPreviewResult):
                self._apply_preview_result(res)

        def _on_fail(err: str) -> None:
            _cleanup_worker()
            if not shiboken6.isValid(self) or self._closed or gen != self._preview_generation:
                return
            self._apply_preview_error(err)

        def _on_cancel() -> None:
            _cleanup_worker()
            if shiboken6.isValid(self) and not self._closed and gen == self._preview_generation:
                self.preview_status_label.setText("")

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
            self.error_label.setVisible(False)
            self.constant_agg_card.setVisible(False)
            self.preview_table.setRowCount(0)
            self._expr_valid = False
            self.apply_btn.setEnabled(False)
            return

        mode: ExpressionMode = self.mode_combo.currentData()
        error_policy = self.get_error_policy()
        src_col_id = (
            str(self.overwrite_combo.currentData())
            if self.overwrite_radio.isChecked() and self.overwrite_combo.count() > 0
            else None
        )

        self._last_inspection = inspect_expression_live(
            expr, mode, self._columns, total_rows=self._total_rows
        )
        try:
            res = self._engine.preview_expression_detailed(
                expr_text=expr,
                mode=mode,
                source_col_id=src_col_id,
                sample_rows=PREVIEW_ROWS,
                error_policy=error_policy,
            )
        except Exception as exc:  # noqa: BLE001
            self._apply_preview_error(str(exc))
            return

        self._apply_preview_result(res)

    def accept(self) -> None:
        if not self._expr_valid:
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


FormulaWizardDialog = PythonCalcDialog
