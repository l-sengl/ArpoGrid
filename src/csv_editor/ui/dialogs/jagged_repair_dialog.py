"""Dialogs for Phase 34: Weg 2 ('Erweitertes Einlesen') & Weg 1A ('Überlänge einkürzen').

NOTE: No `pyarrow` imports are permitted in `src/csv_editor/ui/`.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt, QThreadPool, QTimer
from PySide6.QtGui import QBrush, QCloseEvent, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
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
    QPushButton,
    QRadioButton,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine.jagged_repair import (
    PREVIEW_CACHE_MAX_ROWS,
    AmbiguityPolicy,
    AnchorRuleKind,
    CollapseMode,
    CollapseScope,
    ColumnRepairRule,
    JaggedPreviewResult,
    JaggedRepairConfig,
    RawCsvPreviewCache,
    RepairStrategy,
    anchor_rule_to_regex_pattern,
    compile_anchor_rule,
    get_anchor_date_format_presets,
    get_anchor_rule_kind_options,
    load_raw_csv_preview_cache,
    preview_jagged_repair,
    read_csv_preview_headers,
)
from csv_editor.engine.types import CancelToken, CsvImportConfig, excel_col_name
from csv_editor.i18n import t
from csv_editor.ui._text_safety import escape_html
from csv_editor.ui.dialogs._widgets import LazyPopupComboBox
from csv_editor.ui.workers import TaskWorker

PREVIEW_MIN_SCAN_ROWS = 100
PREVIEW_MAX_SCAN_ROWS = 100_000
PREVIEW_DEFAULT_SCAN_ROWS = 10_000
PREVIEW_DEBOUNCE_MS = 450

_BG_GREEN = QColor("#e6f4ea")
_BG_YELLOW = QColor("#fff8e1")
_BG_RED = QColor("#fce8e6")
_FG_GREEN = QColor("#137333")
_FG_YELLOW = QColor("#8a5300")
_FG_RED = QColor("#b3261e")


def _centered_checkbox(parent: QWidget | None = None) -> tuple[QWidget, QCheckBox]:
    container = QWidget(parent)
    layout = QHBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
    cb = QCheckBox(container)
    layout.addWidget(cb)
    return container, cb


def _format_fields_preview(rows: tuple[tuple[str, ...], ...]) -> str:
    """Format one or more raw rows compactly for the Before column."""
    lines = [" | ".join(cell.replace("\n", "↵") for cell in r) for r in rows]
    return "\n↳ ".join(lines)


def _format_single_row_preview(row: tuple[str, ...]) -> str:
    return " | ".join(cell.replace("\n", "↵") for cell in row)


class JaggedRepairDialog(QDialog):
    """Weg 2 dialog: structural CSV repair with free-text markers, regex anchors & live preview."""

    def __init__(
        self,
        import_cfg: CsvImportConfig,
        parent: QWidget | None = None,
        initial_repair_cfg: JaggedRepairConfig | None = None,
    ) -> None:
        super().__init__(parent)
        self._import_cfg = import_cfg
        self._headers: list[str] = []
        self._freetext_checks: list[QCheckBox] = []
        self._anchor_combos: list[QComboBox] = []
        self._param_stacks: list[QStackedWidget] = []
        self._date_combos: list[QComboBox] = []
        self._text_param_edits: list[QLineEdit] = []
        self._allow_empty_checks: list[QCheckBox] = []
        self._validation_labels: list[QLabel] = []
        self._last_preview: JaggedPreviewResult | None = None
        self._raw_cache: RawCsvPreviewCache | None = None
        self._preview_pool = QThreadPool(self)
        self._preview_pool.setMaxThreadCount(1)
        self._preview_generation: int = 0
        self._active_cancel_token: CancelToken | None = None
        self._active_workers: list[TaskWorker] = []
        self._updating_ui = False

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(PREVIEW_DEBOUNCE_MS)
        self._refresh_timer.timeout.connect(self.start_async_preview)

        self.setWindowTitle(t("dialogs.jagged_repair.title", name=import_cfg.path.name))
        self.resize(1040, 720)

        self._build_ui()
        self._init_from_file(initial_repair_cfg)

    @property
    def last_preview(self) -> JaggedPreviewResult | None:
        return self._last_preview

    @property
    def raw_cache(self) -> RawCsvPreviewCache | None:
        return self._raw_cache

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(8)

        self.header_info_label = QLabel("", self)
        self.header_info_label.setWordWrap(True)
        root.addWidget(self.header_info_label)

        hint_label = QLabel(t("dialogs.jagged_repair.hint"), self)
        hint_label.setWordWrap(True)
        hint_label.setStyleSheet(
            "QLabel { color: #1c4e80; background: #e8f1fa; padding: 6px; border-radius: 4px; }"
        )
        root.addWidget(hint_label)

        # Top solver options row
        opts_row = QHBoxLayout()
        opts_row.addWidget(QLabel(t("dialogs.jagged_repair.joiner_label"), self))
        self.joiner_edit = QLineEdit(self._import_cfg.delimiter, self)
        self.joiner_edit.setFixedWidth(56)
        self.joiner_edit.textChanged.connect(self._schedule_refresh)
        opts_row.addWidget(self.joiner_edit)

        opts_row.addSpacing(12)
        opts_row.addWidget(QLabel(t("dialogs.jagged_repair.lookahead_label"), self))
        self.lookahead_spin = QSpinBox(self)
        self.lookahead_spin.setRange(0, 50)
        self.lookahead_spin.setValue(5)
        self.lookahead_spin.valueChanged.connect(self._schedule_refresh)
        opts_row.addWidget(self.lookahead_spin)

        opts_row.addSpacing(12)
        opts_row.addWidget(QLabel(t("dialogs.jagged_repair.ambiguity_label"), self))
        self.ambiguity_combo = QComboBox(self)
        self.ambiguity_combo.addItem(
            t("dialogs.jagged_repair.ambiguity_leave"), "leave_unchanged"
        )
        self.ambiguity_combo.addItem(t("dialogs.jagged_repair.ambiguity_first"), "first_match")
        self.ambiguity_combo.currentIndexChanged.connect(self._schedule_refresh)
        opts_row.addWidget(self.ambiguity_combo)

        opts_row.addStretch(1)
        opts_row.addWidget(QLabel(t("dialogs.jagged_repair.preview_rows_label"), self))
        self.preview_rows_spin = QSpinBox(self)
        self.preview_rows_spin.setRange(PREVIEW_MIN_SCAN_ROWS, PREVIEW_MAX_SCAN_ROWS)
        self.preview_rows_spin.setSingleStep(1_000)
        self.preview_rows_spin.setValue(PREVIEW_DEFAULT_SCAN_ROWS)
        self.preview_rows_spin.setKeyboardTracking(False)
        self.preview_rows_spin.setToolTip(t("dialogs.jagged_repair.preview_rows_tooltip"))
        self.preview_rows_spin.valueChanged.connect(self._schedule_refresh)
        opts_row.addWidget(self.preview_rows_spin)

        opts_row.addSpacing(8)
        self.live_preview_check = QCheckBox(t("dialogs.jagged_repair.live_preview_label"), self)
        self.live_preview_check.setChecked(True)
        self.live_preview_check.setToolTip(t("dialogs.jagged_repair.live_preview_tooltip"))
        self.live_preview_check.toggled.connect(self._on_live_preview_toggled)
        opts_row.addWidget(self.live_preview_check)

        opts_row.addSpacing(8)
        self.refresh_button = QPushButton(t("dialogs.jagged_repair.refresh_btn"), self)
        self.refresh_button.clicked.connect(self.start_async_preview)
        opts_row.addWidget(self.refresh_button)
        root.addLayout(opts_row)

        # Second options row: Repair strategy (Newlines-first gated on Column 1 anchor)
        strategy_row = QHBoxLayout()
        strategy_row.addWidget(QLabel(t("dialogs.jagged_repair.strategy_label"), self))
        self.strategy_combo = QComboBox(self)
        self.strategy_combo.addItem(t("dialogs.jagged_repair.strategy_auto"), "auto")
        self.strategy_combo.addItem(
            t("dialogs.jagged_repair.strategy_newlines_first"), "newlines_first"
        )
        self.strategy_combo.setEnabled(False)
        self.strategy_combo.currentIndexChanged.connect(self._schedule_refresh)
        strategy_row.addWidget(self.strategy_combo)

        strategy_row.addSpacing(8)
        self.strategy_hint_label = QLabel("", self)
        self.strategy_hint_label.setStyleSheet("QLabel { color: #5f6368; font-size: 11px; }")
        self.strategy_hint_label.setWordWrap(True)
        strategy_row.addWidget(self.strategy_hint_label, 1)
        root.addLayout(strategy_row)

        # Column rules configuration table
        rules_group = QGroupBox(t("dialogs.jagged_repair.rules_group"), self)
        rules_layout = QVBoxLayout(rules_group)
        self.rules_table = QTableWidget(0, 6, rules_group)
        self.rules_table.setHorizontalHeaderLabels(
            [
                t("dialogs.jagged_repair.col_column"),
                t("dialogs.jagged_repair.col_freetext"),
                t("dialogs.jagged_repair.col_anchor"),
                t("dialogs.jagged_repair.col_param"),
                t("dialogs.jagged_repair.col_allow_empty"),
                t("dialogs.jagged_repair.col_validation"),
            ]
        )
        self.rules_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.rules_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        rv_hdr = self.rules_table.verticalHeader()
        rv_hdr.setVisible(False)
        rv_hdr.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        rv_hdr.setDefaultSectionSize(30)
        rh_hdr = self.rules_table.horizontalHeader()
        rh_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        rh_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        rh_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        rh_hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        rh_hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Interactive)
        rh_hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Interactive)
        self.rules_table.setColumnWidth(0, 160)
        self.rules_table.setColumnWidth(1, 72)
        self.rules_table.setColumnWidth(2, 160)
        self.rules_table.setColumnWidth(4, 80)
        self.rules_table.setColumnWidth(5, 130)
        rules_layout.addWidget(self.rules_table)
        root.addWidget(rules_group, 2)

        # Live preview group (traffic-light summary + Before -> After table)
        preview_group = QGroupBox(t("dialogs.jagged_repair.preview_group"), self)
        preview_layout = QVBoxLayout(preview_group)

        self.summary_label = QLabel("", preview_group)
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet(
            "QLabel { font-weight: bold; padding: 5px; background: #f4f6f8; border-radius: 4px; }"
        )
        preview_layout.addWidget(self.summary_label)

        self.preview_table = QTableWidget(0, 5, preview_group)
        self.preview_table.setHorizontalHeaderLabels(
            [
                t("dialogs.jagged_repair.prev_col_line"),
                t("dialogs.jagged_repair.prev_col_status"),
                t("dialogs.jagged_repair.prev_col_before"),
                t("dialogs.jagged_repair.prev_col_after"),
                t("dialogs.jagged_repair.prev_col_reason"),
            ]
        )
        self.preview_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.preview_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.preview_table.setWordWrap(False)
        pv_hdr = self.preview_table.verticalHeader()
        pv_hdr.setVisible(False)
        pv_hdr.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        pv_hdr.setDefaultSectionSize(28)
        ph_hdr = self.preview_table.horizontalHeader()
        ph_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        ph_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        ph_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        ph_hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        ph_hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        preview_layout.addWidget(self.preview_table, 1)
        root.addWidget(preview_group, 3)

        # Bottom buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        self.import_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if self.import_button is not None:
            self.import_button.setText(t("dialogs.jagged_repair.import_repaired_btn"))
        cancel_btn = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel_btn is not None:
            cancel_btn.setText(t("common.cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _init_from_file(self, initial_repair_cfg: JaggedRepairConfig | None) -> None:
        base_cfg = initial_repair_cfg or JaggedRepairConfig(joiner=self._import_cfg.delimiter)
        self._headers = list(
            read_csv_preview_headers(
                self._import_cfg,
                expected_col_count=base_cfg.expected_col_count,
            )
        )

        self.header_info_label.setTextFormat(Qt.TextFormat.RichText)
        self.header_info_label.setText(
            t(
                "dialogs.jagged_repair.header_info",
                path=escape_html(self._import_cfg.path),
                delim=escape_html(self._import_cfg.delimiter),
                enc=escape_html(self._import_cfg.encoding),
                cols=len(self._headers),
            )
        )

        self._updating_ui = True
        try:
            if base_cfg.joiner is not None:
                self.joiner_edit.setText(base_cfg.joiner)
            self.lookahead_spin.setValue(base_cfg.max_lookahead)
            amb_idx = self.ambiguity_combo.findData(base_cfg.ambiguity_policy)
            if amb_idx >= 0:
                self.ambiguity_combo.setCurrentIndex(amb_idx)
            self._populate_rules_table(base_cfg)
            self._sync_strategy_control()
            if self.strategy_combo.isEnabled():
                strat_idx = self.strategy_combo.findData(base_cfg.repair_strategy)
                if strat_idx >= 0:
                    self.strategy_combo.setCurrentIndex(strat_idx)
        finally:
            self._updating_ui = False

        self.start_async_preview()

    def _populate_rules_table(self, repair_cfg: JaggedRepairConfig) -> None:
        rule_by_idx = {r.col_idx: r for r in repair_cfg.column_rules}
        kind_options = get_anchor_rule_kind_options()
        date_presets = get_anchor_date_format_presets()

        self.rules_table.setUpdatesEnabled(False)
        try:
            self.rules_table.setRowCount(len(self._headers))
            self._freetext_checks.clear()
            self._anchor_combos.clear()
            self._param_stacks.clear()
            self._date_combos.clear()
            self._text_param_edits.clear()
            self._allow_empty_checks.clear()
            self._validation_labels.clear()
            self._row_val_states: list[str] = ["empty"] * len(self._headers)
            self._row_errors: list[str | None] = [None] * len(self._headers)

            for col_idx, name in enumerate(self._headers):
                rule = rule_by_idx.get(col_idx, ColumnRepairRule(col_idx=col_idx))

                # Col 0: Column letter + header name
                col_item = QTableWidgetItem(f"{excel_col_name(col_idx)}: {name}")
                self.rules_table.setItem(col_idx, 0, col_item)

                # Col 1: Free-Text checkbox
                ft_wrap, ft_cb = _centered_checkbox(self.rules_table)
                ft_cb.setChecked(rule.is_freetext)
                ft_cb.toggled.connect(self._on_freetext_toggled)
                self.rules_table.setCellWidget(col_idx, 1, ft_wrap)
                self._freetext_checks.append(ft_cb)

                # Col 2: Stage-1 Anchor Rule ComboBox
                anchor_combo = LazyPopupComboBox(self.rules_table, popup_min_width=220)
                for lbl, val in kind_options:
                    anchor_combo.addItem(lbl, val)
                k_idx = anchor_combo.findData(rule.anchor_kind)
                if k_idx >= 0:
                    anchor_combo.setCurrentIndex(k_idx)
                anchor_combo.currentIndexChanged.connect(
                    lambda _i, c=col_idx: self._on_anchor_kind_changed(c)
                )
                self.rules_table.setCellWidget(col_idx, 2, anchor_combo)
                self._anchor_combos.append(anchor_combo)

                # Col 3: Stage-2 Parameter QStackedWidget (0=empty, 1=date_combo, 2=text_edit)
                stack = QStackedWidget(self.rules_table)
                empty_edit = QLineEdit(stack)
                empty_edit.setEnabled(False)
                stack.addWidget(empty_edit)

                date_combo = LazyPopupComboBox(stack, popup_min_width=220)
                date_combo.setEditable(True)
                for lbl, pat in date_presets:
                    date_combo.addItem(lbl, pat)
                if rule.anchor_kind == "date_time" and rule.anchor_param:
                    d_idx = date_combo.findData(rule.anchor_param)
                    if d_idx >= 0:
                        date_combo.setCurrentIndex(d_idx)
                    else:
                        date_combo.setCurrentText(rule.anchor_param)
                date_combo.currentIndexChanged.connect(
                    lambda _i, c=col_idx: self._on_param_changed(c)
                )
                date_combo.editTextChanged.connect(lambda _t, c=col_idx: self._on_param_changed(c))
                stack.addWidget(date_combo)

                text_edit = QLineEdit(stack)
                if rule.anchor_kind in ("value_list", "regex"):
                    text_edit.setText(rule.anchor_param)
                text_edit.textChanged.connect(lambda _t, c=col_idx: self._on_param_changed(c))
                stack.addWidget(text_edit)

                self.rules_table.setCellWidget(col_idx, 3, stack)
                self._param_stacks.append(stack)
                self._date_combos.append(date_combo)
                self._text_param_edits.append(text_edit)

                # Col 4: Allow empty checkbox
                ae_wrap, ae_cb = _centered_checkbox(self.rules_table)
                ae_cb.setChecked(rule.allow_empty)
                ae_cb.toggled.connect(self._schedule_refresh)
                self.rules_table.setCellWidget(col_idx, 4, ae_wrap)
                self._allow_empty_checks.append(ae_cb)

                # Col 5: Validation status label
                val_lbl = QLabel("", self.rules_table)
                val_lbl.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                self.rules_table.setCellWidget(col_idx, 5, val_lbl)
                self._validation_labels.append(val_lbl)

                self._sync_param_widget_for_row(col_idx)
        finally:
            self.rules_table.setUpdatesEnabled(True)

    def _selected_date_pattern(self, col_idx: int) -> str:
        combo = self._date_combos[col_idx]
        cur_idx = combo.currentIndex()
        if cur_idx >= 0 and combo.currentText() == combo.itemText(cur_idx):
            data = combo.itemData(cur_idx)
            if isinstance(data, str) and data.strip():
                return data.strip()
        return combo.currentText().strip()

    def _sync_param_widget_for_row(self, col_idx: int) -> None:
        kind: AnchorRuleKind = self._anchor_combos[col_idx].currentData() or "none"
        stack = self._param_stacks[col_idx]
        text_edit = self._text_param_edits[col_idx]
        ae_cb = self._allow_empty_checks[col_idx]

        if kind == "date_time":
            stack.setCurrentIndex(1)
        elif kind == "value_list":
            text_edit.setPlaceholderText(t("dialogs.jagged_repair.param_placeholder_values"))
            stack.setCurrentIndex(2)
        elif kind == "regex":
            text_edit.setPlaceholderText(t("dialogs.jagged_repair.param_placeholder_regex"))
            stack.setCurrentIndex(2)
        else:
            stack.setCurrentIndex(0)

        ae_cb.setEnabled(kind not in ("none", "not_empty"))
        self._update_row_validation(col_idx)

    def _update_row_validation(self, col_idx: int) -> str | None:
        rule = self._build_rule_for_row(col_idx)
        pat_src, _ = anchor_rule_to_regex_pattern(rule)
        _compiled, err = compile_anchor_rule(rule)
        lbl = self._validation_labels[col_idx]
        text_edit = self._text_param_edits[col_idx]
        prev_state = self._row_val_states[col_idx] if col_idx < len(self._row_val_states) else ""

        if err is not None:
            new_state = "err"
            lbl.setText(err)
            lbl.setToolTip(err)
            if prev_state != new_state:
                lbl.setStyleSheet("QLabel { color: #b3261e; font-weight: bold; }")
                text_edit.setStyleSheet("QLineEdit { border: 1px solid #b3261e; }")
                if col_idx < len(self._row_val_states):
                    self._row_val_states[col_idx] = new_state
            if col_idx < len(self._row_errors):
                self._row_errors[col_idx] = err
            return err

        if pat_src is not None:
            new_state = "ok"
            lbl.setText(t("dialogs.jagged_repair.valid_ok"))
            lbl.setToolTip(t("dialogs.jagged_repair.regex_tooltip", pattern=pat_src))
            if prev_state != new_state:
                if prev_state == "err":
                    text_edit.setStyleSheet("")
                lbl.setStyleSheet("QLabel { color: #137333; }")
                if col_idx < len(self._row_val_states):
                    self._row_val_states[col_idx] = new_state
        else:
            new_state = "empty"
            if lbl.text():
                lbl.setText("")
            if lbl.toolTip():
                lbl.setToolTip("")
            if prev_state != new_state:
                if prev_state == "err":
                    text_edit.setStyleSheet("")
                lbl.setStyleSheet("")
                if col_idx < len(self._row_val_states):
                    self._row_val_states[col_idx] = new_state
        if col_idx < len(self._row_errors):
            self._row_errors[col_idx] = None
        return None

    def _has_prefix_anchor_before_freetext(self) -> bool:
        """Return True if at least one column strictly before the first free-text col has anchor."""
        first_ft = len(self._anchor_combos)
        for idx, cb in enumerate(self._freetext_checks):
            if cb.isChecked():
                first_ft = idx
                break
        for idx in range(first_ft):
            kind: AnchorRuleKind = self._anchor_combos[idx].currentData() or "none"
            if kind != "none":
                return True
        return False

    def _sync_strategy_control(self) -> None:
        has_prefix = self._has_prefix_anchor_before_freetext()
        self.strategy_combo.setEnabled(has_prefix)
        if not has_prefix:
            if self.strategy_combo.currentData() != "auto":
                prev_upd = self._updating_ui
                self._updating_ui = True
                try:
                    self.strategy_combo.setCurrentIndex(0)
                finally:
                    self._updating_ui = prev_upd
            hint = t("dialogs.jagged_repair.strategy_requires_prefix_anchor")
            self.strategy_combo.setToolTip(hint)
            self.strategy_hint_label.setText(hint)
        else:
            self.strategy_combo.setToolTip(t("dialogs.jagged_repair.strategy_tooltip"))
            self.strategy_hint_label.setText("")

    def _on_freetext_toggled(self, _checked: bool) -> None:
        self._sync_strategy_control()
        if not self._updating_ui:
            self._schedule_refresh()

    def _on_anchor_kind_changed(self, col_idx: int) -> None:
        self._sync_param_widget_for_row(col_idx)
        self._sync_strategy_control()
        if not self._updating_ui:
            self._schedule_refresh()

    def _on_param_changed(self, col_idx: int) -> None:
        self._update_row_validation(col_idx)
        if not self._updating_ui:
            self._schedule_refresh()

    def _on_live_preview_toggled(self, checked: bool) -> None:
        if not checked:
            self._cancel_active_preview()
        elif not self._updating_ui:
            self.start_async_preview()

    def _sync_import_button_enabled(self) -> int:
        error_count = sum(1 for e in self._row_errors if e is not None)
        if self.import_button is not None:
            self.import_button.setEnabled(error_count == 0 and len(self._headers) > 0)
        return error_count

    def _validate_all_rows(self) -> int:
        error_count = 0
        for col_idx in range(len(self._headers)):
            if self._update_row_validation(col_idx) is not None:
                error_count += 1
        if self.import_button is not None:
            self.import_button.setEnabled(error_count == 0 and len(self._headers) > 0)
        return error_count

    def _cancel_active_preview(self) -> None:
        self._refresh_timer.stop()
        self._preview_generation += 1
        if self._active_cancel_token is not None:
            self._active_cancel_token.cancel()
            self._active_cancel_token = None

    def _schedule_refresh(self) -> None:
        if self._updating_ui:
            return
        self._sync_import_button_enabled()
        if not self.live_preview_check.isChecked():
            return
        if self._active_cancel_token is not None:
            self._active_cancel_token.cancel()
        self._refresh_timer.start()

    def start_async_preview(self) -> None:
        """Compute preview off the main thread with cooperative cancellation & 25k RAM cache."""
        self._cancel_active_preview()
        gen = self._preview_generation
        error_count = self._validate_all_rows()
        if error_count > 0:
            self._apply_validation_error_summary(error_count)
            return

        cfg = self.get_repair_config()
        max_scan = self.preview_rows_spin.value()
        import_cfg = self._import_cfg
        existing_cache = self._raw_cache

        self.summary_label.setText(t("dialogs.jagged_repair.summary_loading", rows=max_scan))
        self.summary_label.setStyleSheet(
            "QLabel { font-weight: bold; color: #1c4e80; background: #e8f1fa; "
            "padding: 5px; border-radius: 4px; }"
        )

        tok = CancelToken()
        self._active_cancel_token = tok

        def _task(
            cancel_tok: CancelToken, _progress: object
        ) -> tuple[RawCsvPreviewCache, JaggedPreviewResult]:
            cache = existing_cache
            if cache is None or (
                cfg.expected_col_count is not None
                and len(cache.headers) != cfg.expected_col_count
            ):
                cache = load_raw_csv_preview_cache(
                    import_cfg,
                    max_cache_rows=PREVIEW_CACHE_MAX_ROWS,
                    expected_col_count=cfg.expected_col_count,
                    cancel=cancel_tok,
                )
            res = preview_jagged_repair(
                import_cfg,
                cfg,
                max_preview_problems=100,
                max_scan_rows=max_scan,
                cancel=cancel_tok,
                raw_cache=cache,
            )
            return cache, res

        worker = TaskWorker(_task, cancel_token=tok)
        self._active_workers.append(worker)

        def _cleanup() -> None:
            if worker in self._active_workers:
                self._active_workers.remove(worker)
            if self._active_cancel_token is tok:
                self._active_cancel_token = None

        def _on_finished(payload: object) -> None:
            _cleanup()
            if not isinstance(payload, tuple) or len(payload) != 2:
                return
            cache, res = payload
            if self._raw_cache is None and isinstance(cache, RawCsvPreviewCache):
                self._raw_cache = cache
            if gen != self._preview_generation:
                return
            if isinstance(res, JaggedPreviewResult):
                self._apply_preview_result(res, error_count=0)

        def _on_cancelled() -> None:
            _cleanup()

        def _on_failed(err_msg: str) -> None:
            _cleanup()
            if gen != self._preview_generation:
                return
            self.summary_label.setText(err_msg)
            self.summary_label.setStyleSheet(
                "QLabel { font-weight: bold; color: #b3261e; background: #fce8e6; "
                "padding: 5px; border-radius: 4px; }"
            )

        worker.signals.finished.connect(_on_finished)
        worker.signals.cancelled.connect(_on_cancelled)
        worker.signals.failed.connect(_on_failed)
        self._preview_pool.start(worker)

    def _apply_validation_error_summary(self, err_cnt: int) -> None:
        self.summary_label.setText(t("dialogs.jagged_repair.summary_errors", count=err_cnt))
        self.summary_label.setStyleSheet(
            "QLabel { font-weight: bold; color: #b3261e; background: #fce8e6; "
            "padding: 5px; border-radius: 4px; }"
        )
        self.preview_table.setRowCount(0)

    def done(self, result: int) -> None:
        self._cancel_active_preview()
        self._preview_pool.waitForDone(2000)
        super().done(result)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._cancel_active_preview()
        self._preview_pool.waitForDone(2000)
        super().closeEvent(event)

    def _build_rule_for_row(self, col_idx: int) -> ColumnRepairRule:
        kind: AnchorRuleKind = self._anchor_combos[col_idx].currentData() or "none"
        if kind == "date_time":
            param = self._selected_date_pattern(col_idx)
        elif kind in ("value_list", "regex"):
            param = self._text_param_edits[col_idx].text()
        else:
            param = ""
        return ColumnRepairRule(
            col_idx=col_idx,
            is_freetext=self._freetext_checks[col_idx].isChecked(),
            anchor_kind=kind,
            anchor_param=param,
            allow_empty=self._allow_empty_checks[col_idx].isChecked(),
        )

    def set_column_rule(
        self,
        col_idx: int,
        *,
        is_freetext: bool | None = None,
        anchor_kind: AnchorRuleKind | None = None,
        anchor_param: str | None = None,
        allow_empty: bool | None = None,
        refresh: bool = True,
    ) -> None:
        """Programmatically configure a column's repair rule (useful for scripts & tests)."""
        if not (0 <= col_idx < len(self._headers)):
            raise IndexError(f"Column index out of bounds: {col_idx}")
        self._updating_ui = True
        try:
            if is_freetext is not None:
                self._freetext_checks[col_idx].setChecked(is_freetext)
            if anchor_kind is not None:
                idx = self._anchor_combos[col_idx].findData(anchor_kind)
                if idx >= 0:
                    self._anchor_combos[col_idx].setCurrentIndex(idx)
            eff_kind: AnchorRuleKind = self._anchor_combos[col_idx].currentData() or "none"
            if anchor_param is not None:
                if eff_kind == "date_time":
                    d_idx = self._date_combos[col_idx].findData(anchor_param)
                    if d_idx >= 0:
                        self._date_combos[col_idx].setCurrentIndex(d_idx)
                    else:
                        self._date_combos[col_idx].setCurrentText(anchor_param)
                else:
                    self._text_param_edits[col_idx].setText(anchor_param)
            if allow_empty is not None:
                self._allow_empty_checks[col_idx].setChecked(allow_empty)
            self._sync_param_widget_for_row(col_idx)
            self._sync_strategy_control()
        finally:
            self._updating_ui = False
        if refresh:
            self.refresh_preview()

    def set_repair_strategy(
        self,
        strategy: RepairStrategy,
        *,
        refresh: bool = True,
    ) -> None:
        """Programmatically select a repair strategy (if enabled)."""
        self._sync_strategy_control()
        if strategy == "newlines_first" and not self.strategy_combo.isEnabled():
            return
        idx = self.strategy_combo.findData(strategy)
        if idx >= 0:
            self._updating_ui = True
            try:
                self.strategy_combo.setCurrentIndex(idx)
            finally:
                self._updating_ui = False
        if refresh:
            self.refresh_preview()

    def get_repair_config(self) -> JaggedRepairConfig:
        """Build the current `JaggedRepairConfig` from all dialog widgets."""
        rules = tuple(self._build_rule_for_row(i) for i in range(len(self._headers)))
        amb: AmbiguityPolicy = self.ambiguity_combo.currentData() or "leave_unchanged"
        strat: RepairStrategy = (
            self.strategy_combo.currentData() or "auto"
            if self.strategy_combo.isEnabled()
            else "auto"
        )
        return JaggedRepairConfig(
            column_rules=rules,
            joiner=self.joiner_edit.text(),
            max_lookahead=self.lookahead_spin.value(),
            ambiguity_policy=amb,
            expected_col_count=len(self._headers) if self._headers else None,
            repair_strategy=strat,
        )

    def refresh_preview(self) -> JaggedPreviewResult:
        """Synchronously re-evaluate the preview using the 25k RAM cache (used by tests/scripts)."""
        self._cancel_active_preview()
        error_count = self._validate_all_rows()
        cfg = self.get_repair_config()
        if self._raw_cache is None or (
            cfg.expected_col_count is not None
            and len(self._raw_cache.headers) != cfg.expected_col_count
        ):
            self._raw_cache = load_raw_csv_preview_cache(
                self._import_cfg,
                max_cache_rows=PREVIEW_CACHE_MAX_ROWS,
                expected_col_count=cfg.expected_col_count,
            )
        res = preview_jagged_repair(
            self._import_cfg,
            cfg,
            max_preview_problems=100,
            max_scan_rows=self.preview_rows_spin.value(),
            raw_cache=self._raw_cache,
        )
        self._apply_preview_result(res, error_count=error_count)
        return res

    def _apply_preview_result(
        self, res: JaggedPreviewResult, *, error_count: int | None = None
    ) -> None:
        self._last_preview = res
        err_cnt = error_count if error_count is not None else len(res.rule_errors)

        if self.import_button is not None:
            self.import_button.setEnabled(err_cnt == 0 and len(self._headers) > 0)

        if err_cnt > 0:
            self._apply_validation_error_summary(err_cnt)
            return

        s = res.summary
        if s.skipped_leading_rows > 0 and s.window_start_line > 0:
            trunc_part = t(
                "dialogs.jagged_repair.summary_window",
                start=s.window_start_line,
                end=s.window_end_line,
            )
        elif s.scan_truncated:
            trunc_part = t("dialogs.jagged_repair.summary_truncated", rows=s.total_raw_rows)
        else:
            trunc_part = ""
        self.summary_label.setText(
            t(
                "dialogs.jagged_repair.summary_text",
                repaired=s.repaired_count,
                ambiguous=s.ambiguous_count,
                unresolved=s.unresolved_count,
                clean=s.clean_count,
                trunc=trunc_part,
            )
        )
        self.summary_label.setStyleSheet(
            "QLabel { font-weight: bold; padding: 5px; background: #f4f6f8; border-radius: 4px; }"
        )

        items = res.items
        if not items:
            self.preview_table.setRowCount(1)
            msg_item = QTableWidgetItem(t("dialogs.jagged_repair.no_problems_hint"))
            self.preview_table.setItem(0, 0, QTableWidgetItem(""))
            self.preview_table.setItem(0, 1, QTableWidgetItem(""))
            self.preview_table.setItem(0, 2, msg_item)
            self.preview_table.setItem(0, 3, QTableWidgetItem(""))
            self.preview_table.setItem(0, 4, QTableWidgetItem(""))
            return

        self.preview_table.setRowCount(len(items))
        for r_idx, item in enumerate(items):
            if item.status == "repaired":
                status_text = t("dialogs.jagged_repair.status_repaired")
                bg, fg = _BG_GREEN, _FG_GREEN
            elif item.status == "ambiguous":
                status_text = t("dialogs.jagged_repair.status_ambiguous")
                bg, fg = _BG_YELLOW, _FG_YELLOW
            else:
                status_text = t("dialogs.jagged_repair.status_unresolved")
                bg, fg = _BG_RED, _FG_RED

            line_str = (
                f"{item.source_line}"
                if item.lines_consumed <= 1
                else f"{item.source_line}–{item.source_line + item.lines_consumed - 1}"
            )
            before_str = _format_fields_preview(item.raw_rows)
            if item.repaired_row is not None:
                after_str = _format_single_row_preview(item.repaired_row)
            elif item.alternative_rows:
                after_str = " / ".join(
                    _format_single_row_preview(alt) for alt in item.alternative_rows[:2]
                )
            else:
                after_str = t("dialogs.jagged_repair.unchanged_marker")

            row_items = [
                QTableWidgetItem(line_str),
                QTableWidgetItem(status_text),
                QTableWidgetItem(before_str),
                QTableWidgetItem(after_str),
                QTableWidgetItem(item.reason),
            ]
            bg_brush = QBrush(bg)
            fg_brush = QBrush(fg)
            for c_i, cell_item in enumerate(row_items):
                cell_item.setBackground(bg_brush)
                if c_i == 1:
                    cell_item.setForeground(fg_brush)
                cell_item.setToolTip(cell_item.text())
                self.preview_table.setItem(r_idx, c_i, cell_item)


# ---------------------------------------------------------------------------
# Weg 1A Dialog: Collapse Selected Cells or Trim Overlong Rows
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CollapseDialogOptions:
    """User-selected options returned by `CollapseOverlongDialog`."""

    mode: CollapseMode
    target_col_count: int
    scope: CollapseScope
    joiner: str
    drop_empty_overhang_cols: bool


class CollapseOverlongDialog(QDialog):
    """Slim Weg 1A dialog for collapsing selected cells or trimming rows to header width."""

    def __init__(
        self,
        *,
        start_col_idx: int,
        end_col_idx: int,
        start_col_name: str,
        end_col_name: str,
        total_cols: int,
        default_target_cols: int,
        selected_row_count: int,
        visible_row_count: int,
        total_row_count: int,
        default_joiner: str = ";",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._can_selection_mode = end_col_idx > start_col_idx
        self._can_target_width_mode = start_col_idx < total_cols - 1

        self.setWindowTitle(t("dialogs.collapse_overlong.title"))
        self.resize(520, 320)

        root = QVBoxLayout(self)
        root.setSpacing(10)

        mode_group = QGroupBox(t("dialogs.collapse_overlong.mode_group"), self)
        mode_layout = QVBoxLayout(mode_group)
        self._mode_buttons = QButtonGroup(self)

        if self._can_selection_mode:
            cols_span = (
                f"{excel_col_name(start_col_idx)}..{excel_col_name(end_col_idx)} "
                f"({start_col_name} .. {end_col_name})"
            )
            sel_label = t(
                "dialogs.collapse_overlong.mode_selection",
                cols=cols_span,
                rows=selected_row_count,
            )
        else:
            sel_label = t("dialogs.collapse_overlong.mode_selection_disabled")

        self.radio_selection = QRadioButton(sel_label, mode_group)
        self.radio_selection.setEnabled(self._can_selection_mode)
        self._mode_buttons.addButton(self.radio_selection)
        mode_layout.addWidget(self.radio_selection)

        self.radio_target_width = QRadioButton(
            t(
                "dialogs.collapse_overlong.mode_target_width",
                col=f"{excel_col_name(start_col_idx)}: {start_col_name}",
            ),
            mode_group,
        )
        self.radio_target_width.setEnabled(self._can_target_width_mode)
        self._mode_buttons.addButton(self.radio_target_width)
        mode_layout.addWidget(self.radio_target_width)
        root.addWidget(mode_group)

        form = QFormLayout()

        self.target_cols_spin = QSpinBox(self)
        min_target = min(total_cols - 1, max(1, start_col_idx + 1))
        max_target = max(min_target, total_cols - 1)
        self.target_cols_spin.setRange(min_target, max_target)
        clamped_default = max(min_target, min(default_target_cols, max_target))
        self.target_cols_spin.setValue(clamped_default)
        form.addRow(t("dialogs.collapse_overlong.target_cols_label"), self.target_cols_spin)

        self.scope_combo = QComboBox(self)
        self.scope_combo.addItem(
            t("dialogs.collapse_overlong.scope_selected", count=selected_row_count),
            "selected",
        )
        self.scope_combo.addItem(
            t("dialogs.collapse_overlong.scope_visible", count=visible_row_count),
            "visible",
        )
        self.scope_combo.addItem(
            t("dialogs.collapse_overlong.scope_all", count=total_row_count),
            "all",
        )
        # Default to "all" when trimming to header width
        self.scope_combo.setCurrentIndex(2)
        form.addRow(t("dialogs.collapse_overlong.scope_label"), self.scope_combo)

        self.joiner_edit = QLineEdit(default_joiner, self)
        self.joiner_edit.setFixedWidth(72)
        form.addRow(t("dialogs.collapse_overlong.joiner_label"), self.joiner_edit)

        self.drop_empty_check = QCheckBox(
            t("dialogs.collapse_overlong.drop_empty_overhang"), self
        )
        self.drop_empty_check.setChecked(True)
        form.addRow("", self.drop_empty_check)
        root.addLayout(form)

        # Pick natural default mode
        if self._can_selection_mode:
            self.radio_selection.setChecked(True)
        elif self._can_target_width_mode:
            self.radio_target_width.setChecked(True)

        self.radio_selection.toggled.connect(self._sync_enabled_controls)
        self.radio_target_width.toggled.connect(self._sync_enabled_controls)
        self._sync_enabled_controls()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setText(t("dialogs.collapse_overlong.apply_btn"))
            ok_btn.setEnabled(self._can_selection_mode or self._can_target_width_mode)
        cancel_btn = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel_btn is not None:
            cancel_btn.setText(t("common.cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _sync_enabled_controls(self) -> None:
        is_width_mode = self.radio_target_width.isChecked()
        self.target_cols_spin.setEnabled(is_width_mode)
        self.scope_combo.setEnabled(is_width_mode)

    def get_options(self) -> CollapseDialogOptions:
        mode: CollapseMode = (
            "selection" if self.radio_selection.isChecked() else "to_target_width"
        )
        scope: CollapseScope = self.scope_combo.currentData() or "all"
        return CollapseDialogOptions(
            mode=mode,
            target_col_count=self.target_cols_spin.value(),
            scope=scope,
            joiner=self.joiner_edit.text(),
            drop_empty_overhang_cols=self.drop_empty_check.isChecked(),
        )
