"""Dialogs for Phase 34: Weg 2 ('Erweitertes Einlesen') & Weg 1A ('Überlänge einkürzen').

NOTE: No `pyarrow` imports are permitted in `src/csv_editor/ui/`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import shiboken6
from PySide6.QtCore import Qt, QThreadPool, QTimer
from PySide6.QtGui import QBrush, QCloseEvent, QColor, QFontDatabase, QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine.jagged_repair import (
    PREVIEW_CACHE_MAX_ROWS,
    RAW_SNIPPET_MAX_BYTES,
    AmbiguityPolicy,
    AnchorRuleKind,
    CollapseMode,
    CollapseScope,
    ColumnRepairRule,
    ColumnSampleSummary,
    JaggedPreviewItem,
    JaggedPreviewResult,
    JaggedRepairConfig,
    RawCsvPreviewCache,
    RawCsvSnippet,
    RepairStrategy,
    anchor_rule_to_regex_pattern,
    compile_anchor_rule,
    detect_column_date_format,
    get_anchor_date_format_presets,
    get_anchor_rule_kind_options,
    load_raw_csv_preview_cache,
    preview_jagged_repair,
    read_csv_preview_headers,
    read_raw_csv_snippet,
    summarize_clean_sample_columns,
)
from csv_editor.engine.types import CancelToken, CsvImportConfig, excel_col_name
from csv_editor.i18n import t
from csv_editor.ui._text_safety import escape_html, safe_tooltip
from csv_editor.ui.dialogs._widgets import LazyPopupComboBox
from csv_editor.ui.workers import TaskWorker

PREVIEW_MIN_SCAN_ROWS = 100
PREVIEW_MAX_SCAN_ROWS = 100_000
PREVIEW_DEFAULT_SCAN_ROWS = 10_000
PREVIEW_DEBOUNCE_MS = 450

_SHARED_JAGGED_PREVIEW_POOL: QThreadPool | None = None
_ACTIVE_JAGGED_PREVIEW_TOKENS: dict[int, CancelToken] = {}


def _get_jagged_preview_pool() -> QThreadPool:
    """Return a shared 1-thread pool whose lifetime outlives transient dialog instances."""
    global _SHARED_JAGGED_PREVIEW_POOL
    if _SHARED_JAGGED_PREVIEW_POOL is None or not shiboken6.isValid(_SHARED_JAGGED_PREVIEW_POOL):
        pool = QThreadPool()
        pool.setMaxThreadCount(1)
        _SHARED_JAGGED_PREVIEW_POOL = pool
    return _SHARED_JAGGED_PREVIEW_POOL


def wait_for_jagged_preview_pool(timeout_ms: int = 2000) -> None:
    """Cancel and drain queued/running jagged repair preview tasks before closing the engine."""
    for tok in list(_ACTIVE_JAGGED_PREVIEW_TOKENS.values()):
        tok.cancel()
    if _SHARED_JAGGED_PREVIEW_POOL is not None and shiboken6.isValid(_SHARED_JAGGED_PREVIEW_POOL):
        _SHARED_JAGGED_PREVIEW_POOL.clear()
        _SHARED_JAGGED_PREVIEW_POOL.waitForDone(timeout_ms)

_BG_GREEN = QColor("#e6f4ea")
_BG_YELLOW = QColor("#fff8e1")
_BG_RED = QColor("#fce8e6")
_FG_GREEN = QColor("#137333")
_FG_YELLOW = QColor("#8a5300")
_FG_RED = QColor("#b3261e")
_FG_MUTED = QColor("#5f6368")

_MAX_TOOLTIP_COLS = 40
_MAX_TOOLTIP_CELL_LEN = 160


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


def _truncate_tooltip_cell(cell: str) -> str:
    clean = cell.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "↵")
    if len(clean) > _MAX_TOOLTIP_CELL_LEN:
        return clean[: _MAX_TOOLTIP_CELL_LEN - 1] + "…"
    return clean


def _format_aligned_row_tooltip(headers: Sequence[str], row: Sequence[str]) -> str:
    """Format a row vertically aligned against column headers for easy visual inspection."""
    lines: list[str] = []
    n_headers = len(headers)
    limit = min(len(row), _MAX_TOOLTIP_COLS)
    for idx in range(limit):
        val = _truncate_tooltip_cell(row[idx])
        if idx < n_headers:
            label = f"{excel_col_name(idx)} ({headers[idx]})"
        else:
            label = t("dialogs.jagged_repair.tooltip_extra_field", idx=idx - n_headers + 1)
        lines.append(f"{label}: {val}")
    if len(row) > limit:
        lines.append("…")
    return "\n".join(lines)


def _format_aligned_rows_tooltip(
    headers: Sequence[str], start_line: int, rows: Sequence[Sequence[str]]
) -> str:
    if len(rows) == 1:
        return _format_aligned_row_tooltip(headers, rows[0])
    blocks: list[str] = []
    for offset, row in enumerate(rows[:4]):
        blocks.append(t("dialogs.jagged_repair.tooltip_row_header", line=start_line + offset))
        blocks.append(_format_aligned_row_tooltip(headers, row))
    if len(rows) > 4:
        blocks.append("…")
    return "\n".join(blocks)


class RawCsvInspectorDialog(QDialog):
    """Lightweight monospace raw-text popup reading <=64 KB via O(1) seek in a background pool."""

    def __init__(
        self,
        import_cfg: CsvImportConfig,
        *,
        source_line: int,
        start_byte_offset: int | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._import_cfg = import_cfg
        self._source_line = source_line
        self._start_byte_offset = start_byte_offset
        self._closed = False
        self._cancel_token = CancelToken()
        self._active_workers: list[TaskWorker] = []

        self.setWindowTitle(t("dialogs.jagged_repair.raw_inspector_title", line=source_line))
        self.resize(780, 420)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        self.info_label = QLabel(t("dialogs.jagged_repair.raw_inspector_loading"), self)
        self.info_label.setTextFormat(Qt.TextFormat.PlainText)
        self.info_label.setWordWrap(True)
        self.info_label.setStyleSheet("QLabel { color: #3c4043; font-size: 11px; }")
        layout.addWidget(self.info_label)

        self.text_edit = QPlainTextEdit(self)
        self.text_edit.setReadOnly(True)
        self.text_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.text_edit.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        layout.addWidget(self.text_edit, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton(t("common.close"), self)
        close_btn.setDefault(True)
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

        self._load_async()

    def _load_async(self) -> None:
        tok = self._cancel_token
        cfg = self._import_cfg
        line_no = self._source_line
        byte_off = self._start_byte_offset

        worker = TaskWorker(
            lambda cancel_t, _prog: read_raw_csv_snippet(
                cfg,
                source_line=line_no,
                start_byte_offset=byte_off,
                max_bytes=RAW_SNIPPET_MAX_BYTES,
                cancel=cancel_t,
            ),
            cancel_token=tok,
        )
        self._active_workers.append(worker)

        def _cleanup() -> None:
            if worker in self._active_workers:
                self._active_workers.remove(worker)

        def _on_ok(payload: object) -> None:
            _cleanup()
            if not shiboken6.isValid(self) or self._closed:
                return
            if isinstance(payload, RawCsvSnippet):
                trunc_txt = (
                    t("dialogs.jagged_repair.raw_inspector_truncated")
                    if payload.truncated
                    else ""
                )
                self.info_label.setText(
                    t(
                        "dialogs.jagged_repair.raw_inspector_info",
                        offset=payload.start_byte_offset,
                        bytes=payload.bytes_read,
                        trunc=trunc_txt,
                    )
                )
                self.text_edit.setPlainText(payload.visible_text)

        def _on_fail(err: str) -> None:
            _cleanup()
            if not shiboken6.isValid(self) or self._closed:
                return
            self.info_label.setText(t("dialogs.jagged_repair.raw_inspector_error", error=err))

        worker.signals.finished.connect(_on_ok, Qt.ConnectionType.QueuedConnection)
        worker.signals.cancelled.connect(_cleanup, Qt.ConnectionType.QueuedConnection)
        worker.signals.failed.connect(_on_fail, Qt.ConnectionType.QueuedConnection)
        _get_jagged_preview_pool().start(worker)

    def done(self, result: int) -> None:
        self._closed = True
        self._cancel_token.cancel()
        super().done(result)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._closed = True
        self._cancel_token.cancel()
        super().closeEvent(event)


class JaggedRepairDialog(QDialog):
    """Weg 2 dialog: structural CSV repair with reference sample preview, rules & live preview."""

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
        self._rendered_clean_samples: tuple[tuple[int, tuple[str, ...]], ...] | None = None
        self._column_sample_summaries: tuple[ColumnSampleSummary, ...] = ()
        self._row_date_hints: list[str | None] = []
        self._preview_items: tuple[JaggedPreviewItem, ...] = ()
        self._preview_pool = _get_jagged_preview_pool()
        self._preview_generation: int = 0
        self._active_cancel_token: CancelToken | None = None
        self._active_workers: list[TaskWorker] = []
        self._updating_ui = False
        self._closed = False

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(PREVIEW_DEBOUNCE_MS)
        self._refresh_timer.timeout.connect(self.start_async_preview)

        self.setWindowTitle(t("dialogs.jagged_repair.title", name=import_cfg.path.name))
        self._apply_screen_aware_geometry()

        self._build_ui()
        self._init_from_file(initial_repair_cfg)

    def _apply_screen_aware_geometry(self) -> None:
        """Size dialog so bottom Import/Cancel buttons always stay reachable at 125–150% DPI."""
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            avail_w, avail_h = avail.width(), avail.height()
        else:
            avail_w, avail_h = 1280, 860
        min_w = min(820, max(620, avail_w - 60))
        min_h = min(520, max(360, avail_h - 80))
        init_w = min(1180, max(min_w, avail_w - 80))
        init_h = min(820, max(min_h, int(avail_h * 0.85)))
        self.setMinimumSize(min_w, min_h)
        self.resize(init_w, init_h)

    @property
    def last_preview(self) -> JaggedPreviewResult | None:
        return self._last_preview

    @property
    def raw_cache(self) -> RawCsvPreviewCache | None:
        return self._raw_cache

    @property
    def column_sample_summaries(self) -> tuple[ColumnSampleSummary, ...]:
        return self._column_sample_summaries

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(8)

        # Scrollable main content area so Import / Cancel remain anchored at the bottom
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        scroll_host = QWidget(self.scroll_area)
        content_layout = QVBoxLayout(scroll_host)
        content_layout.setContentsMargins(0, 0, 4, 0)
        content_layout.setSpacing(8)

        # Compact file metadata
        self.header_info_label = QLabel("", scroll_host)
        self.header_info_label.setWordWrap(True)
        content_layout.addWidget(self.header_info_label)

        # Resizable 3-section workflow splitter
        self.main_splitter = QSplitter(Qt.Orientation.Vertical, scroll_host)
        self.main_splitter.setChildrenCollapsible(False)

        # ------------------------------------------------------------------
        # Section 1: Scrollable Reference Preview of Regular-Width Rows
        # ------------------------------------------------------------------
        self.clean_samples_group = QGroupBox(
            t("dialogs.jagged_repair.clean_samples_group"), self.main_splitter
        )
        clean_layout = QVBoxLayout(self.clean_samples_group)
        clean_layout.setSpacing(4)

        self.clean_samples_table = QTableWidget(0, 0, self.clean_samples_group)
        self.clean_samples_table.setMinimumHeight(110)
        self.clean_samples_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.clean_samples_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.clean_samples_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.clean_samples_table.setAlternatingRowColors(True)
        self.clean_samples_table.setWordWrap(False)
        self.clean_samples_table.setHorizontalScrollMode(
            QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self.clean_samples_table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        cv_hdr = self.clean_samples_table.verticalHeader()
        cv_hdr.setVisible(False)
        cv_hdr.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        cv_hdr.setDefaultSectionSize(24)
        ch_hdr = self.clean_samples_table.horizontalHeader()
        ch_hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        ch_hdr.setStretchLastSection(False)
        ch_hdr.sectionClicked.connect(self._on_clean_sample_header_clicked)
        self.clean_samples_table.cellClicked.connect(self._on_clean_sample_cell_clicked)
        clean_layout.addWidget(self.clean_samples_table, 1)
        self.main_splitter.addWidget(self.clean_samples_group)

        # ------------------------------------------------------------------
        # Section 2: Column Rules (with Typical Values) + Collapsible Options
        # ------------------------------------------------------------------
        self.rules_group = QGroupBox(t("dialogs.jagged_repair.rules_group"), self.main_splitter)
        rules_layout = QVBoxLayout(self.rules_group)
        rules_layout.setSpacing(6)

        self.rules_table = QTableWidget(0, 7, self.rules_group)
        self.rules_table.setMinimumHeight(130)
        self.rules_table.setHorizontalHeaderLabels(
            [
                t("dialogs.jagged_repair.col_column"),
                t("dialogs.jagged_repair.col_freetext"),
                t("dialogs.jagged_repair.col_anchor"),
                t("dialogs.jagged_repair.col_param"),
                t("dialogs.jagged_repair.col_allow_empty"),
                t("dialogs.jagged_repair.col_validation"),
                t("dialogs.jagged_repair.col_examples"),
            ]
        )
        ae_hdr_item = self.rules_table.horizontalHeaderItem(4)
        if ae_hdr_item is not None:
            ae_hdr_item.setToolTip(
                safe_tooltip(t("dialogs.jagged_repair.col_allow_empty_tooltip"))
            )
        self.rules_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.rules_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.rules_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.rules_table.setAlternatingRowColors(True)
        self.rules_table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.rules_table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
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
        rh_hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.Interactive)
        self.rules_table.setColumnWidth(0, 155)
        self.rules_table.setColumnWidth(1, 68)
        self.rules_table.setColumnWidth(2, 155)
        self.rules_table.setColumnWidth(4, 108)
        self.rules_table.setColumnWidth(5, 130)
        self.rules_table.setColumnWidth(6, 220)
        rules_layout.addWidget(self.rules_table, 1)

        # Collapsible Advanced Repair Options inside Section 2
        self.advanced_options_toggle = QPushButton(
            t("dialogs.jagged_repair.advanced_options_show"), self.rules_group
        )
        self.advanced_options_toggle.setCheckable(True)
        self.advanced_options_toggle.setChecked(False)
        self.advanced_options_toggle.setFlat(True)
        self.advanced_options_toggle.setStyleSheet(
            "QPushButton { text-align: left; font-weight: bold; color: #3c4043; "
            "padding: 3px 4px; border: none; }"
            "QPushButton:hover { color: #1c4e80; }"
        )
        self.advanced_options_toggle.toggled.connect(self._on_advanced_options_toggled)
        rules_layout.addWidget(self.advanced_options_toggle)

        self.advanced_options_panel = QWidget(self.rules_group)
        adv_layout = QVBoxLayout(self.advanced_options_panel)
        adv_layout.setContentsMargins(12, 2, 4, 2)
        adv_layout.setSpacing(6)

        opts_row = QHBoxLayout()
        opts_row.addWidget(
            QLabel(t("dialogs.jagged_repair.joiner_label"), self.advanced_options_panel)
        )
        self.joiner_edit = QLineEdit(self._import_cfg.delimiter, self.advanced_options_panel)
        self.joiner_edit.setFixedWidth(56)
        self.joiner_edit.textChanged.connect(self._schedule_refresh)
        opts_row.addWidget(self.joiner_edit)

        opts_row.addSpacing(12)
        opts_row.addWidget(
            QLabel(t("dialogs.jagged_repair.lookahead_label"), self.advanced_options_panel)
        )
        self.lookahead_spin = QSpinBox(self.advanced_options_panel)
        self.lookahead_spin.setRange(0, 50)
        self.lookahead_spin.setValue(5)
        self.lookahead_spin.valueChanged.connect(self._schedule_refresh)
        opts_row.addWidget(self.lookahead_spin)

        opts_row.addSpacing(12)
        opts_row.addWidget(
            QLabel(t("dialogs.jagged_repair.ambiguity_label"), self.advanced_options_panel)
        )
        self.ambiguity_combo = QComboBox(self.advanced_options_panel)
        self.ambiguity_combo.addItem(
            t("dialogs.jagged_repair.ambiguity_leave"), "leave_unchanged"
        )
        self.ambiguity_combo.addItem(t("dialogs.jagged_repair.ambiguity_first"), "first_match")
        self.ambiguity_combo.currentIndexChanged.connect(self._schedule_refresh)
        opts_row.addWidget(self.ambiguity_combo)
        opts_row.addStretch(1)
        adv_layout.addLayout(opts_row)

        strategy_row = QHBoxLayout()
        strategy_row.addWidget(
            QLabel(t("dialogs.jagged_repair.strategy_label"), self.advanced_options_panel)
        )
        self.strategy_combo = QComboBox(self.advanced_options_panel)
        self.strategy_combo.addItem(t("dialogs.jagged_repair.strategy_auto"), "auto")
        self.strategy_combo.addItem(
            t("dialogs.jagged_repair.strategy_newlines_first"), "newlines_first"
        )
        self.strategy_combo.setEnabled(False)
        self.strategy_combo.currentIndexChanged.connect(self._schedule_refresh)
        strategy_row.addWidget(self.strategy_combo)

        strategy_row.addSpacing(8)
        self.strategy_hint_label = QLabel("", self.advanced_options_panel)
        self.strategy_hint_label.setStyleSheet("QLabel { color: #5f6368; font-size: 11px; }")
        self.strategy_hint_label.setWordWrap(True)
        strategy_row.addWidget(self.strategy_hint_label, 1)
        adv_layout.addLayout(strategy_row)

        quotes_row = QHBoxLayout()
        self.ignore_quotes_check = QCheckBox(
            t("dialogs.jagged_repair.ignore_quotes_label"), self.advanced_options_panel
        )
        self.ignore_quotes_check.setToolTip(
            safe_tooltip(t("dialogs.jagged_repair.ignore_quotes_tooltip"))
        )
        self.ignore_quotes_check.toggled.connect(self._on_ignore_quotes_toggled)
        quotes_row.addWidget(self.ignore_quotes_check)
        quotes_row.addStretch(1)
        adv_layout.addLayout(quotes_row)

        self.advanced_options_panel.setVisible(False)
        rules_layout.addWidget(self.advanced_options_panel)
        self.main_splitter.addWidget(self.rules_group)

        # ------------------------------------------------------------------
        # Section 3: Live Problem Preview (Traffic-Light Summary + Before -> After)
        # ------------------------------------------------------------------
        self.preview_group = QGroupBox(
            t("dialogs.jagged_repair.preview_group"), self.main_splitter
        )
        preview_layout = QVBoxLayout(self.preview_group)
        preview_layout.setSpacing(6)

        preview_bar = QHBoxLayout()
        self.summary_label = QLabel("", self.preview_group)
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet(
            "QLabel { font-weight: bold; padding: 5px 8px; background: #f4f6f8; "
            "border-radius: 4px; }"
        )
        preview_bar.addWidget(self.summary_label, 1)

        preview_bar.addSpacing(8)
        preview_bar.addWidget(
            QLabel(t("dialogs.jagged_repair.preview_rows_label"), self.preview_group)
        )
        self.preview_rows_spin = QSpinBox(self.preview_group)
        self.preview_rows_spin.setRange(PREVIEW_MIN_SCAN_ROWS, PREVIEW_MAX_SCAN_ROWS)
        self.preview_rows_spin.setSingleStep(1_000)
        self.preview_rows_spin.setValue(PREVIEW_DEFAULT_SCAN_ROWS)
        self.preview_rows_spin.setKeyboardTracking(False)
        self.preview_rows_spin.setToolTip(t("dialogs.jagged_repair.preview_rows_tooltip"))
        self.preview_rows_spin.valueChanged.connect(self._schedule_refresh)
        preview_bar.addWidget(self.preview_rows_spin)

        preview_bar.addSpacing(6)
        self.live_preview_check = QCheckBox(
            t("dialogs.jagged_repair.live_preview_label"), self.preview_group
        )
        self.live_preview_check.setChecked(True)
        self.live_preview_check.setToolTip(t("dialogs.jagged_repair.live_preview_tooltip"))
        self.live_preview_check.toggled.connect(self._on_live_preview_toggled)
        preview_bar.addWidget(self.live_preview_check)

        preview_bar.addSpacing(6)
        self.refresh_button = QPushButton(
            t("dialogs.jagged_repair.refresh_btn"), self.preview_group
        )
        self.refresh_button.clicked.connect(self.start_async_preview)
        preview_bar.addWidget(self.refresh_button)

        preview_bar.addSpacing(6)
        self.inspect_raw_button = QPushButton(
            t("dialogs.jagged_repair.inspect_raw_btn"), self.preview_group
        )
        self.inspect_raw_button.setToolTip(
            safe_tooltip(t("dialogs.jagged_repair.inspect_raw_tooltip"))
        )
        self.inspect_raw_button.setEnabled(False)
        self.inspect_raw_button.clicked.connect(self.open_raw_inspector_for_selected)
        preview_bar.addWidget(self.inspect_raw_button)
        preview_layout.addLayout(preview_bar)

        # Contextual warning: free-text set without any anchor column
        self.no_anchor_warning_label = QLabel(
            t("dialogs.jagged_repair.no_anchor_warning"), self.preview_group
        )
        self.no_anchor_warning_label.setTextFormat(Qt.TextFormat.PlainText)
        self.no_anchor_warning_label.setWordWrap(True)
        self.no_anchor_warning_label.setStyleSheet(
            "QLabel { color: #8a5300; background: #fff8e1; border: 1px solid #f0c36d; "
            "padding: 4px 8px; border-radius: 4px; font-size: 11px; }"
        )
        self.no_anchor_warning_label.setVisible(False)
        preview_layout.addWidget(self.no_anchor_warning_label)

        # Contextual hint: unresolved lines after clean rows (last col = freetext) -> newlines_first
        self.newlines_first_hint_widget = QWidget(self.preview_group)
        nf_hint_row = QHBoxLayout(self.newlines_first_hint_widget)
        nf_hint_row.setContentsMargins(8, 4, 8, 4)
        nf_hint_row.setSpacing(8)
        self.newlines_first_hint_label = QLabel(
            t("dialogs.jagged_repair.newlines_first_hint"), self.newlines_first_hint_widget
        )
        self.newlines_first_hint_label.setTextFormat(Qt.TextFormat.PlainText)
        self.newlines_first_hint_label.setWordWrap(True)
        self.newlines_first_hint_label.setStyleSheet(
            "QLabel { color: #1c4e80; font-size: 11px; }"
        )
        self.enable_newlines_first_btn = QPushButton(
            t("dialogs.jagged_repair.newlines_first_enable_btn"),
            self.newlines_first_hint_widget,
        )
        self.enable_newlines_first_btn.clicked.connect(self._activate_newlines_first_from_hint)
        nf_hint_row.addWidget(self.newlines_first_hint_label, 1)
        nf_hint_row.addWidget(self.enable_newlines_first_btn)
        self.newlines_first_hint_widget.setStyleSheet(
            "QWidget { background: #e8f1fa; border: 1px solid #b6d4f2; border-radius: 4px; }"
        )
        self.newlines_first_hint_widget.setVisible(False)
        preview_layout.addWidget(self.newlines_first_hint_widget)

        # Contextual hint: unclosed quote or suspicious multi-line cell -> ignore_quotes opt-in
        self.unclosed_quote_hint_widget = QWidget(self.preview_group)
        uq_hint_row = QHBoxLayout(self.unclosed_quote_hint_widget)
        uq_hint_row.setContentsMargins(8, 4, 8, 4)
        uq_hint_row.setSpacing(8)
        self.unclosed_quote_hint_label = QLabel(
            t("dialogs.jagged_repair.unclosed_quote_hint"), self.unclosed_quote_hint_widget
        )
        self.unclosed_quote_hint_label.setTextFormat(Qt.TextFormat.PlainText)
        self.unclosed_quote_hint_label.setWordWrap(True)
        self.unclosed_quote_hint_label.setStyleSheet(
            "QLabel { color: #8a5300; font-size: 11px; }"
        )
        self.enable_ignore_quotes_btn = QPushButton(
            t("dialogs.jagged_repair.ignore_quotes_enable_btn"),
            self.unclosed_quote_hint_widget,
        )
        self.enable_ignore_quotes_btn.clicked.connect(self._activate_ignore_quotes_from_hint)
        uq_hint_row.addWidget(self.unclosed_quote_hint_label, 1)
        uq_hint_row.addWidget(self.enable_ignore_quotes_btn)
        self.unclosed_quote_hint_widget.setStyleSheet(
            "QWidget { background: #fff8e1; border: 1px solid #f0c36d; border-radius: 4px; }"
        )
        self.unclosed_quote_hint_widget.setVisible(False)
        preview_layout.addWidget(self.unclosed_quote_hint_widget)

        self.preview_table = QTableWidget(0, 5, self.preview_group)
        self.preview_table.setMinimumHeight(130)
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
        self.preview_table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.preview_table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        pv_hdr = self.preview_table.verticalHeader()
        pv_hdr.setVisible(False)
        pv_hdr.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        pv_hdr.setDefaultSectionSize(28)
        ph_hdr = self.preview_table.horizontalHeader()
        ph_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        ph_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        ph_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        ph_hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        ph_hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Interactive)
        self.preview_table.setColumnWidth(0, 74)
        self.preview_table.setColumnWidth(1, 132)
        self.preview_table.setColumnWidth(4, 180)
        self.preview_table.cellDoubleClicked.connect(self._on_preview_row_double_clicked)
        preview_layout.addWidget(self.preview_table, 1)
        self.main_splitter.addWidget(self.preview_group)

        self.main_splitter.setStretchFactor(0, 1)
        self.main_splitter.setStretchFactor(1, 2)
        self.main_splitter.setStretchFactor(2, 2)
        self.main_splitter.setSizes([180, 245, 255])
        content_layout.addWidget(self.main_splitter, 1)

        self.scroll_area.setWidget(scroll_host)
        root.addWidget(self.scroll_area, 1)

        # Fixed bottom footer (outside QScrollArea): optional status columns + Import / Cancel
        footer_box = QVBoxLayout()
        footer_box.setSpacing(4)

        self.status_cols_frame = QWidget(self)
        sc_layout = QVBoxLayout(self.status_cols_frame)
        sc_layout.setContentsMargins(6, 4, 6, 4)
        sc_layout.setSpacing(2)
        self.include_status_cols_check = QCheckBox(
            t("dialogs.jagged_repair.include_status_cols_label"), self.status_cols_frame
        )
        self.include_status_cols_check.setToolTip(
            safe_tooltip(t("dialogs.jagged_repair.include_status_cols_tooltip"))
        )
        self.include_status_cols_check.toggled.connect(self._on_status_cols_toggled)
        sc_layout.addWidget(self.include_status_cols_check)

        self.status_cols_hint_label = QLabel(
            t("dialogs.jagged_repair.include_status_cols_hint"), self.status_cols_frame
        )
        self.status_cols_hint_label.setTextFormat(Qt.TextFormat.PlainText)
        self.status_cols_hint_label.setWordWrap(True)
        self.status_cols_hint_label.setStyleSheet(
            "QLabel { color: #5f6368; font-size: 11px; padding-left: 20px; }"
        )
        self.status_cols_hint_label.setVisible(False)
        sc_layout.addWidget(self.status_cols_hint_label)
        footer_box.addWidget(self.status_cols_frame)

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
        footer_box.addWidget(buttons)
        root.addLayout(footer_box)

    def _on_status_cols_toggled(self, checked: bool) -> None:
        self.status_cols_hint_label.setVisible(checked)

    def _activate_newlines_first_from_hint(self) -> None:
        self.advanced_options_toggle.setChecked(True)
        self.set_repair_strategy("newlines_first", refresh=False)
        self.start_async_preview()

    def _on_ignore_quotes_toggled(self, _checked: bool) -> None:
        self._raw_cache = None
        self._rendered_clean_samples = None
        self._column_sample_summaries = ()
        if not self._updating_ui:
            self._schedule_refresh()

    def _activate_ignore_quotes_from_hint(self) -> None:
        self.advanced_options_toggle.setChecked(True)
        self.set_ignore_quotes(True, refresh=False)
        self.start_async_preview()

    def _selected_preview_item(self) -> JaggedPreviewItem | None:
        if not self._preview_items:
            return None
        row = self.preview_table.currentRow()
        if 0 <= row < len(self._preview_items):
            return self._preview_items[row]
        return self._preview_items[0]

    def _on_preview_row_double_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._preview_items):
            self.open_raw_inspector(self._preview_items[row].source_line)

    def open_raw_inspector_for_selected(self) -> None:
        item = self._selected_preview_item()
        if item is not None:
            self.open_raw_inspector(item.source_line)

    def open_raw_inspector(self, source_line: int) -> None:
        """Open the lightweight O(1)-seek raw-text popup for `source_line`."""
        byte_off = (
            self._raw_cache.byte_offset_for_line(source_line)
            if self._raw_cache is not None
            else None
        )
        if source_line > 1 and byte_off is None:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Information)
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.setWindowTitle(t("dialogs.jagged_repair.raw_inspector_title", line=source_line))
            box.setText(t("dialogs.jagged_repair.raw_inspector_out_of_window", line=source_line))
            box.exec()
            return
        dlg = RawCsvInspectorDialog(
            self._import_cfg,
            source_line=source_line,
            start_byte_offset=byte_off,
            parent=self,
        )
        try:
            dlg.exec()
        finally:
            dlg.deleteLater()

    def _on_advanced_options_toggled(self, expanded: bool) -> None:
        self.advanced_options_panel.setVisible(expanded)
        self.advanced_options_toggle.setText(
            t("dialogs.jagged_repair.advanced_options_hide")
            if expanded
            else t("dialogs.jagged_repair.advanced_options_show")
        )

    def _focus_rule_for_column(self, col_idx: int) -> None:
        if 0 <= col_idx < self.rules_table.rowCount():
            self.rules_table.selectRow(col_idx)
            item = self.rules_table.item(col_idx, 0)
            if item is not None:
                self.rules_table.scrollToItem(
                    item, QAbstractItemView.ScrollHint.PositionAtCenter
                )

    def _on_clean_sample_header_clicked(self, logical_idx: int) -> None:
        if logical_idx >= 1:
            self._focus_rule_for_column(logical_idx - 1)

    def _on_clean_sample_cell_clicked(self, _row: int, col: int) -> None:
        if col >= 1:
            self._focus_rule_for_column(col - 1)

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
            self.include_status_cols_check.setChecked(bool(base_cfg.include_repair_status_cols))
            self.status_cols_hint_label.setVisible(bool(base_cfg.include_repair_status_cols))
            self.ignore_quotes_check.setChecked(bool(base_cfg.ignore_quotes))
            self._populate_rules_table(base_cfg)
            self._sync_strategy_control()
            if self.strategy_combo.isEnabled():
                strat_idx = self.strategy_combo.findData(base_cfg.repair_strategy)
                if strat_idx >= 0:
                    self.strategy_combo.setCurrentIndex(strat_idx)

            # Auto-expand advanced options if caller supplied non-default settings
            has_custom_advanced = (
                (base_cfg.joiner is not None and base_cfg.joiner != self._import_cfg.delimiter)
                or base_cfg.max_lookahead != 5
                or base_cfg.ambiguity_policy != "leave_unchanged"
                or base_cfg.repair_strategy != "auto"
                or base_cfg.ignore_quotes
            )
            if has_custom_advanced:
                self.advanced_options_toggle.setChecked(True)
        finally:
            self._updating_ui = False

        self._configure_clean_samples_headers()
        self.start_async_preview()

    def _configure_clean_samples_headers(self) -> None:
        """Initialize columns of the unaffected reference rows table without expensive resizing."""
        n_cols = len(self._headers)
        self.clean_samples_table.setUpdatesEnabled(False)
        try:
            self.clean_samples_table.setColumnCount(n_cols + 1 if n_cols > 0 else 0)
            if n_cols > 0:
                labels = [t("dialogs.jagged_repair.clean_samples_col_line")] + [
                    f"{excel_col_name(i)}: {name}" for i, name in enumerate(self._headers)
                ]
                self.clean_samples_table.setHorizontalHeaderLabels(labels)
                self.clean_samples_table.setColumnWidth(0, 68)
                for col_i in range(1, n_cols + 1):
                    self.clean_samples_table.setColumnWidth(col_i, 140)
        finally:
            self.clean_samples_table.setUpdatesEnabled(True)

    def _apply_clean_samples(
        self, samples: tuple[tuple[int, tuple[str, ...]], ...]
    ) -> None:
        """Populate the scrollable reference sample table and per-column typical value summaries."""
        if self._rendered_clean_samples == samples:
            return
        self._rendered_clean_samples = samples
        summaries = summarize_clean_sample_columns(self._headers, samples)
        self._column_sample_summaries = summaries

        n_cols = len(self._headers)
        if not samples or n_cols == 0:
            self.clean_samples_table.setRowCount(0)
        else:
            self.clean_samples_table.setUpdatesEnabled(False)
            try:
                if self.clean_samples_table.columnCount() != n_cols + 1:
                    self._configure_clean_samples_headers()
                self.clean_samples_table.setRowCount(len(samples))
                muted_brush = QBrush(_FG_MUTED)
                for r_idx, (line_no, cells) in enumerate(samples):
                    line_item = QTableWidgetItem(str(line_no))
                    line_item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                    line_item.setForeground(muted_brush)
                    self.clean_samples_table.setItem(r_idx, 0, line_item)

                    for c_idx in range(min(n_cols, len(cells))):
                        raw_val = cells[c_idx]
                        disp_val = raw_val.replace("\r\n", "\n").replace("\r", "\n").replace(
                            "\n", "↵"
                        )
                        cell_item = QTableWidgetItem(disp_val)
                        if disp_val:
                            cell_item.setToolTip(safe_tooltip(disp_val))
                        self.clean_samples_table.setItem(r_idx, c_idx + 1, cell_item)
            finally:
                self.clean_samples_table.setUpdatesEnabled(True)

        # Update column 6 ('Typical Values') in rules_table
        self.rules_table.setUpdatesEnabled(False)
        try:
            muted_brush = QBrush(_FG_MUTED)
            for summary in summaries:
                if summary.col_idx >= self.rules_table.rowCount():
                    continue
                if summary.total_sample_rows == 0:
                    text = "—"
                    tip = ""
                elif not summary.examples:
                    text = t("dialogs.jagged_repair.examples_empty")
                    tip = t(
                        "dialogs.jagged_repair.examples_tooltip_empty",
                        total=summary.total_sample_rows,
                    )
                else:
                    shown = list(summary.examples[:3])
                    text = ", ".join(shown)
                    if len(summary.examples) > 3:
                        text += ", …"
                    header_line = t(
                        "dialogs.jagged_repair.examples_tooltip_header",
                        filled=summary.non_empty_count,
                        total=summary.total_sample_rows,
                    )
                    tip = header_line + "\n" + "\n".join(f"• {ex}" for ex in summary.examples)
                ex_item = self.rules_table.item(summary.col_idx, 6)
                if ex_item is None:
                    ex_item = QTableWidgetItem(text)
                    self.rules_table.setItem(summary.col_idx, 6, ex_item)
                else:
                    ex_item.setText(text)
                ex_item.setForeground(muted_brush)
                ex_item.setToolTip(safe_tooltip(tip))
        finally:
            self.rules_table.setUpdatesEnabled(True)

        # Refresh row validation hints (e.g. empty-in-sample notice for active anchors)
        for col_idx in range(len(self._headers)):
            self._update_row_validation(col_idx)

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
            self._row_date_hints = [None] * len(self._headers)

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
                if rule.anchor_kind in ("starts_with", "value_list", "regex"):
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
                ae_cb.setToolTip(
                    safe_tooltip(t("dialogs.jagged_repair.col_allow_empty_tooltip"))
                )
                ae_cb.toggled.connect(lambda _chk, c=col_idx: self._on_allow_empty_toggled(c))
                self.rules_table.setCellWidget(col_idx, 4, ae_wrap)
                self._allow_empty_checks.append(ae_cb)

                # Col 5: Validation status label
                val_lbl = QLabel("", self.rules_table)
                val_lbl.setTextFormat(Qt.TextFormat.PlainText)
                val_lbl.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                self.rules_table.setCellWidget(col_idx, 5, val_lbl)
                self._validation_labels.append(val_lbl)

                # Col 6: Typical values summary placeholder (populated once reference rows load)
                ex_item = QTableWidgetItem(t("dialogs.jagged_repair.examples_loading"))
                ex_item.setForeground(QBrush(_FG_MUTED))
                self.rules_table.setItem(col_idx, 6, ex_item)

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
        elif kind == "starts_with":
            text_edit.setPlaceholderText(t("dialogs.jagged_repair.param_placeholder_starts_with"))
            stack.setCurrentIndex(2)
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

    def _on_allow_empty_toggled(self, col_idx: int) -> None:
        self._update_row_validation(col_idx)
        if not self._updating_ui:
            self._schedule_refresh()

    def _collect_regular_column_values(self, col_idx: int) -> list[str]:
        """Collect non-empty M == N values for `col_idx` from the 25k preview cache (or samples)."""
        n_cols = len(self._headers)
        if n_cols <= 0 or not (0 <= col_idx < n_cols):
            return []
        vals: list[str] = []
        if self._raw_cache is not None and self._raw_cache.rows:
            for row in self._raw_cache.rows:
                if len(row) == n_cols:
                    cell = row[col_idx].strip()
                    if cell:
                        vals.append(cell)
        if not vals and self._rendered_clean_samples:
            for _ln, row_t in self._rendered_clean_samples:
                if len(row_t) == n_cols:
                    cell = row_t[col_idx].strip()
                    if cell:
                        vals.append(cell)
        return vals

    def _try_autorecognize_date_format(self, col_idx: int) -> None:
        """Auto-select a 100%-matching date preset on manual choice, or flag ambiguity."""
        vals = self._collect_regular_column_values(col_idx)
        det = detect_column_date_format(vals)
        if det.matched_pattern is not None:
            self._row_date_hints[col_idx] = None
            combo = self._date_combos[col_idx]
            prev_upd = self._updating_ui
            self._updating_ui = True
            try:
                idx = combo.findData(det.matched_pattern)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
                else:
                    combo.setCurrentText(det.matched_pattern)
            finally:
                self._updating_ui = prev_upd
        elif det.ambiguous_patterns:
            pats = ", ".join(det.ambiguous_patterns)
            self._row_date_hints[col_idx] = t(
                "dialogs.jagged_repair.date_ambiguous_tooltip", patterns=pats
            )
        else:
            self._row_date_hints[col_idx] = None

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
            lbl.setToolTip(safe_tooltip(err))
            if prev_state != new_state:
                lbl.setStyleSheet("QLabel { color: #b3261e; font-weight: bold; }")
                text_edit.setStyleSheet("QLineEdit { border: 1px solid #b3261e; }")
                if col_idx < len(self._row_val_states):
                    self._row_val_states[col_idx] = new_state
            if col_idx < len(self._row_errors):
                self._row_errors[col_idx] = err
            return err

        if pat_src is not None:
            date_hint = (
                self._row_date_hints[col_idx]
                if (rule.anchor_kind == "date_time" and col_idx < len(self._row_date_hints))
                else None
            )
            sample_summary = (
                self._column_sample_summaries[col_idx]
                if col_idx < len(self._column_sample_summaries)
                else None
            )
            has_empty_in_sample = (
                sample_summary is not None
                and sample_summary.total_sample_rows > 0
                and sample_summary.non_empty_count < sample_summary.total_sample_rows
                and rule.anchor_kind not in ("none", "not_empty")
                and not rule.allow_empty
            )
            base_tip = t("dialogs.jagged_repair.regex_tooltip", pattern=pat_src)
            if date_hint is not None:
                new_state = "warn_date"
                lbl.setText(t("dialogs.jagged_repair.date_ambiguous_short"))
                lbl.setToolTip(safe_tooltip(f"{date_hint}\n{base_tip}"))
                if prev_state != new_state:
                    if prev_state == "err":
                        text_edit.setStyleSheet("")
                    lbl.setStyleSheet("QLabel { color: #8a5300; font-weight: bold; }")
                    if col_idx < len(self._row_val_states):
                        self._row_val_states[col_idx] = new_state
            elif has_empty_in_sample and sample_summary is not None:
                new_state = "warn_empty"
                empty_cnt = sample_summary.total_sample_rows - sample_summary.non_empty_count
                empty_tip = t(
                    "dialogs.jagged_repair.valid_ok_has_empty_tooltip",
                    empty=empty_cnt,
                    total=sample_summary.total_sample_rows,
                )
                lbl.setText(t("dialogs.jagged_repair.valid_ok_has_empty"))
                lbl.setToolTip(safe_tooltip(f"{empty_tip}\n{base_tip}"))
                if prev_state != new_state:
                    if prev_state == "err":
                        text_edit.setStyleSheet("")
                    lbl.setStyleSheet("QLabel { color: #8a5300; }")
                    if col_idx < len(self._row_val_states):
                        self._row_val_states[col_idx] = new_state
            else:
                new_state = "ok"
                lbl.setText(t("dialogs.jagged_repair.valid_ok"))
                lbl.setToolTip(safe_tooltip(base_tip))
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
        kind: AnchorRuleKind = self._anchor_combos[col_idx].currentData() or "none"
        if col_idx < len(self._row_date_hints):
            self._row_date_hints[col_idx] = None
        if not self._updating_ui and kind == "date_time":
            self._try_autorecognize_date_format(col_idx)
        self._sync_param_widget_for_row(col_idx)
        self._sync_strategy_control()
        if not self._updating_ui:
            self._schedule_refresh()

    def _on_param_changed(self, col_idx: int) -> None:
        if not self._updating_ui and col_idx < len(self._row_date_hints):
            # User explicitly chose/edited a date format -> clear ambiguity warning
            self._row_date_hints[col_idx] = None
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
        _ACTIVE_JAGGED_PREVIEW_TOKENS[id(tok)] = tok

        def _task(
            cancel_tok: CancelToken, _progress: object
        ) -> tuple[RawCsvPreviewCache, JaggedPreviewResult]:
            cache = existing_cache
            if (
                cache is None
                or cache.ignore_quotes != cfg.ignore_quotes
                or (
                    cfg.expected_col_count is not None
                    and len(cache.headers) != cfg.expected_col_count
                )
            ):
                cache = load_raw_csv_preview_cache(
                    import_cfg,
                    max_cache_rows=PREVIEW_CACHE_MAX_ROWS,
                    expected_col_count=cfg.expected_col_count,
                    ignore_quotes=cfg.ignore_quotes,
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
            _ACTIVE_JAGGED_PREVIEW_TOKENS.pop(id(tok), None)
            if worker in self._active_workers:
                self._active_workers.remove(worker)
            if self._active_cancel_token is tok:
                self._active_cancel_token = None

        def _on_finished(payload: object) -> None:
            _cleanup()
            if not shiboken6.isValid(self) or self._closed:
                return
            if not isinstance(payload, tuple) or len(payload) != 2:
                return
            cache, res = payload
            if (
                isinstance(cache, RawCsvPreviewCache)
                and cache.ignore_quotes == self.ignore_quotes_check.isChecked()
                and (
                    self._raw_cache is None
                    or self._raw_cache.ignore_quotes != cache.ignore_quotes
                )
            ):
                self._raw_cache = cache
                self._apply_clean_samples(cache.clean_sample_rows)
            if gen != self._preview_generation:
                return
            if isinstance(res, JaggedPreviewResult):
                self._apply_preview_result(res, error_count=0)

        def _on_cancelled() -> None:
            _cleanup()

        def _on_failed(err_msg: str) -> None:
            _cleanup()
            if not shiboken6.isValid(self) or self._closed or gen != self._preview_generation:
                return
            self.summary_label.setTextFormat(Qt.TextFormat.PlainText)
            self.summary_label.setText(err_msg)
            self.summary_label.setStyleSheet(
                "QLabel { font-weight: bold; color: #b3261e; background: #fce8e6; "
                "padding: 5px; border-radius: 4px; }"
            )

        worker.signals.finished.connect(_on_finished, Qt.ConnectionType.QueuedConnection)
        worker.signals.cancelled.connect(_on_cancelled, Qt.ConnectionType.QueuedConnection)
        worker.signals.failed.connect(_on_failed, Qt.ConnectionType.QueuedConnection)
        self._preview_pool.start(worker)

    def _apply_validation_error_summary(self, err_cnt: int) -> None:
        self._preview_items = ()
        self.inspect_raw_button.setEnabled(False)
        self.no_anchor_warning_label.setVisible(False)
        self.newlines_first_hint_widget.setVisible(False)
        self.status_cols_frame.setStyleSheet("")
        self.summary_label.setTextFormat(Qt.TextFormat.PlainText)
        self.summary_label.setText(t("dialogs.jagged_repair.summary_errors", count=err_cnt))
        self.summary_label.setStyleSheet(
            "QLabel { font-weight: bold; color: #b3261e; background: #fce8e6; "
            "padding: 5px; border-radius: 4px; }"
        )
        self.preview_table.setRowCount(0)

    def _teardown_preview_pool(self) -> None:
        self._closed = True
        self._cancel_active_preview()

    def done(self, result: int) -> None:
        self._teardown_preview_pool()
        super().done(result)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._teardown_preview_pool()
        super().closeEvent(event)

    def _build_rule_for_row(self, col_idx: int) -> ColumnRepairRule:
        kind: AnchorRuleKind = self._anchor_combos[col_idx].currentData() or "none"
        if kind == "date_time":
            param = self._selected_date_pattern(col_idx)
        elif kind in ("starts_with", "value_list", "regex"):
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

    def set_ignore_quotes(
        self,
        enabled: bool,
        *,
        refresh: bool = True,
    ) -> None:
        """Programmatically toggle `ignore_quotes`, invalidating the raw preview cache."""
        self._raw_cache = None
        self._rendered_clean_samples = None
        self._column_sample_summaries = ()
        self._updating_ui = True
        try:
            self.ignore_quotes_check.setChecked(bool(enabled))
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
            include_repair_status_cols=self.include_status_cols_check.isChecked(),
            ignore_quotes=self.ignore_quotes_check.isChecked(),
        )

    def refresh_preview(self) -> JaggedPreviewResult:
        """Synchronously re-evaluate the preview using the 25k RAM cache (used by tests/scripts)."""
        self._cancel_active_preview()
        error_count = self._validate_all_rows()
        cfg = self.get_repair_config()
        if (
            self._raw_cache is None
            or self._raw_cache.ignore_quotes != cfg.ignore_quotes
            or (
                cfg.expected_col_count is not None
                and len(self._raw_cache.headers) != cfg.expected_col_count
            )
        ):
            self._raw_cache = load_raw_csv_preview_cache(
                self._import_cfg,
                max_cache_rows=PREVIEW_CACHE_MAX_ROWS,
                expected_col_count=cfg.expected_col_count,
                ignore_quotes=cfg.ignore_quotes,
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

    def _update_contextual_hints(self, res: JaggedPreviewResult) -> None:
        s = res.summary
        has_any_freetext = any(cb.isChecked() for cb in self._freetext_checks)
        has_any_anchor = any(
            (cb.currentData() or "none") != "none" for cb in self._anchor_combos
        )
        self.no_anchor_warning_label.setVisible(has_any_freetext and not has_any_anchor)

        last_col_freetext = bool(self._freetext_checks) and self._freetext_checks[-1].isChecked()
        cur_strat: RepairStrategy = (
            self.strategy_combo.currentData() or "auto"
            if self.strategy_combo.isEnabled()
            else "auto"
        )
        show_nf_hint = (
            cur_strat == "auto"
            and self.strategy_combo.isEnabled()
            and last_col_freetext
            and s.clean_count > 0
            and s.unresolved_count > 0
        )
        self.newlines_first_hint_widget.setVisible(show_nf_hint)

        show_uq_hint = not self.ignore_quotes_check.isChecked() and (
            s.unclosed_quote_detected or s.suspicious_multiline_count > 0
        )
        self.unclosed_quote_hint_widget.setVisible(show_uq_hint)

        has_remaining_problems = (s.ambiguous_count + s.unresolved_count) > 0
        if has_remaining_problems:
            self.status_cols_frame.setStyleSheet(
                "QWidget { background: #fff8e1; border: 1px solid #f0c36d; border-radius: 4px; }"
            )
        else:
            self.status_cols_frame.setStyleSheet("")

    def _apply_preview_result(
        self, res: JaggedPreviewResult, *, error_count: int | None = None
    ) -> None:
        self._last_preview = res
        self._preview_items = res.items
        self.inspect_raw_button.setEnabled(bool(res.items))
        if res.clean_sample_rows or self._rendered_clean_samples is None:
            clean_rows = res.clean_sample_rows
            if not clean_rows and self._raw_cache is not None:
                clean_rows = self._raw_cache.clean_sample_rows
            self._apply_clean_samples(clean_rows)
        elif not res.clean_sample_rows and self._rendered_clean_samples:
            self._apply_clean_samples(())

        err_cnt = error_count if error_count is not None else len(res.rule_errors)

        if self.import_button is not None:
            self.import_button.setEnabled(err_cnt == 0 and len(self._headers) > 0)

        if err_cnt > 0:
            self.no_anchor_warning_label.setVisible(False)
            self.newlines_first_hint_widget.setVisible(False)
            self._apply_validation_error_summary(err_cnt)
            return

        self._update_contextual_hints(res)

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
            "QLabel { font-weight: bold; padding: 5px 8px; background: #f4f6f8; "
            "border-radius: 4px; }"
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

        self.preview_table.setUpdatesEnabled(False)
        try:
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
                before_tip = (
                    _format_aligned_rows_tooltip(self._headers, item.source_line, item.raw_rows)
                    if item.raw_rows
                    else before_str
                )
                if item.repaired_row is not None:
                    after_str = _format_single_row_preview(item.repaired_row)
                    after_tip = _format_aligned_row_tooltip(self._headers, item.repaired_row)
                elif item.alternative_rows:
                    after_str = " / ".join(
                        _format_single_row_preview(alt) for alt in item.alternative_rows[:2]
                    )
                    after_tip = after_str
                else:
                    after_str = t("dialogs.jagged_repair.unchanged_marker")
                    after_tip = after_str

                row_items = [
                    QTableWidgetItem(line_str),
                    QTableWidgetItem(status_text),
                    QTableWidgetItem(before_str),
                    QTableWidgetItem(after_str),
                    QTableWidgetItem(item.reason),
                ]
                tooltips = [
                    line_str,
                    status_text,
                    before_tip,
                    after_tip,
                    item.reason,
                ]
                bg_brush = QBrush(bg)
                fg_brush = QBrush(fg)
                for c_i, (cell_item, tip_text) in enumerate(zip(row_items, tooltips, strict=True)):
                    cell_item.setBackground(bg_brush)
                    if c_i == 1:
                        cell_item.setForeground(fg_brush)
                    cell_item.setToolTip(safe_tooltip(tip_text))
                    self.preview_table.setItem(r_idx, c_i, cell_item)
        finally:
            self.preview_table.setUpdatesEnabled(True)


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
