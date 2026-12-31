"""Character-error / mojibake repair dialog with async analysis and live before/after preview."""

from __future__ import annotations

from typing import TypeVar

import shiboken6
from PySide6.QtCore import QEvent, Qt, QThreadPool, QTimer
from PySide6.QtGui import QCloseEvent, QFont, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine._codecs import canonical_codec_name
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.mojibake import (
    CHARSET_PRESETS,
    SUPPORTED_ENCODINGS,
    MojibakeCandidate,
    MojibakeRepairConfig,
    NonAsciiSampleResult,
    clean_header_name,
    detect_mojibake_candidates,
    get_charset_preset_labels,
    get_encoding_display_labels,
    repair_value,
)
from csv_editor.engine.types import CancelToken, ColumnRef, ProgressCallback, excel_col_name
from csv_editor.i18n import t
from csv_editor.ui.workers import TaskWorker

_T = TypeVar("_T")

_TARGET_CHARS_DEBOUNCE_MS = 180
_MAX_PREVIEW_ROWS = 30
_MAX_PREVIEW_HEADERS = 6
_MAX_PREVIEW_UNCHANGED_WITH_CHANGES = 6
_MAX_PREVIEW_UNCHANGED_ONLY = 24

_INVISIBLE_REPLACEMENTS: dict[str, str] = {
    "\ufeff": "[BOM]",
    "\u00a0": "[NBSP]",
    "\u200b": "[ZWSP]",
    "\u200c": "[ZWNJ]",
    "\u200d": "[ZWJ]",
    "\u00ad": "[SHY]",
    "\u200e": "[LRM]",
    "\u200f": "[RLM]",
    "\t": "⇥",
}


def _is_string_col(col: ColumnRef) -> bool:
    dtype_s = str(col.dtype)
    return dtype_s in ("String", "Utf8") or "String" in dtype_s


def _is_default_text_col(col: ColumnRef) -> bool:
    return _is_string_col(col) and not col.is_date


def _format_preview_text(text: str) -> tuple[str, bool]:
    """Render invisible / control characters visibly for the preview table."""
    if not text:
        return "", False
    out: list[str] = []
    had_invisible = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\r":
            if i + 1 < n and text[i + 1] == "\n":
                i += 1
            out.append("↵")
            had_invisible = True
        elif ch == "\n":
            out.append("↵")
            had_invisible = True
        elif ch in _INVISIBLE_REPLACEMENTS:
            out.append(_INVISIBLE_REPLACEMENTS[ch])
            had_invisible = True
        else:
            code = ord(ch)
            if code < 32 or 0x7F <= code <= 0x9F:
                out.append(f"[0x{code:02X}]")
                had_invisible = True
            else:
                out.append(ch)
        i += 1
    return "".join(out), had_invisible


def _pick_representative(items: list[_T], limit: int) -> list[_T]:
    """Deterministically pick up to `limit` items spread evenly across `items`."""
    if limit <= 0 or not items:
        return []
    if len(items) <= limit:
        return list(items)
    if limit == 1:
        return [items[0]]
    last = len(items) - 1
    indices = [round(i * last / (limit - 1)) for i in range(limit)]
    seen: set[int] = set()
    picked: list[_T] = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            picked.append(items[idx])
    return picked


def _confidence_label(cand: MojibakeCandidate) -> str:
    """Map numeric heuristic score & match ratio to a user-friendly confidence label."""
    matched = cand.matched_count if cand.matched_count > 0 else len(cand.sample_pairs)
    total = max(cand.total_samples, matched, 1)
    ratio = matched / total
    if cand.score >= 20.0 or (ratio >= 0.6 and cand.score >= 8.0) or (
        matched >= 3 and ratio >= 0.5
    ):
        return t("dialogs.mojibake.confidence_high")
    if cand.score >= 6.0 or (ratio >= 0.25 and matched >= 2):
        return t("dialogs.mojibake.confidence_medium")
    return t("dialogs.mojibake.confidence_low")


class MojibakeRepairDialog(QDialog):
    """Interactive character-error / mojibake repair dialog with async analysis."""

    def __init__(
        self,
        engine: CsvEngine,
        columns: tuple[ColumnRef, ...],
        initial_col_idx: int = 0,
        initial_samples: list[str] | None = None,
        parent: QWidget | None = None,
        preselect_only_initial: bool = False,
        *,
        initial_scan_result: NonAsciiSampleResult | None = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._columns = columns
        self._initial_col_idx = max(0, min(initial_col_idx, max(len(columns) - 1, 0)))
        self._preselect_only_initial = preselect_only_initial
        self._default_text_cols = [c for c in columns if _is_default_text_col(c)]
        self._string_cols = [c for c in columns if _is_string_col(c)]

        self._scan_result: NonAsciiSampleResult | None = initial_scan_result
        self._header_samples: list[str] = []
        self._cell_samples: list[str] = []
        self._cell_sample_cols: list[str] = []
        self._samples: list[str] = []
        self._candidates: list[MojibakeCandidate] = []

        self._updating_controls = False
        self._manual_override = False
        self._preview_has_changes = False
        self._preview_has_header_changes = False
        self._is_analyzing = False
        self._is_deep_scanning = False
        self._has_analysis_error = False
        self._sync_injected_samples = initial_samples is not None or initial_scan_result is not None

        self._sample_workers: set[TaskWorker] = set()
        self._active_cancel_tokens: list[CancelToken] = []
        self._sample_generation = 0
        self._ok_btn: QPushButton | None = None

        self._target_chars_timer = QTimer(self)
        self._target_chars_timer.setSingleShot(True)
        self._target_chars_timer.setInterval(_TARGET_CHARS_DEBOUNCE_MS)
        self._target_chars_timer.timeout.connect(self._on_target_chars_debounced)

        self.setWindowTitle(t("dialogs.mojibake.title"))
        self.setMinimumSize(640, 480)
        self.resize(840, 620)

        self._build_ui()
        self._apply_theme_styles()
        self._update_context_banners()

        if initial_scan_result is not None:
            self._load_scan_result_data(initial_scan_result)
            self._reanalyze_samples_sync()
        elif initial_samples is not None:
            self._load_flat_samples_data(initial_samples)
            self._reanalyze_samples_sync()
        elif self.selected_col_ids():
            self._fetch_samples_async(self.selected_col_ids())
        else:
            self._apply_empty_state()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(8)

        # --- Contextual banners (hidden unless applicable) ---
        self.info_banner = QLabel("", self)
        self.info_banner.setWordWrap(True)
        self.info_banner.setTextFormat(Qt.TextFormat.PlainText)
        self.info_banner.setVisible(False)
        root.addWidget(self.info_banner)

        self.fffd_banner = QLabel(t("dialogs.mojibake.fffd_banner"), self)
        self.fffd_banner.setWordWrap(True)
        self.fffd_banner.setTextFormat(Qt.TextFormat.PlainText)
        self.fffd_banner.setVisible(False)
        root.addWidget(self.fffd_banner)

        # --- Top section: Compact Column Scope + Expected Language ---
        col_group = QGroupBox(t("dialogs.mojibake.group_columns"), self)
        col_layout = QVBoxLayout(col_group)
        col_layout.setSpacing(6)

        scope_row = QHBoxLayout()
        self.scope_all_radio = QRadioButton(
            t(
                "dialogs.mojibake.scope_all_text",
                text=len(self._default_text_cols),
                total=len(self._columns),
            ),
            self,
        )
        self.scope_selected_radio = QRadioButton(t("dialogs.mojibake.scope_specific"), self)
        scope_row.addWidget(self.scope_all_radio)
        scope_row.addSpacing(12)
        scope_row.addWidget(self.scope_selected_radio)
        scope_row.addStretch(1)
        col_layout.addLayout(scope_row)

        # Specific column checklist (only shown when "Specific column(s)" is chosen)
        self.col_picker_container = QWidget(self)
        picker_layout = QVBoxLayout(self.col_picker_container)
        picker_layout.setContentsMargins(0, 2, 0, 0)
        picker_layout.setSpacing(4)

        self.col_list = QListWidget(self.col_picker_container)
        self.col_list.setMaximumHeight(96)
        for idx, col in enumerate(self._columns):
            is_str = _is_string_col(col)
            base_label = f"{excel_col_name(idx)}: {col.name}"
            if not is_str:
                label = f"{base_label} ({t('dialogs.mojibake.col_tag_numeric')})"
            elif col.is_date:
                label = f"{base_label} ({t('dialogs.mojibake.col_tag_date')})"
            else:
                label = base_label
            item = QListWidgetItem(label, self.col_list)
            item.setData(Qt.ItemDataRole.UserRole, col.col_id)
            if is_str:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                if self._preselect_only_initial:
                    should_check = idx == self._initial_col_idx
                else:
                    should_check = not col.is_date
                item.setCheckState(
                    Qt.CheckState.Checked if should_check else Qt.CheckState.Unchecked
                )
            else:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                item.setCheckState(Qt.CheckState.Unchecked)
                item.setToolTip(t("dialogs.mojibake.col_numeric_tooltip"))

        if self._columns:
            self.col_list.setCurrentRow(self._initial_col_idx)
        picker_layout.addWidget(self.col_list)

        col_btn_row = QHBoxLayout()
        btn_all = QPushButton(t("common.all"), self.col_picker_container)
        btn_none = QPushButton(t("common.none"), self.col_picker_container)
        btn_all.clicked.connect(lambda: self._set_all_columns(True))
        btn_none.clicked.connect(lambda: self._set_all_columns(False))
        col_btn_row.addWidget(btn_all)
        col_btn_row.addWidget(btn_none)
        col_btn_row.addStretch(1)
        picker_layout.addLayout(col_btn_row)
        col_layout.addWidget(self.col_picker_container)

        if self._preselect_only_initial:
            self.scope_selected_radio.setChecked(True)
            self.col_picker_container.setVisible(True)
        else:
            self.scope_all_radio.setChecked(True)
            self.col_picker_container.setVisible(False)

        # Expected language row right inside primary area
        lang_row = QHBoxLayout()
        lang_row.addWidget(QLabel(t("dialogs.mojibake.expected_language"), self))
        preset_labels = get_charset_preset_labels()
        self.preset_combo = QComboBox(self)
        for key in CHARSET_PRESETS:
            self.preset_combo.addItem(preset_labels[key], key)
        self.preset_combo.addItem(t("dialogs.mojibake.preset_custom"), "custom")
        lang_row.addWidget(self.preset_combo, 1)
        col_layout.addLayout(lang_row)

        root.addWidget(col_group)

        # --- Detected suggestions + optional deep-scan button ---
        cand_group = QGroupBox(t("dialogs.mojibake.group_candidates"), self)
        cand_layout = QVBoxLayout(cand_group)
        cand_layout.setSpacing(6)

        status_row = QHBoxLayout()
        self.status_label = QLabel("", self)
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.status_label.setWordWrap(True)
        status_row.addWidget(self.status_label, 1)

        self.deep_scan_btn = QPushButton(t("dialogs.mojibake.deep_scan_btn"), self)
        self.deep_scan_btn.setToolTip(t("dialogs.mojibake.deep_scan_tooltip"))
        self.deep_scan_btn.setVisible(False)
        status_row.addWidget(self.deep_scan_btn)
        cand_layout.addLayout(status_row)

        self.candidate_list = QListWidget(self)
        self.candidate_list.setMaximumHeight(96)
        cand_layout.addWidget(self.candidate_list)
        root.addWidget(cand_group)

        # --- Live Preview Table (Original -> Repaired | Source) ---
        preview_group = QGroupBox(t("dialogs.mojibake.group_preview"), self)
        preview_layout = QVBoxLayout(preview_group)
        self.preview_table = QTableWidget(0, 3, self)
        self.preview_table.setHorizontalHeaderLabels(
            [
                t("common.original"),
                t("dialogs.mojibake.col_repaired"),
                t("dialogs.mojibake.col_source"),
            ]
        )
        self.preview_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.preview_table.setAlternatingRowColors(True)
        hheader = self.preview_table.horizontalHeader()
        hheader.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hheader.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hheader.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        self.preview_table.setColumnWidth(2, 140)
        vheader = self.preview_table.verticalHeader()
        vheader.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        vheader.setDefaultSectionSize(22)
        preview_layout.addWidget(self.preview_table)
        root.addWidget(preview_group, 1)

        # --- Collapsible Manual / Advanced section ---
        self.advanced_toggle_btn = QToolButton(self)
        self.advanced_toggle_btn.setCheckable(True)
        self.advanced_toggle_btn.setChecked(False)
        self.advanced_toggle_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.advanced_toggle_btn.setAutoRaise(True)
        self.advanced_toggle_btn.setText(t("dialogs.mojibake.advanced_toggle_collapsed"))
        root.addWidget(self.advanced_toggle_btn, 0, Qt.AlignmentFlag.AlignLeft)

        self.advanced_container = QWidget(self)
        self.advanced_container.setVisible(False)
        adv_layout = QVBoxLayout(self.advanced_container)
        adv_layout.setContentsMargins(6, 2, 6, 4)
        adv_layout.setSpacing(6)

        adv_grid = QGridLayout()
        adv_grid.setHorizontalSpacing(10)
        adv_grid.setVerticalSpacing(6)

        enc_labels = get_encoding_display_labels()
        self.encode_as_combo = QComboBox(self.advanced_container)
        self.decode_as_combo = QComboBox(self.advanced_container)
        for enc in SUPPORTED_ENCODINGS:
            disp = enc_labels.get(enc, enc)
            self.encode_as_combo.addItem(disp, enc)
            self.decode_as_combo.addItem(disp, enc)
        self._set_combo_codec(self.encode_as_combo, "cp1252")
        self._set_combo_codec(self.decode_as_combo, "utf-8")
        self.encode_as_combo.setToolTip(t("dialogs.mojibake.encode_as_tooltip"))
        self.decode_as_combo.setToolTip(t("dialogs.mojibake.decode_as_tooltip"))

        enc_lbl = QLabel(t("dialogs.mojibake.encode_as"), self.advanced_container)
        enc_lbl.setToolTip(t("dialogs.mojibake.encode_as_tooltip"))
        dec_lbl = QLabel(t("dialogs.mojibake.decode_as"), self.advanced_container)
        dec_lbl.setToolTip(t("dialogs.mojibake.decode_as_tooltip"))
        adv_grid.addWidget(enc_lbl, 0, 0)
        adv_grid.addWidget(self.encode_as_combo, 0, 1)
        adv_grid.addWidget(dec_lbl, 0, 2)
        adv_grid.addWidget(self.decode_as_combo, 0, 3)

        self.passes_spin = QSpinBox(self.advanced_container)
        self.passes_spin.setRange(1, 3)
        self.passes_spin.setValue(1)
        self.passes_spin.setToolTip(t("dialogs.mojibake.passes_tooltip"))
        passes_lbl = QLabel(t("dialogs.mojibake.passes"), self.advanced_container)
        passes_lbl.setToolTip(t("dialogs.mojibake.passes_tooltip"))

        self.target_chars_edit = QLineEdit(CHARSET_PRESETS["de"], self.advanced_container)
        self.target_chars_edit.setPlaceholderText(t("dialogs.mojibake.target_chars_placeholder"))
        self.target_chars_edit.setToolTip(t("dialogs.mojibake.target_chars_tooltip"))
        target_lbl = QLabel(t("dialogs.mojibake.target_chars"), self.advanced_container)
        target_lbl.setToolTip(t("dialogs.mojibake.target_chars_tooltip"))

        adv_grid.addWidget(passes_lbl, 1, 0)
        adv_grid.addWidget(self.passes_spin, 1, 1)
        adv_grid.addWidget(target_lbl, 1, 2)
        adv_grid.addWidget(self.target_chars_edit, 1, 3)
        adv_grid.setColumnStretch(1, 1)
        adv_grid.setColumnStretch(3, 1)
        adv_layout.addLayout(adv_grid)

        self.same_encoding_warning = QLabel(
            t("dialogs.mojibake.same_encoding_warning"), self.advanced_container
        )
        self.same_encoding_warning.setWordWrap(True)
        self.same_encoding_warning.setTextFormat(Qt.TextFormat.PlainText)
        self.same_encoding_warning.setVisible(False)
        adv_layout.addWidget(self.same_encoding_warning)

        opt_row = QHBoxLayout()
        self.only_suspicious_check = QCheckBox(
            t("dialogs.mojibake.only_suspicious"), self.advanced_container
        )
        self.only_suspicious_check.setChecked(True)
        self.only_suspicious_check.setToolTip(t("dialogs.mojibake.only_suspicious_tooltip"))
        self.new_column_check = QCheckBox(
            t("dialogs.mojibake.new_column"), self.advanced_container
        )
        self.new_column_check.setChecked(False)
        self.new_column_check.setToolTip(t("dialogs.mojibake.new_column_tooltip"))
        opt_row.addWidget(self.only_suspicious_check)
        opt_row.addStretch(1)
        opt_row.addWidget(self.new_column_check)
        adv_layout.addLayout(opt_row)

        root.addWidget(self.advanced_container)

        # --- Buttons ---
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self._ok_btn = ok_btn
        if ok_btn is not None:
            ok_btn.setText(t("dialogs.mojibake.repair_btn"))
        cancel_btn = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel_btn is not None:
            cancel_btn.setText(t("common.cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        # --- Signal wiring ---
        self.scope_all_radio.toggled.connect(self._on_scope_toggled)
        self.col_list.itemChanged.connect(self._on_col_check_changed)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        self.target_chars_edit.textChanged.connect(self._on_target_chars_changed)
        self.candidate_list.currentRowChanged.connect(self._on_candidate_selected)
        self.deep_scan_btn.clicked.connect(self._on_deep_scan_clicked)
        self.advanced_toggle_btn.toggled.connect(self._on_advanced_toggled)
        self.encode_as_combo.currentIndexChanged.connect(self._on_manual_encoding_changed)
        self.decode_as_combo.currentIndexChanged.connect(self._on_manual_encoding_changed)
        self.passes_spin.valueChanged.connect(self._on_manual_encoding_changed)
        self.only_suspicious_check.toggled.connect(self._on_option_toggled)

    # ------------------------------------------------------------------
    # Theme & Banner helpers (WCAG >= 4.5:1 in both Light and Dark themes)
    # ------------------------------------------------------------------

    def _is_dark_theme(self) -> bool:
        return self.palette().color(QPalette.ColorRole.Window).lightness() < 128

    def _apply_theme_styles(self) -> None:
        if self._is_dark_theme():
            warn_css = (
                "background-color: #3d2e00; color: #ffeb99; "
                "border: 1px solid #b58900; border-radius: 4px; padding: 6px 8px;"
            )
            info_css = (
                "background-color: #162b40; color: #d6e9ff; "
                "border: 1px solid #4a89c7; border-radius: 4px; padding: 6px 8px;"
            )
        else:
            warn_css = (
                "background-color: #fff4ce; color: #3b2600; "
                "border: 1px solid #d9a404; border-radius: 4px; padding: 6px 8px;"
            )
            info_css = (
                "background-color: #e8f1fb; color: #102a43; "
                "border: 1px solid #5b9bd5; border-radius: 4px; padding: 6px 8px;"
            )
        self.fffd_banner.setStyleSheet(warn_css)
        self.same_encoding_warning.setStyleSheet(warn_css)
        self.info_banner.setStyleSheet(info_css)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802
        if event.type() == QEvent.Type.PaletteChange:
            self._apply_theme_styles()
        super().changeEvent(event)

    def _update_context_banners(self) -> None:
        if not self._string_cols:
            self.info_banner.setText(t("dialogs.mojibake.no_text_columns_info"))
            self.info_banner.setVisible(True)
            return
        if (
            self._preselect_only_initial
            and self._columns
            and not _is_string_col(self._columns[self._initial_col_idx])
            and self.scope_selected_radio.isChecked()
            and not self.selected_col_ids()
        ):
            col_name = self._columns[self._initial_col_idx].name
            self.info_banner.setText(t("dialogs.mojibake.clicked_non_text_info", col=col_name))
            self.info_banner.setVisible(True)
            return
        self.info_banner.setVisible(False)

    def _update_fffd_banner(self) -> None:
        has_fffd = any("\ufffd" in s for s in self._header_samples) or any(
            "\ufffd" in s for s in self._cell_samples
        )
        self.fffd_banner.setVisible(has_fffd)

    # ------------------------------------------------------------------
    # Codec helpers & validation
    # ------------------------------------------------------------------

    def _current_codec(self, combo: QComboBox) -> str:
        data = combo.currentData()
        return data if isinstance(data, str) and data else combo.currentText()

    def _set_combo_codec(self, combo: QComboBox, codec: str) -> None:
        idx = combo.findData(codec)
        if idx >= 0:
            combo.setCurrentIndex(idx)
        else:
            combo.setCurrentText(codec)

    def _is_same_encoding(self) -> bool:
        enc = self._current_codec(self.encode_as_combo)
        dec = self._current_codec(self.decode_as_combo)
        c_enc = canonical_codec_name(enc) or enc.strip().lower()
        c_dec = canonical_codec_name(dec) or dec.strip().lower()
        return c_enc == c_dec

    def _update_ok_button_state(self) -> None:
        same_enc = self._is_same_encoding()
        self.same_encoding_warning.setVisible(same_enc)
        if self._ok_btn is None:
            return
        has_cols = bool(self.selected_col_ids())
        has_action = (
            (bool(self._candidates) and not self._manual_override)
            or (self._manual_override and self._preview_has_changes)
            or self._preview_has_header_changes
        )
        self._ok_btn.setEnabled(
            has_cols
            and not self._is_analyzing
            and not self._has_analysis_error
            and not same_enc
            and has_action
        )

    # ------------------------------------------------------------------
    # Column scope & advanced toggle interactions
    # ------------------------------------------------------------------

    def _on_scope_toggled(self, all_checked: bool) -> None:
        self.col_picker_container.setVisible(not all_checked)
        self._update_context_banners()
        self._update_ok_button_state()
        self._sync_injected_samples = False
        self._fetch_samples_async(self.selected_col_ids())

    def _set_all_columns(self, checked: bool) -> None:
        self._updating_controls = True
        try:
            if not checked and self.scope_all_radio.isChecked():
                self.scope_selected_radio.setChecked(True)
                self.col_picker_container.setVisible(True)
            state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
            for i in range(self.col_list.count()):
                item = self.col_list.item(i)
                if item is not None and bool(item.flags() & Qt.ItemFlag.ItemIsUserCheckable):
                    item.setCheckState(state)
        finally:
            self._updating_controls = False
        self._update_context_banners()
        self._update_ok_button_state()
        self._sync_injected_samples = False
        self._fetch_samples_async(self.selected_col_ids())

    def _on_col_check_changed(self, _item: QListWidgetItem) -> None:
        if self._updating_controls:
            return
        self._update_context_banners()
        self._update_ok_button_state()
        if self.scope_selected_radio.isChecked():
            self._sync_injected_samples = False
            self._fetch_samples_async(self.selected_col_ids())

    def _on_advanced_toggled(self, expanded: bool) -> None:
        self.advanced_container.setVisible(expanded)
        self.advanced_toggle_btn.setText(
            t("dialogs.mojibake.advanced_toggle_expanded")
            if expanded
            else t("dialogs.mojibake.advanced_toggle_collapsed")
        )

    # ------------------------------------------------------------------
    # Sample loading & async background workers
    # ------------------------------------------------------------------

    def _load_scan_result_data(self, scan: NonAsciiSampleResult) -> None:
        self._scan_result = scan
        self._header_samples = list(scan.header_samples)
        self._cell_samples = list(scan.cell_samples)
        if len(scan.cell_sample_cols) == len(scan.cell_samples):
            self._cell_sample_cols = list(scan.cell_sample_cols)
        else:
            self._cell_sample_cols = [""] * len(scan.cell_samples)
        self._samples = list(scan.samples)

    def _load_flat_samples_data(self, samples: list[str]) -> None:
        self._scan_result = None
        non_ascii_headers = {c.name for c in self._columns if not c.name.isascii()}
        headers: list[str] = []
        cells: list[str] = []
        seen_headers: set[str] = set()
        for val in samples:
            if val in non_ascii_headers and val not in seen_headers:
                headers.append(val)
                seen_headers.add(val)
            else:
                cells.append(val)
        self._header_samples = headers
        self._cell_samples = cells
        self._cell_sample_cols = [""] * len(cells)
        self._samples = [*headers, *cells]

    def _cancel_active_sample_workers(self) -> None:
        self._target_chars_timer.stop()
        self._sample_generation += 1
        for tok in list(self._active_cancel_tokens):
            tok.cancel()
        self._active_cancel_tokens.clear()

    def done(self, result: int) -> None:
        self._cancel_active_sample_workers()
        super().done(result)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._cancel_active_sample_workers()
        super().closeEvent(event)

    def _reset_sample_and_analysis_state(self, *, clear_samples: bool = True) -> None:
        if clear_samples:
            self._scan_result = None
            self._header_samples = []
            self._cell_samples = []
            self._cell_sample_cols = []
            self._samples = []
        self._candidates = []
        self._preview_has_changes = False
        self._preview_has_header_changes = False
        self.candidate_list.clear()
        self.preview_table.setRowCount(0)
        self._update_fffd_banner()

    def _apply_empty_state(self) -> None:
        self._is_analyzing = False
        self._is_deep_scanning = False
        self._has_analysis_error = False
        self._reset_sample_and_analysis_state(clear_samples=True)
        self.deep_scan_btn.setVisible(False)
        self.status_label.setText(t("dialogs.mojibake.no_non_ascii"))
        self._update_ok_button_state()

    def _fetch_samples_async(self, col_ids: list[str], *, deep_scan: bool = False) -> None:
        self._cancel_active_sample_workers()
        gen = self._sample_generation
        if not col_ids:
            self._apply_empty_state()
            return

        self._is_analyzing = True
        self._is_deep_scanning = deep_scan
        self._has_analysis_error = False
        self.status_label.setText(
            t("dialogs.mojibake.deep_scanning") if deep_scan else t("dialogs.mojibake.analyzing")
        )
        if deep_scan:
            self.deep_scan_btn.setText(t("dialogs.mojibake.deep_scan_cancel_btn"))
            self.deep_scan_btn.setVisible(True)
        else:
            self.deep_scan_btn.setVisible(False)
            self._reset_sample_and_analysis_state(clear_samples=True)
        self._update_ok_button_state()

        expected = self.target_chars_edit.text()
        tok = CancelToken()
        self._active_cancel_tokens.append(tok)

        def _worker_fn(
            cancel_tok: CancelToken, prog: ProgressCallback
        ) -> tuple[NonAsciiSampleResult, list[MojibakeCandidate]]:
            scan = self._engine.sample_non_ascii_scan_multi(
                col_ids,
                max_samples=500,
                max_scan_batches=20,
                cancel_token=cancel_tok,
                deep_scan=deep_scan,
                progress_cb=prog,
            )
            cancel_tok.raise_if_cancelled()
            cands = detect_mojibake_candidates(scan.samples, expected_chars=expected)
            return scan, cands

        worker = TaskWorker(fn=_worker_fn, cancel_token=tok)
        self._sample_workers.add(worker)

        def _cleanup() -> None:
            self._sample_workers.discard(worker)
            if tok in self._active_cancel_tokens:
                self._active_cancel_tokens.remove(tok)

        def _on_progress(_pct: int, msg: str) -> None:
            if not shiboken6.isValid(self) or gen != self._sample_generation:
                return
            if msg:
                self.status_label.setText(msg)

        def _on_loaded(result: object) -> None:
            _cleanup()
            if not shiboken6.isValid(self) or gen != self._sample_generation:
                return
            self._is_analyzing = False
            self._is_deep_scanning = False
            if isinstance(result, tuple) and len(result) == 2:
                scan, cands = result
                if isinstance(scan, NonAsciiSampleResult):
                    self._load_scan_result_data(scan)
                self._apply_analysis_result(list(cands) if isinstance(cands, list) else [])
            else:
                self._apply_empty_state()

        def _on_cancelled() -> None:
            _cleanup()
            if not shiboken6.isValid(self) or gen != self._sample_generation:
                return
            was_deep = self._is_deep_scanning
            self._is_analyzing = False
            self._is_deep_scanning = False
            if was_deep:
                self.status_label.setText(t("dialogs.mojibake.scan_cancelled"))
            self._update_deep_scan_button()
            self._update_ok_button_state()

        def _on_failed(err: str) -> None:
            _cleanup()
            if not shiboken6.isValid(self) or gen != self._sample_generation:
                return
            was_deep = self._is_deep_scanning
            self._is_analyzing = False
            self._is_deep_scanning = False
            self._has_analysis_error = True
            self._reset_sample_and_analysis_state(clear_samples=not was_deep)
            self.status_label.setText(t("dialogs.mojibake.analyze_error", error=err))
            self._update_deep_scan_button()
            self._update_ok_button_state()

        worker.signals.progress.connect(_on_progress, Qt.ConnectionType.QueuedConnection)
        worker.signals.finished.connect(_on_loaded, Qt.ConnectionType.QueuedConnection)
        worker.signals.cancelled.connect(_on_cancelled, Qt.ConnectionType.QueuedConnection)
        worker.signals.failed.connect(_on_failed, Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(worker)

    def _analyze_existing_samples_async(self) -> None:
        self._cancel_active_sample_workers()
        gen = self._sample_generation
        samples_copy = list(self._samples)
        expected = self.target_chars_edit.text()

        if not samples_copy:
            self._apply_analysis_result([])
            return

        self._is_analyzing = True
        self._has_analysis_error = False
        self.status_label.setText(t("dialogs.mojibake.analyzing"))
        self._update_ok_button_state()

        tok = CancelToken()
        self._active_cancel_tokens.append(tok)

        def _worker_fn(cancel_tok: CancelToken, _prog: ProgressCallback) -> list[MojibakeCandidate]:
            cancel_tok.raise_if_cancelled()
            return detect_mojibake_candidates(samples_copy, expected_chars=expected)

        worker = TaskWorker(fn=_worker_fn, cancel_token=tok)
        self._sample_workers.add(worker)

        def _cleanup() -> None:
            self._sample_workers.discard(worker)
            if tok in self._active_cancel_tokens:
                self._active_cancel_tokens.remove(tok)

        def _on_loaded(result: object) -> None:
            _cleanup()
            if not shiboken6.isValid(self) or gen != self._sample_generation:
                return
            self._is_analyzing = False
            self._apply_analysis_result(list(result) if isinstance(result, list) else [])

        def _on_cancelled() -> None:
            _cleanup()
            if not shiboken6.isValid(self) or gen != self._sample_generation:
                return
            self._is_analyzing = False
            self._update_ok_button_state()

        def _on_failed(err: str) -> None:
            _cleanup()
            if not shiboken6.isValid(self) or gen != self._sample_generation:
                return
            self._is_analyzing = False
            self._has_analysis_error = True
            self._reset_sample_and_analysis_state(clear_samples=False)
            self.status_label.setText(t("dialogs.mojibake.analyze_error", error=err))
            self._update_ok_button_state()

        worker.signals.finished.connect(_on_loaded, Qt.ConnectionType.QueuedConnection)
        worker.signals.cancelled.connect(_on_cancelled, Qt.ConnectionType.QueuedConnection)
        worker.signals.failed.connect(_on_failed, Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(worker)

    def _on_deep_scan_clicked(self) -> None:
        if self._is_deep_scanning:
            for tok in list(self._active_cancel_tokens):
                tok.cancel()
            return
        self._fetch_samples_async(self.selected_col_ids(), deep_scan=True)

    def _update_deep_scan_button(self) -> None:
        show_deep = self._scan_result is not None and self._scan_result.is_partial_scan
        self.deep_scan_btn.setText(t("dialogs.mojibake.deep_scan_btn"))
        self.deep_scan_btn.setVisible(show_deep)

    # ------------------------------------------------------------------
    # Preset / target chars / candidate & manual interactions
    # ------------------------------------------------------------------

    def _on_preset_changed(self) -> None:
        if self._updating_controls:
            return
        preset_key = self.preset_combo.currentData()
        if isinstance(preset_key, str) and preset_key in CHARSET_PRESETS:
            self._updating_controls = True
            try:
                self.target_chars_edit.setText(CHARSET_PRESETS[preset_key])
            finally:
                self._updating_controls = False
            if self._sync_injected_samples and len(self._samples) <= 50:
                self._reanalyze_samples_sync()
            else:
                self._analyze_existing_samples_async()

    def _on_target_chars_changed(self, text: str) -> None:
        if self._updating_controls:
            return
        matched = next((k for k, v in CHARSET_PRESETS.items() if v == text), "custom")
        idx = self.preset_combo.findData(matched)
        if idx >= 0 and idx != self.preset_combo.currentIndex():
            self._updating_controls = True
            try:
                self.preset_combo.setCurrentIndex(idx)
            finally:
                self._updating_controls = False
        self._target_chars_timer.start()

    def _on_target_chars_debounced(self) -> None:
        if not shiboken6.isValid(self):
            return
        self._analyze_existing_samples_async()

    def _reanalyze_samples_sync(self) -> None:
        expected = self.target_chars_edit.text()
        cands = detect_mojibake_candidates(self._samples, expected_chars=expected)
        self._apply_analysis_result(cands)

    def _apply_analysis_result(self, candidates: list[MojibakeCandidate]) -> None:
        self._has_analysis_error = False
        self._candidates = candidates
        self._update_fffd_banner()
        self._update_deep_scan_button()

        scan_suffix = ""
        if self._scan_result is not None and self._scan_result.total_batches > 0:
            if self._scan_result.is_partial_scan:
                scan_suffix = t(
                    "dialogs.mojibake.partial_scan_hint",
                    scanned=self._scan_result.scanned_batches,
                    total=self._scan_result.total_batches,
                )
            elif self._scan_result.hit_sample_limit:
                scan_suffix = t(
                    "dialogs.mojibake.sample_limit_hint",
                    scanned=self._scan_result.scanned_batches,
                    total=self._scan_result.total_batches,
                )

        self._updating_controls = True
        try:
            self.candidate_list.clear()
            if not self._samples:
                self.status_label.setText(t("dialogs.mojibake.no_non_ascii") + scan_suffix)
            elif not self._candidates:
                self.status_label.setText(
                    t("dialogs.mojibake.none_detected", count=len(self._samples)) + scan_suffix
                )
            else:
                self.status_label.setText(
                    t(
                        "dialogs.mojibake.candidates_found",
                        samples=len(self._samples),
                        candidates=len(self._candidates),
                    )
                    + scan_suffix
                )
                for cand in self._candidates:
                    matched = (
                        cand.matched_count if cand.matched_count > 0 else len(cand.sample_pairs)
                    )
                    total = max(cand.total_samples, matched)
                    text = t(
                        "dialogs.mojibake.candidate_item",
                        label=cand.label,
                        matched=matched,
                        total=total,
                        confidence=_confidence_label(cand),
                    )
                    self.candidate_list.addItem(text)

                if not self._manual_override:
                    self.candidate_list.setCurrentRow(0)
                    top = self._candidates[0]
                    self._set_combo_codec(self.encode_as_combo, top.encode_as)
                    self._set_combo_codec(self.decode_as_combo, top.decode_as)
                    self.passes_spin.setValue(top.passes)
                else:
                    self.candidate_list.clearSelection()
                    self.candidate_list.setCurrentRow(-1)
        finally:
            self._updating_controls = False

        self._refresh_preview_table()
        self._update_ok_button_state()

    def _on_candidate_selected(self, row: int) -> None:
        if self._updating_controls or not (0 <= row < len(self._candidates)):
            return
        self._manual_override = False
        cand = self._candidates[row]
        self._updating_controls = True
        try:
            self._set_combo_codec(self.encode_as_combo, cand.encode_as)
            self._set_combo_codec(self.decode_as_combo, cand.decode_as)
            self.passes_spin.setValue(cand.passes)
        finally:
            self._updating_controls = False
        self._refresh_preview_table()
        self._update_ok_button_state()

    def _on_manual_encoding_changed(self) -> None:
        if self._updating_controls:
            return
        self._manual_override = True
        self._updating_controls = True
        try:
            self.candidate_list.clearSelection()
            self.candidate_list.setCurrentRow(-1)
        finally:
            self._updating_controls = False
        self._refresh_preview_table()
        self._update_ok_button_state()

    def _on_option_toggled(self) -> None:
        if self._updating_controls:
            return
        self._refresh_preview_table()
        self._update_ok_button_state()

    # ------------------------------------------------------------------
    # Live preview table (headers via clean_header_name, cells via repair_value)
    # ------------------------------------------------------------------

    def _refresh_preview_table(self) -> None:
        enc = self._current_codec(self.encode_as_combo)
        dec = self._current_codec(self.decode_as_combo)
        passes = self.passes_spin.value()
        only_susp = self.only_suspicious_check.isChecked()
        target_chars = self.target_chars_edit.text()
        target_set = frozenset(target_chars)
        same_enc = self._is_same_encoding()
        header_badge = t("dialogs.mojibake.badge_header")

        changed_headers: list[tuple[str, str, str]] = []
        unchanged_headers: list[tuple[str, str, str]] = []
        changed_cells: list[tuple[str, str, str]] = []
        unchanged_cells: list[tuple[str, str, str]] = []

        for hdr in self._header_samples:
            repaired_h = (
                hdr
                if same_enc
                else clean_header_name(
                    hdr,
                    encode_as=enc,
                    decode_as=dec,
                    passes=passes,
                    only_suspicious=only_susp,
                    target_chars=target_chars,
                )
            )
            if repaired_h != hdr:
                changed_headers.append((hdr, repaired_h, header_badge))
            else:
                unchanged_headers.append((hdr, repaired_h, header_badge))

        for idx, sample in enumerate(self._cell_samples):
            col_name = self._cell_sample_cols[idx] if idx < len(self._cell_sample_cols) else ""
            if same_enc:
                repaired_c = sample
            else:
                rep_val = repair_value(
                    sample,
                    encode_as=enc,
                    decode_as=dec,
                    passes=passes,
                    only_suspicious=only_susp,
                    target_chars=target_chars,
                    _target_set=target_set,
                )
                repaired_c = str(rep_val) if rep_val is not None else sample
            if repaired_c != sample:
                changed_cells.append((sample, repaired_c, col_name))
            else:
                unchanged_cells.append((sample, repaired_c, col_name))

        self._preview_has_header_changes = bool(changed_headers)
        self._preview_has_changes = bool(changed_headers or changed_cells)

        if self._preview_has_changes:
            shown_headers = changed_headers[:_MAX_PREVIEW_HEADERS]
            cell_budget = max(
                0,
                _MAX_PREVIEW_ROWS - len(shown_headers) - _MAX_PREVIEW_UNCHANGED_WITH_CHANGES,
            )
            shown_changed = _pick_representative(changed_cells, cell_budget)
            rem = max(0, _MAX_PREVIEW_ROWS - len(shown_headers) - len(shown_changed))
            shown_unchanged = _pick_representative(
                unchanged_cells, min(_MAX_PREVIEW_UNCHANGED_WITH_CHANGES, rem)
            )
            rows_to_show = [*shown_headers, *shown_changed, *shown_unchanged]
        else:
            all_unchanged = [*unchanged_headers, *unchanged_cells]
            rows_to_show = _pick_representative(all_unchanged, _MAX_PREVIEW_UNCHANGED_ONLY)

        self.preview_table.setRowCount(len(rows_to_show))

        bold_font = QFont()
        bold_font.setBold(True)

        for r_idx, (orig, rep, source_label) in enumerate(rows_to_show):
            orig_disp, orig_inv = _format_preview_text(orig)
            rep_disp, rep_inv = _format_preview_text(rep)
            orig_item = QTableWidgetItem(orig_disp)
            rep_item = QTableWidgetItem(rep_disp)
            src_item = QTableWidgetItem(source_label)
            if orig != rep:
                rep_item.setFont(bold_font)
            if orig_inv or len(orig_disp) > 60:
                orig_item.setToolTip(orig_disp)
            if rep_inv or len(rep_disp) > 60:
                rep_item.setToolTip(rep_disp)
            self.preview_table.setItem(r_idx, 0, orig_item)
            self.preview_table.setItem(r_idx, 1, rep_item)
            self.preview_table.setItem(r_idx, 2, src_item)

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    def selected_col_ids(self) -> list[str]:
        """Return target column IDs based on the active column scope."""
        if self.scope_all_radio.isChecked():
            return [c.col_id for c in self._default_text_cols]
        ids: list[str] = []
        for i in range(self.col_list.count()):
            item = self.col_list.item(i)
            if (
                item is not None
                and bool(item.flags() & Qt.ItemFlag.ItemIsUserCheckable)
                and item.checkState() == Qt.CheckState.Checked
            ):
                cid = item.data(Qt.ItemDataRole.UserRole)
                if isinstance(cid, str):
                    ids.append(cid)
        return ids

    def get_config(self) -> MojibakeRepairConfig:
        """Build a `MojibakeRepairConfig` from the current dialog controls."""
        return MojibakeRepairConfig(
            col_ids=self.selected_col_ids(),
            encode_as=self._current_codec(self.encode_as_combo),
            decode_as=self._current_codec(self.decode_as_combo),
            passes=self.passes_spin.value(),
            only_suspicious=self.only_suspicious_check.isChecked(),
            target_chars=self.target_chars_edit.text(),
            in_place=not self.new_column_check.isChecked(),
        )
