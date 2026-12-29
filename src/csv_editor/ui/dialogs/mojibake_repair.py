"""Anti-Mojibaker dialog: charset presets, ranked hypotheses, and live before/after preview."""

from __future__ import annotations

import shiboken6
from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtGui import QCloseEvent, QFont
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
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.mojibake import (
    CHARSET_PRESETS,
    SUPPORTED_ENCODINGS,
    MojibakeCandidate,
    MojibakeRepairConfig,
    detect_mojibake_candidates,
    get_charset_preset_labels,
    repair_value,
)
from csv_editor.engine.types import CancelToken, ColumnRef, excel_col_name
from csv_editor.i18n import t
from csv_editor.ui.workers import TaskWorker


class MojibakeRepairDialog(QDialog):
    """Interactive encoding/mojibake repair dialog with live before/after preview."""

    def __init__(
        self,
        engine: CsvEngine,
        columns: tuple[ColumnRef, ...],
        initial_col_idx: int = 0,
        initial_samples: list[str] | None = None,
        parent: QWidget | None = None,
        preselect_only_initial: bool = False,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._columns = columns
        self._initial_col_idx = max(0, min(initial_col_idx, max(len(columns) - 1, 0)))
        self._preselect_only_initial = preselect_only_initial
        self._samples: list[str] = list(initial_samples) if initial_samples is not None else []
        self._candidates: list[MojibakeCandidate] = []
        self._updating_controls = False
        self._sample_workers: set[TaskWorker] = set()
        self._active_cancel_tokens: list[CancelToken] = []
        self._sample_generation = 0
        self._ok_btn: QPushButton | None = None

        self.setWindowTitle(t("dialogs.mojibake.title"))
        self.resize(860, 660)

        self._build_ui()
        self._update_ok_button_state()

        if initial_samples is not None:
            self._reanalyze_samples()
        elif self._columns:
            self._fetch_samples_async(self.selected_col_ids())

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(8)

        # --- Top row: Column selection (left) + Target charset & manual encoding (right) ---
        top_row = QHBoxLayout()

        # Left: target columns checklist
        col_group = QGroupBox(t("dialogs.mojibake.group_columns"), self)
        col_layout = QVBoxLayout(col_group)
        self.col_list = QListWidget(self)
        self.col_list.setMaximumHeight(140)
        for idx, col in enumerate(self._columns):
            item = QListWidgetItem(f"{excel_col_name(idx)}: {col.name}", self.col_list)
            item.setData(Qt.ItemDataRole.UserRole, col.col_id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            should_check = (
                (idx == self._initial_col_idx)
                if self._preselect_only_initial
                else True
            )
            item.setCheckState(
                Qt.CheckState.Checked if should_check else Qt.CheckState.Unchecked
            )
        if self._columns:
            self.col_list.setCurrentRow(self._initial_col_idx)
        col_layout.addWidget(self.col_list)

        col_btn_row = QHBoxLayout()
        btn_all = QPushButton(t("common.all"), self)
        btn_none = QPushButton(t("common.none"), self)
        btn_all.clicked.connect(lambda: self._set_all_columns(True))
        btn_none.clicked.connect(lambda: self._set_all_columns(False))
        col_btn_row.addWidget(btn_all)
        col_btn_row.addWidget(btn_none)
        col_btn_row.addStretch(1)
        col_layout.addLayout(col_btn_row)

        preview_col_row = QHBoxLayout()
        preview_col_row.addWidget(QLabel(t("dialogs.mojibake.preview_source"), self))
        self.preview_col_combo = QComboBox(self)
        self.preview_col_combo.addItem(t("dialogs.mojibake.preview_all_checked"), "__all__")
        for idx, col in enumerate(self._columns):
            self.preview_col_combo.addItem(f"{excel_col_name(idx)}: {col.name}", col.col_id)
        if self._preselect_only_initial and self._columns:
            init_cid = self._columns[self._initial_col_idx].col_id
            found_idx = self.preview_col_combo.findData(init_cid)
            self.preview_col_combo.setCurrentIndex(max(0, found_idx))
        else:
            self.preview_col_combo.setCurrentIndex(0)
        preview_col_row.addWidget(self.preview_col_combo, 1)
        col_layout.addLayout(preview_col_row)

        top_row.addWidget(col_group, 1)

        # Right: target charset preset + manual encoding selection
        cfg_group = QGroupBox(t("dialogs.mojibake.group_config"), self)
        cfg_form = QFormLayout(cfg_group)

        preset_labels = get_charset_preset_labels()
        self.preset_combo = QComboBox(self)
        for key in CHARSET_PRESETS:
            self.preset_combo.addItem(preset_labels[key], key)
        self.preset_combo.addItem(t("dialogs.mojibake.preset_custom"), "custom")
        cfg_form.addRow(t("dialogs.mojibake.expected_language"), self.preset_combo)

        self.target_chars_edit = QLineEdit(CHARSET_PRESETS["de"], self)
        self.target_chars_edit.setPlaceholderText(t("dialogs.mojibake.target_chars_placeholder"))
        cfg_form.addRow(t("dialogs.mojibake.target_chars"), self.target_chars_edit)

        self.encode_as_combo = QComboBox(self)
        self.decode_as_combo = QComboBox(self)
        for enc in SUPPORTED_ENCODINGS:
            self.encode_as_combo.addItem(enc, enc)
            self.decode_as_combo.addItem(enc, enc)
        self.encode_as_combo.setCurrentText("cp1252")
        self.decode_as_combo.setCurrentText("utf-8")
        cfg_form.addRow(t("dialogs.mojibake.encode_as"), self.encode_as_combo)
        cfg_form.addRow(t("dialogs.mojibake.decode_as"), self.decode_as_combo)

        self.passes_spin = QSpinBox(self)
        self.passes_spin.setRange(1, 3)
        self.passes_spin.setValue(1)
        self.passes_spin.setToolTip(t("dialogs.mojibake.passes_tooltip"))
        cfg_form.addRow(t("dialogs.mojibake.passes"), self.passes_spin)

        top_row.addWidget(cfg_group, 1)
        root.addLayout(top_row)

        # --- Middle: Detected hypotheses ---
        cand_group = QGroupBox(t("dialogs.mojibake.group_candidates"), self)
        cand_layout = QVBoxLayout(cand_group)
        self.status_label = QLabel("", self)
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        cand_layout.addWidget(self.status_label)
        self.candidate_list = QListWidget(self)
        self.candidate_list.setMaximumHeight(115)
        cand_layout.addWidget(self.candidate_list)
        root.addWidget(cand_group)

        # --- Preview Table ---
        preview_group = QGroupBox(t("dialogs.mojibake.group_preview"), self)
        preview_layout = QVBoxLayout(preview_group)
        self.preview_table = QTableWidget(0, 2, self)
        self.preview_table.setHorizontalHeaderLabels(
            [t("common.original"), t("dialogs.mojibake.col_repaired")]
        )
        self.preview_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.preview_table.setAlternatingRowColors(True)
        self.preview_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        vheader = self.preview_table.verticalHeader()
        vheader.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        vheader.setDefaultSectionSize(22)
        preview_layout.addWidget(self.preview_table)
        root.addWidget(preview_group, 1)

        # --- Options checkboxes ---
        opt_row = QHBoxLayout()
        self.only_suspicious_check = QCheckBox(t("dialogs.mojibake.only_suspicious"), self)
        self.only_suspicious_check.setChecked(True)
        self.new_column_check = QCheckBox(t("dialogs.mojibake.new_column"), self)
        self.new_column_check.setChecked(False)
        opt_row.addWidget(self.only_suspicious_check)
        opt_row.addStretch(1)
        opt_row.addWidget(self.new_column_check)
        root.addLayout(opt_row)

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
        self.col_list.itemChanged.connect(self._on_col_check_changed)
        self.preview_col_combo.currentIndexChanged.connect(self._on_preview_col_changed)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        self.target_chars_edit.textChanged.connect(self._on_target_chars_changed)
        self.candidate_list.currentRowChanged.connect(self._on_candidate_selected)
        self.encode_as_combo.currentIndexChanged.connect(self._on_manual_encoding_changed)
        self.decode_as_combo.currentIndexChanged.connect(self._on_manual_encoding_changed)
        self.passes_spin.valueChanged.connect(self._on_manual_encoding_changed)
        self.only_suspicious_check.toggled.connect(self._refresh_preview_table)

    def _update_ok_button_state(self) -> None:
        if self._ok_btn is not None:
            self._ok_btn.setEnabled(bool(self.selected_col_ids()))

    def _set_all_columns(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        self._updating_controls = True
        try:
            for i in range(self.col_list.count()):
                item = self.col_list.item(i)
                if item is not None:
                    item.setCheckState(state)
        finally:
            self._updating_controls = False
        self._update_ok_button_state()
        if self.preview_col_combo.currentData() == "__all__":
            self._fetch_samples_async(self.selected_col_ids())

    def _on_col_check_changed(self, _item: QListWidgetItem) -> None:
        if self._updating_controls:
            return
        self._update_ok_button_state()
        if self.preview_col_combo.currentData() == "__all__":
            self._fetch_samples_async(self.selected_col_ids())

    def _on_preview_col_changed(self) -> None:
        self._update_ok_button_state()
        col_id = self.preview_col_combo.currentData()
        if col_id == "__all__":
            self._fetch_samples_async(self.selected_col_ids())
        elif isinstance(col_id, str) and col_id:
            self._fetch_samples_async([col_id])

    def _cancel_active_sample_workers(self) -> None:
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

    def _fetch_samples_async(self, col_ids: list[str]) -> None:
        self._cancel_active_sample_workers()
        gen = self._sample_generation
        if not col_ids:
            self._samples = []
            self._reanalyze_samples()
            return
        self.status_label.setText(t("dialogs.mojibake.analyzing"))
        self.candidate_list.clear()
        self.preview_table.setRowCount(0)

        tok = CancelToken()
        self._active_cancel_tokens.append(tok)
        worker = TaskWorker(
            fn=lambda cancel_tok, _prog: self._engine.sample_non_ascii_values_multi(
                col_ids, max_samples=200, max_scan_batches=20, cancel_token=cancel_tok
            ),
            cancel_token=tok,
        )
        self._sample_workers.add(worker)

        def _cleanup() -> None:
            self._sample_workers.discard(worker)
            if tok in self._active_cancel_tokens:
                self._active_cancel_tokens.remove(tok)

        def _on_loaded(result: object) -> None:
            _cleanup()
            if not shiboken6.isValid(self) or gen != self._sample_generation:
                return
            self._samples = list(result) if isinstance(result, list) else []
            self._reanalyze_samples()

        def _on_failed(err: str) -> None:
            _cleanup()
            if not shiboken6.isValid(self) or gen != self._sample_generation:
                return
            self.status_label.setText(t("dialogs.mojibake.analyze_error", error=err))

        worker.signals.finished.connect(_on_loaded, Qt.ConnectionType.QueuedConnection)
        worker.signals.cancelled.connect(_cleanup, Qt.ConnectionType.QueuedConnection)
        worker.signals.failed.connect(_on_failed, Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(worker)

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
            self._reanalyze_samples()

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
        self._reanalyze_samples()

    def _reanalyze_samples(self) -> None:
        expected = self.target_chars_edit.text()
        self._candidates = detect_mojibake_candidates(self._samples, expected_chars=expected)

        self._updating_controls = True
        try:
            self.candidate_list.clear()
            if not self._samples:
                self.status_label.setText(t("dialogs.mojibake.no_non_ascii"))
            elif not self._candidates:
                self.status_label.setText(
                    t("dialogs.mojibake.none_detected", count=len(self._samples))
                )
            else:
                self.status_label.setText(
                    t(
                        "dialogs.mojibake.candidates_found",
                        samples=len(self._samples),
                        candidates=len(self._candidates),
                    )
                )
                for cand in self._candidates:
                    text = t(
                        "dialogs.mojibake.candidate_item",
                        label=cand.label,
                        pairs=len(cand.sample_pairs),
                        score=cand.score,
                    )
                    self.candidate_list.addItem(text)
                # Auto-select top candidate
                self.candidate_list.setCurrentRow(0)
                top = self._candidates[0]
                self.encode_as_combo.setCurrentText(top.encode_as)
                self.decode_as_combo.setCurrentText(top.decode_as)
                self.passes_spin.setValue(top.passes)
        finally:
            self._updating_controls = False

        self._refresh_preview_table()

    def _on_candidate_selected(self, row: int) -> None:
        if self._updating_controls or not (0 <= row < len(self._candidates)):
            return
        cand = self._candidates[row]
        self._updating_controls = True
        try:
            self.encode_as_combo.setCurrentText(cand.encode_as)
            self.decode_as_combo.setCurrentText(cand.decode_as)
            self.passes_spin.setValue(cand.passes)
        finally:
            self._updating_controls = False
        self._refresh_preview_table()

    def _on_manual_encoding_changed(self) -> None:
        if self._updating_controls:
            return
        self._refresh_preview_table()

    def _refresh_preview_table(self) -> None:
        enc = self.encode_as_combo.currentText()
        dec = self.decode_as_combo.currentText()
        passes = self.passes_spin.value()
        only_susp = self.only_suspicious_check.isChecked()
        target_chars = self.target_chars_edit.text()
        target_set = frozenset(target_chars)

        changed_rows: list[tuple[str, str]] = []
        unchanged_rows: list[tuple[str, str]] = []

        for sample in self._samples[:80]:
            repaired = repair_value(
                sample,
                encode_as=enc,
                decode_as=dec,
                passes=passes,
                only_suspicious=only_susp,
                target_chars=target_chars,
                _target_set=target_set,
            )
            if repaired != sample:
                changed_rows.append((sample, str(repaired)))
            else:
                unchanged_rows.append((sample, str(repaired)))

        # Show changed examples first, then up to 15 unchanged examples (mixed-data verification)
        rows_to_show = changed_rows[:40] + unchanged_rows[:15]
        self.preview_table.setRowCount(len(rows_to_show))

        bold_font = QFont()
        bold_font.setBold(True)

        for r_idx, (orig, rep) in enumerate(rows_to_show):
            orig_item = QTableWidgetItem(orig)
            rep_item = QTableWidgetItem(rep)
            if orig != rep:
                rep_item.setFont(bold_font)
            self.preview_table.setItem(r_idx, 0, orig_item)
            self.preview_table.setItem(r_idx, 1, rep_item)

    def selected_col_ids(self) -> list[str]:
        """Return all checked column IDs (never silently falling back to preview combo)."""
        ids: list[str] = []
        for i in range(self.col_list.count()):
            item = self.col_list.item(i)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                cid = item.data(Qt.ItemDataRole.UserRole)
                if isinstance(cid, str):
                    ids.append(cid)
        return ids

    def get_config(self) -> MojibakeRepairConfig:
        """Build a `MojibakeRepairConfig` from the current dialog controls."""
        return MojibakeRepairConfig(
            col_ids=self.selected_col_ids(),
            encode_as=self.encode_as_combo.currentText(),
            decode_as=self.decode_as_combo.currentText(),
            passes=self.passes_spin.value(),
            only_suspicious=self.only_suspicious_check.isChecked(),
            target_chars=self.target_chars_edit.text(),
            in_place=not self.new_column_check.isChecked(),
        )
