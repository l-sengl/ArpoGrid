"""LibreOffice-inspired CSV Import Wizard with live 100-row preview."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QShowEvent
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
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.dates import get_import_column_type_options
from csv_editor.engine.importers import (
    SOURCE_FORMAT_JSON,
    SOURCE_FORMAT_SPREADSHEET,
    SOURCE_FORMAT_XML,
    detect_source_format,
)
from csv_editor.engine.jagged_repair import JaggedRepairConfig
from csv_editor.engine.sniffer import SNIFF_SAMPLE_BYTES
from csv_editor.engine.types import (
    CsvImportConfig,
    ImportColumnType,
    LineTerminatorOption,
    SniffResult,
    excel_col_name,
)
from csv_editor.engine.user_config import UserConfig, load_user_config, save_user_config
from csv_editor.i18n import t
from csv_editor.ui._text_safety import escape_html, safe_plain_dialog_text
from csv_editor.ui.dialogs._widgets import (
    LazyPopupComboBox,
    get_delimiter_presets,
    get_import_date_target_formats,
    is_valid_text_encoding,
)
from csv_editor.ui.dialogs.jagged_repair_dialog import JaggedRepairDialog

_COMMON_ENCODINGS: tuple[str, ...] = (
    "utf-8",
    "utf-8-sig",
    "cp1252",
    "iso-8859-1",
    "iso-8859-15",
    "utf-16-le",
    "utf-16-be",
    "latin-1",
)


def _get_quote_options() -> tuple[tuple[str, str | None], ...]:
    return (
        (t("common.quotes.double"), '"'),
        (t("common.quotes.single"), "'"),
        (t("common.quotes.none_disabled"), None),
    )


def _get_eol_options() -> tuple[tuple[str, LineTerminatorOption], ...]:
    return (
        (t("common.eol.auto"), "auto"),
        (t("common.eol.crlf"), "\r\n"),
        (t("common.eol.lf"), "\n"),
        (t("common.eol.cr"), "\r"),
    )


def _get_col_type_badge(col_type: ImportColumnType) -> str:
    if col_type == "auto":
        return ""
    return t(f"dialogs.import_wizard.badge_{col_type}")


class ImportWizardDialog(QDialog):
    """LibreOffice-style CSV import configuration dialog with instant preview."""

    defaults_saved = Signal(object)

    def __init__(
        self,
        engine: CsvEngine,
        file_path: Path,
        parent: QWidget | None = None,
        user_config: UserConfig | None = None,
        config_path: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._file_path = Path(file_path)
        self._config_path = config_path
        self._user_config = (
            user_config if user_config is not None else load_user_config(config_path)
        )
        self._updating_controls = False
        self._column_types: dict[int, ImportColumnType] = {}
        self._last_headers: list[str] = []
        self._repair_config: JaggedRepairConfig | None = None
        self._cached_raw_sample: tuple[bytes, int] | None = None
        self.column_type_combos: list[QComboBox] = []
        _kind = detect_source_format(self._file_path)
        self._is_spreadsheet = _kind == SOURCE_FORMAT_SPREADSHEET
        self._is_json = _kind == SOURCE_FORMAT_JSON
        self._is_xml = _kind == SOURCE_FORMAT_XML
        self._is_csv = not (self._is_spreadsheet or self._is_json or self._is_xml)

        if self._is_spreadsheet:
            window_title = t("dialogs.import_wizard.title_spreadsheet", name=self._file_path.name)
        elif self._is_json:
            window_title = t("dialogs.import_wizard.title_json", name=self._file_path.name)
        elif self._is_xml:
            window_title = t("dialogs.import_wizard.title_xml", name=self._file_path.name)
        else:
            window_title = t("dialogs.import_wizard.title", name=self._file_path.name)
        self.setWindowTitle(window_title)
        self.resize(900, 620)

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(120)
        self._preview_timer.timeout.connect(self.refresh_preview)

        self._build_ui()

        # Cache the 256 KB CSV sample once so option tweaks never re-read from disk
        if self._is_csv:
            try:
                with open(self._file_path, "rb") as fh:
                    raw = fh.read(SNIFF_SAMPLE_BYTES)
                self._cached_raw_sample = (raw, self._file_path.stat().st_size)
            except OSError:
                self._cached_raw_sample = None

        # Run initial auto-detection (dialect stays 100% file-specific)
        initial = self._engine.sniff(self._file_path, raw_sample=self._cached_raw_sample)
        self._apply_sniff_result(initial, populate_controls=True)
        self._apply_user_import_preferences(initial.detected_config)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        header_info = QLabel(
            t("dialogs.import_wizard.file_label", path=escape_html(self._file_path)), self
        )
        header_info.setTextFormat(Qt.TextFormat.RichText)
        header_info.setWordWrap(True)
        root.addWidget(header_info)

        # Options container (two columns side by side)
        options_row = QHBoxLayout()

        left_group = QGroupBox(t("dialogs.import_wizard.group_format"), self)
        left_form = QFormLayout(left_group)

        self.encoding_combo = QComboBox(self)
        self.encoding_combo.setEditable(True)
        self.encoding_combo.addItems(_COMMON_ENCODINGS)
        left_form.addRow(t("dialogs.import_wizard.encoding"), self.encoding_combo)

        delim_row = QHBoxLayout()
        self.delimiter_combo = QComboBox(self)
        for label, value in get_delimiter_presets():
            self.delimiter_combo.addItem(label, value)
        self.custom_delimiter_edit = QLineEdit(self)
        self.custom_delimiter_edit.setMaxLength(1)
        self.custom_delimiter_edit.setFixedWidth(48)
        self.custom_delimiter_edit.setPlaceholderText(";")
        self.custom_delimiter_edit.setEnabled(False)
        delim_row.addWidget(self.delimiter_combo, 1)
        delim_row.addWidget(self.custom_delimiter_edit)
        left_form.addRow(t("dialogs.import_wizard.delimiter"), delim_row)

        self.quote_combo = QComboBox(self)
        for label, value in _get_quote_options():
            self.quote_combo.addItem(label, value)
        left_form.addRow(t("dialogs.import_wizard.quote"), self.quote_combo)

        eol_row = QHBoxLayout()
        self.eol_combo = QComboBox(self)
        for label, value in _get_eol_options():
            self.eol_combo.addItem(label, value)
        self.detected_eol_label = QLabel("", self)
        eol_row.addWidget(self.eol_combo, 1)
        eol_row.addWidget(self.detected_eol_label)
        left_form.addRow(t("dialogs.import_wizard.eol"), eol_row)

        options_row.addWidget(left_group, 1)

        # Spreadsheet sources (.xlsx/.xls/.xlsb/.ods): worksheet picker replaces CSV dialect.
        self.sheet_group = QGroupBox(t("dialogs.import_wizard.group_sheet"), self)
        sheet_form = QFormLayout(self.sheet_group)
        self.sheet_combo = LazyPopupComboBox(self, popup_min_width=220)
        self.sheet_combo.setMinimumWidth(140)
        sheet_form.addRow(t("dialogs.import_wizard.sheet_label"), self.sheet_combo)
        options_row.addWidget(self.sheet_group, 1)
        left_group.setVisible(self._is_csv)
        self.sheet_group.setVisible(self._is_spreadsheet)

        # JSON / NDJSON sources: record-array path + flattening replace the CSV dialect.
        self.json_group = QGroupBox(t("dialogs.import_wizard.group_json"), self)
        json_form = QFormLayout(self.json_group)
        self.json_layout_label = QLabel("", self)
        json_form.addRow(self.json_layout_label)
        self.json_path_combo = LazyPopupComboBox(self, popup_min_width=220)
        self.json_path_combo.setEditable(True)
        self.json_path_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.json_path_combo.setMinimumWidth(140)
        self.json_path_combo.setToolTip(t("dialogs.import_wizard.json_path_tooltip"))
        json_form.addRow(t("dialogs.import_wizard.json_path_label"), self.json_path_combo)
        self.json_flatten_check = QCheckBox(t("dialogs.import_wizard.json_flatten"), self)
        self.json_flatten_check.setChecked(True)
        json_form.addRow("", self.json_flatten_check)
        self.json_depth_spin = QSpinBox(self)
        self.json_depth_spin.setRange(0, 64)
        json_form.addRow(t("dialogs.import_wizard.json_depth_label"), self.json_depth_spin)
        options_row.addWidget(self.json_group, 1)
        self.json_group.setVisible(self._is_json)

        # XML sources: record-element path, attribute columns, and namespace stripping.
        self.xml_group = QGroupBox(t("dialogs.import_wizard.group_xml"), self)
        xml_form = QFormLayout(self.xml_group)
        self.xml_path_combo = LazyPopupComboBox(self, popup_min_width=220)
        self.xml_path_combo.setEditable(True)
        self.xml_path_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.xml_path_combo.setMinimumWidth(140)
        self.xml_path_combo.setToolTip(t("dialogs.import_wizard.xml_path_tooltip"))
        xml_form.addRow(t("dialogs.import_wizard.xml_path_label"), self.xml_path_combo)
        self.xml_attrs_check = QCheckBox(
            t("dialogs.import_wizard.xml_include_attributes"), self
        )
        self.xml_attrs_check.setChecked(True)
        xml_form.addRow("", self.xml_attrs_check)
        self.xml_strip_ns_check = QCheckBox(
            t("dialogs.import_wizard.xml_strip_namespaces"), self
        )
        self.xml_strip_ns_check.setChecked(True)
        xml_form.addRow("", self.xml_strip_ns_check)
        options_row.addWidget(self.xml_group, 1)
        self.xml_group.setVisible(self._is_xml)

        right_group = QGroupBox(t("dialogs.import_wizard.group_rows_types"), self)
        right_form = QFormLayout(right_group)

        self.skip_rows_spin = QSpinBox(self)
        self.skip_rows_spin.setRange(0, 1_000_000)
        self.skip_rows_spin.setValue(0)
        right_form.addRow(t("dialogs.import_wizard.skip_rows"), self.skip_rows_spin)

        self.has_header_check = QCheckBox(t("dialogs.import_wizard.has_header"), self)
        self.has_header_check.setChecked(True)
        right_form.addRow("", self.has_header_check)

        self.all_as_text_check = QCheckBox(t("dialogs.import_wizard.all_as_text"), self)
        self.all_as_text_check.setChecked(True)
        right_form.addRow("", self.all_as_text_check)

        self.trim_whitespace_check = QCheckBox(t("dialogs.import_wizard.trim_whitespace"), self)
        self.trim_whitespace_check.setChecked(False)
        self.trim_whitespace_check.setToolTip(t("dialogs.import_wizard.trim_whitespace_tooltip"))
        right_form.addRow("", self.trim_whitespace_check)

        options_row.addWidget(right_group, 1)
        root.addLayout(options_row)

        self.warning_label = QLabel("", self)
        self.warning_label.setTextFormat(Qt.TextFormat.PlainText)
        self.warning_label.setStyleSheet(
            "QLabel { color: #8a4b00; background: #fff3cd; padding: 6px; border-radius: 4px; }"
        )
        self.warning_label.setVisible(False)
        root.addWidget(self.warning_label)

        preview_header_row = QHBoxLayout()
        preview_label = QLabel(t("dialogs.import_wizard.preview_header"), self)
        preview_header_row.addWidget(preview_label)
        preview_header_row.addStretch(1)

        preview_header_row.addWidget(QLabel(t("dialogs.import_wizard.date_target"), self))
        self.date_target_format_combo = QComboBox(self)
        for label, fmt in get_import_date_target_formats():
            self.date_target_format_combo.addItem(label, fmt)
        preview_header_row.addWidget(self.date_target_format_combo)

        root.addLayout(preview_header_row)

        # Coupled container: synced per-column type dropdown bar directly above preview table
        self.preview_container = QWidget(self)
        preview_container_layout = QVBoxLayout(self.preview_container)
        preview_container_layout.setContentsMargins(0, 0, 0, 0)
        preview_container_layout.setSpacing(0)

        bar_height = max(28, self.date_target_format_combo.sizeHint().height() + 4)
        self.column_type_bar = QWidget(self.preview_container)
        self.column_type_bar.setFixedHeight(bar_height)

        self._type_corner_label = QLabel(
            t("dialogs.import_wizard.type_corner"), self.column_type_bar
        )
        self._type_corner_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self._type_clip_widget = QWidget(self.column_type_bar)

        preview_container_layout.addWidget(self.column_type_bar)

        self.preview_table = QTableWidget(self.preview_container)
        self.preview_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.preview_table.setAlternatingRowColors(True)
        self.preview_table.setWordWrap(False)
        vheader = self.preview_table.verticalHeader()
        vheader.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        vheader.setDefaultSectionSize(22)
        hheader = self.preview_table.horizontalHeader()
        hheader.setDefaultSectionSize(135)
        hheader.setMinimumSectionSize(75)
        hheader.setStretchLastSection(False)
        preview_container_layout.addWidget(self.preview_table, 1)

        root.addWidget(self.preview_container, 1)

        # Keep per-column dropdowns pixel-aligned during scroll, column resize, and layout changes
        self.preview_table.horizontalScrollBar().valueChanged.connect(
            self._sync_column_dropdown_geometries
        )
        self.preview_table.horizontalScrollBar().rangeChanged.connect(
            self._sync_column_dropdown_geometries
        )
        hheader.sectionResized.connect(self._sync_column_dropdown_geometries)
        hheader.sectionMoved.connect(self._sync_column_dropdown_geometries)
        hheader.geometriesChanged.connect(self._sync_column_dropdown_geometries)
        vheader.geometriesChanged.connect(self._sync_column_dropdown_geometries)
        self.preview_table.installEventFilter(self)
        self.preview_table.viewport().installEventFilter(self)
        self.column_type_bar.installEventFilter(self)

        bottom_row = QHBoxLayout()
        self.save_default_button = QPushButton(t("common.save_as_default"), self)
        self.save_default_button.setToolTip(t("dialogs.import_wizard.save_default_tooltip"))
        self.save_default_button.clicked.connect(self.save_as_default)
        self.save_default_status_label = QLabel("", self)
        self.advanced_repair_button = QPushButton(
            t("dialogs.import_wizard.advanced_repair_btn"), self
        )
        self.advanced_repair_button.setToolTip(
            t("dialogs.import_wizard.advanced_repair_tooltip")
        )
        self.advanced_repair_button.clicked.connect(self.open_advanced_repair_dialog)
        bottom_row.addWidget(self.save_default_button)
        bottom_row.addWidget(self.save_default_status_label)
        bottom_row.addWidget(self.advanced_repair_button)
        self.advanced_repair_button.setVisible(self._is_csv)
        if self._is_json or self._is_xml:
            # Structured records always derive named columns: header / skip-rows do not apply.
            self.skip_rows_spin.setEnabled(False)
            self.has_header_check.setEnabled(False)
        bottom_row.addStretch(1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setText(t("dialogs.import_wizard.import_btn"))
        cancel_btn = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel_btn is not None:
            cancel_btn.setText(t("common.cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        bottom_row.addWidget(buttons)
        root.addLayout(bottom_row)

        # Wire live preview updates (debounced for free-text edits, immediate for clicks)
        self.encoding_combo.currentTextChanged.connect(self._on_text_option_changed)
        self.delimiter_combo.currentIndexChanged.connect(self._on_delimiter_combo_changed)
        self.custom_delimiter_edit.textChanged.connect(self._on_text_option_changed)
        self.quote_combo.currentIndexChanged.connect(self._on_option_changed)
        self.eol_combo.currentIndexChanged.connect(self._on_option_changed)
        self.skip_rows_spin.valueChanged.connect(self._on_text_option_changed)
        self.has_header_check.toggled.connect(self._on_option_changed)
        self.all_as_text_check.toggled.connect(self._on_all_as_text_toggled)
        self.trim_whitespace_check.toggled.connect(self._on_option_changed)
        self.date_target_format_combo.currentIndexChanged.connect(self._on_option_changed)
        self.sheet_combo.currentIndexChanged.connect(self._on_sheet_changed)
        self.json_path_combo.activated.connect(self._on_json_option_changed)
        line_edit = self.json_path_combo.lineEdit()
        if line_edit is not None:
            line_edit.editingFinished.connect(self._on_json_option_changed)
        self.json_flatten_check.toggled.connect(self._on_json_option_changed)
        self.json_depth_spin.valueChanged.connect(self._on_json_option_changed)
        self.xml_path_combo.activated.connect(self._on_xml_option_changed)
        xml_line_edit = self.xml_path_combo.lineEdit()
        if xml_line_edit is not None:
            xml_line_edit.editingFinished.connect(self._on_xml_option_changed)
        self.xml_attrs_check.toggled.connect(self._on_xml_option_changed)
        self.xml_strip_ns_check.toggled.connect(self._on_xml_strip_ns_toggled)

    def _on_xml_option_changed(self, *_args: object) -> None:
        if self._updating_controls:
            return
        self._column_types.clear()
        self.refresh_preview()

    def _on_xml_strip_ns_toggled(self, *_args: object) -> None:
        if self._updating_controls:
            return
        self._column_types.clear()
        self._updating_controls = True
        try:
            self.xml_path_combo.clear()
        finally:
            self._updating_controls = False
        self.refresh_preview()

    def _current_xml_path(self) -> str | None:
        text = self.xml_path_combo.currentText().strip()
        if not text:
            return None
        idx = self.xml_path_combo.findText(text)
        if idx >= 0:
            data = self.xml_path_combo.itemData(idx)
            return str(data) if data else text
        return text

    def _on_json_option_changed(self, *_args: object) -> None:
        if self._updating_controls:
            return
        self._column_types.clear()
        self.json_depth_spin.setEnabled(self.json_flatten_check.isChecked())
        self.refresh_preview()

    def _current_json_path(self) -> str:
        text = self.json_path_combo.currentText().strip()
        idx = self.json_path_combo.findText(text)
        if idx >= 0:
            return str(self.json_path_combo.itemData(idx) or "")
        return text

    def _on_sheet_changed(self) -> None:
        if self._updating_controls:
            return
        self._column_types.clear()
        self.refresh_preview()

    def _apply_user_import_preferences(self, detected_cfg: CsvImportConfig) -> None:
        """Apply file-independent user import defaults without touching sniffed dialect."""
        ucfg = self._user_config
        needs_resniff = (
            ucfg.import_has_header != detected_cfg.has_header
            or ucfg.import_trim_whitespace != detected_cfg.trim_whitespace
        )
        badges_changed = (
            ucfg.import_all_as_text != detected_cfg.all_as_text
            or ucfg.import_date_target_format != detected_cfg.import_date_target_format
        )
        self._updating_controls = True
        try:
            self.has_header_check.setChecked(ucfg.import_has_header)
            self.all_as_text_check.setChecked(ucfg.import_all_as_text)
            self.trim_whitespace_check.setChecked(ucfg.import_trim_whitespace)
            self._column_types.clear()

            fmt = ucfg.import_date_target_format
            fmt_idx = self.date_target_format_combo.findData(fmt)
            if fmt_idx >= 0:
                self.date_target_format_combo.setCurrentIndex(fmt_idx)
            elif fmt:
                self.date_target_format_combo.addItem(fmt, fmt)
                self.date_target_format_combo.setCurrentIndex(
                    self.date_target_format_combo.count() - 1
                )
        finally:
            self._updating_controls = False

        if needs_resniff:
            self.refresh_preview()
        else:
            if badges_changed and self._last_headers:
                self.preview_table.setHorizontalHeaderLabels(
                    [
                        f"{excel_col_name(i)}: {name}"
                        f"{_get_col_type_badge(self._effective_column_type(i))}"
                        for i, name in enumerate(self._last_headers)
                    ]
                )
            self._sync_column_dropdown_values()

    def save_as_default(self) -> UserConfig:
        """Persist only stable import preferences (never file-specific dialect parameters)."""
        cfg = load_user_config(self._config_path)
        cfg.import_all_as_text = self.all_as_text_check.isChecked()
        cfg.import_trim_whitespace = self.trim_whitespace_check.isChecked()
        cfg.import_has_header = self.has_header_check.isChecked()
        cfg.import_date_target_format = str(
            self.date_target_format_combo.currentData() or "YYYY-MM-DD"
        )
        save_user_config(cfg, path=self._config_path)
        self._user_config = cfg
        self.save_default_status_label.setText(t("dialogs.import_wizard.save_default_done"))
        self.defaults_saved.emit(cfg)
        return cfg

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self._sync_column_dropdown_geometries)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched in (
            self.preview_table,
            self.preview_table.viewport(),
            self.column_type_bar,
        ) and event.type() in (
            QEvent.Type.Resize,
            QEvent.Type.Show,
            QEvent.Type.LayoutRequest,
        ):
            self._sync_column_dropdown_geometries()
            if event.type() == QEvent.Type.Show:
                QTimer.singleShot(0, self._sync_column_dropdown_geometries)
        return super().eventFilter(watched, event)

    def _effective_column_type(self, col_idx: int) -> ImportColumnType:
        if self.all_as_text_check.isChecked():
            return "text"
        return self._column_types.get(col_idx, "auto")

    def column_type_combo_for(self, col_idx: int) -> QComboBox:
        """Return the per-column type selector QComboBox for `col_idx`."""
        return self.column_type_combos[col_idx]

    def _rebuild_column_dropdowns(self, headers: list[str]) -> None:
        """Ensure exactly one synced QComboBox exists per preview column."""
        if len(headers) != len(self.column_type_combos):
            for old_combo in self.column_type_combos:
                old_combo.setParent(None)
                old_combo.deleteLater()
            self.column_type_combos.clear()

            type_options = get_import_column_type_options()
            for col_idx in range(len(headers)):
                combo = LazyPopupComboBox(
                    self._type_clip_widget,
                    popup_min_width=220,
                    min_hint_width=48,
                )
                for label, value in type_options:
                    combo.addItem(label, value)
                combo.currentIndexChanged.connect(
                    lambda _idx, c=col_idx: self._on_column_dropdown_changed(c)
                )
                combo.show()
                self.column_type_combos.append(combo)

        for col_idx, (combo, name) in enumerate(
            zip(self.column_type_combos, headers, strict=True)
        ):
            combo.setToolTip(
                t(
                    "dialogs.import_wizard.col_type_tooltip",
                    col_letter=excel_col_name(col_idx),
                    name=name,
                )
            )

        self._sync_column_dropdown_values()
        self._sync_column_dropdown_geometries()
        QTimer.singleShot(0, self._sync_column_dropdown_geometries)

    def _sync_column_dropdown_values(self) -> None:
        """Synchronize all per-column dropdown selections without firing change signals."""
        self._updating_controls = True
        try:
            for col_idx, combo in enumerate(self.column_type_combos):
                eff_type = self._effective_column_type(col_idx)
                idx = combo.findData(eff_type)
                if idx >= 0 and combo.currentIndex() != idx:
                    combo.setCurrentIndex(idx)
        finally:
            self._updating_controls = False

    def _sync_column_dropdown_geometries(self, *_args: object) -> None:
        """Align every per-column QComboBox with its preview_table column header."""
        hheader = self.preview_table.horizontalHeader()
        vheader = self.preview_table.verticalHeader()
        vp = self.preview_table.viewport()

        vp_top_left = vp.mapTo(self.preview_container, QPoint(0, 0))
        left_x = vp_top_left.x()
        if left_x <= 0:
            left_x = self.preview_table.frameWidth() + (
                vheader.width() if vheader.isVisible() else 0
            )

        vp_width = vp.width()
        if vp_width <= 0:
            vp_width = max(0, self.column_type_bar.width() - left_x)

        bar_h = self.column_type_bar.height()
        self._type_corner_label.setGeometry(0, 0, max(0, left_x - 3), bar_h)
        self._type_clip_widget.setGeometry(left_x, 0, max(0, vp_width), bar_h)

        # Position only visible column dropdowns on wide (>32 col) tables to avoid 200x setGeometry
        # per scroll pixel, while keeping all combos positioned on narrow (<=32 col) tables.
        cull_offscreen = len(self.column_type_combos) > 32
        eff_vp_w = vp_width if vp_width > 0 else max(800, self.width() - left_x)
        pad_y = 2
        combo_h = max(20, bar_h - 2 * pad_y)
        for col_idx, combo in enumerate(self.column_type_combos):
            sec_x = hheader.sectionViewportPosition(col_idx)
            sec_w = hheader.sectionSize(col_idx)
            in_view = (not cull_offscreen) or (
                sec_w > 0 and (sec_x + sec_w) > 0 and sec_x < eff_vp_w
            )
            if in_view:
                if not combo.isVisible():
                    combo.show()
                target_x = sec_x + 1
                target_w = max(0, sec_w - 2)
                g = combo.geometry()
                if (
                    g.x() != target_x
                    or g.y() != pad_y
                    or g.width() != target_w
                    or g.height() != combo_h
                ):
                    combo.setGeometry(target_x, pad_y, target_w, combo_h)
            elif combo.isVisible():
                combo.hide()

    def _on_all_as_text_toggled(self, checked: bool) -> None:
        if self._updating_controls:
            return
        if checked:
            self._column_types.clear()
        else:
            # Blanket Text columns switch back to Standard ("auto") when unchecked manually
            self._column_types = {
                k: v for k, v in self._column_types.items() if v != "text"
            }
        self._sync_column_dropdown_values()
        self.refresh_preview()

    def _on_column_dropdown_changed(self, col_idx: int) -> None:
        if self._updating_controls:
            return
        if col_idx < 0 or col_idx >= len(self.column_type_combos):
            return
        col_type: ImportColumnType = self.column_type_combos[col_idx].currentData() or "auto"
        self._apply_column_type_change(col_idx, col_type)

    def _apply_column_type_change(self, col_idx: int, col_type: ImportColumnType) -> None:
        if col_idx < 0:
            return
        num_cols = len(self._last_headers)

        if self.all_as_text_check.isChecked():
            if col_type == "text":
                self._sync_column_dropdown_values()
                return
            # Diverging one column from global "all_as_text": uncheck the global box
            # while explicitly preserving all other columns as "text".
            self._column_types = {i: "text" for i in range(num_cols) if i != col_idx}
            if col_type != "auto":
                self._column_types[col_idx] = col_type
            self._updating_controls = True
            try:
                self.all_as_text_check.setChecked(False)
            finally:
                self._updating_controls = False
        else:
            if col_type == "auto":
                self._column_types.pop(col_idx, None)
            else:
                self._column_types[col_idx] = col_type

            # Reverse feedback: if every visible column is now "text", re-check all_as_text
            if num_cols > 0 and all(
                self._column_types.get(i, "auto") == "text" for i in range(num_cols)
            ):
                self._column_types.clear()
                self._updating_controls = True
                try:
                    self.all_as_text_check.setChecked(True)
                finally:
                    self._updating_controls = False

        self._sync_column_dropdown_values()
        self.refresh_preview()

    def set_column_type(self, col_idx: int, col_type: ImportColumnType) -> None:
        """Programmatically set a column's import type and refresh the preview."""
        self._apply_column_type_change(col_idx, col_type)

    def _on_delimiter_combo_changed(self) -> None:
        is_custom = self.delimiter_combo.currentData() == "__custom__"
        self.custom_delimiter_edit.setEnabled(is_custom)
        if is_custom and not self.custom_delimiter_edit.text():
            self.custom_delimiter_edit.setFocus()
        self._on_option_changed()

    def _on_text_option_changed(self, *_args: object) -> None:
        if self._updating_controls:
            return
        if self.isVisible():
            self._preview_timer.start()
        else:
            self.refresh_preview()

    def _on_option_changed(self) -> None:
        if self._updating_controls:
            return
        self.refresh_preview()

    def get_repair_config(self) -> JaggedRepairConfig | None:
        """Return the Weg 2 `JaggedRepairConfig` if chosen via Advanced Import, else None."""
        return self._repair_config

    def _validate_csv_controls(self) -> bool:
        if not self._is_csv:
            return True
        delim_data = self.delimiter_combo.currentData()
        if delim_data == "__custom__":
            delimiter = self.custom_delimiter_edit.text()
            if len(delimiter) != 1 or delimiter in ("\r", "\n"):
                QMessageBox.warning(
                    self,
                    t("common.invalid_delimiter_title"),
                    t("common.invalid_delimiter_msg"),
                )
                return False
        else:
            delimiter = str(delim_data)

        quote_char = self.quote_combo.currentData()
        if isinstance(quote_char, str) and quote_char and quote_char == delimiter:
            QMessageBox.warning(
                self,
                t("common.invalid_delimiter_title"),
                t("common.delimiter_equals_quote_msg"),
            )
            return False

        enc = self.encoding_combo.currentText().strip() or "utf-8"
        if not is_valid_text_encoding(enc):
            QMessageBox.warning(
                self,
                t("dialogs.settings.invalid_encoding_title"),
                safe_plain_dialog_text(t("dialogs.settings.invalid_encoding_msg", encoding=enc)),
            )
            return False
        return True

    def accept(self) -> None:
        if self._repair_config is None and not self._validate_csv_controls():
            return
        self._preview_timer.stop()
        super().accept()

    def done(self, result: int) -> None:
        self._preview_timer.stop()
        super().done(result)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._preview_timer.stop()
        super().closeEvent(event)

    def open_advanced_repair_dialog(self) -> bool:
        """Open Weg 2 'Erweitertes Einlesen (Struktur-Reparatur)' prefilled with current dialect."""
        if not self._validate_csv_controls():
            return False
        dlg = JaggedRepairDialog(
            self.get_config(),
            parent=self,
            initial_repair_cfg=self._repair_config,
        )
        try:
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return False
            self._repair_config = dlg.get_repair_config()
        finally:
            dlg.deleteLater()
        self.accept()
        return True

    def get_config(self) -> CsvImportConfig:
        """Build the current `CsvImportConfig` from all dialog controls."""
        encoding = self.encoding_combo.currentText().strip() or "utf-8"

        delim_data = self.delimiter_combo.currentData()
        if delim_data == "__custom__":
            custom_text = self.custom_delimiter_edit.text()
            delimiter = custom_text[0] if custom_text else ";"
        else:
            delimiter = str(delim_data)

        quote_char: str | None = self.quote_combo.currentData()
        line_terminator: LineTerminatorOption = self.eol_combo.currentData()

        target_fmt = str(self.date_target_format_combo.currentData() or "YYYY-MM-DD")
        all_as_text = self.all_as_text_check.isChecked()
        if all_as_text:
            effective_col_types: dict[int, ImportColumnType] = {}
        elif self._last_headers:
            num_cols = len(self._last_headers)
            effective_col_types = {
                k: v for k, v in self._column_types.items() if 0 <= k < num_cols
            }
        else:
            effective_col_types = dict(self._column_types)

        return CsvImportConfig(
            path=self._file_path,
            encoding=encoding,
            delimiter=delimiter,
            quote_char=quote_char,
            line_terminator=line_terminator,
            has_header=(
                True if (self._is_json or self._is_xml) else self.has_header_check.isChecked()
            ),
            skip_rows=0 if (self._is_json or self._is_xml) else self.skip_rows_spin.value(),
            all_as_text=all_as_text,
            column_types=effective_col_types,
            import_date_target_format=target_fmt,
            trim_whitespace=self.trim_whitespace_check.isChecked(),
            source_format=(
                "spreadsheet"
                if self._is_spreadsheet
                else "json"
                if self._is_json
                else "xml"
                if self._is_xml
                else "auto"
            ),
            sheet_name=(
                str(self.sheet_combo.currentData())
                if self._is_spreadsheet and self.sheet_combo.currentData() is not None
                else None
            ),
            json_array_path=(
                self._current_json_path()
                if (
                    self._is_json
                    and self.json_path_combo.isEnabled()
                    and (
                        self.json_path_combo.count() > 0
                        or bool(self.json_path_combo.currentText().strip())
                    )
                )
                else None
            ),
            json_flatten=self.json_flatten_check.isChecked(),
            json_flatten_depth=self.json_depth_spin.value(),
            xml_record_path=self._current_xml_path() if self._is_xml else None,
            xml_include_attributes=self.xml_attrs_check.isChecked(),
            xml_strip_namespaces=self.xml_strip_ns_check.isChecked(),
        )

    def refresh_preview(self) -> None:
        """Re-sniff the cached 256 KB prefix with current overrides and update the preview table."""
        self._preview_timer.stop()
        cfg = self.get_config()
        if self._is_csv and not is_valid_text_encoding(cfg.encoding):
            self.warning_label.setText(
                t("dialogs.settings.invalid_encoding_msg", encoding=cfg.encoding)
            )
            self.warning_label.setVisible(True)
            return
        result = self._engine.sniff(
            self._file_path, override=cfg, raw_sample=self._cached_raw_sample
        )
        self._apply_sniff_result(result, populate_controls=False)

    def _populate_json_controls(self, result: SniffResult) -> None:
        paths = list(result.available_json_paths)
        chosen = result.detected_config.json_array_path or ""
        self._updating_controls = True
        try:
            self.json_layout_label.setText(
                t(f"dialogs.import_wizard.json_layout_{result.json_layout or 'json'}")
            )
            self.json_path_combo.setEnabled(result.json_layout != "ndjson")
            self.json_flatten_check.setEnabled(True)
            self.json_depth_spin.setEnabled(self.json_flatten_check.isChecked())
            existing = [
                str(self.json_path_combo.itemData(i) or "")
                for i in range(self.json_path_combo.count())
            ]
            if existing != paths:
                self.json_path_combo.clear()
                for p in paths:
                    if p == "":
                        label = t("dialogs.import_wizard.json_path_root")
                    elif p == "$":
                        label = t("dialogs.import_wizard.json_path_object")
                    else:
                        label = p
                    self.json_path_combo.addItem(label, p)
            idx = self.json_path_combo.findData(chosen)
            if idx >= 0:
                self.json_path_combo.setCurrentIndex(idx)
        finally:
            self._updating_controls = False

    def _populate_xml_controls(self, result: SniffResult) -> None:
        paths = list(result.available_xml_paths)
        chosen = result.detected_config.xml_record_path or ""
        self._updating_controls = True
        try:
            existing = [
                str(self.xml_path_combo.itemData(i) or "")
                for i in range(self.xml_path_combo.count())
            ]
            if existing != paths:
                self.xml_path_combo.clear()
                for p in paths:
                    self.xml_path_combo.addItem(p, p)
            idx = self.xml_path_combo.findData(chosen)
            if idx >= 0:
                self.xml_path_combo.setCurrentIndex(idx)
            elif chosen:
                self.xml_path_combo.setCurrentText(chosen)
        finally:
            self._updating_controls = False

    def _apply_sniff_result(self, result: SniffResult, populate_controls: bool) -> None:
        if self._is_spreadsheet:
            self._updating_controls = True
            try:
                if self.sheet_combo.count() != len(result.available_sheets) or populate_controls:
                    self.sheet_combo.clear()
                    for name in result.available_sheets:
                        self.sheet_combo.addItem(name, name)
                target = result.detected_config.sheet_name
                idx = self.sheet_combo.findData(target) if target is not None else -1
                if idx >= 0:
                    self.sheet_combo.setCurrentIndex(idx)
            finally:
                self._updating_controls = False
        if self._is_json:
            self._populate_json_controls(result)
        if self._is_xml:
            self._populate_xml_controls(result)
        if populate_controls and self._is_csv:
            self._updating_controls = True
            try:
                cfg = result.detected_config

                # Encoding
                enc_idx = self.encoding_combo.findText(cfg.encoding)
                if enc_idx >= 0:
                    self.encoding_combo.setCurrentIndex(enc_idx)
                else:
                    self.encoding_combo.setCurrentText(cfg.encoding)

                # Delimiter
                delim_idx = self.delimiter_combo.findData(cfg.delimiter)
                if delim_idx >= 0:
                    self.delimiter_combo.setCurrentIndex(delim_idx)
                    self.custom_delimiter_edit.setEnabled(False)
                else:
                    custom_idx = self.delimiter_combo.findData("__custom__")
                    self.delimiter_combo.setCurrentIndex(custom_idx)
                    self.custom_delimiter_edit.setEnabled(True)
                    self.custom_delimiter_edit.setText(cfg.delimiter)

                # Quote char
                q_idx = self.quote_combo.findData(cfg.quote_char)
                if q_idx >= 0:
                    self.quote_combo.setCurrentIndex(q_idx)

                # Line terminator
                eol_idx = self.eol_combo.findData(cfg.line_terminator)
                if eol_idx >= 0:
                    self.eol_combo.setCurrentIndex(eol_idx)

                self.skip_rows_spin.setValue(cfg.skip_rows)
                self.has_header_check.setChecked(cfg.has_header)
                self.all_as_text_check.setChecked(cfg.all_as_text)
                self.trim_whitespace_check.setChecked(cfg.trim_whitespace)
                if cfg.all_as_text:
                    self._column_types.clear()
                else:
                    self._column_types = dict(cfg.column_types)
            finally:
                self._updating_controls = False

        self.detected_eol_label.setText(f"({result.detected_eol_display})")

        if result.had_encoding_replacements:
            self.warning_label.setText(t("dialogs.import_wizard.encoding_warning"))
            self.warning_label.setVisible(True)
        else:
            self.warning_label.setVisible(False)

        headers = result.preview_headers
        rows = result.preview_rows
        col_count_changed = len(headers) != self.preview_table.columnCount()
        self._last_headers = list(headers)

        self.preview_table.setUpdatesEnabled(False)
        try:
            if col_count_changed:
                self.preview_table.clear()
                self.preview_table.setColumnCount(len(headers))
            else:
                self.preview_table.clearContents()

            self.preview_table.setRowCount(len(rows))
            self.preview_table.setHorizontalHeaderLabels(
                [
                    f"{excel_col_name(i)}: {name}"
                    f"{_get_col_type_badge(self._effective_column_type(i))}"
                    for i, name in enumerate(headers)
                ]
            )
            for r_idx, row in enumerate(rows):
                for c_idx, cell in enumerate(row):
                    self.preview_table.setItem(r_idx, c_idx, QTableWidgetItem(cell))
        finally:
            self.preview_table.setUpdatesEnabled(True)

        self._rebuild_column_dropdowns(headers)
