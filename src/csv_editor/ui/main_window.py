"""Main application window for the High-Performance CSV Editor."""

from __future__ import annotations

import logging
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from PySide6.QtCore import (
    QItemSelectionModel,
    QLibraryInfo,
    QLocale,
    QProcess,
    QSettings,
    Qt,
    QThreadPool,
    QTimer,
    QTranslator,
)
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QCloseEvent,
    QDragEnterEvent,
    QDropEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from csv_editor.crash_log import (
    get_crash_log_path as get_crash_log_path,
)
from csv_editor.crash_log import (
    install_crash_hook,
)
from csv_editor.engine._formula_wizard_helpers import (
    format_friendly_calc_error,
    is_probable_grid_formula,
    normalize_grid_formula_to_row1,
)
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.file_lock import (
    DocumentLockManager,
    FileFingerprint,
    capture_file_fingerprint,
    has_external_modification,
)
from csv_editor.engine.importers import (
    JSON_EXTENSIONS,
    SPREADSHEET_EXTENSIONS,
    XML_EXTENSIONS,
    is_non_csv_source,
)
from csv_editor.engine.jagged_repair import JaggedRepairConfig, JaggedRepairSummary
from csv_editor.engine.recipe import Recipe, RecipeRunner
from csv_editor.engine.types import (
    OVERSIZED_CELL_DIAGNOSTIC_CHARS,
    SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD,
    CancelToken,
    ConcreteLineTerminator,
    CsvExportConfig,
    CsvImportConfig,
    ExpressionErrorPolicy,
    ExpressionMode,
    FilterCondition,
    ImportDiagnostics,
    LineTerminatorOption,
    MemoryMode,
    NumberDisplayFormat,
    SelectionStats,
    SortSpec,
    TableSnapshot,
    excel_col_name,
)
from csv_editor.engine.user_config import (
    UserConfig,
    default_config_path,
    load_user_config,
    save_user_config,
)
from csv_editor.i18n import (
    DEFAULT_LANGUAGE,
    SETTINGS_APP,
    SETTINGS_LANGUAGE_KEY,
    SETTINGS_ORG,
    available_languages,
    get_language,
    set_language,
    t,
)
from csv_editor.ui._main_window_actions import (
    build_actions_and_menus,
    create_file_action_icon,
    create_history_arrow_icon,
    create_standard_filter_icon,
)
from csv_editor.ui._text_safety import safe_plain_dialog_text, safe_tooltip
from csv_editor.ui.dialogs.autofilter import AutoFilterDialog
from csv_editor.ui.dialogs.column_type_dialog import ColumnTypeDialog
from csv_editor.ui.dialogs.date_format_dialog import DateFormatDialog
from csv_editor.ui.dialogs.export_dialog import ExportDialog
from csv_editor.ui.dialogs.find_replace import FindReplaceDialog
from csv_editor.ui.dialogs.formula_detected_dialog import FormulaDetectedDialog
from csv_editor.ui.dialogs.import_wizard import ImportWizardDialog
from csv_editor.ui.dialogs.jagged_repair_dialog import (
    CollapseOverlongDialog,
    JaggedRepairDialog,
)
from csv_editor.ui.dialogs.mass_ops import (
    DeduplicateDialog,
    DeleteEveryNthDialog,
    TextTransformDialog,
)
from csv_editor.ui.dialogs.mojibake_repair import MojibakeRepairDialog
from csv_editor.ui.dialogs.python_calc import FormulaWizardDialog, PythonCalcDialog
from csv_editor.ui.dialogs.recipe_panel import (
    RecipePanelDialog,
    confirm_recipe_code_execution,
)
from csv_editor.ui.dialogs.settings_dialog import SettingsDialog
from csv_editor.ui.dialogs.sort_dialog import SortDialog
from csv_editor.ui.dialogs.standard_filter_dialog import StandardFilterDialog
from csv_editor.ui.dialogs.text_to_cols import TextToColumnsDialog
from csv_editor.ui.formula_bar import FormulaBar
from csv_editor.ui.splash import (
    ArpoGridApplication as ArpoGridApplication,
)
from csv_editor.ui.splash import (
    FileOpenEventController as FileOpenEventController,
)
from csv_editor.ui.splash import (
    StartupSplash,
    create_gui_application,
    show_crash_dialog,
)
from csv_editor.ui.table_model import (
    PAGE_CACHE_BYTE_CAP_DEFAULT,
    PAGE_CACHE_BYTE_CAP_ECO,
    VirtualCsvTableModel,
)
from csv_editor.ui.table_view import ROW_HEIGHT_PX as ROW_HEIGHT_PX
from csv_editor.ui.table_view import SpreadsheetTableView
from csv_editor.ui.workers import (
    CellValueFetchRunnable,
    CellValueFetchSignals,
    ProgressDialog,
    TaskCallable,
    TaskWorker,
)

_PSUTIL_PROC: Any | None = None
_DIRTY_SENTINEL: object = object()


def get_process_rss_mb() -> float:
    """Return current process resident set size (RSS) in megabytes."""
    global _PSUTIL_PROC
    try:
        if _PSUTIL_PROC is None:
            import psutil  # type: ignore[import-untyped]

            _PSUTIL_PROC = psutil.Process(os.getpid())
        return float(_PSUTIL_PROC.memory_info().rss) / (1024 * 1024)
    except Exception:  # noqa: BLE001
        pass

    # Lightweight Linux fallback without psutil
    try:
        with open("/proc/self/statm", encoding="ascii") as fh:
            parts = fh.read().split()
            if len(parts) >= 2:
                pages = int(parts[1])
                page_size = os.sysconf("SC_PAGE_SIZE")
                return (pages * page_size) / (1024 * 1024)
    except Exception:  # noqa: BLE001
        pass

    return 0.0


def _dispose_modal_dialog(dialog: Any) -> None:
    """Schedule Qt cleanup for a short-lived modal dialog (safe with minimal test stubs)."""
    delete_later = getattr(dialog, "deleteLater", None)
    if callable(delete_later):
        delete_later()


# Backwards-compatible aliases for icon builders extracted into `_main_window_actions.py`.
_create_history_arrow_icon = create_history_arrow_icon
_create_file_action_icon = create_file_action_icon
_create_standard_filter_icon = create_standard_filter_icon


SUPPORTED_OPEN_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".csv",
        ".tsv",
        ".txt",
        ".dat",
        ".tab",
        *JSON_EXTENSIONS,
        *SPREADSHEET_EXTENSIONS,
        *XML_EXTENSIONS,
    }
)


def is_supported_open_file(path: Path) -> bool:
    """Return True if `path` has a file extension supported for opening or recipe loading."""
    name = path.name.lower()
    return name.endswith(".csvrecipe.json") or path.suffix.lower() in SUPPORTED_OPEN_EXTENSIONS


def _looks_like_recipe_file(path: Path) -> bool:
    """Return True if a dropped `.json` file is a CSV recipe template (not a data file)."""
    name = path.name.lower()
    if name.endswith(".csvrecipe.json"):
        return True
    if path.suffix.lower() != ".json":
        return False
    try:
        with open(path, "rb") as fh:
            head = fh.read(4096).decode("utf-8", errors="replace")
    except OSError:
        return False
    return head.lstrip("\ufeff \t\r\n").startswith("{") and (
        '"steps"' in head and '"version"' in head
    )


def _detect_concrete_eol(
    path: Path | None,
    line_terminator: LineTerminatorOption = "auto",
) -> ConcreteLineTerminator:
    """Resolve an import line terminator ('auto' or explicit) to a concrete export EOL."""
    if line_terminator in ("\r\n", "\n", "\r"):
        return line_terminator
    if path is not None:
        try:
            with open(path, "rb") as fh:
                sample = fh.read(65_536)
            if b"\r\n" in sample:
                return "\r\n"
            if b"\n" in sample:
                return "\n"
            if b"\r" in sample:
                return "\r"
        except OSError:
            pass
    return "\r\n" if os.name == "nt" else "\n"


_logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Primary desktop window hosting menus, toolbar, virtual QTableView, and status bar."""

    # Actions, menus, and toolbars populated by `_main_window_actions.build_actions_and_menus`.
    action_new: QAction
    action_open: QAction
    action_save: QAction
    action_export: QAction
    action_run_template: QAction
    action_exit: QAction
    action_undo: QAction
    action_redo: QAction
    action_copy: QAction
    action_cut: QAction
    action_paste: QAction
    action_clear: QAction
    action_insert_rows: QAction
    action_delete_rows: QAction
    action_fill_down: QAction
    action_fill_right: QAction
    action_goto: QAction
    action_find: QAction
    action_replace: QAction
    action_sort: QAction
    action_toggle_autofilter: QAction
    action_standard_filter: QAction
    action_reset_filters: QAction
    action_promote_row_header_delete_above: QAction
    action_promote_row_header: QAction
    action_demote_header_to_row: QAction
    action_delete_header_row: QAction
    action_delete_visible_filtered: QAction
    action_keep_only_filtered: QAction
    action_delete_every_nth: QAction
    action_deduplicate: QAction
    action_transform_text: QAction
    action_text_to_cols: QAction
    action_mojibake_repair: QAction
    action_column_type: QAction
    action_date_format: QAction
    action_collapse_overlong: QAction
    action_merge_newline_row: QAction
    formulas_menu: QMenu
    action_formula_wizard: QAction
    action_formula_count_freq: QAction
    action_formula_lookup_col: QAction
    action_enable_python_code: QAction
    action_python_calc: QAction
    action_recipe_panel: QAction
    action_mem_auto: QAction
    action_mem_eco: QAction
    action_mem_turbo: QAction
    action_num_fmt_international: QAction
    action_num_fmt_german: QAction
    action_num_fmt_dot_only: QAction
    action_num_fmt_comma_only: QAction
    language_menu: QMenu
    language_action_group: QActionGroup
    language_actions: dict[str, QAction]
    action_settings: QAction
    action_about: QAction
    main_toolbar: QToolBar
    data_toolbar: QToolBar

    def __init__(
        self,
        engine: CsvEngine | None = None,
        parent: QWidget | None = None,
        confirm_unsaved_on_close: bool | None = None,
        config_path: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine if engine is not None else CsvEngine()
        self._config_path: Path | None = config_path
        self._user_config: UserConfig = UserConfig()
        self._current_file: Path | None = None
        self._last_open_dir: Path | None = None
        self._source_is_non_csv: bool = False
        self._clean_snapshot: object | None = None
        self._snapshot_header_modes: dict[int, bool] = {}
        self._in_history_step: bool = False
        self._active_export_template: CsvExportConfig | None = None
        self._lock_manager = DocumentLockManager()
        self._doc_open_mode: Literal["normal", "read_only", "working_copy"] = "normal"
        self._lossy_save_confirmed: bool = False
        self._working_copy_source_name: str | None = None
        self._file_fingerprint: FileFingerprint | None = None
        self._last_lock_heartbeat: float = 0.0
        self._lock_io_pool = QThreadPool(self)
        self._lock_io_pool.setMaxThreadCount(1)
        self._heartbeat_in_flight: bool = False
        self._lock_workers: set[TaskWorker] = set()
        self._confirm_unsaved_on_close: bool = (
            confirm_unsaved_on_close
            if confirm_unsaved_on_close is not None
            else ("PYTEST_CURRENT_TEST" not in os.environ)
        )
        self._force_closing: bool = False
        self._is_closing: bool = False
        self._ui_doc_generation: int = 0
        self._active_tasks: list[tuple[TaskWorker, ProgressDialog]] = []
        self._staged_locks: set[DocumentLockManager] = set()
        self._pending_phantom_edits: int = 0
        self._deferred_after_phantom_edits: list[Callable[[], Any]] = []
        self._deferred_save_after_phantom: tuple[bool, Callable[[], None] | None] | None = None
        self._deferred_close_after_phantom: bool = False
        self._pending_external_opens: list[Path] = []
        self._find_dialog: FindReplaceDialog | None = None
        self._stats_generation: int = 0
        self._stats_cancel: CancelToken | None = None
        self._stats_workers: set[TaskWorker] = set()

        self.setWindowTitle(t("window.title_empty"))
        self.resize(1200, 760)
        self.setAcceptDrops(True)

        self._model = VirtualCsvTableModel(self._engine, parent=self)
        self._model.set_task_runner(self._run_model_task)
        self._model.snapshot_changed.connect(self._on_snapshot_changed)
        self._model.dataChanged.connect(self._on_model_data_changed)
        self._model.page_fetch_failed.connect(self._on_page_fetch_failed)
        self._table_view = SpreadsheetTableView(
            self._engine,
            parent=self,
            task_runner=self._run_table_task,
        )
        self._table_view.setModel(self._model)
        self._table_view.filter_requested.connect(self.open_autofilter_dialog)
        self._table_view.sort_requested.connect(self.toggle_column_sort)
        self._table_view.sort_direction_requested.connect(self.sort_by_column)
        self._table_view.mojibake_requested.connect(self.open_mojibake_dialog)
        self._table_view.column_type_requested.connect(self.open_column_type_dialog)
        self._table_view.date_format_requested.connect(self.open_date_format_dialog)
        self._table_view.collapse_overlong_requested.connect(self.open_collapse_overlong_dialog)
        self._table_view.merge_newline_row_requested.connect(self.merge_next_unfiltered_row_at)
        self._table_view.current_cell_changed.connect(self._on_current_cell_changed)
        self._table_view.header_cell_changed.connect(self._on_header_cell_changed)
        self._table_view.header_renamed.connect(self._on_header_renamed)
        self._table_view.autofilter_toggled.connect(self._on_table_autofilter_toggled)
        if self._table_view.selectionModel() is not None:
            self._table_view.selectionModel().selectionChanged.connect(
                self._schedule_selection_stats
            )

        self._formula_bar = FormulaBar(self)
        self._formula_bar_fetch_seq: int = 0
        self._formula_bar_fetch_cancel: CancelToken | None = None
        self._formula_bar_fetch_signals = CellValueFetchSignals(self)
        self._formula_bar_fetch_signals.loaded.connect(self._on_formula_bar_full_value_loaded)
        self._formula_bar_fetch_signals.failed.connect(self._on_formula_bar_full_value_failed)
        self._formula_bar_fetch_target: (
            tuple[int, int, str, int | None, str | None, str, TableSnapshot, int, int] | None
        ) = None
        self._formula_bar.commit_requested.connect(self._on_formula_bar_commit)
        self._formula_bar.commit_and_advance_requested.connect(
            self._on_formula_bar_commit_and_advance
        )
        self._formula_bar.cancel_requested.connect(self._on_formula_bar_cancel)
        self._formula_bar.open_formula_wizard_requested.connect(
            lambda: self.open_formula_wizard()
        )
        self._formula_bar.open_python_dialog_requested.connect(self.open_python_calc_dialog)
        self._table_view.set_manual_cell_commit_interceptor(
            self._handle_manual_cell_equals_prompt
        )

        central = QWidget(self)
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(self._formula_bar)
        central_layout.addWidget(self._table_view, 1)
        self.setCentralWidget(central)

        self._build_actions_and_menus()
        self._build_status_bar()
        self._init_user_config()
        self._update_ui_state()

        self._stats_timer = QTimer(self)
        self._stats_timer.setSingleShot(True)
        self._stats_timer.setInterval(100)
        self._stats_timer.timeout.connect(self._dispatch_selection_stats)

        self._ram_timer = QTimer(self)
        self._ram_timer.setInterval(4000)
        self._ram_timer.timeout.connect(self._update_ram_label)
        self._ram_timer.start()
        self._update_ram_label()

    @property
    def engine(self) -> CsvEngine:
        return self._engine

    @property
    def table_model(self) -> VirtualCsvTableModel:
        return self._model

    @property
    def table_view(self) -> SpreadsheetTableView:
        return self._table_view

    @property
    def formula_bar(self) -> FormulaBar:
        return self._formula_bar

    @property
    def is_dirty(self) -> bool:
        """Return True if the active document has unsaved modifications."""
        if self._pending_phantom_edits > 0:
            return True
        snap = self._model.snapshot
        if snap is None or self._clean_snapshot is None:
            return False
        return snap is not self._clean_snapshot

    def mark_clean(self) -> None:
        """Mark the currently displayed snapshot as clean (saved)."""
        self._clean_snapshot = self._model.snapshot
        self._update_ui_state()

    def _on_snapshot_changed(self, snapshot: object) -> None:
        if snapshot is None:
            self._clean_snapshot = None
            self._snapshot_header_modes.clear()
        elif isinstance(snapshot, TableSnapshot):
            if self._clean_snapshot is None:
                self._clean_snapshot = snapshot
            if not self._in_history_step:
                snap_key = id(snapshot)
                self._snapshot_header_modes.pop(snap_key, None)
                while len(self._snapshot_header_modes) >= 512:
                    self._snapshot_header_modes.pop(next(iter(self._snapshot_header_modes)))
                self._snapshot_header_modes[snap_key] = self._table_view.has_header_mode
        self._update_ui_state()
        if self._find_dialog is not None and self._model.snapshot is not None:
            self._find_dialog.set_columns(self._model.snapshot.columns)
        self._schedule_selection_stats()
        self._sync_formula_bar_from_current_cell()

    def _run_model_task(
        self,
        title: str,
        initial_message: str,
        fn: TaskCallable,
        on_finished: Callable[[Any], None],
    ) -> None:
        """Run an async model edit (e.g. >50k phantom materialization) tracked for Ctrl+S/close."""
        self._pending_phantom_edits += 1

        def _finish_edit(res: Any) -> None:
            try:
                on_finished(res)
            finally:
                self._pending_phantom_edits = max(0, self._pending_phantom_edits - 1)
                if self._pending_phantom_edits == 0:
                    callbacks = list(self._deferred_after_phantom_edits)
                    self._deferred_after_phantom_edits.clear()
                    deferred_save = self._deferred_save_after_phantom
                    self._deferred_save_after_phantom = None
                    deferred_close = self._deferred_close_after_phantom
                    self._deferred_close_after_phantom = False
                    for cb in callbacks:
                        QTimer.singleShot(0, cb)
                    if deferred_save is not None:
                        save_close, save_cb = deferred_save
                        eff_close = save_close or deferred_close
                        QTimer.singleShot(
                            0,
                            lambda c=eff_close, fn=save_cb: self.save_current_file(
                                close_after_save=c,
                                on_saved_callback=fn,
                            ),
                        )
                    elif deferred_close:
                        QTimer.singleShot(0, self.close)

        def _abort_edit(*_args: Any) -> None:
            self._pending_phantom_edits = max(0, self._pending_phantom_edits - 1)
            if self._pending_phantom_edits == 0:
                had_deferred = bool(
                    self._deferred_after_phantom_edits
                    or self._deferred_save_after_phantom is not None
                    or self._deferred_close_after_phantom
                )
                self._deferred_after_phantom_edits.clear()
                self._deferred_save_after_phantom = None
                self._deferred_close_after_phantom = False
                if had_deferred:
                    self.statusBar().showMessage(t("status.operation_cancelled"), 6000)

        self._run_background_task(
            title=title,
            initial_message=initial_message,
            fn=fn,
            on_finished=_finish_edit,
            on_cancelled=_abort_edit,
            on_failed=_abort_edit,
            on_stale=_abort_edit,
        )

    def _run_table_task(
        self,
        title: str,
        initial_message: str,
        fn: TaskCallable,
        on_finished: Callable[[Any], None],
    ) -> None:
        self._run_background_task(
            title=title,
            initial_message=initial_message,
            fn=fn,
            on_finished=on_finished,
        )

    def _build_actions_and_menus(self) -> None:
        build_actions_and_menus(self)

    def _build_status_bar(self) -> None:
        sb = self.statusBar()
        self.row_count_label = QLabel(t("status.no_file"), self)
        self.row_count_label.setTextFormat(Qt.TextFormat.PlainText)
        self.reset_filters_button = QPushButton(t("menu.actions.reset_filters"), self)
        self.reset_filters_button.clicked.connect(self.reset_all_filters)
        self.reset_filters_button.setVisible(False)
        self.selection_stats_label = QLabel("", self)
        self.selection_stats_label.setTextFormat(Qt.TextFormat.PlainText)
        self.ram_label = QLabel(t("status.ram_initial"), self)
        self.ram_label.setTextFormat(Qt.TextFormat.PlainText)
        sb.addWidget(self.row_count_label)
        sb.addWidget(self.reset_filters_button)
        sb.addPermanentWidget(self.selection_stats_label, 1)
        sb.addPermanentWidget(self.ram_label)

    # ------------------------------------------------------------------
    # Language Switch with Forced Restart (Phase 28)
    # ------------------------------------------------------------------

    def _sync_language_actions(self, lang_code: str) -> None:
        for code, action in self.language_actions.items():
            action.setChecked(code == lang_code)

    def _confirm_discard_before_restart(self, target_lang: str) -> bool:
        """Ask before discarding unsaved edits prior to restarting for a language change."""
        self._commit_active_editors()
        if not self._confirm_unsaved_on_close or not self.is_dirty:
            return True
        box = QMessageBox(self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(t("dialogs.unsaved.title"))
        box.setText(t("dialogs.unsaved.before_restart"))
        btn_save = box.addButton(t("common.save"), QMessageBox.ButtonRole.AcceptRole)
        btn_discard = box.addButton(t("common.discard"), QMessageBox.ButtonRole.DestructiveRole)
        btn_cancel = box.addButton(t("common.cancel"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_save)
        box.exec()
        clicked = box.clickedButton()
        if clicked is btn_discard:
            return True
        if clicked is btn_save:
            started = self.save_current_file(
                on_saved_callback=lambda: self._complete_language_restart(target_lang)
            )
            if not started:
                self._sync_language_actions(get_language())
            return False
        _ = btn_cancel
        self._sync_language_actions(get_language())
        return False

    def _build_relaunch_command(self) -> tuple[str, list[str]]:
        """Build `(program, arguments)` to spawn a fresh instance of ArpoGrid."""
        args: list[str] = []
        if not getattr(sys, "frozen", False):
            args.extend(["-m", "csv_editor.main"])
        if self._current_file is not None and self._current_file.is_file():
            args.append(str(self._current_file))
        return sys.executable, args

    def _relaunch_application(self) -> bool:
        """Start a detached replacement process for the application."""
        program, args = self._build_relaunch_command()
        return bool(QProcess.startDetached(program, args))

    def _shutdown_background_work(self) -> None:
        """Cancel and drain all background workers & page fetchers before closing the engine."""
        self._is_closing = True
        self._ram_timer.stop()
        self._stats_timer.stop()
        if self._stats_cancel is not None:
            self._stats_cancel.cancel()
        self._cancel_formula_bar_fetch()
        self._table_view._delegate._cancel_editor_fetch()  # noqa: SLF001
        if self._find_dialog is not None:
            self._find_dialog.close()
        for worker, _dialog in list(self._active_tasks):
            worker.cancel_token.cancel()
        self._model.shutdown(timeout_ms=5000)
        self._lock_io_pool.waitForDone(2000)
        QThreadPool.globalInstance().waitForDone(5000)
        from csv_editor.ui.dialogs.jagged_repair_dialog import wait_for_jagged_preview_pool
        from csv_editor.ui.dialogs.python_calc import wait_for_calc_preview_pool

        wait_for_calc_preview_pool(2000)
        wait_for_jagged_preview_pool(2000)
        for staged in list(self._staged_locks):
            self._release_staged_lock(staged)
        self._staged_locks.clear()
        self._lock_manager.release()
        self._engine.close()

    def _complete_language_restart(self, target_lang: str) -> None:
        """Persist `target_lang`, cleanly release lock/engine, relaunch, and close."""
        settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
        settings.setValue(SETTINGS_LANGUAGE_KEY, target_lang)
        settings.sync()

        self._force_closing = True
        self._shutdown_background_work()

        self._relaunch_application()
        self.close()
        app = QApplication.instance()
        if app is not None and "PYTEST_CURRENT_TEST" not in os.environ:
            app.quit()

    def request_language_change(self, lang_code: str) -> bool:
        """Prompt for a forced restart to switch UI language; keeps old language on cancel."""
        current_lang = get_language()
        if lang_code == current_lang:
            self._sync_language_actions(current_lang)
            return False

        lang_map = dict(available_languages())
        if lang_code not in lang_map:
            self._sync_language_actions(current_lang)
            return False
        display_name = lang_map[lang_code]

        box = QMessageBox(self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(t("dialogs.language_restart.title"))
        box.setText(t("dialogs.language_restart.message", language=display_name))
        btn_restart = box.addButton(
            t("dialogs.language_restart.restart_now"), QMessageBox.ButtonRole.AcceptRole
        )
        btn_cancel = box.addButton(t("common.cancel"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_restart)
        box.exec()
        if box.clickedButton() is not btn_restart:
            _ = btn_cancel
            self._sync_language_actions(current_lang)
            return False

        if not self._confirm_discard_before_restart(lang_code):
            return False

        self._complete_language_restart(lang_code)
        return True

    @property
    def user_config(self) -> UserConfig:
        """Return the active persistent `UserConfig` instance."""
        return self._user_config

    def _migrate_legacy_qsettings(self, cfg: UserConfig) -> bool:
        """One-time migration of legacy `QSettings` entries into `UserConfig`."""
        settings = QSettings("CsvEditor", "CsvEditor")
        migrated = False

        if settings.contains("memory_mode"):
            saved_mode = str(settings.value("memory_mode", "auto"))
            if saved_mode in ("eco", "auto", "turbo"):
                cfg.memory_mode = saved_mode  # type: ignore[assignment]
                migrated = True

        if settings.contains("memory_custom_budget_mb"):
            raw_mb = settings.value("memory_custom_budget_mb", None)
            if raw_mb is not None and str(raw_mb).isdigit():
                cfg.memory_custom_budget_mb = int(str(raw_mb))
                migrated = True

        if settings.contains("number_display_format"):
            saved_fmt = str(settings.value("number_display_format", "dot_only"))
            if saved_fmt in ("international", "german", "dot_only", "comma_only"):
                cfg.number_display_format = saved_fmt  # type: ignore[assignment]
                migrated = True

        return migrated

    def _init_user_config(self) -> None:
        target = (
            self._config_path if self._config_path is not None else default_config_path()
        )
        if target.is_file():
            cfg = load_user_config(target)
        else:
            cfg = UserConfig()
            if self._migrate_legacy_qsettings(cfg):
                save_user_config(cfg, path=self._config_path)
        self._user_config = cfg
        self._last_open_dir = self._saved_open_dir(cfg.last_open_dir)
        self.apply_memory_mode(
            cfg.memory_mode,
            custom_budget_mb=cfg.memory_custom_budget_mb,
            persist=False,
        )
        self.apply_number_display_format(cfg.number_display_format, persist=False)
        self.set_python_code_expressions_enabled(
            cfg.enable_python_code_expressions, persist=False
        )

    def _on_dialog_defaults_saved(self, cfg: object) -> None:
        if isinstance(cfg, UserConfig):
            self._user_config = cfg
            self.statusBar().showMessage(t("status.settings_saved"), 4000)

    def open_settings_dialog(self) -> None:
        """Open the central 'Standard-Konfiguration' dialog and apply saved changes live."""
        target = (
            self._config_path if self._config_path is not None else default_config_path()
        )
        current = load_user_config(target) if target.is_file() else self._user_config
        dlg = SettingsDialog(
            current_config=current,
            config_path=target,
            parent=self,
        )
        try:
            if dlg.exec() != SettingsDialog.DialogCode.Accepted:
                return
            new_cfg = dlg.get_config()
        finally:
            _dispose_modal_dialog(dlg)
        if not new_cfg.last_open_dir and self._user_config.last_open_dir:
            new_cfg.last_open_dir = self._user_config.last_open_dir
        self.apply_user_config(new_cfg, persist=True)

    def apply_user_config(self, cfg: UserConfig, persist: bool = True) -> None:
        """Apply a `UserConfig` live to the window/engine and optionally persist it."""
        self._user_config = cfg
        self.apply_memory_mode(
            cfg.memory_mode,
            custom_budget_mb=cfg.memory_custom_budget_mb,
            persist=persist,
        )
        self.apply_number_display_format(cfg.number_display_format, persist=persist)
        self.set_python_code_expressions_enabled(
            cfg.enable_python_code_expressions, persist=False
        )
        if persist:
            save_user_config(self._user_config, path=self._config_path)
            self.statusBar().showMessage(t("status.settings_saved"), 4000)

    def set_python_code_expressions_enabled(
        self, enabled: bool, *, persist: bool = True
    ) -> None:
        """Toggle experimental Python/Polars expression UI visibility and persist in UserConfig."""
        flag = bool(enabled)
        self._user_config.enable_python_code_expressions = flag
        if hasattr(self, "action_enable_python_code"):
            self.action_enable_python_code.blockSignals(True)
            try:
                self.action_enable_python_code.setChecked(flag)
            finally:
                self.action_enable_python_code.blockSignals(False)
        if hasattr(self, "_formula_bar"):
            self._formula_bar.set_python_code_enabled(flag)
        if hasattr(self, "action_python_calc"):
            can_edit = self._model.snapshot is not None and not self.is_read_only
            self.action_python_calc.setVisible(flag)
            self.action_python_calc.setEnabled(flag and can_edit)
        if persist:
            save_user_config(self._user_config, path=self._config_path)

    def _init_memory_mode_from_settings(self) -> None:
        self._init_user_config()

    def configure_turbo_memory_mode(self) -> None:
        cur = self._engine.get_memory_status()
        default_mb = max(512, int(cur.cache_budget_bytes // (1024 * 1024)))
        budget_mb, ok = QInputDialog.getInt(
            self,
            t("dialogs.turbo_memory.title"),
            t("dialogs.turbo_memory.label"),
            default_mb,
            256,
            65_536,
            256,
        )
        if not ok:
            # Restore previous radio check state
            self._sync_memory_mode_actions(cur.mode)
            return
        self.apply_memory_mode("turbo", custom_budget_mb=budget_mb, persist=True)

    def _sync_memory_mode_actions(self, mode: MemoryMode) -> None:
        self.action_mem_auto.setChecked(mode == "auto")
        self.action_mem_eco.setChecked(mode == "eco")
        self.action_mem_turbo.setChecked(mode == "turbo")

    def _dispatch_lock_heartbeat_async(self) -> None:
        """Run `DocumentLockManager.refresh_heartbeat()` off the Qt main thread (SMB-safe)."""
        if self._heartbeat_in_flight or not self._lock_manager.is_holding_lock:
            return
        self._heartbeat_in_flight = True
        self._last_lock_heartbeat = time.monotonic()
        lock_mgr = self._lock_manager
        worker = TaskWorker(lambda _cancel, _prog: lock_mgr.refresh_heartbeat())
        self._lock_workers.add(worker)

        def _done(_res: Any = None) -> None:
            self._heartbeat_in_flight = False
            self._lock_workers.discard(worker)

        worker.signals.finished.connect(_done, Qt.ConnectionType.QueuedConnection)
        worker.signals.failed.connect(_done, Qt.ConnectionType.QueuedConnection)
        worker.signals.cancelled.connect(_done, Qt.ConnectionType.QueuedConnection)
        self._lock_io_pool.start(worker)

    def _finalize_memory_mode_switch(
        self,
        status: Any,
        custom_budget_mb: int | None,
        persist: bool,
    ) -> None:
        self._sync_memory_mode_actions(status.mode)
        # Dynamically scale PageCache (64 pages when >= 2 GB budget, else 8 pages) & hard Byte-Cap
        page_cap = 64 if (status.mode != "eco" and status.cache_budget_bytes >= 2 * 1024**3) else 8
        byte_cap = (
            PAGE_CACHE_BYTE_CAP_ECO if status.mode == "eco" else PAGE_CACHE_BYTE_CAP_DEFAULT
        )
        self._model.set_max_cached_pages(page_cap)
        self._model.set_max_cached_bytes(byte_cap)
        self._user_config.memory_mode = status.mode
        self._user_config.memory_custom_budget_mb = (
            custom_budget_mb if status.mode == "turbo" else None
        )
        if persist:
            save_user_config(self._user_config, path=self._config_path)
            settings = QSettings("CsvEditor", "CsvEditor")
            settings.setValue("memory_mode", status.mode)
            if custom_budget_mb is not None and status.mode == "turbo":
                settings.setValue("memory_custom_budget_mb", custom_budget_mb)
            else:
                settings.remove("memory_custom_budget_mb")
        self._update_ram_label(force=True)

    def apply_memory_mode(
        self,
        mode: MemoryMode,
        custom_budget_mb: int | None = None,
        persist: bool = True,
    ) -> None:
        cur_status = self._engine.get_memory_status()
        # Switching to "eco" spills active RAM files with LZ4: offload off main thread!
        if mode == "eco" and cur_status.in_memory_files > 0 and cur_status.cache_used_bytes > 0:
            def _resync_mode(*_args: Any) -> None:
                self._sync_memory_mode_actions(self._engine.get_memory_status().mode)
                self._update_ram_label(force=True)

            self._run_background_task(
                title=t("tasks.memory_mode_title"),
                initial_message=t("tasks.memory_mode_eco_init"),
                fn=lambda _cancel, _prog: self._engine.set_memory_mode(
                    mode, custom_budget_mb=custom_budget_mb
                ),
                on_finished=lambda st: self._finalize_memory_mode_switch(
                    st, custom_budget_mb, persist
                ),
                on_cancelled=_resync_mode,
                on_failed=_resync_mode,
            )
            return
        status = self._engine.set_memory_mode(mode, custom_budget_mb=custom_budget_mb)
        self._finalize_memory_mode_switch(status, custom_budget_mb, persist)

    @property
    def number_display_format(self) -> NumberDisplayFormat:
        """Return the active global numeric display format."""
        return self._model.number_display_format

    def _init_number_display_format_from_settings(self) -> None:
        self.apply_number_display_format(self._user_config.number_display_format, persist=False)

    def _sync_number_display_format_actions(self, fmt: NumberDisplayFormat) -> None:
        self.action_num_fmt_international.setChecked(fmt == "international")
        self.action_num_fmt_german.setChecked(fmt == "german")
        self.action_num_fmt_dot_only.setChecked(fmt == "dot_only")
        self.action_num_fmt_comma_only.setChecked(fmt == "comma_only")

    def apply_number_display_format(
        self,
        fmt: NumberDisplayFormat,
        persist: bool = True,
    ) -> None:
        """Apply global numeric display formatting immediately and persist in config & QSettings."""
        self._model.set_number_display_format(fmt)
        self._sync_number_display_format_actions(fmt)
        self._user_config.number_display_format = fmt
        if persist:
            save_user_config(self._user_config, path=self._config_path)
            settings = QSettings("CsvEditor", "CsvEditor")
            settings.setValue("number_display_format", fmt)

    def _update_ram_label(self, force: bool = False) -> None:
        if self._lock_manager.is_holding_lock and (
            time.monotonic() - self._last_lock_heartbeat >= 60.0
        ):
            self._dispatch_lock_heartbeat_async()
        if not force and (not self.isVisible() or self.isMinimized() or not self.isActiveWindow()):
            return
        st = self._engine.get_memory_status()
        rss_mb = st.rss_bytes / (1024 * 1024) if st.rss_bytes > 0 else get_process_rss_mb()
        used_mb = st.cache_used_bytes / (1024 * 1024)
        budget_mb = st.cache_budget_bytes / (1024 * 1024)
        mode_tag = {"eco": "Eco", "auto": "Auto", "turbo": "Turbo"}[st.mode]
        self.ram_label.setText(
            t(
                "status.ram_telemetry",
                rss=rss_mb,
                used=used_mb,
                budget=budget_mb,
                mode=mode_tag,
            )
        )

    def _update_ui_state(self) -> None:
        snap = self._model.snapshot
        has_doc = snap is not None
        can_edit = has_doc and not self.is_read_only
        has_filters = snap is not None and bool(snap.active_filters)
        can_delete_filtered = has_filters and not self.is_read_only
        can_undo = self._engine.can_undo() and not self.is_read_only
        can_redo = self._engine.can_redo() and not self.is_read_only

        self._model.set_read_only(self.is_read_only)
        self.action_save.setEnabled(has_doc)
        self.action_export.setEnabled(has_doc)
        self.action_undo.setEnabled(can_undo)
        self.action_redo.setEnabled(can_redo)
        undo_desc = self._engine.undo_description if can_undo else None
        redo_desc = self._engine.redo_description if can_redo else None
        self.action_undo.setToolTip(
            safe_tooltip(t("menu.actions.undo_tooltip_desc", desc=undo_desc))
            if undo_desc
            else t("menu.actions.undo_tooltip")
        )
        self.action_redo.setToolTip(
            safe_tooltip(t("menu.actions.redo_tooltip_desc", desc=redo_desc))
            if redo_desc
            else t("menu.actions.redo_tooltip")
        )
        self.action_find.setEnabled(has_doc)
        self.action_replace.setEnabled(can_edit)
        self.action_sort.setEnabled(has_doc)
        self.action_toggle_autofilter.setEnabled(has_doc)
        self.action_standard_filter.setEnabled(has_doc)
        self.action_reset_filters.setEnabled(has_filters)
        has_rows = snap is not None and snap.visible_rows > 0
        has_cols = snap is not None and bool(snap.columns)
        self.action_promote_row_header_delete_above.setEnabled(can_edit and has_rows and has_cols)
        self.action_promote_row_header.setEnabled(can_edit and has_rows and has_cols)
        self.action_demote_header_to_row.setEnabled(can_edit and has_cols)
        self.action_delete_header_row.setEnabled(can_edit and has_cols)
        self.action_delete_visible_filtered.setEnabled(can_delete_filtered)
        self.action_keep_only_filtered.setEnabled(can_delete_filtered)
        self.action_delete_every_nth.setEnabled(can_edit)
        self.action_deduplicate.setEnabled(can_edit)
        self.action_transform_text.setEnabled(can_edit)
        self.action_text_to_cols.setEnabled(can_edit)
        self.action_mojibake_repair.setEnabled(can_edit)
        self.action_column_type.setEnabled(can_edit)
        self.action_date_format.setEnabled(can_edit)
        self.action_collapse_overlong.setEnabled(can_edit)
        self.action_merge_newline_row.setEnabled(can_edit)
        self.action_formula_wizard.setEnabled(can_edit and has_cols)
        self.action_formula_count_freq.setEnabled(can_edit and has_cols)
        self.action_formula_lookup_col.setEnabled(can_edit and has_cols)
        py_enabled = bool(self._user_config.enable_python_code_expressions)
        self.action_python_calc.setVisible(py_enabled)
        self.action_python_calc.setEnabled(py_enabled and can_edit)
        self._formula_bar.setEnabled(can_edit)
        self.reset_filters_button.setVisible(has_filters)

        if snap is None:
            self.row_count_label.setText(t("status.no_file"))
            self.row_count_label.setToolTip("")
            self.selection_stats_label.setText("")
            self.setWindowTitle(t("window.title_empty"))
        else:
            if self._doc_open_mode == "working_copy":
                src_name = self._working_copy_source_name or t("common.untitled")
                file_part = t("window.working_copy_title", source=src_name)
            else:
                file_part = (
                    self._current_file.name if self._current_file else t("common.untitled_csv")
                )
                if self._doc_open_mode == "read_only":
                    file_part = f"{file_part}{t('window.read_only_suffix')}"
            dirty_prefix = "*" if self.is_dirty else ""
            self.setWindowTitle(
                t("window.title_document", dirty=dirty_prefix, file=file_part)
            )
            if has_filters:
                regex_filters = [
                    f for f in snap.active_filters if f.op in ("regex", "not_regex")
                ]
                if len(regex_filters) > 1:
                    filter_tag = t("status.filter_tag_regex_multi", count=len(regex_filters))
                elif regex_filters:
                    filter_tag = t("status.filter_tag_regex")
                else:
                    filter_tag = t("status.filter_tag")
                self.row_count_label.setText(
                    t(
                        "status.rows_filtered_cols",
                        visible=snap.visible_rows,
                        total=snap.total_rows,
                        tag=filter_tag,
                        cols=len(snap.columns),
                    )
                )
                col_names = {c.col_id: c.name for c in snap.columns}
                tip_lines: list[str] = []
                for f in snap.active_filters:
                    cname = col_names.get(f.col_id, f.col_id)
                    if f.op == "regex":
                        tip_lines.append(
                            t("status.active_filter_regex", col=cname, pattern=f.value)
                        )
                    elif f.op == "not_regex":
                        tip_lines.append(
                            t("status.active_filter_not_regex", col=cname, pattern=f.value)
                        )
                    elif f.op == "non_unique":
                        tip_lines.append(t("status.active_filter_non_unique", col=cname))
                    elif f.op == "is_unique":
                        tip_lines.append(t("status.active_filter_is_unique", col=cname))
                    else:
                        tip_lines.append(t("status.active_filter_other", col=cname, op=f.op))
                self.row_count_label.setToolTip(
                    safe_tooltip(
                        t("status.active_filters_header", lines="\n".join(tip_lines))
                    )
                )
            else:
                self.row_count_label.setText(
                    t("status.rows_cols", total=snap.total_rows, cols=len(snap.columns))
                )
                self.row_count_label.setToolTip("")

    def _run_background_task(
        self,
        title: str,
        initial_message: str,
        fn: TaskCallable,
        on_finished: Callable[[Any], None],
        on_cancelled: Callable[[], None] | None = None,
        on_failed: Callable[[str], None] | None = None,
        modal: bool = True,
        *,
        replaces_document: bool = False,
        on_stale: Callable[[], None] | None = None,
        show_error_dialog: bool = True,
    ) -> None:
        if replaces_document:
            self._ui_doc_generation += 1
        captured_ui_gen = self._ui_doc_generation
        captured_engine_gen = self._engine.document_generation

        cancel_token = CancelToken()
        worker = TaskWorker(fn, cancel_token=cancel_token)
        dialog = ProgressDialog(
            title=title,
            initial_message=initial_message,
            cancel_token=cancel_token,
            parent=self,
            modal=modal,
        )
        task_entry = (worker, dialog)
        self._active_tasks.append(task_entry)

        def _is_stale_callback() -> bool:
            if self._is_closing:
                return True
            if self._ui_doc_generation != captured_ui_gen:
                return True
            if not replaces_document and self._engine.document_generation != captured_engine_gen:
                return True
            return False

        def _cleanup() -> None:
            dialog.mark_finished()
            if task_entry in self._active_tasks:
                self._active_tasks.remove(task_entry)
            dialog.deleteLater()
            if not self._is_closing and not self._active_tasks and self._pending_external_opens:
                next_ext = self._pending_external_opens.pop(0)
                QTimer.singleShot(0, lambda p=next_ext: self.handle_external_file_open(p))

        def _handle_finished(result: Any) -> None:
            _cleanup()
            if _is_stale_callback():
                if on_stale is not None:
                    on_stale()
                return
            on_finished(result)

        def _handle_cancelled() -> None:
            _cleanup()
            if _is_stale_callback():
                if on_stale is not None:
                    on_stale()
                return
            self.statusBar().showMessage(t("status.operation_cancelled"), 4000)
            if on_cancelled is not None:
                on_cancelled()

        def _handle_failed(error_msg: str) -> None:
            _cleanup()
            if _is_stale_callback():
                if on_stale is not None:
                    on_stale()
                return
            if on_failed is not None:
                on_failed(error_msg)
            if show_error_dialog:
                QMessageBox.critical(
                    self,
                    t("common.error"),
                    safe_plain_dialog_text(t("status.operation_failed", error=error_msg)),
                )

        worker.signals.progress.connect(
            dialog.update_progress, Qt.ConnectionType.QueuedConnection
        )
        worker.signals.finished.connect(_handle_finished, Qt.ConnectionType.QueuedConnection)
        worker.signals.cancelled.connect(_handle_cancelled, Qt.ConnectionType.QueuedConnection)
        worker.signals.failed.connect(_handle_failed, Qt.ConnectionType.QueuedConnection)

        dialog.show()
        QThreadPool.globalInstance().start(worker)

    def _confirm_discard_before_new(
        self,
        columns: list[str] | None = None,
        initial_rows: int = 0,
    ) -> bool:
        """Ask before discarding unsaved edits when creating a fresh empty CSV."""
        self._commit_active_editors()
        if not self._confirm_unsaved_on_close or not self.is_dirty:
            return True
        box = QMessageBox(self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(t("dialogs.unsaved.title"))
        box.setText(t("dialogs.unsaved.before_new"))
        btn_save = box.addButton(t("common.save"), QMessageBox.ButtonRole.AcceptRole)
        btn_discard = box.addButton(t("common.discard"), QMessageBox.ButtonRole.DestructiveRole)
        btn_cancel = box.addButton(t("common.cancel"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_save)
        box.exec()
        clicked = box.clickedButton()
        if clicked is btn_discard:
            return True
        if clicked is btn_save:
            self.save_current_file(
                on_saved_callback=lambda: self._create_new_document_without_prompt(
                    columns=columns,
                    initial_rows=initial_rows,
                )
            )
            return False
        _ = btn_cancel
        return False

    def _create_new_document_without_prompt(
        self,
        columns: list[str] | None = None,
        initial_rows: int = 0,
    ) -> TableSnapshot:
        """Reset document state, release any active lockfile, and open a fresh empty CSV."""
        self._ui_doc_generation += 1
        if self._stats_cancel is not None:
            self._stats_cancel.cancel()
        self._lock_manager.release()
        snapshot = self._engine.new_document(columns=columns, initial_rows=initial_rows)
        self._current_file = None
        self._source_is_non_csv = False
        self._doc_open_mode = "normal"
        self._working_copy_source_name = None
        self._file_fingerprint = None
        self._active_export_template = None
        self._clean_snapshot = snapshot
        self._table_view.unfreeze_columns()
        self._table_view.show_all_columns()
        self._table_view.set_has_header_mode(True)
        self._snapshot_header_modes = {id(snapshot): True}
        self._model.set_phantom_enabled(True)
        self._model.set_snapshot(snapshot)
        if self._model.rowCount() > 0 and self._model.columnCount() > 0:
            a1 = self._model.index(0, 0)
            self._table_view.setCurrentIndex(a1)
            self._on_current_cell_changed(0, 0)
        self._update_ui_state()
        self.statusBar().showMessage(t("status.new_csv_created"), 4000)
        return snapshot

    def new_document(
        self,
        columns: list[str] | None = None,
        initial_rows: int = 0,
    ) -> bool:
        """Create a fresh writable empty CSV document (File -> Neue CSV / Ctrl+N)."""
        if not self._confirm_discard_before_new(columns=columns, initial_rows=initial_rows):
            return False
        self._create_new_document_without_prompt(columns=columns, initial_rows=initial_rows)
        return True

    @staticmethod
    def _saved_open_dir(raw: str) -> Path | None:
        """Return the persisted open folder if it still exists, else None (-> home fallback)."""
        if not raw:
            return None
        try:
            candidate = Path(raw)
            return candidate if candidate.is_dir() else None
        except (OSError, ValueError):
            return None

    def _remember_open_dir(self, file_path: Path) -> None:
        """Remember the folder of the last opened file in memory and persistently."""
        folder = file_path.resolve().parent
        self._last_open_dir = folder
        if self._user_config.last_open_dir == str(folder):
            return
        self._user_config.last_open_dir = str(folder)
        try:
            save_user_config(self._user_config, path=self._config_path)
        except OSError:
            pass

    def _get_open_start_dir(self) -> str:
        """Return the initial directory for the Open dialog within this app instance."""
        if self._last_open_dir is not None and self._last_open_dir.is_dir():
            return str(self._last_open_dir)
        if self._current_file is not None and self._current_file.parent.is_dir():
            return str(self._current_file.parent)
        return str(Path.home())

    def open_file_dialog(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            t("dialogs.open_file.title"),
            self._get_open_start_dir(),
            t("common.file_filters.open_supported"),
        )
        if filename:
            self.open_csv_with_wizard(Path(filename))

    def _confirm_discard_before_open(self, next_path: Path) -> bool:
        """Ask before discarding unsaved edits when opening a different CSV file."""
        self._commit_active_editors()
        if not self._confirm_unsaved_on_close or not self.is_dirty:
            return True
        box = QMessageBox(self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(t("dialogs.unsaved.title"))
        box.setText(t("dialogs.unsaved.before_open"))
        btn_save = box.addButton(t("common.save"), QMessageBox.ButtonRole.AcceptRole)
        btn_discard = box.addButton(t("common.discard"), QMessageBox.ButtonRole.DestructiveRole)
        btn_cancel = box.addButton(t("common.cancel"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_save)
        box.exec()
        clicked = box.clickedButton()
        if clicked is btn_discard:
            return True
        if clicked is btn_save:
            self.save_current_file(
                on_saved_callback=lambda: self._open_wizard_without_prompt(next_path)
            )
            return False
        _ = btn_cancel
        return False

    def open_csv_with_wizard(self, path: Path) -> None:
        """Show the LibreOffice-inspired ImportWizardDialog and load the CSV asynchronously."""
        if not self._confirm_discard_before_open(path):
            return
        self._open_wizard_without_prompt(path)

    @property
    def is_read_only(self) -> bool:
        """Return True if the current document was opened read-only."""
        return self._doc_open_mode == "read_only"

    @property
    def doc_open_mode(self) -> Literal["normal", "read_only", "working_copy"]:
        """Return the active document open mode ('normal', 'read_only', or 'working_copy')."""
        return self._doc_open_mode

    @property
    def lock_manager(self) -> DocumentLockManager:
        """Return this window's cooperative document lock manager."""
        return self._lock_manager

    def _resolve_lock_for_open(
        self, file_path: Path
    ) -> tuple[Literal["normal", "read_only", "working_copy"] | None, DocumentLockManager | None]:
        """Acquire lockfile via a staged manager (preserving current lock until load)."""
        resolved = Path(file_path).resolve()
        if (
            self._lock_manager.is_holding_lock
            and self._lock_manager.locked_target_path == resolved
        ):
            res = self._lock_manager.acquire(file_path)
            if res.acquired:
                self._last_lock_heartbeat = time.monotonic()
                return "normal", None
        staged = DocumentLockManager()
        res = staged.acquire(file_path)
        if res.acquired:
            self._staged_locks.add(staged)
            self._last_lock_heartbeat = time.monotonic()
            return "normal", staged
        staged.release()
        if res.read_only_dir:
            self.statusBar().showMessage(
                t("status.readonly_dir_notice", name=file_path.name),
                6000,
            )
            return "read_only", None

        info = res.conflict
        owner = info.owner_user if info is not None else t("common.unknown")
        host = info.hostname if info is not None else t("common.unknown")
        pid_part = (
            t("dialogs.lock.pid_part", pid=info.pid) if info is not None and info.pid > 0 else ""
        )
        since_part = ""
        if info is not None and info.acquired_at:
            hhmm = info.acquired_at.split("T")[-1][:5]
            since_part = t("dialogs.lock.since_part", time=hhmm)

        details = f"{pid_part.lstrip(', ')}{since_part}"
        box = QMessageBox(self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(t("dialogs.lock.already_open_title"))
        box.setText(
            t(
                "dialogs.lock.already_open_msg",
                name=file_path.name,
                owner=owner,
                host=host,
                details=details,
            )
        )
        btn_ro = box.addButton(t("dialogs.lock.open_read_only"), QMessageBox.ButtonRole.AcceptRole)
        btn_copy = box.addButton(
            t("dialogs.lock.open_working_copy"), QMessageBox.ButtonRole.ActionRole
        )
        btn_cancel = box.addButton(t("common.cancel"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_ro)
        box.exec()
        clicked = box.clickedButton()
        if clicked is btn_ro:
            return "read_only", None
        if clicked is btn_copy:
            return "working_copy", None
        _ = btn_cancel
        return None, None

    def _release_staged_lock(self, staged_lock: DocumentLockManager | None) -> None:
        if staged_lock is not None:
            self._staged_locks.discard(staged_lock)
            if staged_lock is not self._lock_manager:
                staged_lock.release()

    def _commit_staged_lock(
        self,
        resolved_mode: Literal["normal", "read_only", "working_copy"],
        staged_lock: DocumentLockManager | None,
        file_path: Path,
    ) -> None:
        """Swap in `staged_lock` and release the previous lock ONLY after load succeeds."""
        if staged_lock is not None:
            self._staged_locks.discard(staged_lock)
        if staged_lock is not None and staged_lock is not self._lock_manager:
            old_lock = self._lock_manager
            self._lock_manager = staged_lock
            old_lock.release()
            self._last_lock_heartbeat = time.monotonic()
        elif resolved_mode != "normal":
            self._lock_manager.release()
        elif self._lock_manager.locked_target_path != Path(file_path).resolve():
            self._lock_manager.release()

    def _restore_previous_lock_state(
        self,
        prev_file: Path | None,
        prev_mode: Literal["normal", "read_only", "working_copy"],
        staged_lock: DocumentLockManager | None = None,
    ) -> None:
        """Discard any staged lock and preserve/restore the previous document's lockfile."""
        self._release_staged_lock(staged_lock)
        if prev_file is not None and prev_mode == "normal":
            resolved_prev = Path(prev_file).resolve()
            if (
                self._lock_manager.is_holding_lock
                and self._lock_manager.locked_target_path == resolved_prev
            ):
                self._dispatch_lock_heartbeat_async()
            else:
                reacq = self._lock_manager.acquire(prev_file)
                if reacq.acquired:
                    self._last_lock_heartbeat = time.monotonic()
                else:
                    self._doc_open_mode = "read_only"
        self._model.set_phantom_enabled(self._doc_open_mode != "read_only")
        self._update_ui_state()

    def _open_wizard_without_prompt(self, path: Path) -> None:
        prev_lock = (self._current_file, self._doc_open_mode)
        resolved_mode, staged_lock = self._resolve_lock_for_open(path)
        if resolved_mode is None:
            self._restore_previous_lock_state(*prev_lock, staged_lock=staged_lock)
            return
        try:
            wizard = ImportWizardDialog(
                self._engine,
                path,
                parent=self,
                user_config=self._user_config,
                config_path=self._config_path,
            )
        except Exception as exc:  # noqa: BLE001
            self._restore_previous_lock_state(*prev_lock, staged_lock=staged_lock)
            QMessageBox.critical(self, t("common.error"), safe_plain_dialog_text(str(exc)))
            return
        wizard.defaults_saved.connect(self._on_dialog_defaults_saved)
        try:
            if wizard.exec() != ImportWizardDialog.DialogCode.Accepted:
                self._restore_previous_lock_state(*prev_lock, staged_lock=staged_lock)
                return
            cfg = wizard.get_config()
            repair_cfg = wizard.get_repair_config()
        finally:
            _dispose_modal_dialog(wizard)
        if repair_cfg is not None:
            self.load_csv_repaired_config(
                cfg,
                repair_cfg,
                open_mode=resolved_mode,
                _prev_lock=prev_lock,
                _staged_lock=staged_lock,
            )
        else:
            self.load_csv_config(
                cfg,
                open_mode=resolved_mode,
                _prev_lock=prev_lock,
                _staged_lock=staged_lock,
            )

    def load_csv_config(
        self,
        cfg: CsvImportConfig,
        open_mode: Literal["normal", "read_only", "working_copy"] | None = None,
        *,
        _prev_lock: (
            tuple[Path | None, Literal["normal", "read_only", "working_copy"]] | None
        ) = None,
        _staged_lock: DocumentLockManager | None = None,
    ) -> bool:
        """Stream-import `cfg` on a background thread with progress dialog & cancellation."""
        file_path = Path(cfg.path)
        prev_lock = (
            _prev_lock
            if _prev_lock is not None
            else (self._current_file, self._doc_open_mode)
        )
        staged_lock = _staged_lock
        if open_mode is None:
            resolved_mode, staged_lock = self._resolve_lock_for_open(file_path)
            if resolved_mode is None:
                self._restore_previous_lock_state(*prev_lock, staged_lock=staged_lock)
                return False
        else:
            resolved_mode = open_mode

        # Capture file fingerprint BEFORE import begins so mid-import external edits are detected
        pre_import_fp = (
            None if resolved_mode == "working_copy" else capture_file_fingerprint(file_path)
        )

        non_csv_source = is_non_csv_source(file_path, cfg.source_format)
        next_export_template: CsvExportConfig | None
        if non_csv_source:
            # Spreadsheets: never derive CSV dialect from the binary file; use user defaults.
            next_export_template = None
        else:
            concrete_eol = _detect_concrete_eol(file_path, cfg.line_terminator)
            next_export_template = CsvExportConfig(
                path=file_path,
                encoding=cfg.encoding,
                delimiter=cfg.delimiter,
                quote_char=cfg.quote_char or "",
                line_terminator=concrete_eol,
                include_header=cfg.has_header,
            )

        def _on_loaded(snapshot: TableSnapshot) -> None:
            self._commit_staged_lock(resolved_mode, staged_lock, file_path)
            self._doc_open_mode = resolved_mode
            self._source_is_non_csv = non_csv_source
            self._remember_open_dir(file_path)
            if resolved_mode == "working_copy":
                self._current_file = None
                self._working_copy_source_name = file_path.name
                self._file_fingerprint = None
            else:
                self._current_file = file_path
                self._working_copy_source_name = None
                self._file_fingerprint = pre_import_fp
            self._active_export_template = next_export_template
            self._lossy_save_confirmed = False
            self._clean_snapshot = snapshot
            self._table_view.unfreeze_columns()
            self._table_view.show_all_columns()
            self._table_view.set_has_header_mode(cfg.has_header)
            self._snapshot_header_modes = {id(snapshot): bool(cfg.has_header)}
            self._model.set_read_only(resolved_mode == "read_only")
            self._model.set_snapshot(snapshot)
            self._update_ui_state()
            mode_hint = (
                t("window.read_only_suffix")
                if resolved_mode == "read_only"
                else (t("window.working_copy_suffix") if resolved_mode == "working_copy" else "")
            )
            self.statusBar().showMessage(
                t(
                    "status.loaded",
                    name=file_path.name,
                    mode_hint=mode_hint,
                    rows=snapshot.total_rows,
                ),
                5000,
            )
            diag = self._engine.last_import_diagnostics
            if diag.skipped_record_count:
                self.statusBar().showMessage(
                    t("engine.importer.json_skipped_records", count=diag.skipped_record_count),
                    10000,
                )
            if diag.has_integrity_warnings or diag.formula_error_cell_count > 0:
                self._show_import_integrity_warning(cfg, diag)
            oversized_action_started = False
            if diag.has_oversized_cells and not non_csv_source:
                oversized_action_started = self._show_oversized_cells_warning(
                    cfg, diag, open_mode=resolved_mode
                )
            if (
                not oversized_action_started
                and diag.has_jagged_rows
                and self._user_config.warn_jagged_rows_on_import
            ):
                self._show_jagged_rows_warning(cfg, diag, open_mode=resolved_mode)

        def _on_import_failed(error_msg: str) -> None:
            self._restore_previous_lock_state(*prev_lock, staged_lock=staged_lock)
            low_err = error_msg.lower()
            is_giant_row_err = (
                not non_csv_source
                and (
                    "field larger than field limit" in low_err
                    or "ram-limit" in low_err
                    or "ram limit" in low_err
                )
            )
            if is_giant_row_err:
                self._show_giant_row_import_recovery(cfg, error_msg, open_mode=resolved_mode)
            else:
                QMessageBox.critical(
                    self,
                    t("common.error"),
                    safe_plain_dialog_text(t("status.operation_failed", error=error_msg)),
                )

        self._run_background_task(
            title=t("tasks.import_title"),
            initial_message=t("tasks.import_init", name=file_path.name),
            fn=lambda cancel, progress: self._engine.load_csv(
                cfg, cancel=cancel, progress=progress
            ),
            on_finished=_on_loaded,
            on_cancelled=lambda: self._restore_previous_lock_state(
                *prev_lock, staged_lock=staged_lock
            ),
            on_failed=_on_import_failed,
            on_stale=lambda: self._release_staged_lock(staged_lock),
            replaces_document=True,
            show_error_dialog=False,
        )
        return True

    def _on_page_fetch_failed(self, page_idx: int, error: str) -> None:
        self.statusBar().showMessage(
            t("status.page_fetch_failed", page=page_idx + 1, error=error), 8000
        )

    def _show_import_integrity_warning(
        self,
        cfg: CsvImportConfig,
        diag: ImportDiagnostics,
    ) -> None:
        """Display localized warning for decoding replacements or conservative quote anomalies."""
        lines: list[str] = []
        if diag.decoding_error_count > 0:
            lines.append(
                t(
                    "dialogs.import_integrity_warning.decoding_errors",
                    count=diag.decoding_error_count,
                    encoding=cfg.encoding,
                )
            )
        if diag.nul_byte_count > 0:
            lines.append(
                t("dialogs.import_integrity_warning.nul_bytes", count=diag.nul_byte_count)
            )
        if diag.unclosed_quote_at_eof:
            lines.append(
                t(
                    "dialogs.import_integrity_warning.unclosed_quote",
                    quote_char=cfg.quote_char or '"',
                )
            )
        if diag.suspicious_multiline_cell_count > 0:
            lines.append(
                t(
                    "dialogs.import_integrity_warning.suspicious_multiline",
                    count=diag.suspicious_multiline_cell_count,
                    threshold=SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD,
                )
            )
        if diag.formula_error_cell_count > 0:
            lines.append(
                t(
                    "dialogs.import_integrity_warning.formula_errors",
                    count=diag.formula_error_cell_count,
                )
            )
        if not lines:
            return
        box = QMessageBox(self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(t("dialogs.import_integrity_warning.title"))
        box.setText("\n\n".join(lines))
        btn_ok = box.addButton(
            t("dialogs.import_integrity_warning.ok_btn"), QMessageBox.ButtonRole.AcceptRole
        )
        box.setDefaultButton(btn_ok)
        box.exec()

    def _show_jagged_rows_warning(
        self,
        cfg: CsvImportConfig,
        diag: ImportDiagnostics,
        *,
        open_mode: Literal["normal", "read_only", "working_copy"] = "normal",
    ) -> None:
        """Display the localized jagged-rows warning popup with 'Don't show again' & repair jump."""
        box = QMessageBox(self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(t("dialogs.jagged_warning.title"))
        box.setText(
            t(
                "dialogs.jagged_warning.message",
                jagged=diag.jagged_row_count,
                header_cols=diag.header_col_count,
                too_long=diag.too_long_row_count,
                too_short=diag.too_short_row_count,
            )
        )
        dont_show_cb = QCheckBox(t("dialogs.jagged_warning.dont_show_again"), box)
        box.setCheckBox(dont_show_cb)
        btn_repair = box.addButton(
            t("dialogs.jagged_warning.repair_btn"), QMessageBox.ButtonRole.ActionRole
        )
        btn_ok = box.addButton(
            t("dialogs.jagged_warning.ok_btn"), QMessageBox.ButtonRole.AcceptRole
        )
        box.setDefaultButton(btn_ok)
        box.exec()

        if dont_show_cb.isChecked():
            self._user_config.warn_jagged_rows_on_import = False
            save_user_config(self._user_config, path=self._config_path)

        if box.clickedButton() is btn_repair:
            self.open_jagged_repair_dialog(cfg, open_mode=open_mode)

    def _prompt_truncation_limit(self) -> int | None:
        limit, ok = QInputDialog.getInt(
            self,
            t("dialogs.oversized_cells_warning.limit_title"),
            t("dialogs.oversized_cells_warning.limit_label"),
            OVERSIZED_CELL_DIAGNOSTIC_CHARS,
            16,
            10_000_000,
            1000,
        )
        return int(limit) if ok else None

    def _truncate_oversized_cells_async(self, max_chars: int) -> None:
        def _on_done(result: tuple[TableSnapshot, int]) -> None:
            new_snap, count = result
            if count > 0:
                self._model.set_snapshot(new_snap)
                self._update_ui_state()
                self._sync_formula_bar_from_current_cell()
            self.statusBar().showMessage(
                t("status.truncated_cells", count=count, limit=max_chars), 6000
            )

        self._run_background_task(
            title=t("tasks.truncate_title"),
            initial_message=t("tasks.truncate_init", limit=max_chars),
            fn=lambda cancel, progress: self._engine.truncate_oversized_cells(
                max_chars, cancel=cancel, progress=progress
            ),
            on_finished=_on_done,
        )

    def _show_oversized_cells_warning(
        self,
        cfg: CsvImportConfig,
        diag: ImportDiagnostics,
        *,
        open_mode: Literal["normal", "read_only", "working_copy"] = "normal",
    ) -> bool:
        """Warn when cells exceed 65,535 chars; return True if a follow-up action started."""
        box = QMessageBox(self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(t("dialogs.oversized_cells_warning.title"))
        box.setText(
            t(
                "dialogs.oversized_cells_warning.message",
                count=diag.oversized_cell_count,
                threshold=OVERSIZED_CELL_DIAGNOSTIC_CHARS,
                max_chars=diag.max_cell_chars,
            )
        )
        btn_keep = box.addButton(
            t("dialogs.oversized_cells_warning.keep_btn"), QMessageBox.ButtonRole.AcceptRole
        )
        btn_repair = box.addButton(
            t("dialogs.oversized_cells_warning.repair_btn"), QMessageBox.ButtonRole.ActionRole
        )
        btn_truncate = None
        if open_mode != "read_only":
            btn_truncate = box.addButton(
                t("dialogs.oversized_cells_warning.truncate_btn"),
                QMessageBox.ButtonRole.DestructiveRole,
            )
        box.setDefaultButton(btn_keep)
        box.exec()

        clicked = box.clickedButton()
        if clicked is btn_repair:
            self.open_jagged_repair_dialog(cfg, open_mode=open_mode)
            return True
        if btn_truncate is not None and clicked is btn_truncate:
            limit = self._prompt_truncation_limit()
            if limit is not None:
                self._truncate_oversized_cells_async(limit)
                return True
        return False

    def _show_giant_row_import_recovery(
        self,
        cfg: CsvImportConfig,
        error_msg: str,
        *,
        open_mode: Literal["normal", "read_only", "working_copy"] = "normal",
    ) -> None:
        """Offer structure repair or truncated re-import when a giant row aborts import."""
        box = QMessageBox(self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(t("dialogs.oversized_cells_warning.recovery_title"))
        box.setText(
            t("dialogs.oversized_cells_warning.recovery_message", error=error_msg)
        )
        btn_repair = box.addButton(
            t("dialogs.oversized_cells_warning.repair_btn"), QMessageBox.ButtonRole.ActionRole
        )
        btn_reimport = box.addButton(
            t("dialogs.oversized_cells_warning.reimport_truncate_btn"),
            QMessageBox.ButtonRole.DestructiveRole,
        )
        btn_cancel = box.addButton(
            t("dialogs.oversized_cells_warning.cancel_btn"), QMessageBox.ButtonRole.RejectRole
        )
        box.setDefaultButton(btn_repair)
        box.exec()

        clicked = box.clickedButton()
        if clicked is btn_repair:
            self.open_jagged_repair_dialog(cfg, open_mode=open_mode)
        elif clicked is btn_reimport:
            limit = self._prompt_truncation_limit()
            if limit is not None:
                self.load_csv_config(replace(cfg, max_cell_chars=limit), open_mode=open_mode)
        elif clicked is btn_cancel:
            return

    def open_jagged_repair_dialog(
        self,
        cfg: CsvImportConfig,
        *,
        open_mode: Literal["normal", "read_only", "working_copy"] | None = None,
    ) -> bool:
        """Open Weg 2 'Erweitertes Einlesen (Struktur-Reparatur)' and re-import on accept."""
        dlg = JaggedRepairDialog(cfg, parent=self)
        try:
            if dlg.exec() != JaggedRepairDialog.DialogCode.Accepted:
                return False
            repair_cfg = dlg.get_repair_config()
        finally:
            _dispose_modal_dialog(dlg)
        effective_mode = open_mode if open_mode is not None else self._doc_open_mode
        return self.load_csv_repaired_config(cfg, repair_cfg, open_mode=effective_mode)

    def load_csv_repaired_config(
        self,
        cfg: CsvImportConfig,
        repair_cfg: JaggedRepairConfig,
        open_mode: Literal["normal", "read_only", "working_copy"] | None = None,
        *,
        _prev_lock: (
            tuple[Path | None, Literal["normal", "read_only", "working_copy"]] | None
        ) = None,
        _staged_lock: DocumentLockManager | None = None,
    ) -> bool:
        """Stream-repair and import `cfg` via Weg 2 solver on a background thread."""
        file_path = Path(cfg.path)
        prev_lock = (
            _prev_lock
            if _prev_lock is not None
            else (self._current_file, self._doc_open_mode)
        )
        staged_lock = _staged_lock
        if open_mode is None:
            resolved_mode, staged_lock = self._resolve_lock_for_open(file_path)
            if resolved_mode is None:
                self._restore_previous_lock_state(*prev_lock, staged_lock=staged_lock)
                return False
        else:
            resolved_mode = open_mode

        pre_import_fp = (
            None if resolved_mode == "working_copy" else capture_file_fingerprint(file_path)
        )
        concrete_eol = _detect_concrete_eol(file_path, cfg.line_terminator)
        next_export_template = CsvExportConfig(
            path=file_path,
            encoding=cfg.encoding,
            delimiter=cfg.delimiter,
            quote_char=cfg.quote_char or "",
            line_terminator=concrete_eol,
            include_header=cfg.has_header,
        )

        def _on_repaired_loaded(result: tuple[TableSnapshot, JaggedRepairSummary]) -> None:
            snapshot, summary = result
            self._commit_staged_lock(resolved_mode, staged_lock, file_path)
            self._doc_open_mode = resolved_mode
            self._source_is_non_csv = False
            self._remember_open_dir(file_path)
            if resolved_mode == "working_copy":
                self._current_file = None
                self._working_copy_source_name = file_path.name
                self._file_fingerprint = None
            else:
                self._current_file = file_path
                self._working_copy_source_name = None
                self._file_fingerprint = pre_import_fp
            self._active_export_template = next_export_template
            self._lossy_save_confirmed = False
            # Repaired document differs from raw file on disk -> mark dirty via sentinel
            # so `_on_snapshot_changed` does not overwrite `_clean_snapshot` with `snapshot`.
            repaired_modified = summary.repaired_count > 0 or (
                summary.ambiguous_count > 0 and repair_cfg.ambiguity_policy == "first_match"
            )
            self._clean_snapshot = _DIRTY_SENTINEL if repaired_modified else snapshot
            self._table_view.unfreeze_columns()
            self._table_view.show_all_columns()
            self._table_view.set_has_header_mode(cfg.has_header)
            self._snapshot_header_modes = {id(snapshot): bool(cfg.has_header)}
            self._model.set_read_only(resolved_mode == "read_only")
            self._model.set_snapshot(snapshot)
            self._update_ui_state()
            mode_hint = (
                t("window.read_only_suffix")
                if resolved_mode == "read_only"
                else (t("window.working_copy_suffix") if resolved_mode == "working_copy" else "")
            )
            self.statusBar().showMessage(
                t(
                    "status.repaired_loaded",
                    name=file_path.name,
                    mode_hint=mode_hint,
                    rows=snapshot.total_rows,
                    repaired=summary.repaired_count,
                    ambiguous=summary.ambiguous_count,
                    unresolved=summary.unresolved_count,
                ),
                8000,
            )
            diag = self._engine.last_import_diagnostics
            if diag.skipped_record_count:
                self.statusBar().showMessage(
                    t("engine.importer.json_skipped_records", count=diag.skipped_record_count),
                    10000,
                )
            if diag.has_integrity_warnings or diag.formula_error_cell_count > 0:
                self._show_import_integrity_warning(cfg, diag)

        self._run_background_task(
            title=t("tasks.jagged_import_title"),
            initial_message=t("tasks.jagged_import_init", name=file_path.name),
            fn=lambda cancel, progress: self._engine.load_csv_repaired(
                cfg, repair_cfg, cancel=cancel, progress=progress
            ),
            on_finished=_on_repaired_loaded,
            on_cancelled=lambda: self._restore_previous_lock_state(
                *prev_lock, staged_lock=staged_lock
            ),
            on_failed=lambda _err: self._restore_previous_lock_state(
                *prev_lock, staged_lock=staged_lock
            ),
            on_stale=lambda: self._release_staged_lock(staged_lock),
            replaces_document=True,
        )
        return True

    def open_collapse_overlong_dialog(
        self,
        fallback_row: int | None = None,
        fallback_col: int | None = None,
    ) -> None:
        """Weg 1A: Open dialog to collapse selected cells or trim overlong rows to header width."""
        snap = self._model.snapshot
        if snap is None or self.is_read_only or len(snap.columns) <= 1 or snap.visible_rows <= 0:
            return

        sel_model = self._table_view.selectionModel()
        ranges = sel_model.selection() if sel_model is not None else []
        n_rows = snap.visible_rows
        n_cols = len(snap.columns)

        row_slices: list[slice] = []
        min_c = n_cols
        max_c = -1
        for r in ranges:
            if not r.isValid() or r.isEmpty():
                continue
            top = max(0, r.top())
            bottom = min(n_rows - 1, r.bottom())
            left = max(0, r.left())
            right = min(n_cols - 1, r.right())
            if top <= bottom and left <= right:
                row_slices.append(slice(top, bottom + 1))
                min_c = min(min_c, left)
                max_c = max(max_c, right)

        if not row_slices:
            cur = self._table_view.currentIndex()
            r0 = fallback_row if fallback_row is not None else (cur.row() if cur.isValid() else 0)
            c0 = (
                fallback_col
                if fallback_col is not None
                else (cur.column() if cur.isValid() else 0)
            )
            r0 = max(0, min(r0, n_rows - 1))
            c0 = max(0, min(c0, n_cols - 1))
            row_slices = [slice(r0, r0 + 1)]
            min_c = max_c = c0

        # Count unique selected rows
        merged_spans: list[tuple[int, int]] = []
        for s, e in sorted((sl.start, sl.stop) for sl in row_slices):
            if merged_spans and s <= merged_spans[-1][1]:
                merged_spans[-1] = (merged_spans[-1][0], max(merged_spans[-1][1], e))
            else:
                merged_spans.append((s, e))
        sel_row_count = sum(e - s for s, e in merged_spans)
        norm_slices = [slice(s, e) for s, e in merged_spans]

        diag_hdr = self._engine.last_import_diagnostics.header_col_count
        default_target = diag_hdr if 0 < diag_hdr < n_cols else max(1, n_cols - 1)
        last_cfg = self._engine.last_import_config
        default_joiner = (
            last_cfg.delimiter
            if last_cfg is not None
            else (
                self._active_export_template.delimiter
                if self._active_export_template is not None
                else ";"
            )
        )

        dlg = CollapseOverlongDialog(
            start_col_idx=min_c,
            end_col_idx=max_c,
            start_col_name=snap.columns[min_c].name,
            end_col_name=snap.columns[max_c].name,
            total_cols=n_cols,
            default_target_cols=default_target,
            selected_row_count=sel_row_count,
            visible_row_count=snap.visible_rows,
            total_row_count=snap.total_rows,
            default_joiner=default_joiner,
            parent=self,
        )
        try:
            if dlg.exec() != CollapseOverlongDialog.DialogCode.Accepted:
                return
            opts = dlg.get_options()
        finally:
            _dispose_modal_dialog(dlg)

        def _on_done(result: tuple[TableSnapshot, int, int]) -> None:
            new_snap, modified, dropped = result
            self._model.apply_snapshot(new_snap)
            if modified > 0 or dropped > 0:
                self.statusBar().showMessage(
                    t("status.collapse_done", rows=modified, dropped=dropped), 5000
                )
            else:
                self.statusBar().showMessage(t("status.collapse_no_changes"), 4000)

        def _run_op(
            cancel: CancelToken, progress: Callable[[int, str], None]
        ) -> tuple[TableSnapshot, int, int]:
            return self._engine.collapse_cells_and_shift_left(
                mode=opts.mode,
                start_col_idx=min_c,
                end_col_idx=max_c if opts.mode == "selection" else None,
                target_col_count=opts.target_col_count,
                scope=opts.scope,
                row_ranges=norm_slices,
                joiner=opts.joiner,
                drop_empty_overhang_cols=opts.drop_empty_overhang_cols,
                cancel=cancel,
                progress=progress,
            )

        est_rows = (
            sel_row_count
            if opts.mode == "selection" or opts.scope == "selected"
            else (snap.visible_rows if opts.scope == "visible" else snap.total_rows)
        )
        if (
            (opts.drop_empty_overhang_cols and snap.total_rows >= 50_000)
            or est_rows * max(1, n_cols - min_c) > 20_000
        ):
            self._run_background_task(
                title=t("tasks.collapse_title"),
                initial_message=t("tasks.collapse_init"),
                fn=_run_op,
                on_finished=_on_done,
            )
        else:
            _on_done(_run_op(CancelToken(), lambda _p, _m: None))

    def merge_next_unfiltered_row_at(
        self,
        visual_row: int | None = None,
        col_idx: int | None = None,
    ) -> None:
        """Weg 1B: Merge the selected cell with the next physical/unfiltered row in base_row_ids."""
        snap = self._model.snapshot
        if snap is None or self.is_read_only or snap.visible_rows <= 0 or not snap.columns:
            return

        cur = self._table_view.currentIndex()
        vrow = visual_row if visual_row is not None else (cur.row() if cur.isValid() else 0)
        cidx = col_idx if col_idx is not None else (cur.column() if cur.isValid() else 0)
        if not (0 <= vrow < snap.visible_rows) or not (0 <= cidx < len(snap.columns)):
            return

        preview = self._engine.preview_merge_next_unfiltered_row(vrow, cidx)
        if not preview.has_next_row:
            QMessageBox.information(
                self,
                t("dialogs.merge_newline.no_next_title"),
                t("dialogs.merge_newline.no_next_msg"),
            )
            return

        allow_overwrite = False
        if preview.overwrite_conflicts:
            lines = [
                t(
                    "dialogs.merge_newline.overwrite_line",
                    col=c.col_name,
                    existing=c.existing_value,
                    incoming="" if c.incoming_value is None else c.incoming_value,
                )
                for c in preview.overwrite_conflicts[:8]
            ]
            hidden_hint = (
                t("dialogs.merge_newline.hidden_row_hint")
                if preview.next_is_hidden_by_filter
                else ""
            )
            box = QMessageBox(self)
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle(t("dialogs.merge_newline.overwrite_title"))
            box.setText(
                t(
                    "dialogs.merge_newline.overwrite_msg",
                    details="\n".join(lines),
                    hidden_hint=hidden_hint,
                )
            )
            btn_confirm = box.addButton(
                t("dialogs.merge_newline.overwrite_confirm"),
                QMessageBox.ButtonRole.DestructiveRole,
            )
            btn_cancel = box.addButton(t("common.cancel"), QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(btn_cancel)
            box.exec()
            if box.clickedButton() is not btn_confirm:
                return
            allow_overwrite = True

        def _on_merged(result: tuple[TableSnapshot, Any]) -> None:
            new_snap, _prev = result
            self._model.apply_snapshot(new_snap)
            self.statusBar().showMessage(t("status.merge_row_done"), 4000)

        if snap.total_rows >= 50_000:
            self._run_background_task(
                title=t("tasks.merge_row_title"),
                initial_message=t("tasks.merge_row_init"),
                fn=lambda cancel, progress: self._engine.merge_next_unfiltered_row(
                    vrow,
                    cidx,
                    allow_overwrite=allow_overwrite,
                    cancel=cancel,
                    progress=progress,
                ),
                on_finished=_on_merged,
            )
        else:
            res = self._engine.merge_next_unfiltered_row(
                vrow, cidx, allow_overwrite=allow_overwrite
            )
            _on_merged(res)

    def _commit_active_editors(self) -> None:
        """Commit any open inline cell, header, or formula-bar editor before saving or closing."""
        if self._model.snapshot is None or self.is_read_only:
            return
        self._table_view.commit_active_editor()
        if self._formula_bar.has_pending_edit():
            self._on_formula_bar_commit("fx", self._formula_bar.input_edit.text())

    def save_current_file(
        self,
        close_after_save: bool = False,
        on_saved_callback: Callable[[], None] | None = None,
    ) -> bool:
        """Save directly to `_current_file` using the remembered CSV dialect (Ctrl+S)."""
        self._commit_active_editors()
        if self._pending_phantom_edits > 0:
            prev = self._deferred_save_after_phantom
            merged_close = close_after_save or (prev[0] if prev is not None else False)
            merged_cb = on_saved_callback if on_saved_callback is not None else (
                prev[1] if prev is not None else None
            )
            self._deferred_save_after_phantom = (merged_close, merged_cb)
            return True
        snap = self._model.snapshot
        if snap is None:
            return False
        if self._source_is_non_csv and self._current_file is not None:
            # Spreadsheet sources are never overwritten: redirect to "Save as CSV...".
            self.statusBar().showMessage(
                t("status.save_csv_redirect", name=self._current_file.name), 6000
            )
            return self.export_file_dialog(
                close_after_save=close_after_save,
                on_saved_callback=on_saved_callback,
            )
        if self._current_file is None or self._doc_open_mode in ("read_only", "working_copy"):
            return self.export_file_dialog(
                close_after_save=close_after_save,
                on_saved_callback=on_saved_callback,
            )

        overwrite_external_confirmed = False
        if has_external_modification(self._current_file, self._file_fingerprint):
            box = QMessageBox(self)
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle(t("dialogs.lock.external_mod_title"))
            box.setText(t("dialogs.lock.external_mod_msg", name=self._current_file.name))
            btn_overwrite = box.addButton(
                t("dialogs.lock.overwrite_anyway"), QMessageBox.ButtonRole.DestructiveRole
            )
            btn_save_as = box.addButton(
                t("dialogs.lock.save_as_dots"), QMessageBox.ButtonRole.AcceptRole
            )
            btn_cancel = box.addButton(t("common.cancel"), QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(btn_save_as)
            box.exec()
            clicked = box.clickedButton()
            if clicked is btn_save_as:
                return self.export_file_dialog(
                    close_after_save=close_after_save,
                    on_saved_callback=on_saved_callback,
                )
            if clicked is not btn_overwrite:
                _ = btn_cancel
                return False
            overwrite_external_confirmed = True

        if snap.active_filters and snap.visible_rows < snap.total_rows:
            box = QMessageBox(self)
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.setIcon(QMessageBox.Icon.Question)
            box.setWindowTitle(t("dialogs.lock.filter_save_title"))
            box.setText(
                t(
                    "dialogs.lock.filter_save_msg",
                    visible=snap.visible_rows,
                    total=snap.total_rows,
                    name=self._current_file.name,
                )
            )
            btn_all = box.addButton(
                t("dialogs.lock.save_all_rows"), QMessageBox.ButtonRole.AcceptRole
            )
            btn_vis = box.addButton(
                t("dialogs.lock.save_filtered_only"), QMessageBox.ButtonRole.ActionRole
            )
            btn_cancel = box.addButton(t("common.cancel"), QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(btn_all)
            box.exec()
            clicked = box.clickedButton()
            if clicked is btn_cancel or clicked not in (btn_all, btn_vis):
                return False
            if clicked is btn_vis:
                # Never truncate the original file with a filtered subset: branch to Save As!
                return self.export_file_dialog(
                    close_after_save=close_after_save,
                    on_saved_callback=on_saved_callback,
                    default_only_visible=True,
                )

        # Warn before overwriting the original file if rows were skipped or import had warnings
        if not self._lossy_save_confirmed:
            last_cfg = self._engine.last_import_config
            diag = self._engine.last_import_diagnostics
            reasons: list[str] = []
            if last_cfg is not None and last_cfg.skip_rows > 0:
                reasons.append(f"skip_rows={last_cfg.skip_rows}")
            if diag.has_integrity_warnings:
                reasons.append(t("dialogs.import_integrity_warning.title"))
            if reasons:
                box = QMessageBox(self)
                box.setTextFormat(Qt.TextFormat.PlainText)
                box.setIcon(QMessageBox.Icon.Warning)
                box.setWindowTitle(t("dialogs.lock.lossy_save_title"))
                box.setText(
                    t(
                        "dialogs.lock.lossy_save_msg",
                        name=self._current_file.name,
                        reasons=", ".join(reasons),
                    )
                )
                btn_save_as = box.addButton(
                    t("dialogs.lock.save_as_dots"), QMessageBox.ButtonRole.AcceptRole
                )
                btn_overwrite = box.addButton(
                    t("dialogs.lock.overwrite_anyway"), QMessageBox.ButtonRole.DestructiveRole
                )
                btn_cancel = box.addButton(t("common.cancel"), QMessageBox.ButtonRole.RejectRole)
                box.setDefaultButton(btn_save_as)
                box.exec()
                clicked = box.clickedButton()
                if clicked is btn_save_as:
                    return self.export_file_dialog(
                        close_after_save=close_after_save,
                        on_saved_callback=on_saved_callback,
                    )
                if clicked is not btn_overwrite:
                    _ = btn_cancel
                    return False
                self._lossy_save_confirmed = True

        if self._active_export_template is not None:
            cfg = replace(self._active_export_template, path=self._current_file)
        else:
            cfg = self._user_config.to_export_config(self._current_file)

        self.export_csv_config(
            cfg,
            only_visible=False,
            close_after_save=close_after_save,
            on_saved_callback=on_saved_callback,
            expected_fingerprint=(
                None if overwrite_external_confirmed else self._file_fingerprint
            ),
        )
        return True

    def export_file_dialog(
        self,
        close_after_save: bool = False,
        on_saved_callback: Callable[[], None] | None = None,
        *,
        default_only_visible: bool = False,
    ) -> bool:
        self._commit_active_editors()
        snap = self._model.snapshot
        if snap is None:
            return False

        default_path = (
            self._current_file.with_name(f"{self._current_file.stem}.csv")
            if self._current_file is not None and self._source_is_non_csv
            else self._current_file.with_name(f"{self._current_file.stem}_filtered.csv")
            if self._current_file is not None and default_only_visible
            else self._current_file.with_name(f"{self._current_file.stem}_export.csv")
            if self._current_file is not None
            else Path.home() / t("common.untitled_csv")
        )
        dialog = ExportDialog(
            default_path=default_path,
            has_active_filters=bool(snap.active_filters),
            parent=self,
            initial_config=self._active_export_template,
            user_config=self._user_config,
            config_path=self._config_path,
            default_only_visible=default_only_visible,
        )
        dialog.defaults_saved.connect(self._on_dialog_defaults_saved)
        try:
            if dialog.exec() != ExportDialog.DialogCode.Accepted:
                return False
            cfg = dialog.get_config()
            only_visible = dialog.only_visible()
        finally:
            _dispose_modal_dialog(dialog)
        self.export_csv_config(
            cfg,
            only_visible=only_visible,
            close_after_save=close_after_save,
            on_saved_callback=on_saved_callback,
        )
        return True

    def export_csv_config(
        self,
        cfg: CsvExportConfig,
        only_visible: bool = False,
        close_after_save: bool = False,
        on_saved_callback: Callable[[], None] | None = None,
        *,
        expected_fingerprint: FileFingerprint | None = None,
    ) -> None:
        """Stream-export the current snapshot asynchronously with off-main-thread lock check."""
        target_path = Path(cfg.path)
        exported_snapshot = self._model.snapshot

        def _on_exported(acquired_lock: DocumentLockManager | None = None) -> None:
            new_target = Path(cfg.path)
            is_partial_export = bool(
                only_visible
                and exported_snapshot is not None
                and exported_snapshot.visible_rows < exported_snapshot.total_rows
            )

            if not is_partial_export:
                self._current_file = new_target
                self._source_is_non_csv = False
                self._working_copy_source_name = None
                self._active_export_template = cfg
                self._file_fingerprint = capture_file_fingerprint(new_target)

                resolved_target = new_target.resolve()
                if self._lock_manager.locked_target_path == resolved_target:
                    self._release_staged_lock(acquired_lock)
                    self._dispatch_lock_heartbeat_async()
                    self._doc_open_mode = "normal"
                elif acquired_lock is not None and acquired_lock.is_holding_lock:
                    self._commit_staged_lock("normal", acquired_lock, new_target)
                    self._doc_open_mode = "normal"
                else:
                    self._release_staged_lock(acquired_lock)
                    self._doc_open_mode = "read_only"

                self._clean_snapshot = exported_snapshot
                self._lossy_save_confirmed = True
                self._model.set_read_only(self._doc_open_mode == "read_only")
            else:
                self._release_staged_lock(acquired_lock)

            self._update_ui_state()
            self.statusBar().showMessage(
                t("status.saved_as", name=new_target.name), 5000
            )
            # Only trigger destructive follow-up actions (close/open/new/restart) when the
            # FULL current document snapshot is actually clean on disk!
            full_doc_saved = (
                not is_partial_export
                and self._clean_snapshot is not None
                and self._clean_snapshot is self._model.snapshot
            )
            if full_doc_saved:
                if on_saved_callback is not None:
                    on_saved_callback()
                if close_after_save:
                    self._force_closing = True
                    self.close()

        def _start_export_task(skip_lock_check: bool) -> None:
            is_partial_export = bool(
                only_visible
                and exported_snapshot is not None
                and exported_snapshot.visible_rows < exported_snapshot.total_rows
            )
            need_target_lock = (
                not is_partial_export
                and self._lock_manager.locked_target_path != target_path.resolve()
            )
            export_staged_holder: list[DocumentLockManager | None] = [None]

            def _worker_fn(
                cancel: CancelToken, progress: Callable[[int, str], None]
            ) -> tuple[str, Any]:
                if not skip_lock_check:
                    foreign = self._lock_manager.check_foreign_lock(target_path)
                    if foreign is not None:
                        return ("foreign_lock", foreign)
                self._engine.export_csv(
                    cfg,
                    only_visible=only_visible,
                    cancel=cancel,
                    progress=progress,
                    expected_fingerprint=expected_fingerprint,
                )
                if need_target_lock:
                    new_lock = DocumentLockManager()
                    acq = new_lock.acquire(target_path)
                    if acq.acquired:
                        export_staged_holder[0] = new_lock
                        self._staged_locks.add(new_lock)
                        return ("ok", new_lock)
                    new_lock.release()
                return ("ok", None)

            def _release_export_staged(*_args: Any) -> None:
                lk = export_staged_holder[0]
                export_staged_holder[0] = None
                self._release_staged_lock(lk)

            def _on_task_finished(result: Any) -> None:
                if isinstance(result, tuple) and result[0] == "foreign_lock":
                    foreign = result[1]
                    pid_part = (
                        t("dialogs.lock.pid_part", pid=foreign.pid) if foreign.pid > 0 else ""
                    )
                    box = QMessageBox(self)
                    box.setTextFormat(Qt.TextFormat.PlainText)
                    box.setIcon(QMessageBox.Icon.Warning)
                    box.setWindowTitle(t("dialogs.lock.target_locked_title"))
                    box.setText(
                        t(
                            "dialogs.lock.target_locked_msg",
                            name=target_path.name,
                            owner=foreign.owner_user,
                            host=foreign.hostname,
                            pid_part=pid_part,
                        )
                    )
                    btn_overwrite = box.addButton(
                        t("dialogs.lock.overwrite_anyway"),
                        QMessageBox.ButtonRole.DestructiveRole,
                    )
                    btn_cancel = box.addButton(
                        t("common.cancel"), QMessageBox.ButtonRole.RejectRole
                    )
                    box.setDefaultButton(btn_cancel)
                    box.exec()
                    if box.clickedButton() is btn_overwrite:
                        _start_export_task(skip_lock_check=True)
                    return
                acq_lock = result[1] if isinstance(result, tuple) and len(result) > 1 else None
                export_staged_holder[0] = None
                _on_exported(acq_lock)

            self._run_background_task(
                title=t("tasks.save_title"),
                initial_message=t("tasks.save_init", name=Path(cfg.path).name),
                fn=_worker_fn,
                on_finished=_on_task_finished,
                on_cancelled=_release_export_staged,
                on_failed=_release_export_staged,
                on_stale=_release_export_staged,
            )

        _start_export_task(skip_lock_check=False)

    # ------------------------------------------------------------------
    # Autofilter, Multi-Sort, Find & Replace, Live Selection Stats (Phase 4)
    # ------------------------------------------------------------------

    def _apply_filters_and_sort_async(
        self,
        filters: list[FilterCondition],
        sorts: list[SortSpec],
        title: str | None = None,
    ) -> None:
        effective_title = title if title is not None else t("tasks.filter_sort_title")

        def _on_done(new_snap: TableSnapshot) -> None:
            self._model.apply_snapshot(new_snap)
            self._update_ui_state()

        self._run_background_task(
            title=effective_title,
            initial_message=t("tasks.filter_sort_init"),
            fn=lambda cancel, progress: self._engine.apply_filters_and_sort(
                filters, sorts, cancel=cancel, progress=progress
            ),
            on_finished=_on_done,
        )

    @staticmethod
    def _merge_column_filters(
        active_filters: Sequence[FilterCondition],
        col_id: str,
        new_for_col: Sequence[FilterCondition],
    ) -> list[FilterCondition]:
        """Merge updated AutoFilter conditions for `col_id` while preserving set order.

        - Newly added column filters are appended at the end (evaluation follows set order).
        - Editing an existing filter on the same column replaces it in-place at its original
          position so tweaking options (e.g. `case_sensitive`) never silently reorders stages.
        - Clearing a column filter (`new_for_col == []`) removes it cleanly.
        """
        first_idx = next(
            (idx for idx, f in enumerate(active_filters) if f.col_id == col_id),
            None,
        )
        if first_idx is None:
            return [*active_filters, *new_for_col]
        merged: list[FilterCondition] = []
        inserted = False
        for f in active_filters:
            if f.col_id == col_id:
                if not inserted:
                    merged.extend(new_for_col)
                    inserted = True
            else:
                merged.append(f)
        return merged

    def toggle_autofilter(self, enabled: bool) -> None:
        """Toggle clickable Autofilter buttons in the pinned header row (`Ctrl+Shift+L`)."""
        self._table_view.set_autofilter_enabled(enabled)

    def _on_table_autofilter_toggled(self, enabled: bool) -> None:
        if self.action_toggle_autofilter.isChecked() != enabled:
            self.action_toggle_autofilter.blockSignals(True)
            try:
                self.action_toggle_autofilter.setChecked(enabled)
            finally:
                self.action_toggle_autofilter.blockSignals(False)

    def _on_header_renamed(self) -> None:
        desired_include = self._table_view.has_header_mode
        if self._active_export_template is None:
            fallback_path = (
                self._current_file
                if self._current_file is not None
                else Path(t("common.untitled_csv"))
            )
            self._active_export_template = replace(
                self._user_config.to_export_config(fallback_path),
                include_header=desired_include,
            )
        elif self._active_export_template.include_header != desired_include:
            self._active_export_template = replace(
                self._active_export_template, include_header=desired_include
            )
        cur_snap = self._model.snapshot
        if cur_snap is not None:
            snap_key = id(cur_snap)
            self._snapshot_header_modes.pop(snap_key, None)
            self._snapshot_header_modes[snap_key] = desired_include
        self._update_ui_state()

    def promote_current_row_to_header(self, *, delete_above: bool = False) -> None:
        """Promote the currently selected data row to column headers."""
        snap = self._model.snapshot
        if snap is None or self.is_read_only or snap.visible_rows <= 0:
            return
        cur = self._table_view.currentIndex()
        row_idx = cur.row() if (cur.isValid() and 0 <= cur.row() < snap.visible_rows) else 0
        self._table_view.promote_row_to_header_at(row_idx, delete_above=delete_above)

    def demote_header_to_row_action(self) -> None:
        """Insert the current column headers as data row 0 and reset headers to generic names."""
        if self.is_read_only:
            return
        self._table_view.demote_header_to_row()

    def delete_header_row_action(self) -> None:
        """Delete the current header row and promote the next data row as new headers."""
        if self.is_read_only:
            return
        self._table_view.delete_header_row()

    def open_autofilter_dialog(self, col_idx: int) -> None:
        snap = self._model.snapshot
        if snap is None or not (0 <= col_idx < len(snap.columns)):
            return
        col = snap.columns[col_idx]

        def _on_values_loaded(result: tuple[list[str], bool]) -> None:
            values, has_more = result
            cur_snap = self._model.snapshot
            if cur_snap is None:
                return
            existing_for_col = [f for f in cur_snap.active_filters if f.col_id == col.col_id]
            dialog = AutoFilterDialog(
                col_id=col.col_id,
                col_name=col.name,
                distinct_values=values,
                has_more=has_more,
                existing_conditions=existing_for_col,
                parent=self,
            )
            try:
                if dialog.exec() != AutoFilterDialog.DialogCode.Accepted:
                    return
                new_for_col = dialog.build_conditions()
            finally:
                dialog.deleteLater()

            if new_for_col:
                existing_stage = next(
                    (f.stage for f in cur_snap.active_filters if f.col_id == col.col_id),
                    None,
                )
                target_stage = (
                    existing_stage
                    if existing_stage is not None
                    else (max((f.stage for f in cur_snap.active_filters), default=-1) + 1)
                )
                new_for_col = [replace(c, stage=target_stage) for c in new_for_col]
            merged_filters = self._merge_column_filters(
                cur_snap.active_filters, col.col_id, new_for_col
            )
            self._apply_filters_and_sort_async(
                merged_filters,
                list(cur_snap.active_sorts),
                title=t("tasks.autofilter_title", col=col.name),
            )

        self._run_background_task(
            title=t("tasks.autofilter_title", col=col.name),
            initial_message=t("tasks.autofilter_init", col=col.name),
            fn=lambda cancel, progress: self._engine.distinct_column_sample(
                col.col_id, limit=1_000, cancel=cancel, progress=progress
            ),
            on_finished=_on_values_loaded,
        )

    def open_standard_filter_dialog(self) -> None:
        """Open the multi-stage Standard Filter dialog (AND/OR groups & stage order)."""
        snap = self._model.snapshot
        if snap is None or not snap.columns:
            return
        dialog = StandardFilterDialog(
            columns=snap.columns,
            existing_filters=snap.active_filters,
            parent=self,
        )
        try:
            if dialog.exec() != StandardFilterDialog.DialogCode.Accepted:
                return
            new_filters = dialog.build_conditions()
        finally:
            _dispose_modal_dialog(dialog)

        self._apply_filters_and_sort_async(
            new_filters,
            list(snap.active_sorts),
            title=t("tasks.standard_filter_title"),
        )

    def reset_all_filters(self) -> None:
        snap = self._model.snapshot
        if snap is None or not snap.active_filters:
            return
        self._apply_filters_and_sort_async(
            [],
            list(snap.active_sorts),
            title=t("tasks.reset_filters_title"),
        )

    def toggle_column_sort(self, col_idx: int) -> None:
        """Cycle single-column direct sort on header click: ASC -> DESC -> unsorted."""
        snap = self._model.snapshot
        if snap is None or not (0 <= col_idx < len(snap.columns)):
            return
        col = snap.columns[col_idx]
        if len(snap.active_sorts) == 1 and snap.active_sorts[0].col_id == col.col_id:
            if not snap.active_sorts[0].descending:
                new_sorts = [SortSpec(col_id=col.col_id, descending=True)]
            else:
                new_sorts = []
        else:
            new_sorts = [SortSpec(col_id=col.col_id, descending=False)]
        self._apply_filters_and_sort_async(
            list(snap.active_filters),
            new_sorts,
            title=t("tasks.sort_by_col_title", col=col.name),
        )

    def sort_by_column(self, col_idx: int, descending: bool) -> None:
        snap = self._model.snapshot
        if snap is None or not (0 <= col_idx < len(snap.columns)):
            return
        col = snap.columns[col_idx]
        self._apply_filters_and_sort_async(
            list(snap.active_filters),
            [SortSpec(col_id=col.col_id, descending=descending)],
            title=t("tasks.sort_by_col_title", col=col.name),
        )

    def open_sort_dialog(self) -> None:
        snap = self._model.snapshot
        if snap is None or not snap.columns:
            return
        dialog = SortDialog(
            columns=snap.columns,
            existing_sorts=snap.active_sorts,
            parent=self,
        )
        try:
            if dialog.exec() != SortDialog.DialogCode.Accepted:
                return
            new_sorts = dialog.get_sorts()
        finally:
            _dispose_modal_dialog(dialog)
        self._apply_filters_and_sort_async(
            list(snap.active_filters),
            new_sorts,
            title=t("tasks.multi_sort_title"),
        )

    def _ensure_find_dialog(self) -> FindReplaceDialog:
        if self._find_dialog is None:
            self._find_dialog = FindReplaceDialog(self)
            self._find_dialog.find_next_requested.connect(self._on_find_next)
            self._find_dialog.replace_all_requested.connect(self._on_replace_all)
        if self._model.snapshot is not None:
            self._find_dialog.set_columns(self._model.snapshot.columns)
        return self._find_dialog

    def open_goto_dialog(self) -> None:
        """Open a quick Go-To Row / Cell dialog (Ctrl+G)."""
        if self._model.snapshot is None or self._model.rowCount() <= 0:
            return
        spec, ok = QInputDialog.getText(
            self,
            t("dialogs.goto.title"),
            t("dialogs.goto.label"),
        )
        if not ok or not spec.strip():
            return
        ok_goto, status_hint = self._table_view.goto_cell_or_row_detailed(spec)
        if not ok_goto:
            QMessageBox.information(
                self,
                t("dialogs.goto.title"),
                safe_plain_dialog_text(t("dialogs.goto.invalid_msg", spec=spec)),
            )
        elif status_hint:
            self.statusBar().showMessage(status_hint, 6000)

    def _preset_selection_only(self, dlg: FindReplaceDialog) -> None:
        """Pre-check "Nur Auswahl" when more than one real data cell is selected."""
        cells = 0
        for sl, cids in self._table_view.get_selection_blocks():
            cells += (sl.stop - sl.start) * len(cids)
            if cells > 1:
                break
        dlg.set_selection_only(cells > 1)

    def open_find_dialog(self) -> None:
        if self._model.snapshot is None:
            return
        dlg = self._ensure_find_dialog()
        self._preset_selection_only(dlg)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        dlg.focus_find()

    def open_replace_dialog(self) -> None:
        if self._model.snapshot is None:
            return
        dlg = self._ensure_find_dialog()
        self._preset_selection_only(dlg)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        dlg.focus_replace()

    def _on_find_next(
        self,
        query: str,
        col_ids: object,
        regex: bool,
        case_sensitive: bool,
    ) -> None:
        snap = self._model.snapshot
        if snap is None or snap.visible_rows <= 0 or not snap.columns:
            return
        cur = self._table_view.currentIndex()
        if (
            cur.isValid()
            and 0 <= cur.row() < snap.visible_rows
            and 0 <= cur.column() < len(snap.columns)
        ):
            start_col = cur.column() + 1
            start_row = cur.row()
            if start_col >= len(snap.columns):
                start_col = 0
                start_row = (start_row + 1) % snap.visible_rows
        else:
            start_row, start_col = 0, 0

        col_list = list(col_ids) if isinstance(col_ids, list) else None
        sel_blocks: list[tuple[slice, list[str]]] | None = None
        if self._find_dialog is not None and self._find_dialog.is_selection_only():
            sel_blocks = self._table_view.get_selection_blocks()
            if not sel_blocks:
                self._find_dialog.set_status(t("dialogs.find_replace.no_valid_selection"))
                return

        def _apply_hit(hit: tuple[int, str] | None) -> None:
            cur_snap = self._model.snapshot
            if cur_snap is None:
                return
            if hit is None:
                if self._find_dialog is not None:
                    self._find_dialog.set_status(t("dialogs.find_replace.not_found"))
                return
            hit_row, hit_col_id = hit
            col_idx = next(
                (idx for idx, c in enumerate(cur_snap.columns) if c.col_id == hit_col_id),
                0,
            )
            target_index = self._model.index(hit_row, col_idx)
            sel_model = self._table_view.selectionModel()
            if sel_blocks is not None and sel_model is not None:
                # Keep the range selection while moving the focus cursor.
                sel_model.setCurrentIndex(
                    target_index, QItemSelectionModel.SelectionFlag.NoUpdate
                )
            else:
                self._table_view.setCurrentIndex(target_index)
            self._table_view.scrollTo(target_index)
            if self._find_dialog is not None:
                self._find_dialog.set_status(
                    t("dialogs.find_replace.found_at", row=hit_row + 1, col=col_idx + 1)
                )

        target_cols = len(col_list) if col_list is not None else len(snap.columns)
        if snap.visible_rows * max(1, target_cols) >= 50_000:
            self._run_background_task(
                title=t("tasks.find_title"),
                initial_message=t("tasks.find_init", query=query),
                fn=lambda cancel, _prog: self._engine.find_next(
                    query=query,
                    start_row=start_row,
                    start_col=start_col,
                    col_ids=col_list,
                    regex=regex,
                    case_sensitive=case_sensitive,
                    cancel=cancel,
                    selection_blocks=sel_blocks,
                ),
                on_finished=_apply_hit,
            )
            return

        try:
            hit = self._engine.find_next(
                query=query,
                start_row=start_row,
                start_col=start_col,
                col_ids=col_list,
                regex=regex,
                case_sensitive=case_sensitive,
                selection_blocks=sel_blocks,
            )
        except Exception as exc:  # noqa: BLE001
            if self._find_dialog is not None:
                self._find_dialog.set_status(
                    t("dialogs.find_replace.invalid_search", error=exc)
                )
            return

        _apply_hit(hit)

    def _on_replace_all(
        self,
        query: str,
        replacement: str,
        col_ids: object,
        regex: bool,
        case_sensitive: bool,
    ) -> None:
        if self._model.snapshot is None:
            return
        if self.is_read_only:
            if self._find_dialog is not None:
                self._find_dialog.set_status(t("dialogs.find_replace.read_only_replace"))
            return
        col_list = list(col_ids) if isinstance(col_ids, list) else None
        sel_blocks: list[tuple[slice, list[str]]] | None = None
        if self._find_dialog is not None and self._find_dialog.is_selection_only():
            sel_blocks = self._table_view.get_selection_blocks()
            if not sel_blocks:
                self._find_dialog.set_status(t("dialogs.find_replace.no_valid_selection"))
                return

        def _on_done(result: tuple[TableSnapshot, int]) -> None:
            new_snap, count = result
            if count > 0:
                self._model.apply_snapshot(new_snap)
                self._update_ui_state()
            msg = t("status.occurrences_replaced", count=count)
            if self._find_dialog is not None:
                self._find_dialog.set_status(msg)
            self.statusBar().showMessage(msg, 5000)

        self._run_background_task(
            title=t("tasks.replace_all_title"),
            initial_message=t("tasks.replace_all_init", query=query),
            fn=lambda cancel, progress: self._engine.replace_all(
                query=query,
                replacement=replacement,
                col_ids=col_list,
                regex=regex,
                case_sensitive=case_sensitive,
                cancel=cancel,
                progress=progress,
                selection_blocks=sel_blocks,
            ),
            on_finished=_on_done,
        )

    def _schedule_selection_stats(self, *_args: Any) -> None:
        if self._model.snapshot is None:
            self.selection_stats_label.setText("")
            return
        self._stats_timer.start()

    def _dispatch_selection_stats(self) -> None:
        if self._model.snapshot is None:
            self.selection_stats_label.setText("")
            return
        row_slices, col_ids = self._table_view.get_selection_slices_and_cols()
        if not row_slices or not col_ids:
            self.selection_stats_label.setText("")
            return

        if self._stats_cancel is not None:
            self._stats_cancel.cancel()

        self._stats_generation += 1
        gen = self._stats_generation
        cancel = CancelToken()
        self._stats_cancel = cancel

        vis_rows = self._model.snapshot.visible_rows
        est_rows = sum(
            max(0, sl.indices(vis_rows)[1] - sl.indices(vis_rows)[0])
            for sl in row_slices
        )
        est_cells = est_rows * len(col_ids)
        if est_cells >= 100_000:
            self.selection_stats_label.setText(t("status.computing_stats", pct=0))

        worker = TaskWorker(
            fn=lambda tok, prog: self._engine.compute_selection_stats(
                row_slices, col_ids, cancel=tok, progress=prog
            ),
            cancel_token=cancel,
        )
        self._stats_workers.add(worker)

        def _cleanup() -> None:
            self._stats_workers.discard(worker)

        def _on_progress(pct: int, msg: str) -> None:
            if gen != self._stats_generation:
                return
            if est_cells >= 100_000:
                self.selection_stats_label.setText(msg or t("status.computing_stats", pct=pct))

        def _on_stats(stats: object) -> None:
            _cleanup()
            if gen != self._stats_generation or not isinstance(stats, SelectionStats):
                return
            self.selection_stats_label.setText(self._format_selection_stats(stats))

        worker.signals.progress.connect(_on_progress, Qt.ConnectionType.QueuedConnection)
        worker.signals.finished.connect(_on_stats, Qt.ConnectionType.QueuedConnection)
        worker.signals.cancelled.connect(_cleanup, Qt.ConnectionType.QueuedConnection)
        worker.signals.failed.connect(lambda _e: _cleanup(), Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(worker)

    @staticmethod
    def _format_number(val: float) -> str:
        if val.is_integer() and abs(val) < 1e15:
            return f"{int(val):,}"
        if abs(val) >= 1e6 or (0 < abs(val) < 1e-4):
            return f"{val:.4g}"
        return f"{val:,.4f}".rstrip("0").rstrip(".")

    @classmethod
    def _format_selection_stats(cls, stats: SelectionStats) -> str:
        if stats.cell_count <= 0:
            return ""
        parts = [t("status.stats_count", count=stats.non_empty_count)]
        if stats.numeric_count > 0:
            parts.append(t("status.stats_numeric", count=stats.numeric_count))
            if stats.sum_val is not None:
                parts.append(t("status.stats_sum", val=cls._format_number(stats.sum_val)))
            if stats.avg_val is not None:
                parts.append(t("status.stats_avg", val=cls._format_number(stats.avg_val)))
            if stats.min_val is not None:
                parts.append(t("status.stats_min", val=cls._format_number(stats.min_val)))
            if stats.max_val is not None:
                parts.append(t("status.stats_max", val=cls._format_number(stats.max_val)))
        return " | ".join(parts)

    # ------------------------------------------------------------------
    # Phase 5: Mass Operations (Delete Filtered, N-th, Dedup, Text, Split)
    # ------------------------------------------------------------------

    def delete_filtered_rows_action(self, keep_instead_of_delete: bool = False) -> None:
        snap = self._model.snapshot
        if snap is None or not snap.active_filters or self.is_read_only:
            return
        title = (
            t("tasks.keep_filtered_title")
            if keep_instead_of_delete
            else t("tasks.delete_filtered_title")
        )

        def _on_done(new_snap: TableSnapshot) -> None:
            removed = snap.total_rows - new_snap.total_rows
            self._model.apply_snapshot(new_snap)
            self._update_ui_state()
            self.statusBar().showMessage(t("status.rows_deleted", count=removed), 5000)

        self._run_background_task(
            title=title,
            initial_message=t("tasks.update_row_index_init"),
            fn=lambda cancel, progress: self._engine.delete_filtered_rows(
                keep_instead_of_delete=keep_instead_of_delete,
                cancel=cancel,
                progress=progress,
            ),
            on_finished=_on_done,
        )

    def open_delete_every_nth_dialog(self) -> None:
        snap = self._model.snapshot
        if snap is None or snap.total_rows <= 0 or self.is_read_only:
            return
        dlg = DeleteEveryNthDialog(
            total_rows=snap.total_rows,
            visible_rows=snap.visible_rows,
            has_active_filters=bool(snap.active_filters),
            parent=self,
        )
        try:
            if dlg.exec() != DeleteEveryNthDialog.DialogCode.Accepted:
                return
            n, offset, on_visible_only = dlg.get_params()
        finally:
            _dispose_modal_dialog(dlg)

        def _on_done(new_snap: TableSnapshot) -> None:
            removed = snap.total_rows - new_snap.total_rows
            self._model.apply_snapshot(new_snap)
            self._update_ui_state()
            self.statusBar().showMessage(t("status.rows_deleted", count=removed), 5000)

        self._run_background_task(
            title=t("tasks.delete_nth_title", n=n),
            initial_message=t("tasks.delete_nth_init", n=n),
            fn=lambda cancel, progress: self._engine.delete_every_nth_row(
                n=n,
                offset=offset,
                on_visible_only=on_visible_only,
                cancel=cancel,
                progress=progress,
            ),
            on_finished=_on_done,
        )

    def open_deduplicate_dialog(self) -> None:
        snap = self._model.snapshot
        if snap is None or not snap.columns or self.is_read_only:
            return
        dlg = DeduplicateDialog(columns=snap.columns, parent=self)
        try:
            if dlg.exec() != DeduplicateDialog.DialogCode.Accepted:
                return
            subset_ids, keep = dlg.get_params()
        finally:
            _dispose_modal_dialog(dlg)
        if not subset_ids:
            return

        def _on_done(result: tuple[TableSnapshot, int]) -> None:
            new_snap, removed = result
            if removed > 0:
                self._model.apply_snapshot(new_snap)
                self._update_ui_state()
            self.statusBar().showMessage(t("status.duplicates_removed", count=removed), 5000)

        self._run_background_task(
            title=t("tasks.dedup_title"),
            initial_message=t("tasks.dedup_init"),
            fn=lambda cancel, progress: self._engine.deduplicate(
                subset_col_ids=subset_ids,
                keep=keep,
                cancel=cancel,
                progress=progress,
            ),
            on_finished=_on_done,
        )

    def open_text_transform_dialog(self) -> None:
        snap = self._model.snapshot
        if snap is None or not snap.columns or self.is_read_only:
            return
        dlg = TextTransformDialog(columns=snap.columns, parent=self)
        try:
            if dlg.exec() != TextTransformDialog.DialogCode.Accepted:
                return
            col_ids, mode = dlg.get_params()
        finally:
            _dispose_modal_dialog(dlg)
        if not col_ids:
            return

        def _on_done(new_snap: TableSnapshot) -> None:
            self._model.apply_snapshot(new_snap)
            self._update_ui_state()
            self.statusBar().showMessage(
                t("status.text_transform_done", mode=mode), 5000
            )

        self._run_background_task(
            title=t("tasks.text_transform_title"),
            initial_message=t("tasks.text_transform_init", mode=mode, count=len(col_ids)),
            fn=lambda cancel, progress: self._engine.transform_text(
                col_ids=col_ids,
                mode=mode,
                cancel=cancel,
                progress=progress,
            ),
            on_finished=_on_done,
        )

    def open_text_to_columns_dialog(self) -> None:
        snap = self._model.snapshot
        if snap is None or not snap.columns or self.is_read_only:
            return
        cur = self._table_view.currentIndex()
        initial_col = (
            cur.column() if (cur.isValid() and 0 <= cur.column() < len(snap.columns)) else 0
        )
        dlg = TextToColumnsDialog(
            engine=self._engine,
            columns=snap.columns,
            initial_col_idx=initial_col,
            parent=self,
            user_config=self._user_config,
            config_path=self._config_path,
        )
        try:
            if dlg.exec() != TextToColumnsDialog.DialogCode.Accepted:
                return
            col_id, delimiter, max_splits = dlg.get_params()
            trim_whitespace = dlg.trim_whitespace()
            quote_char = dlg.quote_char()
        finally:
            _dispose_modal_dialog(dlg)
        if not delimiter:
            return

        def _on_done(new_snap: TableSnapshot) -> None:
            self._model.apply_snapshot(new_snap)
            self._update_ui_state()
            self.statusBar().showMessage(t("status.column_split_done"), 5000)

        self._run_background_task(
            title=t("tasks.text_to_cols_title"),
            initial_message=t("tasks.text_to_cols_init"),
            fn=lambda cancel, progress: self._engine.split_text_to_columns(
                col_id=col_id,
                delimiter=delimiter,
                max_splits=max_splits,
                cancel=cancel,
                progress=progress,
                trim_whitespace=trim_whitespace,
                quote_char=quote_char,
            ),
            on_finished=_on_done,
        )

    def open_mojibake_dialog(self, col_idx: int | None = None) -> None:
        """Open the character-error repair dialog immediately; sampling runs asynchronously."""
        snap = self._model.snapshot
        if snap is None or not snap.columns or self.is_read_only:
            return
        explicit_col = col_idx is not None
        if col_idx is None:
            cur = self._table_view.currentIndex()
            col_idx = cur.column() if cur.isValid() else 0
        if not (0 <= col_idx < len(snap.columns)):
            col_idx = 0

        dlg = MojibakeRepairDialog(
            engine=self._engine,
            columns=snap.columns,
            initial_col_idx=col_idx,
            initial_samples=None,
            parent=self,
            preselect_only_initial=explicit_col,
        )
        try:
            if dlg.exec() != MojibakeRepairDialog.DialogCode.Accepted:
                return
            cfg = dlg.get_config()
        finally:
            dlg.deleteLater()
        if not cfg.col_ids:
            return

        base_snap = self._model.snapshot

        def _on_repaired(new_snap: TableSnapshot) -> None:
            if new_snap is base_snap:
                self.statusBar().showMessage(t("status.mojibake_noop"), 5000)
                return
            self._model.apply_snapshot(new_snap)
            self._update_ui_state()
            self.statusBar().showMessage(new_snap.description, 5000)

        self._run_background_task(
            title=t("tasks.mojibake_title"),
            initial_message=t("tasks.mojibake_init", count=len(cfg.col_ids)),
            fn=lambda cancel, progress: self._engine.apply_mojibake_repair(
                cfg,
                progress_cb=progress,
                cancel_token=cancel,
            ),
            on_finished=_on_repaired,
        )

    # ------------------------------------------------------------------
    # Phase 17: Column Data Type Conversion Dialog (Text <-> Number)
    # ------------------------------------------------------------------

    def open_column_type_dialog(self, col_idx: int | None = None) -> None:
        """Open the post-import column type conversion dialog (`Text` <-> `Number`)."""
        snap = self._model.snapshot
        if snap is None or not snap.columns or self.is_read_only:
            return

        initial_col_ids: list[str] = []
        if col_idx is not None and 0 <= col_idx < len(snap.columns):
            initial_col_ids = [snap.columns[col_idx].col_id]
        else:
            sel_model = self._table_view.selectionModel()
            if sel_model is not None:
                seen: set[int] = set()
                for sel_range in sel_model.selection():
                    for c_i in range(sel_range.left(), sel_range.right() + 1):
                        if 0 <= c_i < len(snap.columns) and c_i not in seen:
                            seen.add(c_i)
                            initial_col_ids.append(snap.columns[c_i].col_id)
            if not initial_col_ids:
                cur_idx = self._table_view.currentIndex()
                if cur_idx.isValid() and 0 <= cur_idx.column() < len(snap.columns):
                    initial_col_ids = [snap.columns[cur_idx.column()].col_id]

        dlg = ColumnTypeDialog(
            engine=self._engine,
            columns=snap.columns,
            initial_col_ids=initial_col_ids,
            parent=self,
        )
        try:
            if dlg.exec() != ColumnTypeDialog.DialogCode.Accepted:
                return
            cfg = dlg.get_config()
        finally:
            _dispose_modal_dialog(dlg)
        if not cfg.col_ids:
            return

        def _on_converted(new_snap: TableSnapshot) -> None:
            self._model.apply_snapshot(new_snap)
            self._update_ui_state()
            self.statusBar().showMessage(new_snap.description, 5000)

        self._run_background_task(
            title=t("tasks.column_type_title"),
            initial_message=t("tasks.column_type_init", count=len(cfg.col_ids)),
            fn=lambda cancel, progress: self._engine.convert_column_type(
                cfg,
                progress_cb=progress,
                cancel_token=cancel,
            ),
            on_finished=_on_converted,
        )

    # ------------------------------------------------------------------
    # Phase 15: Date Format Conversion Dialog (Ctrl+1)
    # ------------------------------------------------------------------

    def open_date_format_dialog(self, col_idx: int | None = None) -> None:
        """Open the LibreOffice Calc-style date format conversion dialog."""
        snap = self._model.snapshot
        if snap is None or not snap.columns or self.is_read_only:
            return

        initial_col_ids: list[str] = []
        if col_idx is not None and 0 <= col_idx < len(snap.columns):
            initial_col_ids = [snap.columns[col_idx].col_id]
        else:
            sel_model = self._table_view.selectionModel()
            if sel_model is not None:
                seen: set[int] = set()
                for sel_range in sel_model.selection():
                    for c_i in range(sel_range.left(), sel_range.right() + 1):
                        if 0 <= c_i < len(snap.columns) and c_i not in seen:
                            seen.add(c_i)
                            initial_col_ids.append(snap.columns[c_i].col_id)
            if not initial_col_ids:
                cur_idx = self._table_view.currentIndex()
                if cur_idx.isValid() and 0 <= cur_idx.column() < len(snap.columns):
                    initial_col_ids = [snap.columns[cur_idx.column()].col_id]

        dlg = DateFormatDialog(
            engine=self._engine,
            columns=snap.columns,
            initial_col_ids=initial_col_ids,
            parent=self,
            user_config=self._user_config,
            config_path=self._config_path,
        )
        try:
            if dlg.exec() != DateFormatDialog.DialogCode.Accepted:
                return
            cfg = dlg.get_config()
        finally:
            _dispose_modal_dialog(dlg)
        if not cfg.col_ids:
            return

        def _on_converted(new_snap: TableSnapshot) -> None:
            self._model.apply_snapshot(new_snap)
            self._update_ui_state()
            self.statusBar().showMessage(new_snap.description, 5000)

        self._run_background_task(
            title=t("tasks.date_format_title"),
            initial_message=t("tasks.date_format_init", count=len(cfg.col_ids)),
            fn=lambda cancel, progress: self._engine.convert_date_format(
                cfg,
                progress_cb=progress,
                cancel_token=cancel,
            ),
            on_finished=_on_converted,
        )

    # ------------------------------------------------------------------
    # Phase 6: Formula Bar & Python/Polars Calculated Column Dialog
    # ------------------------------------------------------------------

    def _on_model_data_changed(
        self,
        top_left: Any,
        bottom_right: Any,
        roles: Sequence[int] = (),
    ) -> None:
        if not top_left.isValid():
            return
        # When a background page arrives covering the active cell, refresh the formula bar
        # unless the user is actively typing inside it.
        if (
            (not roles or int(Qt.ItemDataRole.EditRole) in roles)
            and not self._formula_bar.input_edit.hasFocus()
        ):
            cur = self._table_view.currentIndex()
            if (
                cur.isValid()
                and top_left.row() <= cur.row() <= bottom_right.row()
                and top_left.column() <= cur.column() <= bottom_right.column()
            ):
                self._on_current_cell_changed(cur.row(), cur.column())

    def _sync_formula_bar_from_current_cell(self) -> None:
        if self._table_view.is_header_focused():
            self._on_header_cell_changed(self._table_view.header_focus_col)
            return
        cur = self._table_view.currentIndex()
        if cur.isValid():
            self._on_current_cell_changed(cur.row(), cur.column())
        else:
            self._cancel_formula_bar_fetch()
            self._formula_bar.set_cell_context(-1, -1, "")

    def _on_header_cell_changed(self, col_idx: int) -> None:
        self._cancel_formula_bar_fetch()
        snap = self._model.snapshot
        if snap is None or col_idx < 0 or col_idx >= len(snap.columns):
            if col_idx < 0:
                cur = self._table_view.currentIndex()
                if cur.isValid():
                    self._on_current_cell_changed(cur.row(), cur.column())
                else:
                    self._formula_bar.set_cell_context(-1, -1, "")
            return
        col_letter = excel_col_name(col_idx)
        self._formula_bar.set_error_hint(None)
        self._formula_bar.set_cell_context(
            0,
            col_idx,
            self._model.column_name(col_idx),
            address_text=t("formula_bar.header_address", col=col_letter),
            address_tooltip=t("formula_bar.header_address_tooltip", col=col_letter),
        )

    def _cancel_formula_bar_fetch(self) -> None:
        if self._formula_bar_fetch_cancel is not None:
            self._formula_bar_fetch_cancel.cancel()
            self._formula_bar_fetch_cancel = None
        self._formula_bar_fetch_target = None

    def _on_formula_bar_full_value_failed(
        self, seq: int, row: int, col_id: str, error: str
    ) -> None:
        if seq != self._formula_bar_fetch_seq or self._formula_bar_fetch_target is None:
            return
        t_row, _t_col, t_cid, *_rest = self._formula_bar_fetch_target
        if t_row != row or t_cid != col_id:
            return
        self._formula_bar_fetch_target = None
        _logger.warning(
            "FormulaBar async cell fetch failed at row=%d col_id=%s: %s",
            row,
            col_id,
            error,
        )
        self.statusBar().showMessage(t("status.operation_failed", error=error), 6000)

    def _on_formula_bar_full_value_loaded(
        self, seq: int, row: int, col_id: str, value: object
    ) -> None:
        if seq != self._formula_bar_fetch_seq or self._formula_bar_fetch_target is None:
            return
        (
            t_row,
            t_col,
            t_cid,
            disp_row,
            addr_text,
            addr_tip,
            t_snap,
            t_ver,
            t_doc_gen,
        ) = self._formula_bar_fetch_target
        if t_row != row or t_cid != col_id:
            return
        self._formula_bar_fetch_target = None
        if self._ui_doc_generation != t_doc_gen:
            return
        snap = self._model.snapshot
        if snap is None or snap is not t_snap or snap.overlay_version != t_ver:
            return
        if self._table_view.is_header_focused():
            return
        cur = self._table_view.currentIndex()
        if not cur.isValid() or cur.row() != t_row or cur.column() != t_col:
            return
        self._formula_bar.set_cell_context(
            t_row,
            t_col,
            "" if value is None else str(value),
            display_row_1based=disp_row,
            address_text=addr_text,
            address_tooltip=addr_tip,
        )

    def _on_current_cell_changed(self, row: int, col: int) -> None:
        self._cancel_formula_bar_fetch()
        snap = self._model.snapshot
        if (
            snap is None
            or not (0 <= col < self._model.columnCount())
            or not (0 <= row < self._model.rowCount())
        ):
            self._formula_bar.set_error_hint(None)
            self._formula_bar.set_cell_context(-1, -1, "")
            return
        disp_row = self._model.display_row_number(row)
        addr_text: str | None = None
        addr_tip: str = ""
        if self._model.is_filtered_unsorted:
            if disp_row is None:
                addr_text = f"{excel_col_name(col)}…"
            elif not self._model.is_phantom_row(row):
                addr_tip = t(
                    "formula_bar.filtered_address_tooltip",
                    original_row=disp_row,
                    visible_row=row + 1,
                )
        if self._model.is_phantom_cell(row, col):
            self._formula_bar.set_error_hint(None)
            self._formula_bar.set_cell_context(
                row,
                col,
                "",
                display_row_1based=disp_row,
                address_text=addr_text,
                address_tooltip=addr_tip,
            )
            return
        idx = self._model.index(row, col)
        val = self._model.data(idx, Qt.ItemDataRole.EditRole)
        val_str = "" if val is None else str(val)
        if 0 <= col < len(snap.columns) and self._model.is_cell_truncated(row, col):
            col_id = snap.columns[col].col_id
            self._formula_bar.set_cell_context(
                row,
                col,
                val_str,
                display_row_1based=disp_row,
                address_text=addr_text,
                address_tooltip=addr_tip,
                force_readonly=True,
            )
            self._formula_bar_fetch_seq += 1
            tok = CancelToken()
            self._formula_bar_fetch_cancel = tok
            self._formula_bar_fetch_target = (
                row,
                col,
                col_id,
                disp_row,
                addr_text,
                addr_tip,
                snap,
                snap.overlay_version,
                self._ui_doc_generation,
            )
            QThreadPool.globalInstance().start(
                CellValueFetchRunnable(
                    engine=self._engine,
                    request_seq=self._formula_bar_fetch_seq,
                    visual_row=row,
                    col_id=col_id,
                    cancel_token=tok,
                    signals=self._formula_bar_fetch_signals,
                )
            )
        else:
            self._formula_bar.set_cell_context(
                row,
                col,
                val_str,
                display_row_1based=disp_row,
                address_text=addr_text,
                address_tooltip=addr_tip,
            )
        self._formula_bar.set_error_hint(None)

    def _on_formula_bar_cancel(self) -> None:
        self._table_view.setFocus()
        if self._table_view.is_header_focused():
            self._on_header_cell_changed(self._table_view.header_focus_col)
            return
        self._formula_bar.set_error_hint(None)

    def _handle_manual_cell_equals_prompt(
        self, row: int, col: int, new_text: str, old_text: str
    ) -> bool:
        """Prompt user when manually typing `=...` into a grid cell; return True to save text."""
        if not self._user_config.prompt_formula_wizard_on_equals:
            return True
        if not is_probable_grid_formula(new_text, old_text):
            return True
        dlg = FormulaDetectedDialog(new_text, parent=self)
        try:
            dlg.exec()
            choice = dlg.choice
            dont_show = dlg.dont_show_again
        finally:
            _dispose_modal_dialog(dlg)
        if dont_show:
            self._user_config.prompt_formula_wizard_on_equals = False
            save_user_config(self._user_config, path=self._config_path)
        if choice == "open_wizard":
            norm_formula = normalize_grid_formula_to_row1(new_text, row)
            QTimer.singleShot(
                0,
                lambda f=norm_formula, c=col: self.open_formula_wizard(
                    initial_expr=f, selected_col_idx=c
                ),
            )
            return False
        return True

    def _on_formula_bar_commit(self, mode: str, text: str) -> None:
        snap = self._model.snapshot
        if snap is None or self.is_read_only:
            return
        if mode == "py":
            self.open_python_calc_dialog(initial_mode="python", initial_expr=text)
            return
        if self._table_view.is_header_focused():
            col_idx = self._table_view.header_focus_col
            self._table_view.commit_header_rename(col_idx, text)
            self._on_header_cell_changed(col_idx)
            self._table_view.setFocus()
            return
        cur = self._table_view.currentIndex()
        if not cur.isValid():
            return
        old_raw = self._model.data(cur, Qt.ItemDataRole.EditRole)
        old_text = "" if old_raw is None else str(old_raw)
        if not self._handle_manual_cell_equals_prompt(
            cur.row(), cur.column(), text, old_text
        ):
            self._on_current_cell_changed(cur.row(), cur.column())
            return
        self._model.setData(cur, text, Qt.ItemDataRole.EditRole)
        self._on_current_cell_changed(cur.row(), cur.column())

    def _on_formula_bar_commit_and_advance(
        self, mode: str, text: str, col_delta: int
    ) -> None:
        snap = self._model.snapshot
        if snap is None or self.is_read_only:
            return
        if mode == "py":
            self.open_python_calc_dialog(initial_mode="python", initial_expr=text)
            return
        if self._table_view.is_header_focused():
            col_idx = self._table_view.header_focus_col
            self._table_view.commit_header_rename(col_idx, text)
            step = 1 if col_delta >= 0 else -1
            next_col = max(0, min(len(snap.columns) - 1, col_idx + step))
            self._table_view.focus_header_cell(next_col)
            return
        cur = self._table_view.currentIndex()
        if not cur.isValid():
            return
        row, col = cur.row(), cur.column()
        old_raw = self._model.data(cur, Qt.ItemDataRole.EditRole)
        old_text = "" if old_raw is None else str(old_raw)
        if not self._handle_manual_cell_equals_prompt(row, col, text, old_text):
            self._on_current_cell_changed(row, col)
            return
        self._model.setData(cur, text, Qt.ItemDataRole.EditRole)
        new_col = max(0, min(self._model.columnCount() - 1, col + col_delta))
        target = self._model.index(row, new_col)
        if target.isValid():
            self._table_view.setCurrentIndex(target)
            self._table_view.scrollTo(target)
        self._table_view.setFocus()

    def _current_selected_col_idx(self, snap: TableSnapshot) -> int:
        cur = self._table_view.currentIndex()
        if cur.isValid() and 0 <= cur.column() < len(snap.columns):
            return cur.column()
        return 0

    def _execute_expression_column_async(
        self,
        *,
        target_name: str,
        overwrite_id: str | None,
        expr_text: str,
        mode: ExpressionMode,
        only_vis: bool,
        error_policy: ExpressionErrorPolicy,
    ) -> None:
        def _on_done(new_snap: TableSnapshot) -> None:
            self._model.apply_snapshot(new_snap)
            self._update_ui_state()
            stats = self._engine.last_expression_stats
            if stats.error_count > 0:
                first_row_1 = (
                    (stats.first_error_row + 1)
                    if stats.first_error_row is not None
                    else 1
                )
                detail = format_friendly_calc_error(
                    stats.first_error_code or "", stats.first_error_detail
                )
                err_str = f"{stats.error_count:,}".replace(",", ".")
                if error_policy == "null":
                    status_msg = t(
                        "status.column_calculated_with_null_errors",
                        name=target_name,
                        errors=err_str,
                        row=first_row_1,
                        detail=detail,
                    )
                else:
                    status_msg = t(
                        "status.column_calculated_with_code_errors",
                        name=target_name,
                        errors=err_str,
                        row=first_row_1,
                        detail=detail,
                    )
                self.statusBar().showMessage(status_msg, 10_000)
            else:
                self.statusBar().showMessage(
                    t("status.column_calculated", name=target_name), 5000
                )

        self._run_background_task(
            title=t("tasks.calc_col_title", name=target_name),
            initial_message=t("tasks.calc_col_init", name=target_name),
            fn=lambda cancel, progress: self._engine.apply_expression_column(
                target_col_name=target_name,
                overwrite_col_id=overwrite_id,
                expr_text=expr_text,
                mode=mode,
                only_visible=only_vis,
                cancel=cancel,
                progress=progress,
                error_policy=error_policy,
            ),
            on_finished=_on_done,
        )

    def open_formula_wizard(
        self,
        *,
        initial_expr: str = "",
        initial_preset: str | None = None,
        selected_col_idx: int | None = None,
    ) -> None:
        """Open the Formula Assistant for all users (independent of Python/Polars opt-in)."""
        snap = self._model.snapshot
        if snap is None or not snap.columns or self.is_read_only:
            return
        col_idx = (
            selected_col_idx
            if selected_col_idx is not None
            else self._current_selected_col_idx(snap)
        )
        allow_code = bool(self._user_config.enable_python_code_expressions)
        dlg = FormulaWizardDialog(
            engine=self._engine,
            columns=snap.columns,
            has_active_filters=bool(snap.active_filters),
            initial_mode="calc",
            initial_expr=initial_expr,
            parent=self,
            allow_code_modes=allow_code,
            selected_col_idx=col_idx,
            initial_preset=initial_preset,
        )
        try:
            if dlg.exec() != FormulaWizardDialog.DialogCode.Accepted:
                return
            target_name, overwrite_id, expr_text, mode, only_vis = dlg.get_params()
            error_policy = dlg.get_error_policy()
        finally:
            _dispose_modal_dialog(dlg)

        self._execute_expression_column_async(
            target_name=target_name,
            overwrite_id=overwrite_id,
            expr_text=expr_text,
            mode=mode,
            only_vis=only_vis,
            error_policy=error_policy,
        )

    def open_python_calc_dialog(
        self,
        _checked: bool = False,
        initial_mode: ExpressionMode = "polars",
        initial_expr: str = "",
    ) -> None:
        if not self._user_config.enable_python_code_expressions:
            return
        snap = self._model.snapshot
        if snap is None or not snap.columns or self.is_read_only:
            return
        dlg = PythonCalcDialog(
            engine=self._engine,
            columns=snap.columns,
            has_active_filters=bool(snap.active_filters),
            initial_mode=initial_mode,
            initial_expr=initial_expr,
            parent=self,
            allow_code_modes=True,
            selected_col_idx=self._current_selected_col_idx(snap),
        )
        try:
            if dlg.exec() != PythonCalcDialog.DialogCode.Accepted:
                return
            target_name, overwrite_id, expr_text, mode, only_vis = dlg.get_params()
            error_policy = dlg.get_error_policy()
        finally:
            _dispose_modal_dialog(dlg)

        self._execute_expression_column_async(
            target_name=target_name,
            overwrite_id=overwrite_id,
            expr_text=expr_text,
            mode=mode,
            only_vis=only_vis,
            error_policy=error_policy,
        )

    def open_recipe_panel(
        self,
        initial_recipe: Recipe | None = None,
        *,
        is_external: bool = False,
    ) -> None:
        """Open the Recipe & Automation dialog (1-click templates & Polars script export)."""
        recipe = initial_recipe if initial_recipe is not None else self._engine.get_active_recipe()
        dlg = RecipePanelDialog(recipe=recipe, parent=self, is_external=is_external)
        try:
            dlg.run_recipe_requested.connect(self.execute_recipe_async)
            dlg.exec()
        finally:
            _dispose_modal_dialog(dlg)

    def run_template_file_dialog(self) -> None:
        """Pick a `.csvrecipe.json` template, input CSV, and output CSV and execute async."""
        tpl_name, _ = QFileDialog.getOpenFileName(
            self,
            t("dialogs.run_template.pick_template"),
            str(Path.home()),
            t("common.file_filters.recipe_open"),
        )
        if not tpl_name:
            return
        try:
            recipe = Recipe.load(Path(tpl_name))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(
                self,
                t("dialogs.run_template.invalid_title"),
                safe_plain_dialog_text(t("dialogs.run_template.load_error", error=exc)),
            )
            return

        in_name, _ = QFileDialog.getOpenFileName(
            self,
            t("dialogs.run_template.pick_input", name=recipe.name),
            self._get_open_start_dir(),
            t("common.file_filters.csv_open_star"),
        )
        if not in_name:
            return
        in_path = Path(in_name)
        default_out = in_path.with_name(f"{in_path.stem}_processed.csv")
        out_name, _ = QFileDialog.getSaveFileName(
            self,
            t("dialogs.run_template.pick_output"),
            str(default_out),
            t("common.file_filters.csv_save_simple"),
        )
        if not out_name:
            return
        self.execute_recipe_async(recipe, in_path, Path(out_name))

    def _confirm_recipe_code_execution(self, recipe: Recipe) -> bool:
        """Ask the user for explicit approval before executing Python/Polars recipe code."""
        return confirm_recipe_code_execution(recipe, parent=self)

    def execute_recipe_async(
        self,
        recipe: Recipe,
        input_path: Path,
        output_path: Path,
    ) -> None:
        """Run a `Recipe` on `input_path` -> `output_path` in the background worker pool."""
        allow_code = False
        if recipe.contains_code_steps():
            if not self._confirm_recipe_code_execution(recipe):
                return
            allow_code = True

        def _on_done(out_p: Path) -> None:
            self.statusBar().showMessage(t("status.template_done", name=out_p.name), 6000)
            QMessageBox.information(
                self,
                t("dialogs.run_template.done_title"),
                safe_plain_dialog_text(
                    t("dialogs.run_template.done_msg", name=recipe.name, path=out_p)
                ),
            )

        self._run_background_task(
            title=t("tasks.run_template_title", name=recipe.name),
            initial_message=t("tasks.run_template_init", name=input_path.name),
            fn=lambda cancel, progress: RecipeRunner.run(
                recipe=recipe,
                input_path=input_path,
                output_path=output_path,
                progress_cb=progress,
                cancel_token=cancel,
                allow_code=allow_code,
            ),
            on_finished=_on_done,
        )

    def _apply_history_step(self, step_fn: Callable[[], TableSnapshot]) -> None:
        snap = step_fn()
        target_header_mode = self._snapshot_header_modes.get(id(snap))
        prev_header_mode = self._table_view.has_header_mode
        self._in_history_step = True
        try:
            if target_header_mode is not None and target_header_mode != prev_header_mode:
                self._table_view.set_has_header_mode(target_header_mode)
                if (
                    self._active_export_template is not None
                    and self._active_export_template.include_header != target_header_mode
                ):
                    self._active_export_template = replace(
                        self._active_export_template,
                        include_header=target_header_mode,
                    )
            self._model.apply_snapshot(snap)
        finally:
            self._in_history_step = False
        self._update_ui_state()

    def perform_undo(self) -> None:
        if self.is_read_only or not self._engine.can_undo():
            return
        self._apply_history_step(self._engine.undo)

    def perform_redo(self) -> None:
        if self.is_read_only or not self._engine.can_redo():
            return
        self._apply_history_step(self._engine.redo)

    def open_about_dialog(self) -> None:
        """Display localized application information (also wired to macOS `AboutRole`)."""
        from csv_editor import __version__

        QMessageBox.about(
            self,
            t("dialogs.about.title"),
            t("dialogs.about.msg", version=__version__),
        )

    def handle_external_file_open(self, path: Path) -> bool:
        """Open a file delivered via CLI, drag-and-drop, or macOS Finder/Dock `QFileOpenEvent`."""
        resolved = Path(path)
        if not resolved.is_file() or not is_supported_open_file(resolved):
            return False
        if self._active_tasks:
            if resolved not in self._pending_external_opens:
                self._pending_external_opens.append(resolved)
            return True
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()
        if _looks_like_recipe_file(resolved):
            self._load_and_open_recipe_file(resolved)
        else:
            self.open_csv_with_wizard(resolved)
        return True

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile() and is_supported_open_file(Path(url.toLocalFile())):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def _load_and_open_recipe_file(self, path: Path) -> None:
        try:
            recipe = Recipe.load(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(
                self,
                t("dialogs.run_template.invalid_recipe_title"),
                safe_plain_dialog_text(
                    t("dialogs.run_template.invalid_recipe_msg", name=path.name, error=exc)
                ),
            )
            return
        self.open_recipe_panel(recipe, is_external=True)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    path = Path(url.toLocalFile())
                    if path.is_file() and is_supported_open_file(path):
                        event.acceptProposedAction()
                        QTimer.singleShot(
                            0, lambda p=path: self.handle_external_file_open(p)
                        )
                        return
        event.ignore()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._force_closing:
            self._commit_active_editors()
            if self._pending_phantom_edits > 0:
                event.ignore()
                self._deferred_close_after_phantom = True
                return
        if self._confirm_unsaved_on_close and not self._force_closing and self.is_dirty:
            box = QMessageBox(self)
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle(t("dialogs.unsaved.title"))
            box.setText(t("dialogs.unsaved.before_close"))
            btn_save = box.addButton(t("common.save"), QMessageBox.ButtonRole.AcceptRole)
            btn_discard = box.addButton(
                t("common.discard"), QMessageBox.ButtonRole.DestructiveRole
            )
            btn_cancel = box.addButton(t("common.cancel"), QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(btn_save)
            box.exec()
            clicked = box.clickedButton()
            if clicked is btn_cancel or clicked not in (btn_save, btn_discard):
                event.ignore()
                return
            if clicked is btn_save:
                event.ignore()
                self.save_current_file(close_after_save=True)
                return

        self._shutdown_background_work()
        super().closeEvent(event)


def install_exception_hook() -> None:
    """Install a global `sys.excepthook` + `faulthandler` writing to the persistent crash log."""
    install_crash_hook(on_exception=show_crash_dialog)


_QT_TRANSLATOR: QTranslator | None = None


def install_qt_translator(app: QApplication, lang_code: str) -> QTranslator | None:
    """Load Qt's `qtbase_<lang>` translator so native dialog buttons match `lang_code`."""
    global _QT_TRANSLATOR
    if _QT_TRANSLATOR is not None:
        app.removeTranslator(_QT_TRANSLATOR)
        _QT_TRANSLATOR = None

    translator = QTranslator(app)
    translations_path = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    loaded = translator.load(f"qtbase_{lang_code}", translations_path)
    if not loaded:
        loaded = translator.load(QLocale(lang_code), "qtbase", "_", translations_path)
    if loaded:
        app.installTranslator(translator)
        _QT_TRANSLATOR = translator
        return translator
    return None


def run_app(
    initial_file: Path | None = None,
    *,
    splash: StartupSplash | None = None,
    manage_event_loop: bool | None = None,
) -> int:
    """Create the QApplication, load saved language & Qt translator, and launch `MainWindow`."""
    settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
    saved_lang = str(settings.value(SETTINGS_LANGUAGE_KEY, DEFAULT_LANGUAGE) or DEFAULT_LANGUAGE)
    set_language(saved_lang)

    app, created_app = create_gui_application(sys.argv)
    should_exec = created_app if manage_event_loop is None else manage_event_loop

    install_qt_translator(app, get_language())
    install_exception_hook()

    try:
        if splash is not None:
            splash.set_status(t("startup.initializing_window"), progress=0.75)

        window = MainWindow()
        if isinstance(app, ArpoGridApplication):
            app.attach_main_window(window)

        if initial_file is not None and initial_file.exists():
            if splash is not None:
                splash.set_status(
                    t("startup.opening_file", name=initial_file.name),
                    progress=0.92,
                )
            QTimer.singleShot(0, lambda: window.handle_external_file_open(initial_file))

        window.show()
        if splash is not None:
            splash.finish(window)
    except Exception:
        if splash is not None:
            splash.safe_close()
        raise

    if should_exec:
        return int(app.exec())
    return 0
