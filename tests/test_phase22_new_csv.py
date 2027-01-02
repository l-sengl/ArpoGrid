"""Tests for Phase 22: File -> Neue CSV (Ctrl+N) empty worksheets from scratch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl
import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.file_lock import lock_path_for
from csv_editor.engine.types import (
    CsvExportConfig,
    CsvImportConfig,
    FilterCondition,
    SortSpec,
)
from csv_editor.ui.dialogs.export_dialog import ExportDialog
from csv_editor.ui.main_window import MainWindow
from csv_editor.ui.table_model import PHANTOM_EXTRA_COLS, PHANTOM_EXTRA_ROWS


def _write_sample_csv(path: Path) -> Path:
    path.write_text("id;name;val\n1;Alpha;10\n2;Beta;20\n", encoding="utf-8")
    return path


def _load_into_window(
    qtbot: Any,
    win: MainWindow,
    csv_path: Path,
    open_mode: str | None = None,
) -> None:
    cfg = CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)
    win.load_csv_config(cfg, open_mode=open_mode)  # type: ignore[arg-type]
    qtbot.waitUntil(
        lambda: win.table_model.snapshot is not None and not win._active_tasks,
        timeout=5000,
    )


def _auto_click_message_box(button_text: str) -> None:
    """Click a button with matching text on the next active QMessageBox."""

    def _click() -> None:
        w = QApplication.activeModalWidget()
        if isinstance(w, QMessageBox):
            for btn in w.buttons():
                if button_text in btn.text():
                    btn.click()
                    return
        QTimer.singleShot(15, _click)

    QTimer.singleShot(15, _click)


# ---------------------------------------------------------------------------
# 1. Headless Engine Tests (`CsvEngine.new_document`)
# ---------------------------------------------------------------------------


def test_engine_new_document_resets_state_and_releases_temp_store(tmp_path: Path) -> None:
    """new_document() resets undo/redo, overlay, formulas, filters, recipes, and TempStore."""
    csv_path = _write_sample_csv(tmp_path / "prev.csv")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        c0 = snap0.columns[0].col_id
        c2 = snap0.columns[2].col_id
        engine.set_cells([(0, c2, "=10+5")])
        engine.apply_filters_and_sort(
            [FilterCondition(col_id=c0, op="equals", value="1")],
            [SortSpec(col_id=c0, descending=True)],
        )
        assert engine.can_undo()
        assert len(engine.get_active_recipe().steps) > 0
        # Undo once so redo_stack is also non-empty
        engine.undo()
        assert engine.can_redo()
        st_before = engine.get_memory_status()
        assert (st_before.in_memory_files + st_before.spilled_files) > 0

        # Create completely empty 0x0 document
        new_snap = engine.new_document()
        assert new_snap.columns == ()
        assert new_snap.total_rows == 0
        assert new_snap.visible_rows == 0
        assert new_snap.physical_row_count == 0
        assert new_snap.base_row_ids_path is None
        assert new_snap.view_row_ids_path is None
        assert new_snap.active_filters == ()
        assert new_snap.active_sorts == ()
        assert not engine.can_undo()
        assert not engine.can_redo()
        assert engine.get_active_recipe().steps == ()
        assert engine.get_active_recipe().import_config == {}
        assert engine.get_active_recipe().export_config == {}
        st_after = engine.get_memory_status()
        assert (st_after.in_memory_files + st_after.spilled_files) == 0
        assert list(engine._temp_store.session_dir.glob("*.arrow")) == []  # noqa: SLF001

        # Materialize cells starting from 0x0 and verify single-step Undo back to 0x0
        s1 = engine.materialize_and_set_cells([(0, 0, "Hallo"), (0, 1, "10")])
        assert len(s1.columns) == 2
        assert [c.name for c in s1.columns] == ["Spalte_1", "Spalte_2"]
        assert s1.total_rows == 1
        assert s1.visible_rows == 1

        # Single Undo reverts cleanly back to 0x0
        s_undo = engine.undo()
        assert s_undo.columns == ()
        assert s_undo.total_rows == 0

        # Redo, materialize a value in phantom col C, and export cleanly
        engine.redo()
        s2 = engine.materialize_and_set_cells([(0, 2, "30")])
        assert len(s2.columns) == 3
        assert [c.name for c in s2.columns] == ["Spalte_1", "Spalte_2", "Spalte_3"]
        page = engine.fetch_page(0, 1)
        assert [page[c.col_id][0] for c in s2.columns] == ["Hallo", "10", "30"]

        out_csv = tmp_path / "from_scratch.csv"
        engine.export_csv(CsvExportConfig(path=out_csv, delimiter=";", line_terminator="\n"))
        assert out_csv.read_text(encoding="utf-8").splitlines() == [
            "Spalte_1;Spalte_2;Spalte_3",
            "Hallo;10;30",
        ]


def test_engine_new_document_with_preset_columns_and_initial_rows(tmp_path: Path) -> None:
    """new_document(columns=..., initial_rows=...) creates O(1) String columns & rows."""
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.new_document(columns=["Artikel", "Menge", "Preis"], initial_rows=3)
        assert [c.name for c in snap.columns] == ["Artikel", "Menge", "Preis"]
        assert all(c.ipc_path is None and c.dtype == pl.String() for c in snap.columns)
        assert snap.total_rows == 3
        assert snap.visible_rows == 3
        assert snap.base_row_ids_path is None
        st = engine.get_memory_status()
        assert (st.in_memory_files + st.spilled_files) == 0

        c_art, c_qty, c_price = (c.col_id for c in snap.columns)
        engine.set_cells([(0, c_art, "Apfel"), (0, c_qty, "4"), (0, c_price, "1.50")])
        page = engine.fetch_page(0, 3)
        assert page[c_art] == ["Apfel", None, None]
        assert page[c_qty] == ["4", None, None]
        assert page[c_price] == ["1.50", None, None]

        out_csv = tmp_path / "preset.csv"
        engine.export_csv(CsvExportConfig(path=out_csv, delimiter=";", line_terminator="\n"))
        assert out_csv.read_text(encoding="utf-8").splitlines() == [
            "Artikel;Menge;Preis",
            "Apfel;4;1.50",
            ";;",
            ";;",
        ]

        with pytest.raises(ValueError, match="initial_rows"):
            engine.new_document(initial_rows=-1)


def test_engine_new_document_paste_tsv_from_zero(tmp_path: Path) -> None:
    """Pasting RFC-4180 TSV into a 0x0 new document materializes exact rows & cols in 1 Undo."""
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        engine.new_document()
        snap = engine.paste_tsv_block(0, 0, 'A\t"B\nLine2"\n10\t20\n')
        assert len(snap.columns) == 2
        assert snap.total_rows == 2
        assert snap.visible_rows == 2
        c0, c1 = snap.columns[0].col_id, snap.columns[1].col_id
        page = engine.fetch_page(0, 2)
        assert page[c0] == ["A", "10"]
        assert page[c1] == ["B\nLine2", "20"]

        # Single Undo reverts back to 0x0
        back = engine.undo()
        assert back.columns == ()
        assert back.total_rows == 0


# ---------------------------------------------------------------------------
# 2. UI & Lifecycle Tests (`MainWindow`, Menu, Dirty Prompt, Lockfile, Ctrl+S)
# ---------------------------------------------------------------------------


def test_ui_file_menu_new_csv_action_and_phantom_grid_lifecycle(
    qtbot: Any, tmp_path: Path
) -> None:
    """File -> Neue CSV (Ctrl+N) is first in File menu and exposes 10x10 phantom grid."""
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.show()

        # Verify File menu placement & shortcut
        file_menus = [
            act.menu()
            for act in win.menuBar().actions()
            if isinstance(act.menu(), QMenu) and "Datei" in act.text()
        ]
        assert len(file_menus) == 1
        file_actions = file_menus[0].actions()
        assert file_actions[0] is win.action_new
        assert file_actions[1] is win.action_open
        assert win.action_new.text() == "Neue CSV"
        assert win.action_new.shortcut() == QKeySequence(QKeySequence.StandardKey.New)

        # Before any document: 0x0 (no phantom cells)
        assert win.table_model.snapshot is None
        assert win.table_model.rowCount() == 0
        assert win.table_model.columnCount() == 0

        # Trigger File -> Neue CSV
        win.action_new.trigger()
        QApplication.processEvents()

        assert win.table_model.snapshot is not None
        assert win.table_model.data_row_count == 0
        assert win.table_model.data_col_count == 0
        assert win.table_model.rowCount() == PHANTOM_EXTRA_ROWS
        assert win.table_model.columnCount() == PHANTOM_EXTRA_COLS
        assert win.doc_open_mode == "normal"
        assert not win.is_dirty
        assert win._current_file is None  # noqa: SLF001
        assert win._active_export_template is None  # noqa: SLF001
        assert win.windowTitle().startswith("Unbenannt.csv —")
        assert win.table_view.currentIndex().row() == 0
        assert win.table_view.currentIndex().column() == 0

        # Type directly into A1 and B1 (including a Calc formula)
        assert win.table_model.setData(win.table_model.index(0, 0), "42", Qt.ItemDataRole.EditRole)
        assert win.table_model.data(win.table_model.index(0, 0)) == "42"
        assert win.table_model.data_row_count == 1
        assert win.table_model.data_col_count == 1
        assert win.table_model.rowCount() == 1 + PHANTOM_EXTRA_ROWS
        assert win.table_model.columnCount() == 1 + PHANTOM_EXTRA_COLS
        assert win.is_dirty
        assert win.windowTitle().startswith("*Unbenannt.csv —")

        assert win.table_model.setData(
            win.table_model.index(0, 1), "=A1*2", Qt.ItemDataRole.EditRole
        )
        assert win.table_model.data(win.table_model.index(0, 1)) == "=A1*2"
        assert (
            win.table_model.data(win.table_model.index(0, 1), Qt.ItemDataRole.EditRole)
            == "=A1*2"
        )

        # Paste TSV into a fresh new document via SpreadsheetTableView
        win.new_document()
        QApplication.processEvents()
        assert win.table_model.data_row_count == 0
        assert win.table_model.data_col_count == 0
        assert win.table_view.paste_tsv("Stadt\tEinwohner\nBerlin\t3700000\n")
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)
        assert win.table_model.data_row_count == 2
        assert win.table_model.data_col_count == 2
        assert win.table_model.data(win.table_model.index(0, 0)) == "Stadt"
        assert win.table_model.data(win.table_model.index(1, 1)) == "3700000"


def test_ui_new_csv_dirty_prompt_cancel_discard_save_and_lockfile_release(
    qtbot: Any, tmp_path: Path
) -> None:
    """Dirty prompt protects unsaved edits (Cancel keeps file+lock; Discard/Save release lock)."""
    csv_path = _write_sample_csv(tmp_path / "locked.csv")
    lock_file = lock_path_for(csv_path)

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        win = MainWindow(engine=engine, confirm_unsaved_on_close=True)
        qtbot.addWidget(win)
        win.show()

        # Load CSV in normal mode -> acquires lockfile
        _load_into_window(qtbot, win, csv_path)
        assert win.lock_manager.is_holding_lock
        assert lock_file.exists()

        # Make document dirty
        snap = win.table_model.snapshot
        assert snap is not None
        assert win.table_model.setData(
            win.table_model.index(0, 1), "Modified", Qt.ItemDataRole.EditRole
        )
        assert win.is_dirty

        # 1) Click "Abbrechen" -> document, edits, and lockfile stay untouched
        _auto_click_message_box("Abbrechen")
        result = win.new_document()
        assert result is False
        assert win._current_file == csv_path  # noqa: SLF001
        assert win.is_dirty
        assert win.lock_manager.is_holding_lock
        assert lock_file.exists()
        assert win.table_model.data_row_count == 2

        # 2) Click "Verwerfen" -> lockfile released, fresh 0x0 Unbenannt.csv opened
        _auto_click_message_box("Verwerfen")
        result = win.new_document()
        assert result is True
        assert not win.lock_manager.is_holding_lock
        assert not lock_file.exists()
        assert win._current_file is None  # noqa: SLF001
        assert not win.is_dirty
        assert win.table_model.data_row_count == 0
        assert win.table_model.data_col_count == 0
        assert win.windowTitle().startswith("Unbenannt.csv —")

        # 3) Reload, edit, click "Speichern" -> saves old CSV first, then opens fresh Unbenannt.csv
        _load_into_window(qtbot, win, csv_path)
        assert lock_file.exists()
        assert win.table_model.setData(
            win.table_model.index(0, 1), "SavedBeforeNew", Qt.ItemDataRole.EditRole
        )
        assert win.is_dirty

        _auto_click_message_box("Speichern")
        win.new_document()
        qtbot.waitUntil(
            lambda: win._current_file is None  # noqa: SLF001
            and win.table_model.data_row_count == 0
            and not win._active_tasks,  # noqa: SLF001
            timeout=5000,
        )
        assert "SavedBeforeNew" in csv_path.read_text(encoding="utf-8")
        assert not win.lock_manager.is_holding_lock
        assert not lock_file.exists()
        assert not win.is_dirty
        assert win.windowTitle().startswith("Unbenannt.csv —")


def test_ui_new_csv_resets_read_only_and_ctrl_s_triggers_save_as_then_direct_save(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New CSV exits read-only mode; Ctrl+S opens Save As first, then saves directly."""
    src_csv = _write_sample_csv(tmp_path / "readonly_src.csv")
    saved_target = tmp_path / "my_new_sheet.csv"

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.show()

        # Open a file in read-only mode (phantom grid disabled)
        _load_into_window(qtbot, win, src_csv, open_mode="read_only")
        assert win.is_read_only
        assert not win.table_model.phantom_enabled

        # File -> Neue CSV resets mode to normal and re-enables 10x10 phantom grid
        win.action_new.trigger()
        QApplication.processEvents()
        assert not win.is_read_only
        assert win.doc_open_mode == "normal"
        assert win.table_model.phantom_enabled
        assert win.table_model.rowCount() == PHANTOM_EXTRA_ROWS
        assert win.table_model.columnCount() == PHANTOM_EXTRA_COLS

        # Type values into A1 and B1
        assert win.table_model.setData(
            win.table_model.index(0, 0), "Kunde", Qt.ItemDataRole.EditRole
        )
        assert win.table_model.setData(
            win.table_model.index(0, 1), "123", Qt.ItemDataRole.EditRole
        )
        assert win.is_dirty

        # Intercept ExportDialog so Ctrl+S runs non-interactively
        export_dialog_calls = 0
        captured_default_paths: list[str] = []

        def _fake_exec(self: ExportDialog) -> int:
            nonlocal export_dialog_calls
            export_dialog_calls += 1
            captured_default_paths.append(self.path_edit.text())
            self.path_edit.setText(str(saved_target))
            return int(ExportDialog.DialogCode.Accepted)

        monkeypatch.setattr(ExportDialog, "exec", _fake_exec)

        # First Ctrl+S on unnamed doc -> automatically opens ExportDialog (Save As)
        assert win.save_current_file() is True
        qtbot.waitUntil(
            lambda: win._current_file == saved_target and not win._active_tasks,  # noqa: SLF001
            timeout=5000,
        )
        assert export_dialog_calls == 1
        assert captured_default_paths[0].endswith("Unbenannt.csv")
        assert not win.is_dirty
        assert win.doc_open_mode == "normal"
        assert win.lock_manager.is_holding_lock
        assert lock_path_for(saved_target).exists()
        assert win.windowTitle() == f"{saved_target.name} — CSV Editor"
        assert saved_target.read_text(encoding="utf-8").splitlines() == [
            "Spalte_1;Spalte_2",
            "Kunde;123",
        ]

        # Edit a second row and press Ctrl+S again -> saves DIRECTLY without ExportDialog!
        assert win.table_model.setData(win.table_model.index(1, 0), "Neu", Qt.ItemDataRole.EditRole)
        assert win.is_dirty
        assert win.save_current_file() is True
        qtbot.waitUntil(
            lambda: not win.is_dirty and not win._active_tasks,  # noqa: SLF001
            timeout=5000,
        )
        assert export_dialog_calls == 1  # ExportDialog was NOT opened a second time!
        assert saved_target.read_text(encoding="utf-8").splitlines() == [
            "Spalte_1;Spalte_2",
            "Kunde;123",
            "Neu;",
        ]
