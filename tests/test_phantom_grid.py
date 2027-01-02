"""Phase 19 tests: Calc-like phantom columns (10 right) & phantom rows (10 bottom).

Covers:
- Engine atomic lazy materialization (`materialize_and_set_cells`, `materialize_and_fill_selection`,
  `paste_tsv_block` across right/bottom edges, `auto_fill` into phantom rows) with single-step Undo.
- `VirtualCsvTableModel` phantom dimensions, `< 1 µs` zero-RAM fast path, muted headers,
  no-op on Esc / empty edits, Read-Only disabling, and incremental cursor-preserving growth.
- `SpreadsheetTableView` & `MainWindow` guards (`Ctrl+A`, `Ctrl+End`, `Ctrl+Arrow`, `Delete`,
  TSV paste, FormulaBar integration, phantom context menus, frozen/hidden columns, CSV export).
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import polars as pl
from PySide6.QtCore import QItemSelection, QItemSelectionModel, Qt, QThreadPool, QTimer
from PySide6.QtGui import QBrush
from PySide6.QtWidgets import QApplication, QLineEdit, QMessageBox

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import (
    INSERTED_ROW_BIT,
    CsvExportConfig,
    CsvImportConfig,
)
from csv_editor.ui.main_window import MainWindow
from csv_editor.ui.table_model import (
    PHANTOM_EXTRA_COLS,
    PHANTOM_EXTRA_ROWS,
    VirtualCsvTableModel,
)


def _write_sample_csv(path: Path, rows: int = 4) -> Path:
    lines = ["a;b;c"]
    for i in range(rows):
        lines.append(f"{(i + 1) * 10};{(i + 1) * 2};Tag_{i}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _wait_page0(qtbot, model: VirtualCsvTableModel) -> None:
    qtbot.waitUntil(lambda: 0 in model.cached_page_indices, timeout=3000)


# ---------------------------------------------------------------------------
# 1. Headless Engine Tests (Atomic Lazy Materialization & Single-Step Undo)
# ---------------------------------------------------------------------------


def test_engine_materialize_phantom_columns_with_gaps_and_formula_single_undo(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Typing in phantom col F (skipping D, E) creates D..F in O(1) + formula in 1 Undo."""
    csv_path = _write_sample_csv(tmp_csv_dir / "mat_cols.csv", rows=3)

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        assert len(snap0.columns) == 3
        assert snap0.visible_rows == 3

        # Write Calc formula '=A1+B1' into row 0, col 5 (column F -> skips D=3, E=4)
        snap1 = engine.materialize_and_set_cells([(0, 5, "=A1+B1")])
        assert len(snap1.columns) == 6
        assert [c.name for c in snap1.columns] == [
            "a",
            "b",
            "c",
            "Spalte_4",
            "Spalte_5",
            "Spalte_6",
        ]
        # O(1) logical columns: ipc_path is None, dtype is pl.String()
        for new_col in snap1.columns[3:]:
            assert new_col.ipc_path is None
            assert new_col.dtype == pl.String()

        col_f_id = snap1.columns[5].col_id
        page = engine.fetch_page(0, 3, [col_f_id])
        assert page[col_f_id] == ["=A1+B1", None, None]

        # Recipe recorded insert_column steps for Spalte_4..Spalte_6
        recipe = engine.get_active_recipe()
        inserted_names = [s.params["name"] for s in recipe.steps if s.kind == "insert_column"]
        assert inserted_names == ["Spalte_4", "Spalte_5", "Spalte_6"]

        # ONE single Undo reverts ALL 3 columns, value, and recipe steps
        snap_undo = engine.undo()
        assert len(snap_undo.columns) == 3
        assert not engine.can_undo()
        assert engine.get_active_recipe().steps == ()

        # ONE Redo restores everything
        snap_redo = engine.redo()
        assert len(snap_redo.columns) == 6
        assert engine.fetch_page(0, 1, [col_f_id])[col_f_id] == ["=A1+B1"]


def test_engine_materialize_bottom_right_corner_and_export_clean(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Materializing bottom-right corner (phantom row + phantom col) is atomic in 1 Undo step."""
    csv_path = _write_sample_csv(tmp_csv_dir / "mat_corner.csv", rows=2)

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        assert (snap0.visible_rows, len(snap0.columns)) == (2, 3)

        # Write in row 5, col 4 (skips rows 2,3,4 and col 3)
        snap1 = engine.materialize_and_set_cells([(5, 4, "CornerVal")])
        assert snap1.visible_rows == 6
        assert snap1.total_rows == 6
        assert len(snap1.columns) == 5

        col4_id = snap1.columns[4].col_id
        assert engine.fetch_page(0, 6, [col4_id])[col4_id] == [
            None,
            None,
            None,
            None,
            None,
            "CornerVal",
        ]

        # Appended rows use synthetic INSERTED_ROW_BIT physical IDs
        assert snap1.base_row_ids_path is not None
        pids = engine._resolve_visual_rows(snap1, [0, 1, 2, 3, 4, 5])  # noqa: SLF001
        assert pids[:2] == [0, 1]
        assert all(pid >= INSERTED_ROW_BIT for pid in pids[2:])

        # Single Undo reverts back to 2x3
        snap_undo = engine.undo()
        assert (snap_undo.visible_rows, len(snap_undo.columns)) == (2, 3)

        # Export writes ONLY real 2x3 data (zero phantom columns or rows)
        out_csv = tmp_path / "clean_export.csv"
        engine.export_csv(
            CsvExportConfig(path=out_csv, delimiter=";", line_terminator="\n"),
            only_visible=False,
        )
        lines = out_csv.read_text(encoding="utf-8").splitlines()
        assert lines == ["a;b;c", "10;2;Tag_0", "20;4;Tag_1"]


def test_engine_paste_tsv_block_into_phantom_cols_and_rows_single_undo(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Pasting TSV starting in or crossing into phantom cols & rows materializes in 1 Undo step."""
    csv_path = _write_sample_csv(tmp_csv_dir / "paste_phantom.csv", rows=2)

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))

        # Paste 2x2 block starting at row 2, col 4 (completely in phantom area)
        snap1 = engine.paste_tsv_block(start_row=2, start_col_idx=4, tsv_text="X1\tY1\nX2\tY2\n")
        assert snap1.visible_rows == 4
        assert len(snap1.columns) == 6
        c4, c5 = snap1.columns[4].col_id, snap1.columns[5].col_id
        page = engine.fetch_page(0, 4, [c4, c5])
        assert page[c4] == [None, None, "X1", "X2"]
        assert page[c5] == [None, None, "Y1", "Y2"]

        # Single Undo reverts both rows & columns
        snap_undo = engine.undo()
        assert (snap_undo.visible_rows, len(snap_undo.columns)) == (2, 3)


def test_engine_auto_fill_extends_into_phantom_rows_single_undo(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Dragging Auto-Fill past the bottom edge materializes new rows + fills in 1 Undo step."""
    csv_path = _write_sample_csv(tmp_csv_dir / "autofill_phantom.csv", rows=2)

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        c0 = snap0.columns[0].col_id  # values: "10", "20"

        # Auto-fill linear series 10, 20 down to row 4 (3 extra rows!)
        snap1 = engine.auto_fill(slice(0, 2), slice(0, 5), [c0])
        assert snap1.visible_rows == 5
        assert snap1.total_rows == 5
        assert engine.fetch_page(0, 5, [c0])[c0] == [10, 20, 30, 40, 50]

        snap_undo = engine.undo()
        assert snap_undo.visible_rows == 2
        assert engine.fetch_page(0, 2, [c0])[c0] == ["10", "20"]


def test_engine_materialize_and_fill_selection_clearing_never_materializes(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Clearing ('') with phantom coordinates must NOT materialize columns or rows."""
    csv_path = _write_sample_csv(tmp_csv_dir / "clear_phantom.csv", rows=2)

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        snap_noop = engine.materialize_and_fill_selection(slice(2, 5), [3, 4], "")
        assert snap_noop is snap0
        assert not engine.can_undo()

        # Non-empty fill extending into phantom col 3 & row 3 materializes atomically
        snap_filled = engine.materialize_and_fill_selection(slice(1, 4), [2, 3], "FILL")
        assert (snap_filled.visible_rows, len(snap_filled.columns)) == (4, 4)
        c3 = snap_filled.columns[3].col_id
        assert engine.fetch_page(0, 4, [c3])[c3] == [None, "FILL", "FILL", "FILL"]
        assert engine.undo().visible_rows == 2


# ---------------------------------------------------------------------------
# 2. VirtualCsvTableModel Tests (Dimensions, Fast-Path, Headers, Esc/Empty, Read-Only)
# ---------------------------------------------------------------------------


def test_model_phantom_dimensions_headers_fast_path_and_empty_noop(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = _write_sample_csv(tmp_csv_dir / "model_phantom.csv", rows=4)

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        model = VirtualCsvTableModel(engine, debounce_ms=0)
        # Without snapshot: 0 rows, 0 cols (no phantom area before a document is open)
        assert model.rowCount() == 0
        assert model.columnCount() == 0
        assert model.phantom_row_count == 0
        assert model.phantom_col_count == 0

        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        model.set_snapshot(snap)
        _wait_page0(qtbot, model)

        assert PHANTOM_EXTRA_COLS == 10
        assert PHANTOM_EXTRA_ROWS == 10
        assert model.data_row_count == 4
        assert model.data_col_count == 3
        assert model.rowCount() == 14
        assert model.columnCount() == 13
        assert model.is_phantom_col(2) is False
        assert model.is_phantom_col(3) is True
        assert model.is_phantom_col(12) is True
        assert model.is_phantom_row(3) is False
        assert model.is_phantom_row(4) is True
        assert model.is_phantom_cell(0, 3) is True
        assert model.is_phantom_cell(4, 0) is True
        assert model.is_phantom_cell(3, 2) is False

        # Headers: real cols show "A: a", phantom cols show letters "D".."M" + muted brush
        assert model.headerData(0, Qt.Orientation.Horizontal) == "A: a"
        assert model.headerData(3, Qt.Orientation.Horizontal) == "D"
        assert model.headerData(12, Qt.Orientation.Horizontal) == "M"
        assert isinstance(
            model.headerData(3, Qt.Orientation.Horizontal, Qt.ItemDataRole.ForegroundRole), QBrush
        )
        assert (
            model.headerData(0, Qt.Orientation.Horizontal, Qt.ItemDataRole.ForegroundRole) is None
        )
        assert model.headerData(4, Qt.Orientation.Vertical) == "5"
        assert isinstance(
            model.headerData(4, Qt.Orientation.Vertical, Qt.ItemDataRole.ForegroundRole), QBrush
        )

        # Fast path: data() on phantom cells returns "" with ZERO PageCache pollution
        model._page_cache.clear()  # noqa: SLF001
        p_idx = model.index(10, 10)
        assert model.data(p_idx, Qt.ItemDataRole.DisplayRole) == ""
        assert model.data(p_idx, Qt.ItemDataRole.EditRole) == ""
        assert model.cached_page_indices == []

        t0 = time.perf_counter()
        for _ in range(2_000):
            model.data(p_idx, Qt.ItemDataRole.DisplayRole)
        elapsed_us = ((time.perf_counter() - t0) * 1e6) / 2_000
        assert elapsed_us < 25.0  # Generous CI ceiling (typically < 1 µs)

        # Empty setData in phantom cell -> returns False, no materialization, no undo step
        assert model.setData(model.index(0, 4), "", Qt.ItemDataRole.EditRole) is False
        assert model.setData(model.index(6, 0), "", Qt.ItemDataRole.EditRole) is False
        assert model.data_row_count == 4
        assert model.data_col_count == 3
        assert not engine.can_undo()

        # Non-empty setData in phantom col 5 (skipping 3 & 4) -> materializes + 10 new phantom cols
        assert model.setData(model.index(0, 5), "=A1+B1", Qt.ItemDataRole.EditRole) is True
        assert model.data_col_count == 6
        assert model.columnCount() == 16
        assert model.headerData(5, Qt.Orientation.Horizontal) == "F: Spalte_6"
        assert model.headerData(6, Qt.Orientation.Horizontal) == "G"
        _ = model.data(model.index(0, 5), Qt.ItemDataRole.DisplayRole)
        _wait_page0(qtbot, model)
        assert model.data(model.index(0, 5), Qt.ItemDataRole.EditRole) == "=A1+B1"

        # Disabling phantom mode (Read-Only) removes all phantom rows & columns
        model.set_phantom_enabled(False)
        assert model.rowCount() == model.data_row_count
        assert model.columnCount() == model.data_col_count
        assert model.is_phantom_col(6) is False
        assert model.is_phantom_row(4) is False

        QThreadPool.globalInstance().waitForDone(2000)


# ---------------------------------------------------------------------------
# 3. SpreadsheetTableView & MainWindow UX Tests
# ---------------------------------------------------------------------------


def test_ui_phantom_typing_esc_undo_ctrl_a_ctrl_end_and_menus(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Verify full UX: typing, Esc no-op, Undo, Ctrl+A, Ctrl+End, Delete, Paste, menus."""
    csv_path = _write_sample_csv(tmp_csv_dir / "ui_phantom.csv", rows=4)

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.show()
        _wait_page0(qtbot, win.table_model)

        model = win.table_model
        view = win.table_view
        ctrl = Qt.KeyboardModifier.ControlModifier

        # 1. Status bar reports real data counts (4 rows, 3 cols), NOT phantom counts
        assert "4" in win.row_count_label.text()
        assert "Spalten: 3" in win.row_count_label.text()

        # 2. Navigating into phantom cell updates FormulaBar ('E1') without materializing
        view.setCurrentIndex(model.index(0, 4))
        assert win.formula_bar.address_label.text() == "E1"
        assert win.formula_bar.input_edit.text() == ""
        assert model.data_col_count == 3

        # 3. Pressing F2 then Esc in phantom cell -> no materialization
        qtbot.keyClick(view, Qt.Key.Key_F2)
        QApplication.processEvents()
        editors = [w for w in view.viewport().findChildren(QLineEdit) if w.isVisible()]
        assert len(editors) == 1
        editors[0].setText("WILL_CANCEL")
        qtbot.keyClick(editors[0], Qt.Key.Key_Escape)
        QApplication.processEvents()
        assert model.data_col_count == 3
        assert not engine.can_undo()

        # 4. Pressing Delete on phantom cells -> no-op, no undo step
        qtbot.keyClick(view, Qt.Key.Key_Delete)
        assert model.data_col_count == 3
        assert not engine.can_undo()

        # 5. Typing in phantom col E + Enter -> materializes D & E, preserves col E -> (1, 4)
        view.setCurrentIndex(model.index(0, 4))
        qtbot.keyClick(view, Qt.Key.Key_F2)
        QApplication.processEvents()
        ed = [w for w in view.viewport().findChildren(QLineEdit) if w.isVisible()][-1]
        ed.setText("phantom_e")
        qtbot.keyClick(ed, Qt.Key.Key_Return)
        QApplication.processEvents()

        assert model.data_col_count == 5
        assert model.columnCount() == 15
        assert view.currentIndex() == model.index(1, 4)
        assert engine.fetch_page(0, 1, [engine.current_snapshot.columns[4].col_id])[
            engine.current_snapshot.columns[4].col_id
        ] == ["phantom_e"]

        # 6. Single Undo via MainWindow restores 3 data columns & 13 total columns
        win.perform_undo()
        assert model.data_col_count == 3
        assert model.columnCount() == 13
        assert not engine.can_undo()

        # 7. Commit via FormulaBar into phantom row 6, col 0 -> materializes rows 4..6 in 1 Undo
        view.setCurrentIndex(model.index(6, 0))
        assert win.formula_bar.address_label.text() == "A7"
        win.formula_bar.input_edit.setText("999")
        qtbot.keyClick(win.formula_bar.input_edit, Qt.Key.Key_Return)
        QApplication.processEvents()
        assert model.data_row_count == 7
        assert model.rowCount() == 17
        assert engine.fetch_page(6, 1, [engine.current_snapshot.columns[0].col_id])[
            engine.current_snapshot.columns[0].col_id
        ] == ["999"]
        win.perform_undo()
        assert model.data_row_count == 4
        assert model.rowCount() == 14

        # 8. Ctrl+A selects ONLY real data (4 x 3 = 12 cells), NOT phantom cells
        view.setCurrentIndex(model.index(0, 0))
        qtbot.keyClick(view, Qt.Key.Key_A, ctrl)
        ranges = view.selectionModel().selection()
        assert len(ranges) == 1
        assert (ranges[0].top(), ranges[0].bottom(), ranges[0].left(), ranges[0].right()) == (
            0,
            3,
            0,
            2,
        )

        # 9. Ctrl+End jumps to end of real data (3, 2), NOT phantom (13, 12)
        view.setCurrentIndex(model.index(0, 0))
        qtbot.keyClick(view, Qt.Key.Key_End, ctrl)
        assert view.currentIndex() == model.index(3, 2)

        # 10. Ctrl+Left from phantom column jumps safely back to real data without IndexError
        view.setCurrentIndex(model.index(0, 5))
        qtbot.keyClick(view, Qt.Key.Key_Left, ctrl)
        assert view.currentIndex() == model.index(0, 2)

        # 11. Ctrl+Up from phantom row jumps safely back to last filled real row
        view.setCurrentIndex(model.index(6, 0))
        qtbot.keyClick(view, Qt.Key.Key_Up, ctrl)
        assert view.currentIndex() == model.index(3, 0)

        # 12. Freeze and Hide respect real data column boundary
        view.freeze_columns(99)
        assert view.frozen_column_count == 3
        view.unfreeze_columns()
        view.hide_column(4)  # phantom col -> ignored
        assert len(view.hidden_columns) == 0

        # 13. Selection stats ignore purely phantom selection
        view.selectionModel().select(
            QItemSelection(model.index(5, 4), model.index(7, 6)),
            QItemSelectionModel.SelectionFlag.ClearAndSelect,
        )
        assert view.get_selection_slices_and_cols() == ([], [])

        # 14. Phantom header context menus disable data-only actions
        col_menu, _ = view._build_column_header_menu(4)  # noqa: SLF001
        col_actions = {a.text(): a.isEnabled() for a in col_menu.actions() if a.text()}
        assert col_actions["Spalte filtern..."] is False
        assert col_actions["Aufsteigend sortieren (A→Z)"] is False
        assert col_actions["Spaltentyp ändern (Text / Zahl)..."] is False
        assert col_actions["Spalte umbenennen..."] is False
        assert col_actions["Spalte löschen"] is False
        assert col_actions["Spalten bis hierher fixieren"] is False

        row_menu, _ = view._build_row_header_menu(6)  # noqa: SLF001
        row_actions = {a.text(): a.isEnabled() for a in row_menu.actions() if a.text()}
        assert row_actions["Zeilen oberhalb einfügen..."] is False
        assert row_actions["Ausgewählte Zeilen löschen"] is False

        # 15. Paste TSV starting in phantom cell materializes cols & rows in 1 Undo step
        view.setCurrentIndex(model.index(4, 3))
        assert view.paste_tsv("P1\tP2\nP3\tP4\n") is True
        assert model.data_row_count == 6
        assert model.data_col_count == 5
        assert model.rowCount() == 16
        assert model.columnCount() == 15
        win.perform_undo()
        assert (model.data_row_count, model.data_col_count) == (4, 3)

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_read_only_mode_disables_phantom_grid(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Opening a locked file in Read-Only mode disables trailing phantom rows and columns."""
    csv_path = _write_sample_csv(tmp_csv_dir / "ro_phantom.csv", rows=3)

    win1 = MainWindow(confirm_unsaved_on_close=False)
    win2 = MainWindow(confirm_unsaved_on_close=False)
    qtbot.addWidget(win1)
    qtbot.addWidget(win2)

    try:
        assert win1.load_csv_config(
            CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)
        )
        qtbot.waitUntil(
            lambda: win1.table_model.snapshot is not None and win1.table_model.data_row_count == 3,
            timeout=5000,
        )
        # Window 1 is writable -> 10 phantom rows & 10 phantom cols
        assert win1.table_model.phantom_enabled is True
        assert win1.table_model.rowCount() == 3 + PHANTOM_EXTRA_ROWS
        assert win1.table_model.columnCount() == 3 + PHANTOM_EXTRA_COLS

        # Window 2 opens locked file as "Schreibgeschützt öffnen" -> NO phantom area
        def _click_ro() -> None:
            modal = QApplication.activeModalWidget()
            if isinstance(modal, QMessageBox):
                for btn in modal.buttons():
                    if "Schreibgeschützt" in btn.text():
                        btn.click()
                        return

        QTimer.singleShot(50, _click_ro)
        assert win2.load_csv_config(
            CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)
        )
        qtbot.waitUntil(
            lambda: win2.table_model.snapshot is not None and win2.table_model.data_row_count == 3,
            timeout=5000,
        )
        assert win2.is_read_only is True
        assert win2.table_model.phantom_enabled is False
        assert win2.table_model.rowCount() == 3
        assert win2.table_model.columnCount() == 3
    finally:
        win1.close()
        win2.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_phase19_architecture_isolation() -> None:
    """Verify engine/csv_engine.py stays Qt-free and ui modules stay pyarrow-free."""
    import ast

    code_engine = (
        "import sys; import csv_editor.engine.csv_engine; "
        "assert not any(m.startswith('PySide6') for m in sys.modules)"
    )
    proc_e = subprocess.run(
        [sys.executable, "-c", code_engine], capture_output=True, text=True, check=False
    )
    assert proc_e.returncode == 0, proc_e.stderr

    for name in ("table_model.py", "table_view.py", "main_window.py"):
        src = Path("src/csv_editor/ui") / name
        tree = ast.parse(src.read_text(encoding="utf-8"))
        imports = [
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        ] + [
            node.module or ""
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
        ]
        assert not any(m == "pyarrow" or m.startswith("pyarrow.") for m in imports), name
