"""Tests for O(1) 1M-row column selection, Copy-on-Write column duplication/move,
out-of-core cell delete-with-shift, and smart two-level context menus.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.recipe import RecipeRunner
from csv_editor.engine.types import (
    CsvExportConfig,
    CsvImportConfig,
    FilterCondition,
    SortSpec,
)
from csv_editor.ui.main_window import MainWindow
from csv_editor.ui.table_model import VirtualCsvTableModel
from csv_editor.ui.table_view import SpreadsheetTableView, _SmartActionMenu


def _make_sample_csv(tmp_path: Path, rows: int = 5) -> Path:
    p = tmp_path / "sample.csv"
    lines = ["A;B;C"]
    for i in range(rows):
        lines.append(f"a{i};b{i};c{i}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# 1. O(1) Column Header Selection Performance (1,000,000 rows)
# ---------------------------------------------------------------------------


def test_select_column_and_select_all_1m_rows_is_o1(qtbot) -> None:
    """Selecting a column or all cells on 1M rows must not call model.flags() O(N) times."""

    class OneMillionRowModel(QAbstractTableModel):
        def __init__(self) -> None:
            super().__init__()
            self.flags_calls = 0

        def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: B008, N802
            return 0 if parent.isValid() else 1_000_000

        def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: B008, N802
            return 0 if parent.isValid() else 10

        def flags(self, index: QModelIndex) -> Qt.ItemFlag:
            self.flags_calls += 1
            return super().flags(index)

        def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
            if role == Qt.ItemDataRole.DisplayRole:
                return f"r{index.row()}c{index.column()}"
            return None

        def headerData(
            self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
        ):
            if role == Qt.ItemDataRole.DisplayRole:
                if orientation == Qt.Orientation.Horizontal:
                    return f"Col_{section}"
                return str(section + 1)
            return None

    view = SpreadsheetTableView()
    qtbot.addWidget(view)
    model = OneMillionRowModel()
    view.setModel(model)
    view.resize(800, 600)
    view.show()
    QApplication.processEvents()

    model.flags_calls = 0
    t0 = time.perf_counter()
    view.selectColumn(2)
    QApplication.processEvents()
    elapsed_col_ms = (time.perf_counter() - t0) * 1000.0
    assert model.flags_calls < 5_000, f"Too many flags() calls: {model.flags_calls}"
    assert elapsed_col_ms < 500.0, f"selectColumn(2) too slow: {elapsed_col_ms:.1f} ms"

    model.flags_calls = 0
    t0 = time.perf_counter()
    view.selectAll()
    QApplication.processEvents()
    elapsed_all_ms = (time.perf_counter() - t0) * 1000.0
    assert model.flags_calls < 5_000, f"Too many flags() calls on selectAll: {model.flags_calls}"
    assert elapsed_all_ms < 500.0, f"selectAll() too slow: {elapsed_all_ms:.1f} ms"


# ---------------------------------------------------------------------------
# 2. Engine: O(1) Copy-on-Write duplicate_column & Recipe Replay
# ---------------------------------------------------------------------------


def test_duplicate_column_cow_isolation_gc_export_undo_and_recipe(tmp_path: Path) -> None:
    csv_path = _make_sample_csv(tmp_path, rows=5)
    out_path = tmp_path / "exported.csv"

    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        col_a_id = snap.columns[0].col_id
        col_b_id = snap.columns[1].col_id

        # Add an overlay edit on column B before duplicating
        snap = engine.set_cells([(1, col_b_id, "EDITED_B1")])

        # Duplicate B to the right (default)
        snap = engine.duplicate_column(col_b_id)
        assert [c.name for c in snap.columns] == ["A", "B", "B_Kopie", "C"]
        dup_b_id = snap.columns[2].col_id

        # Must share physical IPC path (zero-copy!)
        assert snap.columns[1].ipc_path == snap.columns[2].ipc_path
        assert snap.columns[1].physical_name == snap.columns[2].physical_name

        # Overlay edit was copied to duplicate
        page = engine.fetch_page(0, 5)
        assert page[dup_b_id] == ["b0", "EDITED_B1", "b2", "b3", "b4"]

        # Editing original does NOT mutate duplicate, and vice versa
        snap = engine.set_cells([(0, col_b_id, "ORIG_ONLY"), (2, dup_b_id, "DUP_ONLY")])
        page = engine.fetch_page(0, 5)
        assert page[col_b_id][0] == "ORIG_ONLY"
        assert page[dup_b_id][0] == "b0"
        assert page[col_b_id][2] == "b2"
        assert page[dup_b_id][2] == "DUP_ONLY"

        # Duplicate A to the end and to the start (auto-unique naming)
        snap = engine.duplicate_column(col_a_id, target_idx=len(snap.columns))
        assert [c.name for c in snap.columns] == ["A", "B", "B_Kopie", "C", "A_Kopie"]
        snap = engine.duplicate_column(col_a_id, target_idx=0)
        assert [c.name for c in snap.columns] == ["A_Kopie_2", "A", "B", "B_Kopie", "C", "A_Kopie"]

        # Deleting original column B leaves B_Kopie intact (TempStore GC keeps backing file)
        snap = engine.delete_columns([col_b_id])
        page = engine.fetch_page(0, 5)
        assert page[dup_b_id] == ["b0", "EDITED_B1", "DUP_ONLY", "b3", "b4"]

        # Export CSV works cleanly with shared physical_name columns
        engine.export_csv(CsvExportConfig(path=out_path, delimiter=";", line_terminator="\n"))
        exported_lines = out_path.read_text(encoding="utf-8").splitlines()
        assert exported_lines[0] == "A_Kopie_2;A;B_Kopie;C;A_Kopie"
        assert exported_lines[2] == "a1;a1;EDITED_B1;c1;a1"

        # Undo restores deleted column B
        snap = engine.undo()
        assert [c.name for c in snap.columns] == ["A_Kopie_2", "A", "B", "B_Kopie", "C", "A_Kopie"]

        # Recipe replay reproduces duplicate_column step
        recipe = engine.get_active_recipe()
        recipe_out = tmp_path / "recipe_out.csv"
        RecipeRunner.run(
            recipe=recipe,
            input_path=csv_path,
            output_path=recipe_out,
        )
        recipe_lines = recipe_out.read_text(encoding="utf-8").splitlines()
        assert recipe_lines[0] == "A_Kopie_2;A;B;B_Kopie;C;A_Kopie"
        assert recipe_lines[1] == "a0;a0;b0;b0;c0;a0"


# ---------------------------------------------------------------------------
# 3. Engine: delete_cells_shift (up / down / left / right + large streaming)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("direction", "expected_a", "expected_b", "expected_c"),
    [
        (
            "up",
            ["a0", "a1", "a2", "a3", "a4"],
            ["b0", "b2", "b3", "b4", None],
            ["c0", "c1", "c2", "c3", "c4"],
        ),
        (
            "down",
            ["a0", "a1", "a2", "a3", "a4"],
            [None, "b0", "b2", "b3", "b4"],
            ["c0", "c1", "c2", "c3", "c4"],
        ),
        (
            "left",
            ["a0", "a1", "a2", "a3", "a4"],
            ["b0", "c1", "b2", "b3", "b4"],
            ["c0", None, "c2", "c3", "c4"],
        ),
        (
            "right",
            ["a0", None, "a2", "a3", "a4"],
            ["b0", "a1", "b2", "b3", "b4"],
            ["c0", "c1", "c2", "c3", "c4"],
        ),
    ],
)
def test_delete_cells_shift_all_four_directions(
    tmp_path: Path,
    direction: str,
    expected_a: list[str | None],
    expected_b: list[str | None],
    expected_c: list[str | None],
) -> None:
    csv_path = _make_sample_csv(tmp_path, rows=5)
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        cids = [c.col_id for c in snap.columns]

        # Delete cell (row=1, col=B) and shift
        snap = engine.delete_cells_shift(slice(1, 2), [cids[1]], direction)  # type: ignore[arg-type]
        page = engine.fetch_page(0, 5)
        assert page[cids[0]] == expected_a
        assert page[cids[1]] == expected_b
        assert page[cids[2]] == expected_c

        # Undo restores exact original cell values
        engine.undo()
        page_after_undo = engine.fetch_page(0, 5)
        assert page_after_undo[cids[0]] == ["a0", "a1", "a2", "a3", "a4"]
        assert page_after_undo[cids[1]] == ["b0", "b1", "b2", "b3", "b4"]
        assert page_after_undo[cids[2]] == ["c0", "c1", "c2", "c3", "c4"]


def test_delete_cells_shift_up_streaming_over_20k_rows(tmp_path: Path) -> None:
    """Verify the out-of-core 65k-batch streaming path (> 20,000 affected rows)."""
    n_rows = 25_000
    csv_path = _make_sample_csv(tmp_path, rows=n_rows)
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        col_b = snap.columns[1].col_id

        snap = engine.delete_cells_shift(slice(2, 4), [col_b], "up")
        top = engine.fetch_page(0, 5, [col_b])[col_b]
        assert top == ["b0", "b1", "b4", "b5", "b6"]
        tail = engine.fetch_page(n_rows - 4, 4, [col_b])[col_b]
        assert tail == [f"b{n_rows - 2}", f"b{n_rows - 1}", None, None]


# ---------------------------------------------------------------------------
# 4. UI: Smart Two-Level Menus, Duplicate/Move/Delete Actions & Shift+F10
# ---------------------------------------------------------------------------


def test_smart_menu_enter_and_click_executes_last_used_default(qtbot) -> None:
    menu = _SmartActionMenu()
    qtbot.addWidget(menu)
    fired: list[str] = []

    sub = menu.addMenu("Spalte duplizieren (Nach rechts)")
    sub.addAction("Nach rechts")
    sub.addAction("Nach links")
    menu.register_submenu_default(sub.menuAction(), lambda: fired.append("default_dup"))

    # Pressing Enter while parent submenu action is active triggers default callback
    menu.setActiveAction(sub.menuAction())
    enter_evt = QKeyEvent(
        QKeyEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier
    )
    menu.keyPressEvent(enter_evt)
    cb = menu.consume_triggered_default()
    assert cb is not None
    cb()
    assert fired == ["default_dup"]

    # Clicking directly on the parent submenu action triggers default callback
    rect = menu.actionGeometry(sub.menuAction())
    local_pos = rect.center().toPointF()
    global_pos = menu.mapToGlobal(rect.center()).toPointF()
    click_evt = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease,
        local_pos,
        global_pos,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    menu.mouseReleaseEvent(click_evt)
    cb2 = menu.consume_triggered_default()
    assert cb2 is not None
    cb2()
    assert fired == ["default_dup", "default_dup"]


def test_table_view_duplicate_move_delete_and_context_menu_builders(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    csv_path = _make_sample_csv(tmp_path, rows=4)
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        model = VirtualCsvTableModel(engine)
        model.set_snapshot(snap)
        view = SpreadsheetTableView(engine=engine)
        qtbot.addWidget(view)
        view.setModel(model)

        # Duplicate column 0 to end -> remembers "end"
        view.duplicate_column_at(0, "end")
        assert [c.name for c in engine.current_snapshot.columns] == ["A", "B", "C", "A_Kopie"]
        assert view._last_duplicate_dir == "end"  # noqa: SLF001

        # Calling without direction repeats "end"
        view.duplicate_column_at(1)
        assert [c.name for c in engine.current_snapshot.columns] == [
            "A",
            "B",
            "C",
            "A_Kopie",
            "B_Kopie",
        ]

        # Move column 0 to end, then column 4 to start
        view.move_column_at(0, "end")
        assert [c.name for c in engine.current_snapshot.columns] == [
            "B",
            "C",
            "A_Kopie",
            "B_Kopie",
            "A",
        ]
        view.move_column_at(4, "start")
        assert [c.name for c in engine.current_snapshot.columns] == [
            "A",
            "B",
            "C",
            "A_Kopie",
            "B_Kopie",
        ]
        view.move_column_at(1, "right")
        assert [c.name for c in engine.current_snapshot.columns] == [
            "A",
            "C",
            "B",
            "A_Kopie",
            "B_Kopie",
        ]

        # Verify both column header and cell context menus contain all requested entries
        col_menu, _ = view._build_column_header_menu(0)  # noqa: SLF001
        col_texts = [a.text() for a in col_menu.actions() if not a.isSeparator()]
        assert any(t.startswith("Spalte duplizieren") for t in col_texts)
        assert any(t.startswith("Spalte verschieben") for t in col_texts)
        assert any(t.startswith("Zelle löschen") for t in col_texts)
        assert "Inhalt löschen" in col_texts
        assert "Zeile löschen" in col_texts
        assert "Spalte löschen" in col_texts

        cell_menu, _ = view._build_cell_context_menu(1, 0)  # noqa: SLF001
        cell_texts = [a.text() for a in cell_menu.actions() if not a.isSeparator()]
        assert any(t.startswith("Spalte duplizieren") for t in cell_texts)
        assert any(t.startswith("Spalte verschieben") for t in cell_texts)
        assert any(t.startswith("Zelle löschen") for t in cell_texts)
        assert any(t.startswith("Inhalt löschen") for t in cell_texts)
        assert "Zeile löschen" in cell_texts
        assert "Spalte löschen" in cell_texts

        # Verify Shift+F10 triggers open_context_menu_for_current_cell
        opened: list[bool] = []
        monkeypatch.setattr(view, "open_context_menu_for_current_cell", lambda: opened.append(True))
        view.setCurrentIndex(model.index(1, 1))
        evt = QKeyEvent(
            QKeyEvent.Type.KeyPress, Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier
        )
        view.keyPressEvent(evt)
        assert opened == [True]


def test_vectorized_selection_stats_german_decimals_overlay_and_progress(tmp_path: Path) -> None:
    """Verify Polars vectorized selection stats matches exact numeric & overlay semantics."""
    p = tmp_path / "stats.csv"
    p.write_text(
        "Val;Text\n"
        "10;Hallo, Welt\n"
        "12,50;   \n"
        "1.234,50;nur text\n"
        ";leer\n"
        "2.5;1,2,3\n",
        encoding="utf-8",
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=p, delimiter=";", all_as_text=True))
        col_val, col_txt = snap.columns[0].col_id, snap.columns[1].col_id

        pcts: list[int] = []
        stats = engine.compute_selection_stats(
            [slice(0, 5)],
            [col_val],
            progress=lambda pct, _msg: pcts.append(pct),
        )
        assert stats.cell_count == 5
        assert stats.non_empty_count == 4
        assert stats.numeric_count == 4
        assert stats.sum_val == pytest.approx(10.0 + 12.5 + 1234.5 + 2.5)
        assert stats.min_val == pytest.approx(2.5)
        assert stats.max_val == pytest.approx(1234.5)
        assert pcts  # progress callback invoked

        # Text column with commas must not misparse "Hallo, Welt" or "1,2,3"
        txt_stats = engine.compute_selection_stats([slice(0, 5)], [col_txt])
        assert txt_stats.cell_count == 5
        assert txt_stats.non_empty_count == 4
        assert txt_stats.numeric_count == 0

        # Overlay edit in batch is respected (including mixed types: bool, float, nan, German str)
        engine.set_cells([(3, col_val, "100,00"), (4, col_val, True)])
        stats_ov = engine.compute_selection_stats([slice(0, 5)], [col_val])
        assert stats_ov.non_empty_count == 5
        assert stats_ov.numeric_count == 4  # True is non-empty but NOT numeric!
        assert stats_ov.sum_val == pytest.approx(10.0 + 12.5 + 1234.5 + 100.0)

        # Filtered view (row_ids_path is not None) also uses Polars vectorized path safely
        engine.apply_filters_and_sort(
            [FilterCondition(col_id=col_txt, op="not_empty")], []
        )
        vis = engine.current_snapshot.visible_rows
        assert vis == 4
        stats_flt = engine.compute_selection_stats([slice(0, vis)], [col_val])
        assert stats_flt.cell_count == 4
        assert stats_flt.non_empty_count == 4
        assert stats_flt.numeric_count == 3  # rows 0 (10), 2 (1234.5), 3 (100); row 4 is True
        assert stats_flt.sum_val == pytest.approx(10.0 + 1234.5 + 100.0)


# ---------------------------------------------------------------------------
# Phase 34b Regressions: Deleting Filtered / Sorted Columns
# ---------------------------------------------------------------------------


def test_delete_filtered_column_prunes_filters_recomputes_view_and_undo_redo(
    tmp_path: Path,
) -> None:
    """Deleting a filtered column must never leave orphaned col_ids in `active_filters`."""
    p = tmp_path / "filt_del.csv"
    p.write_text(
        "id;cat;flag;val\n"
        "1;A;yes;10\n"
        "2;B;yes;20\n"
        "3;A;no;30\n"
        "4;B;no;40\n",
        encoding="utf-8",
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=p, delimiter=";", all_as_text=True))
        c_id, c_cat, c_flag, c_val = (c.col_id for c in snap0.columns)

        # (a1) Single active filter on deleted column -> view resets cleanly to all rows (0 ms I/O)
        snap_f1 = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_flag, op="equals", value="yes")], []
        )
        assert snap_f1.visible_rows == 2
        snap_del1 = engine.delete_columns([c_flag])
        assert snap_del1.active_filters == ()
        assert snap_del1.active_sorts == ()
        assert snap_del1.view_row_ids_path is None
        assert snap_del1.visible_rows == 4

        # Subsequent filter & sort on remaining columns must work without KeyError
        snap_next = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_cat, op="equals", value="A")],
            [SortSpec(col_id=c_val, descending=True)],
        )
        assert snap_next.visible_rows == 2
        assert engine.fetch_page(0, 2, [c_id])[c_id] == ["3", "1"]

        # Undo restores deleted column & its filter/view cleanly, Redo re-applies
        engine.undo()  # undo snap_next
        snap_undone = engine.undo()  # undo delete_columns
        assert c_flag in {c.col_id for c in snap_undone.columns}
        assert len(snap_undone.active_filters) == 1
        assert snap_undone.active_filters[0].col_id == c_flag
        assert snap_undone.visible_rows == 2

        # (a2) Multiple active filters (cat == 'A' AND flag == 'yes') -> delete `flag`
        # Remaining filter `cat == 'A'` must stay active and recompute visible rows (1 -> 2 rows!)
        snap_f2 = engine.apply_filters_and_sort(
            [
                FilterCondition(col_id=c_cat, op="equals", value="A"),
                FilterCondition(col_id=c_flag, op="equals", value="yes"),
            ],
            [],
        )
        assert snap_f2.visible_rows == 1
        snap_del2 = engine.delete_columns([c_flag])
        assert [f.col_id for f in snap_del2.active_filters] == [c_cat]
        assert snap_del2.visible_rows == 2
        assert engine.fetch_page(0, 2, [c_id])[c_id] == ["1", "3"]

        # Undo restores both filters & 1 visible row; Redo re-applies 1 filter & 2 visible rows
        snap_u2 = engine.undo()
        assert snap_u2.visible_rows == 1
        assert {f.col_id for f in snap_u2.active_filters} == {c_cat, c_flag}
        snap_r2 = engine.redo()
        assert snap_r2.visible_rows == 2
        assert [f.col_id for f in snap_r2.active_filters] == [c_cat]


def test_delete_sorted_column_prunes_sorts_and_syncs_ui(qtbot, tmp_path: Path) -> None:
    """Deleting a sorted/filtered column updates `active_sorts`, view order, and MainWindow UI."""
    p = tmp_path / "sort_del.csv"
    p.write_text(
        "id;grp;score\n"
        "1;B;30\n"
        "2;A;10\n"
        "3;B;20\n"
        "4;A;40\n",
        encoding="utf-8",
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=p, delimiter=";", all_as_text=False))
        c_id, c_grp, c_score = (c.col_id for c in snap0.columns)

        # (b1) Single sort on `score` -> delete `score` resets view to original order
        engine.apply_filters_and_sort([], [SortSpec(col_id=c_score, descending=True)])
        assert engine.fetch_page(0, 4, [c_id])[c_id] == [4, 1, 3, 2]
        snap_d1 = engine.delete_columns([c_score])
        assert snap_d1.active_sorts == ()
        assert snap_d1.view_row_ids_path is None
        assert engine.fetch_page(0, 4, [c_id])[c_id] == [1, 2, 3, 4]

        # Undo restores `score` & descending sort order
        engine.undo()
        assert engine.fetch_page(0, 4, [c_id])[c_id] == [4, 1, 3, 2]

        # (b2) Multi-column sort (grp ASC, score DESC) -> delete `grp` preserves `score DESC`
        engine.apply_filters_and_sort(
            [],
            [
                SortSpec(col_id=c_grp, descending=False),
                SortSpec(col_id=c_score, descending=True),
            ],
        )
        assert engine.fetch_page(0, 4, [c_id])[c_id] == [4, 2, 1, 3]
        snap_d2 = engine.delete_columns([c_grp])
        assert [s.col_id for s in snap_d2.active_sorts] == [c_score]
        assert engine.fetch_page(0, 4, [c_id])[c_id] == [4, 1, 3, 2]

        # (b3) UI sync in MainWindow: delete filtered column clears reset-filter UI state
        engine.undo()
        win = MainWindow(
            engine=engine,
            confirm_unsaved_on_close=False,
            config_path=tmp_path / "cfg.json",
        )
        qtbot.addWidget(win)
        snap_flt = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_grp, op="equals", value="A")], []
        )
        win.table_model.set_snapshot(snap_flt)
        assert win.action_reset_filters.isEnabled() is True
        assert win.table_model.is_column_filtered(1) is True

        win.table_view.delete_column_at(1)
        assert win.table_model.snapshot is not None
        assert win.table_model.snapshot.active_filters == ()
        assert win.table_model.snapshot.visible_rows == 4
        assert win.action_reset_filters.isEnabled() is False
        assert win.reset_filters_button.isVisible() is False
        assert win.table_model.is_column_filtered(1) is False
