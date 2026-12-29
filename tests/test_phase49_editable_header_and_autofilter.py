"""Phase 49a tests: Calc-like pinned editable header row, promote/demote & Autofilter bar."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from PySide6.QtCore import QModelIndex, QPoint, QPointF, Qt, QThreadPool
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.recipe import Recipe, RecipeRunner, RecipeStep
from csv_editor.engine.types import (
    CsvExportConfig,
    CsvImportConfig,
    FilterCondition,
    SortSpec,
)
from csv_editor.i18n import t
from csv_editor.ui.main_window import MainWindow


def _write_csv(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def _click_widget(widget, pos: QPoint, *, double: bool = False) -> None:
    """Synthesize a left mouse press/release (or double-click) at local `pos`."""
    ev_type = (
        QMouseEvent.Type.MouseButtonDblClick
        if double
        else QMouseEvent.Type.MouseButtonPress
    )
    ev = QMouseEvent(
        ev_type,
        QPointF(pos),
        QPointF(widget.mapToGlobal(pos)),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    if double:
        widget.mouseDoubleClickEvent(ev)
    else:
        widget.mousePressEvent(ev)


def _send_key(
    widget,
    key: Qt.Key,
    mods: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
    text: str = "",
) -> None:
    ev = QKeyEvent(QKeyEvent.Type.KeyPress, key, mods, text)
    widget.keyPressEvent(ev)


# ---------------------------------------------------------------------------
# 1. Engine & Recipe Tests: rename_columns, promote_row_to_header, demote_header_to_row
# ---------------------------------------------------------------------------


def test_engine_rename_columns_atomic_undo_redo(tmp_path: Path) -> None:
    csv_path = _write_csv(tmp_path / "data.csv", ["a;b;c", "1;2;3", "4;5;6"])
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap0 = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c0, c1, c2 = (c.col_id for c in snap0.columns)

        # No-op rename produces no undo step
        snap_noop = eng.rename_columns({c0: "a"})
        assert snap_noop is snap0
        assert not eng.can_undo()

        # Multi-column rename lands in 1 single atomic Undo step
        snap1 = eng.rename_columns({c0: "Alpha", c2: "Gamma"})
        assert [c.name for c in snap1.columns] == ["Alpha", "b", "Gamma"]
        assert eng.can_undo()

        snap_undo = eng.undo()
        assert [c.name for c in snap_undo.columns] == ["a", "b", "c"]
        assert not eng.can_undo()

        snap_redo = eng.redo()
        assert [c.name for c in snap_redo.columns] == ["Alpha", "b", "Gamma"]

        with pytest.raises(KeyError):
            eng.rename_columns({"nonexistent": "X"})


def test_engine_promote_row_to_header_with_and_without_delete_above_and_undo(
    tmp_path: Path,
) -> None:
    # 5 preamble lines + row index 5 is the real header (with empty & duplicate cells) + 2 data rows
    csv_path = _write_csv(
        tmp_path / "preamble.csv",
        [
            "c1;c2;c3;c4",
            "Meta 1;;;",
            "Meta 2;;;",
            "Meta 3;;;",
            "Meta 4;;;",
            "Meta 5;;;",
            "ID;;Name;Name",
            "100;Berlin;Alice;A2",
            "200;Munich;Bob;B2",
        ],
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap0 = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        assert snap0.visible_rows == 8

        # Promote row 5 deleting rows 0..4 above it
        snap1 = eng.promote_row_to_header(5, delete_above=True)
        prefix = t("common.column_prefix")
        assert [c.name for c in snap1.columns] == ["ID", f"{prefix}_2", "Name", "Name_2"]
        assert snap1.visible_rows == 2
        assert snap1.total_rows == 2
        page = eng.fetch_page(0, 10)
        assert [page[c.col_id][0] for c in snap1.columns] == ["100", "Berlin", "Alice", "A2"]
        assert [page[c.col_id][1] for c in snap1.columns] == ["200", "Munich", "Bob", "B2"]

        # Full atomic Undo restores all 8 rows and original headers
        snap_undo = eng.undo()
        assert snap_undo.visible_rows == 8
        assert [c.name for c in snap_undo.columns] == ["c1", "c2", "c3", "c4"]

        # Promote only row 5 (keep rows 0..4 above)
        snap2 = eng.promote_row_to_header(5, delete_above=False)
        assert [c.name for c in snap2.columns] == ["ID", f"{prefix}_2", "Name", "Name_2"]
        assert snap2.visible_rows == 7
        page2 = eng.fetch_page(0, 10)
        assert page2[snap2.columns[0].col_id][0] == "Meta 1"
        assert page2[snap2.columns[0].col_id][5] == "100"

        # Undo + Redo works cleanly
        eng.undo()
        assert eng.current_snapshot.visible_rows == 8
        snap2_redo = eng.redo()
        assert snap2_redo.visible_rows == 7
        assert snap2_redo.columns[0].name == "ID"


def test_engine_demote_header_to_row_and_undo_redo_and_export(tmp_path: Path) -> None:
    csv_path = _write_csv(tmp_path / "nohdr.csv", ["Alice;00123;Berlin", "Bob;00456;Hamburg"])
    out_path = tmp_path / "exported.csv"
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap0 = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        assert [c.name for c in snap0.columns] == ["Alice", "00123", "Berlin"]
        assert snap0.visible_rows == 1

        snap1 = eng.demote_header_to_row()
        prefix = t("common.column_prefix")
        assert [c.name for c in snap1.columns] == [f"{prefix}_1", f"{prefix}_2", f"{prefix}_3"]
        assert snap1.visible_rows == 2
        assert snap1.total_rows == 2
        page = eng.fetch_page(0, 10)
        assert [page[c.col_id][0] for c in snap1.columns] == ["Alice", "00123", "Berlin"]
        assert [page[c.col_id][1] for c in snap1.columns] == ["Bob", "00456", "Hamburg"]

        # Undo restores original 1-row state
        snap_undo = eng.undo()
        assert [c.name for c in snap_undo.columns] == ["Alice", "00123", "Berlin"]
        assert snap_undo.visible_rows == 1

        # Redo + rename headers + export verifies modified headers written to CSV
        snap_redo = eng.redo()
        eng.rename_columns(
            {
                snap_redo.columns[0].col_id: "Person",
                snap_redo.columns[1].col_id: "PLZ",
                snap_redo.columns[2].col_id: "Ort",
            }
        )
        eng.export_csv(
            CsvExportConfig(
                path=out_path, delimiter=";", line_terminator="\n", include_header=True
            )
        )

    assert out_path.read_text(encoding="utf-8").splitlines() == [
        "Person;PLZ;Ort",
        "Alice;00123;Berlin",
        "Bob;00456;Hamburg",
    ]


def test_recipe_roundtrip_and_validate_promote_demote_header(tmp_path: Path) -> None:
    in1 = _write_csv(
        tmp_path / "in1.csv",
        ["Preamble1;x", "Preamble2;y", "Name;City", "Ada;London", "Grace;NYC"],
    )
    in2 = _write_csv(
        tmp_path / "in2.csv",
        ["Ignore1;a", "Ignore2;b", "Name;City", "Alan;Manchester"],
    )
    recipe_path = tmp_path / "header_ops.csvrecipe.json"
    out_path = tmp_path / "out.csv"

    with CsvEngine(temp_root=tmp_path / "tmp1") as eng:
        eng.load_csv(CsvImportConfig(path=in1, delimiter=";", all_as_text=True))
        eng.demote_header_to_row()
        eng.promote_row_to_header(2, delete_above=True)
        eng.export_csv(
            CsvExportConfig(
                path=tmp_path / "out1.csv", delimiter=";", line_terminator="\n", include_header=True
            )
        )
        recipe = eng.get_active_recipe(name="Header-Pipeline")
        recipe.save(recipe_path)

    reloaded = Recipe.load(recipe_path)
    assert [s.kind for s in reloaded.steps] == ["demote_header_to_row", "promote_row_to_header"]
    assert reloaded.steps[1].params == {"row_index": 2, "delete_above": True}

    RecipeRunner.run(
        reloaded,
        input_path=in2,
        output_path=out_path,
        temp_root=tmp_path / "tmp2",
    )
    assert out_path.read_text(encoding="utf-8").splitlines() == [
        "Name;City",
        "Alan;Manchester",
    ]

    # Validation rejects negative row_index or non-bool delete_above
    bad_recipe = Recipe(
        name="bad",
        steps=[RecipeStep(kind="promote_row_to_header", params={"row_index": -1}, label="bad")],
    )
    with pytest.raises(ValueError):
        bad_recipe.validate()

    bad_recipe2 = Recipe(
        name="bad2",
        steps=[
            RecipeStep(kind="promote_row_to_header", params={"delete_above": "yes"}, label="bad2")
        ],
    )
    with pytest.raises(ValueError):
        bad_recipe2.validate()


# ---------------------------------------------------------------------------
# 2. UI Tests: Pinned Editable Header Row, FormulaBar, Autofilter, Nav & Freeze
# ---------------------------------------------------------------------------


def test_ui_editable_header_inline_f2_formulabar_paste_undo_and_nav(
    qtbot, tmp_path: Path
) -> None:
    csv_path = _write_csv(
        tmp_path / "grid.csv",
        ["name;city;score", "Alice;Berlin;10", "Bob;Munich;20", "Cara;Hamburg;30"],
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.resize(900, 500)
        win.show()
        qtbot.wait(30)

        view = win.table_view
        bar = view.header_row_bar

        # 1) Arrow Up from data row 0 moves focus into pinned header row & syncs FormulaBar
        view.setCurrentIndex(win.table_model.index(0, 1))
        _send_key(view, Qt.Key.Key_Up)
        assert view.is_header_focused()
        assert view.header_focus_col == 1
        assert win.formula_bar.input_edit.text() == "city"
        assert "B" in win.formula_bar.address_label.text()

        # 2) F2 opens inline QLineEdit over header cell, Enter commits and moves to data row 0
        _send_key(view, Qt.Key.Key_F2)
        assert bar.is_editing
        ed = bar.active_editor
        assert ed is not None
        ed.setText("Stadt")
        _send_key(ed, Qt.Key.Key_Return)
        assert not bar.is_editing
        assert engine.current_snapshot.columns[1].name == "Stadt"
        assert not view.is_header_focused()
        assert view.currentIndex().row() == 0
        assert view.currentIndex().column() == 1

        # 3) Direct typing on focused header cell replaces text & Tab advances to next header
        view.focus_header_cell(0)
        _send_key(view, Qt.Key.Key_N, text="N")
        assert bar.is_editing
        ed2 = bar.active_editor
        assert ed2 is not None
        assert ed2.text() == "N"
        ed2.setText("Vorname")
        _send_key(ed2, Qt.Key.Key_Tab)
        assert engine.current_snapshot.columns[0].name == "Vorname"
        assert view.is_header_focused()
        assert view.header_focus_col == 1

        # 4) FormulaBar edit commits header rename atomically
        win.formula_bar.input_edit.setText("Wohnort")
        win.formula_bar.commit_requested.emit("fx", "Wohnort")
        assert engine.current_snapshot.columns[1].name == "Wohnort"

        # 5) Multi-column TSV paste onto header row -> 1 single atomic Undo/Redo step!
        view.focus_header_cell(0)
        assert view.paste_tsv("Kunde\tOrt\tPunkte")
        assert [c.name for c in engine.current_snapshot.columns] == ["Kunde", "Ort", "Punkte"]

        win.action_undo.trigger()
        assert [c.name for c in engine.current_snapshot.columns] == ["Vorname", "Wohnort", "score"]
        win.action_redo.trigger()
        assert [c.name for c in engine.current_snapshot.columns] == ["Kunde", "Ort", "Punkte"]

        # 6) Combined header + data selection copy (RFC-4180 TSV)
        view.setCurrentIndex(win.table_model.index(0, 0))
        _send_key(view, Qt.Key.Key_Up, mods=Qt.KeyboardModifier.ShiftModifier)
        assert view.header_selection_range() == (0, 0)
        assert view.copy_selection()
        clip = QApplication.clipboard().text()
        assert clip.splitlines() == ["Kunde", "Alice"]

        # 7) Delete over multi-selected header cells clears them in 1 single Undo step
        view.select_entire_header_row()
        _send_key(view, Qt.Key.Key_Delete)
        assert [c.name for c in engine.current_snapshot.columns] == ["", "", ""]
        win.action_undo.trigger()
        assert [c.name for c in engine.current_snapshot.columns] == ["Kunde", "Ort", "Punkte"]

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_phase51a_tab_and_backtab_stay_in_header_row(qtbot, tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "tab.csv", ["a;b;c", "1;2;3", "4;5;6"]
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.resize(900, 500)
        win.show()
        qtbot.wait(30)
        view = win.table_view
        bar = view.header_row_bar

        def _dispatch(widget, key: Qt.Key, mods=Qt.KeyboardModifier.NoModifier) -> bool:
            # Goes through QWidget.event() like real key delivery (not keyPressEvent directly).
            return widget.event(QKeyEvent(QKeyEvent.Type.KeyPress, key, mods))

        # Tab on a focused (non-editing) header cell stays in the header row
        view.focus_header_cell(0)
        assert _dispatch(view, Qt.Key.Key_Tab)
        assert view.is_header_focused() and view.header_focus_col == 1
        assert _dispatch(view, Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
        assert view.is_header_focused() and view.header_focus_col == 0

        # Tab inside the inline editor commits and moves to the next header cell
        assert view.start_header_edit(0)
        ed = bar.active_editor
        assert ed is not None
        ed.setText("A1")
        assert _dispatch(ed, Qt.Key.Key_Tab)
        assert engine.current_snapshot.columns[0].name == "A1"
        assert view.is_header_focused() and view.header_focus_col == 1

        assert view.start_header_edit(1)
        ed = bar.active_editor
        assert ed is not None
        assert _dispatch(ed, Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
        assert view.is_header_focused() and view.header_focus_col == 0

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_phase51b_header_editable_immediately_without_body_edit(
    qtbot, tmp_path: Path
) -> None:
    from PySide6.QtGui import QFocusEvent

    csv_path = _write_csv(tmp_path / "fresh.csv", ["a;b;c", "1;2;3", "4;5;6"])
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.resize(900, 500)
        win.show()
        qtbot.wait(30)
        view = win.table_view
        bar = view.header_row_bar
        view.setCurrentIndex(QModelIndex())  # no body interaction yet
        assert not view.currentIndex().isValid()

        # Click on header cell, then the view gaining focus must not drop header focus
        _click_widget(bar, bar.cell_rect(1).center())
        assert view.header_focus_col == 1
        for reason in (Qt.FocusReason.TabFocusReason, Qt.FocusReason.MouseFocusReason):
            view.focusInEvent(QFocusEvent(QFocusEvent.Type.FocusIn, reason))
            assert view.is_header_focused() and view.header_focus_col == 1

        # Direct typing
        _send_key(view, Qt.Key.Key_X, text="X")
        assert bar.is_editing
        bar.cancel_edit()
        # F2
        _send_key(view, Qt.Key.Key_F2)
        assert bar.is_editing
        bar.cancel_edit()
        # Double click
        _click_widget(bar, bar.cell_rect(0).center(), double=True)
        assert bar.is_editing
        ed = bar.active_editor
        assert ed is not None
        ed.setText("A")
        _send_key(ed, Qt.Key.Key_Return)
        assert engine.current_snapshot.columns[0].name == "A"

        # FormulaBar
        view.focus_header_cell(2)
        win.formula_bar.input_edit.setText("C2")
        win.formula_bar.commit_requested.emit("fx", "C2")
        assert engine.current_snapshot.columns[2].name == "C2"

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_ui_autofilter_toggle_click_and_filter_sort_never_hides_or_moves_header(
    qtbot, tmp_path: Path
) -> None:
    csv_path = _write_csv(
        tmp_path / "af.csv",
        ["city;amount", "Munich;30", "Berlin;10", "Hamburg;20", "Berlin;40"],
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.resize(900, 500)
        win.show()
        qtbot.wait(30)

        view = win.table_view
        bar = view.header_row_bar

        # Autofilter is ON by default, shortcut is Ctrl+Shift+L
        assert view.autofilter_enabled is True
        assert win.action_toggle_autofilter.isChecked() is True
        assert win.action_toggle_autofilter.shortcut().toString() == "Ctrl+Shift+L"

        btn_rect = bar.filter_button_rect(0)
        assert btn_rect.isValid()

        # Clicking `▾` emits filter_requested WITHOUT starting inline header editor!
        clicked_cols: list[int] = []
        view.filter_requested.disconnect(win.open_autofilter_dialog)
        view.filter_requested.connect(clicked_cols.append)
        _click_widget(bar, btn_rect.center())
        assert clicked_cols == [0]
        assert not bar.is_editing

        # Toggling Autofilter OFF hides the `▾` buttons; toggling ON restores them
        win.action_toggle_autofilter.trigger()
        assert view.autofilter_enabled is False
        assert not bar.filter_button_rect(0).isValid()

        win.action_toggle_autofilter.trigger()
        assert view.autofilter_enabled is True
        assert bar.filter_button_rect(0).isValid()

        # Filtering and sorting NEVER hide or move the pinned header row
        c_city = snap.columns[0].col_id
        c_amt = snap.columns[1].col_id
        snap_fs = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_city, op="regex", value="^Ber")],
            [SortSpec(col_id=c_amt, descending=True)],
        )
        win.table_model.apply_snapshot(snap_fs)
        assert win.table_model.data_row_count == 2
        assert win.table_model.column_name(0) == "city"
        assert win.table_model.column_name(1) == "amount"
        assert win.table_model.is_column_regex_filtered(0) is True
        assert win.table_model.column_sort_descending(1) is True
        assert bar.isVisible()
        # Trigger a paint pass with active regex filter + sort indicator to verify zero errors
        bar.repaint()

        # Header-row promote, demote & delete actions via table_view + read-only guard
        view.demote_header_to_row()
        assert engine.current_snapshot.visible_rows == 3
        win.action_undo.trigger()
        assert engine.current_snapshot.visible_rows == 2

        view.delete_header_row()
        assert engine.current_snapshot.columns[0].name == "Berlin"
        assert engine.current_snapshot.visible_rows == 1
        win.action_undo.trigger()
        assert engine.current_snapshot.columns[0].name == "city"

        # Read-only protection blocks header edits & deletes
        win.table_model.set_read_only(True)
        view.focus_header_cell(0)
        assert view.start_header_edit(0) is False
        assert view.commit_header_rename(0, "Blocked") is False
        assert engine.current_snapshot.columns[0].name == "city"

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_ui_pinned_header_frozen_column_sync_and_no_header_mode(
    qtbot, tmp_path: Path
) -> None:
    csv_path = _write_csv(
        tmp_path / "wide.csv",
        [
            "c0;c1;c2;c3;c4",
            "a0;b0;c0v;d0;e0",
            "a1;b1;c1v;d1;e1",
        ],
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(
            CsvImportConfig(path=csv_path, delimiter=";", has_header=False, all_as_text=True)
        )
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win._active_export_template = CsvExportConfig(
            path=csv_path, delimiter=";", include_header=False
        )
        win.table_view.set_has_header_mode(False)
        win.table_model.set_snapshot(snap)
        win.resize(700, 400)
        win.show()
        qtbot.wait(30)

        view = win.table_view
        assert view.has_header_mode is False

        # Freeze first 2 columns -> frozen header bar becomes visible and aligns with frozen view
        view.freeze_columns(2)
        qtbot.wait(20)
        fbar = view.frozen_header_row_bar
        assert view.frozen_view.isVisible()
        assert fbar.isVisible()
        assert fbar.height() == view.header_row_bar.height()
        assert fbar.filter_button_rect(0).isValid()
        assert fbar.filter_button_rect(1).isValid()
        assert not fbar.filter_button_rect(2).isValid()

        # Editing a frozen header cell works inline AND switches include_header=True
        assert view.start_header_edit(0) is True
        assert fbar.is_editing is True
        ed = fbar.active_editor
        assert ed is not None
        ed.setText("FirstCol")
        _send_key(ed, Qt.Key.Key_Return)
        assert engine.current_snapshot.columns[0].name == "FirstCol"
        assert view.has_header_mode is True
        assert win._active_export_template.include_header is True

        # Repaint both main and frozen header bars after column resize
        view.setColumnWidth(0, 180)
        assert view.frozen_view.columnWidth(0) == 180
        fbar.repaint()
        view.header_row_bar.repaint()

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_phase49_architecture_boundaries() -> None:
    """Verify engine stays PySide6-free and ui/_header_row_bar.py stays pyarrow-free."""
    root = Path(__file__).resolve().parents[1] / "src" / "csv_editor"
    for py_file in (root / "engine").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("PySide6"), f"PySide6 in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("PySide6"), f"PySide6 in {py_file}"

    hdr_ui = root / "ui" / "_header_row_bar.py"
    tree = ast.parse(hdr_ui.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("pyarrow")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("pyarrow")
