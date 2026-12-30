"""Phase 50d regression tests: UI & Phase-49 header data safety."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QAbstractItemView, QApplication, QInputDialog, QLineEdit, QMessageBox

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.jagged_repair import ColumnRepairRule, JaggedRepairConfig
from csv_editor.engine.types import (
    CsvExportConfig,
    CsvImportConfig,
    FilterCondition,
    SortSpec,
)
from csv_editor.ui import _header_row_bar, formula_bar, table_view
from csv_editor.ui.main_window import MainWindow


def _write_csv(path: Path, lines: list[str], *, encoding: str = "utf-8") -> Path:
    path.write_text("\n".join(lines) + "\n", encoding=encoding, newline="\n")
    return path


def _send_key(
    widget,
    key: Qt.Key,
    mods: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
    text: str = "",
) -> None:
    ev = QKeyEvent(QKeyEvent.Type.KeyPress, key, mods, text)
    widget.keyPressEvent(ev)


def _wait_idle(qtbot, win: MainWindow, timeout_ms: int = 5000) -> None:
    qtbot.waitUntil(lambda: not win._active_tasks, timeout=timeout_ms)
    QThreadPool.globalInstance().waitForDone(2000)
    QApplication.processEvents()


def _wait_page0_cached(qtbot, win: MainWindow, timeout_ms: int = 5000) -> None:
    idx00 = win.table_model.index(0, 0)
    win.table_model.data(idx00, Qt.ItemDataRole.DisplayRole)
    qtbot.waitUntil(lambda: 0 in win.table_model._page_cache, timeout=timeout_ms)
    QApplication.processEvents()


# ---------------------------------------------------------------------------
# 1. Weg-2 Repair: is_dirty remains True after load and prompts on close
# ---------------------------------------------------------------------------


def test_weg2_repair_marks_document_dirty_and_prompts_on_close(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    csv_path = _write_csv(
        tmp_path / "jagged.csv",
        [
            "id;name;city",
            "1;Alice;Berlin",
            "2;Bob;von;Hamburg",
        ],
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        win = MainWindow(engine=engine, confirm_unsaved_on_close=True)
        qtbot.addWidget(win)

        cfg = CsvImportConfig(path=csv_path, delimiter=";", has_header=True, all_as_text=True)
        repair_cfg = JaggedRepairConfig(
            column_rules=(
                ColumnRepairRule(col_idx=0, anchor_kind="integer"),
                ColumnRepairRule(col_idx=1, is_freetext=True),
                ColumnRepairRule(col_idx=2, anchor_kind="not_empty"),
            ),
            expected_col_count=3,
            joiner=" ",
            ambiguity_policy="first_match",
        )
        assert win.load_csv_repaired_config(cfg, repair_cfg, open_mode="normal")
        _wait_idle(qtbot, win)

        # Must immediately be dirty (not overwritten by _on_snapshot_changed)
        assert win.is_dirty is True
        assert "*" in win.windowTitle()

        # Closing must trigger the unsaved changes dialog; cancelling keeps window open
        prompted: list[str] = []

        def _fake_exec(box: QMessageBox) -> int:
            prompted.append(box.windowTitle())
            return 0

        monkeypatch.setattr(QMessageBox, "exec", _fake_exec)
        assert win.close() is False
        assert len(prompted) == 1

        # Saving clears dirty state
        assert win.save_current_file() is True
        _wait_idle(qtbot, win)
        assert win.is_dirty is False

        win._confirm_unsaved_on_close = False
        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


# ---------------------------------------------------------------------------
# 2. Ctrl+S preserves sanitize_formulas/strict_encoding & commits open editors
# ---------------------------------------------------------------------------


def test_save_current_file_preserves_export_template_flags(qtbot, tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "flags.csv",
        [
            "expr;note",
            "=1+1;ok",
        ],
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        assert win.load_csv_config(
            CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True),
            open_mode="normal",
        )
        _wait_idle(qtbot, win)

        # Put a non-ASCII char that fails strict ASCII encoding to test strict_encoding=False,
        # and keep "=1+1" in col 0 to test sanitize_formulas=True.
        snap = engine.current_snapshot
        snap2 = engine.set_cells([(0, snap.columns[1].col_id, "München")])
        win.table_model.apply_snapshot(snap2)

        win._active_export_template = CsvExportConfig(
            path=csv_path,
            encoding="ascii",
            delimiter=";",
            quote_char='"',
            line_terminator="\n",
            include_header=True,
            strict_encoding=False,
            sanitize_formulas=True,
        )

        assert win.save_current_file() is True
        _wait_idle(qtbot, win)

        saved = csv_path.read_text(encoding="ascii")
        lines = saved.splitlines()
        assert lines[0] == "expr;note"
        assert lines[1].startswith("'=1+1;")
        assert "M?nchen" in lines[1]

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_save_current_file_and_close_commit_open_cell_header_and_formula_bar_editors(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    csv_path = _write_csv(
        tmp_path / "editors.csv",
        [
            "name;city",
            "Alice;Berlin",
        ],
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.resize(800, 400)
        win.show()
        assert win.load_csv_config(
            CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True),
            open_mode="normal",
        )
        _wait_idle(qtbot, win)
        _wait_page0_cached(qtbot, win)
        view = win.table_view

        # (A) Uncommitted inline cell editor -> Ctrl+S commits and writes to disk
        idx00 = win.table_model.index(0, 0)
        view.setCurrentIndex(idx00)
        view.edit(idx00)
        assert view.state() == QAbstractItemView.State.EditingState
        cell_ed = view._delegate.active_editor
        assert isinstance(cell_ed, QLineEdit)
        cell_ed.setText("Alicia")
        assert win.save_current_file() is True
        _wait_idle(qtbot, win)
        assert view.state() != QAbstractItemView.State.EditingState
        assert "Alicia;Berlin" in csv_path.read_text(encoding="utf-8")

        # (B) Uncommitted inline header editor -> Ctrl+S commits and writes to disk
        assert view.start_header_edit(0) is True
        hdr_ed = view.header_row_bar.active_editor
        assert hdr_ed is not None
        hdr_ed.setText("FullName")
        assert win.save_current_file() is True
        _wait_idle(qtbot, win)
        assert not view.header_row_bar.is_editing
        lines = csv_path.read_text(encoding="utf-8").splitlines()
        assert lines[0] == "FullName;city"

        # (C) Uncommitted FormulaBar edit -> Ctrl+S commits and writes to disk
        view.clear_header_focus()
        idx01 = win.table_model.index(0, 1)
        view.setCurrentIndex(idx01)
        win._on_current_cell_changed(0, 1)
        win.formula_bar.input_edit.setText("Munich")
        assert win.save_current_file() is True
        _wait_idle(qtbot, win)
        assert "Alicia;Munich" in csv_path.read_text(encoding="utf-8")
        assert win.is_dirty is False

        # (D) closeEvent commits an uncommitted FormulaBar edit so is_dirty becomes True and prompts
        win._confirm_unsaved_on_close = True
        win.formula_bar.input_edit.setText("Hamburg")
        assert win.is_dirty is False  # not committed yet
        prompted: list[str] = []

        def _fake_exec(box: QMessageBox) -> int:
            prompted.append(box.windowTitle())
            return 0

        monkeypatch.setattr(QMessageBox, "exec", _fake_exec)
        assert win.close() is False
        assert len(prompted) == 1
        assert win.is_dirty is True
        page = engine.fetch_page(0, 1)
        assert page[engine.current_snapshot.columns[1].col_id][0] == "Hamburg"

        # (E) closeEvent commits an open inline cell editor on a clean document
        win.mark_clean()
        assert win.is_dirty is False
        _wait_page0_cached(qtbot, win)
        idx00 = win.table_model.index(0, 0)
        view.setCurrentIndex(idx00)
        view.edit(idx00)
        ed_close = view._delegate.active_editor
        assert isinstance(ed_close, QLineEdit)
        ed_close.setText("CloseCommittedCell")
        assert win.close() is False
        assert len(prompted) == 2
        assert win.is_dirty is True
        assert engine.fetch_page(0, 1)[engine.current_snapshot.columns[0].col_id][0] == (
            "CloseCommittedCell"
        )

        # (F) closeEvent commits an open inline header editor on a clean document
        win.mark_clean()
        assert win.is_dirty is False
        assert view.start_header_edit(0) is True
        hdr_close = view.header_row_bar.active_editor
        assert hdr_close is not None
        hdr_close.setText("CloseCommittedHeader")
        assert win.close() is False
        assert len(prompted) == 3
        assert win.is_dirty is True
        assert engine.current_snapshot.columns[0].name == "CloseCommittedHeader"

        win._confirm_unsaved_on_close = False
        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


# ---------------------------------------------------------------------------
# 3. > 32 KB QLineEdit truncation eliminated (FormulaBar, Cell & Header Editors)
# ---------------------------------------------------------------------------


def test_long_cells_over_32kb_not_truncated_in_editors_or_formula_bar(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    long_val = "A" * 50_000 + "_TAIL"
    long_hdr = "H" * 40_000 + "_END"
    csv_path = _write_csv(
        tmp_path / "long.csv",
        [
            f"{long_hdr};short",
            f"{long_val};x",
        ],
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.resize(800, 400)
        win.show()
        _wait_page0_cached(qtbot, win)

        view = win.table_view
        idx00 = win.table_model.index(0, 0)
        view.setCurrentIndex(idx00)
        win._on_current_cell_changed(0, 0)

        # FormulaBar preserves full 50,005 chars (> Qt's 32,767 default limit; loaded async via 53c)
        qtbot.waitUntil(
            lambda: len(win.formula_bar.input_edit.text()) == len(long_val),
            timeout=5000,
        )
        assert win.formula_bar.input_edit.text().endswith("_TAIL")
        win.formula_bar.input_edit.setText(long_val + "!")
        win.formula_bar.commit_requested.emit("fx", win.formula_bar.input_edit.text())
        page = engine.fetch_page(0, 1)
        assert page[snap.columns[0].col_id][0] == long_val + "!"

        # Inline cell editor preserves full > 50,000 chars (loaded async via 53c)
        view.edit(idx00)
        cell_ed = view._delegate.active_editor
        assert isinstance(cell_ed, QLineEdit)
        qtbot.waitUntil(lambda: len(cell_ed.text()) == len(long_val) + 1, timeout=5000)
        assert cell_ed.text().endswith("_TAIL!")
        cell_ed.setText(long_val + "!!")
        view.commit_active_editor()
        page2 = engine.fetch_page(0, 1)
        assert page2[snap.columns[0].col_id][0] == long_val + "!!"

        # Inline header editor preserves full > 40,000-char column name
        assert view.start_header_edit(0) is True
        hdr_ed = view.header_row_bar.active_editor
        assert hdr_ed is not None
        assert len(hdr_ed.text()) == len(long_hdr)
        assert hdr_ed.text().endswith("_END")
        hdr_ed.setText(long_hdr + "_OK")
        view.commit_active_editor()
        assert engine.current_snapshot.columns[0].name == long_hdr + "_OK"

        # Extreme oversized cell (> MAX_EDITOR_TEXT_LENGTH) cannot be silently truncated
        view.clear_header_focus()
        _wait_page0_cached(qtbot, win)
        monkeypatch.setattr(formula_bar, "MAX_EDITOR_TEXT_LENGTH", 100)
        monkeypatch.setattr(table_view, "MAX_EDITOR_TEXT_LENGTH", 100)
        monkeypatch.setattr(_header_row_bar, "MAX_EDITOR_TEXT_LENGTH", 100)
        win._on_current_cell_changed(0, 0)
        assert win.formula_bar.input_edit.isReadOnly() is True
        assert win.formula_bar.has_pending_edit() is False
        win.formula_bar._on_commit()
        assert engine.fetch_page(0, 1)[snap.columns[0].col_id][0] == long_val + "!!"

        view.edit(idx00)
        ed_over = view._delegate.active_editor
        assert isinstance(ed_over, QLineEdit)
        assert ed_over.isReadOnly() is True
        view.commit_active_editor()
        assert engine.fetch_page(0, 1)[snap.columns[0].col_id][0] == long_val + "!!"

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


# ---------------------------------------------------------------------------
# 4. Header Focus: Cut/Copy & Shortcuts never touch unrelated data cells
# ---------------------------------------------------------------------------


def test_header_focus_cut_copy_and_shortcuts_never_touch_data_cells(
    qtbot, tmp_path: Path
) -> None:
    csv_path = _write_csv(
        tmp_path / "hdr_focus.csv",
        [
            "name;city;score",
            "Alice;Berlin;10",
            "Bob;Munich;20",
        ],
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.resize(800, 400)
        win.show()
        _wait_page0_cached(qtbot, win)

        view = win.table_view
        # First focus a data cell so currentIndex() points to (0, 0) = "Alice"
        view.setCurrentIndex(win.table_model.index(0, 0))
        # Now move focus to header col 1 ("city")
        assert view.focus_header_cell(1) is True
        assert view.is_header_focused() is True
        assert view._selected_ranges() == []

        # Ctrl+C copies ONLY header cell "city"
        _send_key(view, Qt.Key.Key_C, mods=Qt.KeyboardModifier.ControlModifier)
        assert QApplication.clipboard().text().strip() == "city"

        # Ctrl+X cuts ONLY header cell "city", leaving data cell (0, 0) = "Alice" intact!
        _send_key(view, Qt.Key.Key_X, mods=Qt.KeyboardModifier.ControlModifier)
        assert QApplication.clipboard().text().strip() == "city"
        assert engine.current_snapshot.columns[1].name == ""
        page = engine.fetch_page(0, 2)
        c0, c1, c2 = (c.col_id for c in engine.current_snapshot.columns)
        assert page[c0] == ["Alice", "Bob"]
        assert page[c1] == ["Berlin", "Munich"]
        assert page[c2] == ["10", "20"]

        # Restore header via Undo
        win.perform_undo()
        assert engine.current_snapshot.columns[1].name == "city"
        assert view.focus_header_cell(1) is True

        # Data-grid shortcuts (Ctrl+-, Ctrl++, Ctrl+=, Ctrl+D, Ctrl+R) must be no-ops on header
        for key in (
            Qt.Key.Key_Minus,
            Qt.Key.Key_Plus,
            Qt.Key.Key_Equal,
            Qt.Key.Key_D,
            Qt.Key.Key_R,
        ):
            _send_key(view, key, mods=Qt.KeyboardModifier.ControlModifier)

        assert engine.current_snapshot.total_rows == 2
        assert engine.current_snapshot.visible_rows == 2
        page_after = engine.fetch_page(0, 2)
        assert page_after[c0] == ["Alice", "Bob"]
        assert page_after[c1] == ["Berlin", "Munich"]
        assert page_after[c2] == ["10", "20"]

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


# ---------------------------------------------------------------------------
# 5. demote_header_to_row: base row 0 under sort/filter + include_header=False + Undo
# ---------------------------------------------------------------------------


def test_engine_demote_header_to_row_places_at_base_row_0_under_sort_and_filter(
    tmp_path: Path,
) -> None:
    csv_path = _write_csv(
        tmp_path / "sort_filter.csv",
        [
            "city;amount",
            "Munich;30",
            "Berlin;10",
            "Hamburg;20",
        ],
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        # (A) Under active Sort
        snap0 = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        c_city, c_amt = snap0.columns[0].col_id, snap0.columns[1].col_id
        eng.apply_filters_and_sort([], [SortSpec(col_id=c_city, descending=False)])
        snap_dem = eng.demote_header_to_row()
        assert snap_dem.total_rows == 4
        assert snap_dem.visible_rows == 4
        # Visual row 0 is the demoted header
        assert eng.fetch_page(0, 1)[c_city][0] == "city"
        # Clearing sort reveals base row 0 is ALSO deterministically the demoted header!
        eng.apply_filters_and_sort([], [])
        page_base = eng.fetch_page(0, 4)
        assert page_base[c_city] == ["city", "Munich", "Berlin", "Hamburg"]
        assert page_base[c_amt] == ["amount", "30", "10", "20"]

        # (B) Under active Filter (row 0 filtered out; only "Hamburg" at base row 2 matches)
        snap0 = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        c_city, c_amt = snap0.columns[0].col_id, snap0.columns[1].col_id
        eng.apply_filters_and_sort(
            [FilterCondition(col_id=c_city, op="equals", value="Hamburg")], []
        )
        assert eng.current_snapshot.visible_rows == 1
        snap_dem_f = eng.demote_header_to_row()
        assert snap_dem_f.total_rows == 4
        assert snap_dem_f.visible_rows == 2
        assert eng.fetch_page(0, 2)[c_city] == ["city", "Hamburg"]
        # Clearing filter confirms base row 0 is the demoted header (NOT middle of file!)
        eng.apply_filters_and_sort([], [])
        page_base_f = eng.fetch_page(0, 4)
        assert page_base_f[c_city] == ["city", "Munich", "Berlin", "Hamburg"]

        # (C) Under active Filter that matches 0 rows
        snap0 = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        c_city = snap0.columns[0].col_id
        eng.apply_filters_and_sort(
            [FilterCondition(col_id=c_city, op="equals", value="NoMatch")], []
        )
        assert eng.current_snapshot.visible_rows == 0
        eng.demote_header_to_row()
        eng.apply_filters_and_sort([], [])
        assert eng.fetch_page(0, 4)[c_city] == ["city", "Munich", "Berlin", "Hamburg"]

        # (D) Under combined active Filter + Sort
        snap0 = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        c_city, c_amt = snap0.columns[0].col_id, snap0.columns[1].col_id
        eng.apply_filters_and_sort(
            [FilterCondition(col_id=c_city, op="not_equals", value="Munich")],
            [SortSpec(col_id=c_amt, descending=True)],
        )
        assert eng.current_snapshot.visible_rows == 2
        eng.demote_header_to_row()
        assert eng.fetch_page(0, 1)[c_city][0] == "city"
        eng.apply_filters_and_sort([], [])
        assert eng.fetch_page(0, 4)[c_city] == ["city", "Munich", "Berlin", "Hamburg"]


def test_ui_demote_header_ctrl_s_and_undo_header_mode_sync(qtbot, tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "demote_save.csv",
        [
            "name;city",
            "Alice;Berlin",
        ],
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        assert win.load_csv_config(
            CsvImportConfig(path=csv_path, delimiter=";", has_header=True, all_as_text=True),
            open_mode="normal",
        )
        _wait_idle(qtbot, win)
        _wait_page0_cached(qtbot, win)
        view = win.table_view

        assert view.has_header_mode is True
        assert win._active_export_template is not None
        assert win._active_export_template.include_header is True

        # Demote header -> sets has_header_mode=False & include_header=False
        assert view.demote_header_to_row() is True
        assert view.has_header_mode is False
        assert win._active_export_template.include_header is False

        # Ctrl+S saves WITHOUT writing fake generic headers ("Spalte_1;Spalte_2")
        assert win.save_current_file() is True
        _wait_idle(qtbot, win)
        assert csv_path.read_text(encoding="utf-8").splitlines() == [
            "name;city",
            "Alice;Berlin",
        ]

        # Undo restores has_header_mode=True & include_header=True; Redo restores False
        win.perform_undo()
        assert view.has_header_mode is True
        assert win._active_export_template.include_header is True
        assert [c.name for c in engine.current_snapshot.columns] == ["name", "city"]

        win.perform_redo()
        assert view.has_header_mode is False
        assert win._active_export_template.include_header is False

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


# ---------------------------------------------------------------------------
# 6. Context-menu rename_column_interactive on headerless CSV & Undo sync
# ---------------------------------------------------------------------------


def test_rename_column_interactive_on_headerless_csv_persists_and_undoes(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    csv_path = _write_csv(
        tmp_path / "no_header.csv",
        [
            "100;Alice",
            "200;Bob",
        ],
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        assert win.load_csv_config(
            CsvImportConfig(path=csv_path, delimiter=";", has_header=False, all_as_text=True),
            open_mode="normal",
        )
        _wait_idle(qtbot, win)
        _wait_page0_cached(qtbot, win)
        view = win.table_view

        assert view.has_header_mode is False
        assert win._active_export_template is not None
        assert win._active_export_template.include_header is False

        monkeypatch.setattr(QInputDialog, "getText", lambda *a, **kw: ("KundenID", True))
        view.rename_column_interactive(0)

        assert engine.current_snapshot.columns[0].name == "KundenID"
        assert view.has_header_mode is True
        assert win._active_export_template.include_header is True

        # Ctrl+S writes the newly created header line
        assert win.save_current_file() is True
        _wait_idle(qtbot, win)
        lines = csv_path.read_text(encoding="utf-8").splitlines()
        assert lines[0].startswith("KundenID;")
        assert lines[1] == "100;Alice"

        # Undo rolls back both header name and headerless mode/include_header
        win.perform_undo()
        assert view.has_header_mode is False
        assert win._active_export_template.include_header is False

        # Promote row 0 to header sets has_header_mode=True & include_header=True; Undo restores
        assert view.promote_row_to_header_at(0) is True
        assert view.has_header_mode is True
        assert win._active_export_template.include_header is True
        win.perform_undo()
        assert view.has_header_mode is False
        assert win._active_export_template.include_header is False

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


# ---------------------------------------------------------------------------
# 7. Header-focus paste_tsv: NUL-byte safety & 1-step atomic Undo for Header+Data
# ---------------------------------------------------------------------------


def test_header_paste_tsv_handles_nul_bytes_and_is_atomic_single_undo(
    qtbot, tmp_path: Path
) -> None:
    csv_path = _write_csv(
        tmp_path / "paste_hdr.csv",
        [
            "c1;c2",
            "old1;old2",
            "old3;old4",
        ],
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        assert win.load_csv_config(
            CsvImportConfig(path=csv_path, delimiter=";", has_header=True, all_as_text=True),
            open_mode="normal",
        )
        _wait_idle(qtbot, win)
        _wait_page0_cached(qtbot, win)
        view = win.table_view

        assert view.focus_header_cell(0) is True
        # Multi-row TSV with embedded NUL bytes in both header and data
        tsv_with_nul = "H\x001\tH2\nV\x001\tV2\nV3\tV4\n"
        assert view.paste_tsv(tsv_with_nul) is True

        snap_after = engine.current_snapshot
        assert [c.name for c in snap_after.columns] == ["H\ufffd1", "H2"]
        c0, c1 = snap_after.columns[0].col_id, snap_after.columns[1].col_id
        page = engine.fetch_page(0, 2)
        assert page[c0] == ["V\ufffd1", "V3"]
        assert page[c1] == ["V2", "V4"]

        # ONE single Undo step reverts BOTH data rows AND column headers!
        win.perform_undo()
        snap_undone = engine.current_snapshot
        assert [c.name for c in snap_undone.columns] == ["c1", "c2"]
        page_undone = engine.fetch_page(0, 2)
        assert page_undone[c0] == ["old1", "old3"]
        assert page_undone[c1] == ["old2", "old4"]
        assert not engine.can_undo()

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_header_paste_tsv_wider_than_table_names_materialized_columns(
    qtbot, tmp_path: Path
) -> None:
    """Multi-row header paste wider than existing columns must apply new header names too."""
    csv_path = _write_csv(tmp_path / "paste_wide.csv", ["A;B", "10;20"])
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        assert win.load_csv_config(
            CsvImportConfig(path=csv_path, delimiter=";", has_header=True, all_as_text=True),
            open_mode="normal",
        )
        _wait_idle(qtbot, win)
        _wait_page0_cached(qtbot, win)
        view = win.table_view

        assert view.focus_header_cell(0) is True
        assert view.paste_tsv("H1\tH2\tH3\tH4\n1\t2\t3\n") is True

        snap_after = engine.current_snapshot
        assert [c.name for c in snap_after.columns] == ["H1", "H2", "H3", "H4"]
        page = engine.fetch_page(0, 1)
        assert [page[c.col_id][0] for c in snap_after.columns] == ["1", "2", "3", None]

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_confirm_discard_before_open_and_new_commits_pending_formula_bar_edit(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    """Ctrl+O / Ctrl+N discard prompts must commit active editors before checking is_dirty."""
    from PySide6.QtWidgets import QMessageBox

    csv_path = _write_csv(tmp_path / "pending_edit.csv", ["A;B", "10;20"])
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        win = MainWindow(engine=engine, confirm_unsaved_on_close=True)
        qtbot.addWidget(win)
        assert win.load_csv_config(
            CsvImportConfig(path=csv_path, delimiter=";", has_header=True, all_as_text=True),
            open_mode="normal",
        )
        _wait_idle(qtbot, win)
        _wait_page0_cached(qtbot, win)

        win.table_view.setCurrentIndex(win.table_model.index(0, 0))
        win._on_current_cell_changed(0, 0)  # noqa: SLF001
        win.formula_bar.input_edit.setText("UNCOMMITTED")
        assert win.formula_bar.has_pending_edit() is True
        assert win.is_dirty is False

        prompted: list[str] = []

        def _fake_exec(self_box: QMessageBox) -> int:
            prompted.append(self_box.text())
            # clickedButton() stays None -> treated as Cancel (neither Save nor Discard)
            return int(QMessageBox.StandardButton.Cancel)

        monkeypatch.setattr(QMessageBox, "exec", _fake_exec)

        # Open check must commit the pending edit first and prompt instead of silent discard!
        assert win._confirm_discard_before_open(tmp_path / "other.csv") is False  # noqa: SLF001
        assert len(prompted) == 1
        assert win.is_dirty is True
        c0_id = engine.current_snapshot.columns[0].col_id
        assert engine.fetch_page(0, 1)[c0_id][0] == "UNCOMMITTED"

        # Same check for _confirm_discard_before_new starting from a clean state
        win.mark_clean()
        win.formula_bar.input_edit.setText("UNCOMMITTED_2")
        assert win.is_dirty is False
        assert win._confirm_discard_before_new() is False  # noqa: SLF001
        assert len(prompted) == 2
        assert win.is_dirty is True

        win._force_closing = True  # noqa: SLF001
        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_demote_header_on_new_document_sets_export_include_header_false(
    qtbot, tmp_path: Path
) -> None:
    """Demoting header on a new_document() must initialize export template include_header=False."""
    from csv_editor.ui.dialogs.export_dialog import ExportDialog

    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        win = MainWindow(
            engine=engine,
            confirm_unsaved_on_close=False,
            config_path=tmp_path / "cfg.json",
        )
        qtbot.addWidget(win)
        win.new_document(columns=["Name", "Age"], initial_rows=1)
        assert win.table_view.has_header_mode is True

        assert win.table_view.demote_header_to_row() is True
        assert win.table_view.has_header_mode is False
        assert win._active_export_template is not None  # noqa: SLF001
        assert win._active_export_template.include_header is False  # noqa: SLF001

        dlg = ExportDialog(
            default_path=tmp_path / "out.csv",
            has_active_filters=False,
            parent=win,
            initial_config=win._active_export_template,  # noqa: SLF001
            user_config=win._user_config,  # noqa: SLF001
            config_path=win._config_path,  # noqa: SLF001
        )
        assert dlg.get_config().include_header is False
        dlg.close()

        # Undo restores both table header mode and export template include_header=True
        win.perform_undo()
        assert win.table_view.has_header_mode is True
        assert win._active_export_template.include_header is True  # noqa: SLF001

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_snapshot_header_modes_fifo_eviction_preserves_undo_history(
    qtbot, tmp_path: Path
) -> None:
    """Exceeding 512 entries in _snapshot_header_modes must evict oldest FIFO, not clear()."""
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.new_document(columns=["A", "B"], initial_rows=2)

        # Pre-fill 512 older synthetic IDs so the very next snapshot exceeds 512
        for fake_id in range(1, 513):
            win._snapshot_header_modes[fake_id] = True  # noqa: SLF001
        orig_snap_id = id(engine.current_snapshot)
        win._snapshot_header_modes.pop(orig_snap_id, None)  # noqa: SLF001
        win._snapshot_header_modes[orig_snap_id] = True  # noqa: SLF001

        # Demote header (pushes snapshot #514 -> FIFO evicts oldest fake ID, keeps orig_snap_id!)
        assert win.table_view.demote_header_to_row() is True
        assert win.table_view.has_header_mode is False
        assert orig_snap_id in win._snapshot_header_modes  # noqa: SLF001
        assert len(win._snapshot_header_modes) <= 512  # noqa: SLF001

        win.perform_undo()
        assert win.table_view.has_header_mode is True

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)
