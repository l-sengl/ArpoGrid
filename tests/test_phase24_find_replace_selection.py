"""Tests for Phase 24: Find & Replace "Nur Auswahl" and file toolbar icons."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QItemSelection, QItemSelectionModel
from PySide6.QtWidgets import QApplication, QToolButton

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import (
    OVERLAY_PROMOTION_THRESHOLD,
    CsvImportConfig,
    FilterCondition,
    SortSpec,
)
from csv_editor.ui.main_window import MainWindow


def _engine(tmp_path: Path, n: int = 20) -> tuple[CsvEngine, list[str]]:
    p = tmp_path / "in.csv"
    lines = ["a;b;c"] + [f"x{i};x{i};x{i}" for i in range(n)]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    eng = CsvEngine(temp_root=tmp_path / "temp")
    snap = eng.load_csv(CsvImportConfig(path=p, delimiter=";", all_as_text=True))
    return eng, [c.col_id for c in snap.columns]


def _col(eng: CsvEngine, cid: str, n: int) -> list[Any]:
    return eng.fetch_page(0, n, [cid])[cid]


# ---------------------------------------------------------------------------
# 1. Engine Search & Replace in Selection (Small Overlay Path)
# ---------------------------------------------------------------------------


def test_find_next_only_inside_selection_with_wrap(tmp_path: Path) -> None:
    eng, (a, b, c) = _engine(tmp_path)
    with eng:
        blocks = [(slice(5, 8), [b]), (slice(12, 14), [c])]
        assert eng.find_next("x", 0, 0, selection_blocks=blocks) == (5, b)
        assert eng.find_next("x", 5, 2, selection_blocks=blocks) == (6, b)
        assert eng.find_next("x", 9, 0, selection_blocks=blocks) == (12, c)
        # Wrap-around back to the first selected cell
        assert eng.find_next("x", 13, 3, selection_blocks=blocks) == (5, b)
        assert eng.find_next("x1", 0, 0, selection_blocks=[(slice(0, 1), [a])]) is None
        assert eng.find_next("x", 0, 0, selection_blocks=[]) is None


def test_replace_only_selection_disjoint_undo_redo_and_recipe_policy(tmp_path: Path) -> None:
    eng, (a, b, c) = _engine(tmp_path)
    with eng:
        _snap, n = eng.replace_all(
            "x", "Y", selection_blocks=[(slice(0, 2), [a, b]), (slice(10, 11), [c])]
        )
        assert n == 5
        assert _col(eng, a, 3) == ["Y0", "Y1", "x2"]
        assert _col(eng, b, 3) == ["Y0", "Y1", "x2"]
        assert _col(eng, c, 12)[10] == "Y10"
        assert _col(eng, c, 12)[0] == "x0"
        assert _col(eng, c, 12)[11] == "x11"
        # Selection-only replace is row-position dependent -> not recorded as global RecipeStep
        assert all(s.kind != "find_replace" for s in eng.get_active_recipe().steps)

        eng.undo()
        assert _col(eng, a, 2) == ["x0", "x1"]
        assert _col(eng, c, 12)[10] == "x10"
        eng.redo()
        assert _col(eng, a, 2) == ["Y0", "Y1"]
        assert _col(eng, c, 12)[10] == "Y10"


def test_replace_selection_noop_does_not_push_undo_snapshot(tmp_path: Path) -> None:
    eng, (a, _b, _c) = _engine(tmp_path, 5)
    with eng:
        snap0 = eng.current_snapshot
        snap1, n = eng.replace_all("x", "x", selection_blocks=[(slice(0, 3), [a])])
        assert n == 0
        assert snap1 is snap0
        assert not eng.can_undo()


def test_replace_selection_regex_groups_case_and_literal_dollar(tmp_path: Path) -> None:
    eng, (a, b, _c) = _engine(tmp_path, 4)
    with eng:
        _snap, n = eng.replace_all(
            r"X(\d)", "<$1>", regex=True, selection_blocks=[(slice(1, 3), [a])]
        )
        assert n == 2
        assert _col(eng, a, 4) == ["x0", "<1>", "<2>", "x3"]
        _snap, n = eng.replace_all(
            "x", "X", case_sensitive=True, selection_blocks=[(slice(0, 1), [a])]
        )
        assert n == 1 and _col(eng, a, 1) == ["X0"]

        # Literal replacement containing "$1" in non-regex case-insensitive mode must stay literal
        _snap, n = eng.replace_all(
            "X", "$1", regex=False, case_sensitive=False, selection_blocks=[(slice(0, 2), [b])]
        )
        assert n == 2
        assert _col(eng, b, 4) == ["$10", "$11", "x2", "x3"]


def test_replace_selection_respects_active_filter_and_sort(tmp_path: Path) -> None:
    p = tmp_path / "filter_sort.csv"
    p.write_text(
        "grp;val\n"
        "A;x0\n"
        "B;x1\n"
        "A;x2\n"
        "B;x3\n"
        "A;x4\n",
        encoding="utf-8",
        newline="\n",
    )
    with CsvEngine(temp_root=tmp_path / "temp") as eng:
        snap0 = eng.load_csv(CsvImportConfig(path=p, delimiter=";", all_as_text=True))
        c_grp, c_val = snap0.columns[0].col_id, snap0.columns[1].col_id

        # Filter to grp == "A" (3 visible rows: x0, x2, x4) and sort descending -> [x4, x2, x0]
        eng.apply_filters_and_sort(
            [FilterCondition(col_id=c_grp, op="equals", value="A")],
            [SortSpec(col_id=c_val, descending=True)],
        )
        assert _col(eng, c_val, 3) == ["x4", "x2", "x0"]

        # Find inside visual rows [0..2) -> only x4 and x2 are reachable
        assert eng.find_next("x0", 0, 0, selection_blocks=[(slice(0, 2), [c_val])]) is None
        assert eng.find_next("x2", 0, 0, selection_blocks=[(slice(0, 2), [c_val])]) == (1, c_val)

        # Replace only visual rows [0..2) (x4, x2) -> x0 (unselected visible) and x1, x3 (hidden)
        # MUST remain untouched!
        _snap, n = eng.replace_all("x", "Z", selection_blocks=[(slice(0, 2), [c_val])])
        assert n == 2
        assert _col(eng, c_val, 3) == ["Z4", "Z2", "x0"]

        # Clear filter & sort and verify hidden rows were untouched
        eng.apply_filters_and_sort([], [])
        assert _col(eng, c_val, 5) == ["x0", "x1", "Z2", "x3", "Z4"]

        # Undo clear-filter, then undo replace -> original filtered view restored
        eng.undo()
        eng.undo()
        assert _col(eng, c_val, 3) == ["x4", "x2", "x0"]


def test_replace_selection_overlay_inserted_rows_and_undo(
    tmp_path: Path,
) -> None:
    p = tmp_path / "formula_ins.csv"
    p.write_text("a;b\n10;x0\n20;x1\n30;x2\n", encoding="utf-8", newline="\n")
    with CsvEngine(temp_root=tmp_path / "temp") as eng:
        snap0 = eng.load_csv(CsvImportConfig(path=p, delimiter=";", all_as_text=True))
        _c_a, c_b = snap0.columns[0].col_id, snap0.columns[1].col_id

        # Put values in rows 0 and 2, and append an inserted row (INSERTED_ROW_BIT) at row 3
        eng.set_cells([(0, c_b, "100"), (2, c_b, "300")])
        assert _col(eng, c_b, 3) == ["100", "x1", "300"]

        eng.materialize_and_set_cells([(3, 1, "100_ins")])
        assert _col(eng, c_b, 4) == ["100", "x1", "300", "100_ins"]

        # Replace "100" -> "999" ONLY in rows 0 and 3 (disjoint); row 2 stays intact!
        _snap, n = eng.replace_all(
            "100",
            "999",
            selection_blocks=[(slice(0, 1), [c_b]), (slice(3, 4), [c_b])],
        )
        assert n == 2
        assert _col(eng, c_b, 4) == ["999", "x1", "300", "999_ins"]

        # Undo restores row 0 and inserted row's previous value
        eng.undo()
        assert _col(eng, c_b, 4) == ["100", "x1", "300", "100_ins"]


# ---------------------------------------------------------------------------
# 2. Large Out-of-Core Streaming Path (> OVERLAY_PROMOTION_THRESHOLD)
# ---------------------------------------------------------------------------


def test_replace_large_selection_streams_sidecar_with_mask_formulas_and_undo(
    tmp_path: Path,
) -> None:
    n = OVERLAY_PROMOTION_THRESHOLD + 20_000
    p = tmp_path / "large_sel.csv"
    lines = ["val"] + [f"item_{i}" for i in range(n)]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="eco") as eng:
        snap0 = eng.load_csv(CsvImportConfig(path=p, delimiter=";", all_as_text=True))
        cid = snap0.columns[0].col_id
        orig_ipc = snap0.columns[0].ipc_path

        # Place two overlay edits: one outside selection (row 5), one inside selection (row 1_005)
        eng.set_cells([(5, cid, "item_f5"), (1_005, cid, "item_f1005")])

        # Select middle 118,000 rows (> OVERLAY_PROMOTION_THRESHOLD), leaving head & tail unselected
        sel = [(slice(1_000, n - 1_000), [cid])]
        snap1, count = eng.replace_all(
            "ITEM_",
            "$OK_",
            regex=False,
            case_sensitive=False,
            selection_blocks=sel,
        )
        assert count == n - 2_000
        # Streamed directly into a brand-new sidecar IPC file with zero leftover physical overlay
        assert snap1.columns[0].ipc_path is not None
        assert snap1.columns[0].ipc_path != orig_ipc
        assert eng._get_overlay_for(snap1).col_edit_count(cid) == 0  # noqa: SLF001

        # Head & tail remain untouched; selected middle replaced (including literal "$OK_")
        assert eng.fetch_page(0, 2, [cid])[cid] == ["item_0", "item_1"]
        assert eng.fetch_page(5, 1, [cid])[cid] == ["item_f5"]
        assert eng.fetch_page(999, 3, [cid])[cid] == ["item_999", "$OK_1000", "$OK_1001"]
        assert eng.fetch_page(1_005, 1, [cid])[cid] == ["$OK_f1005"]
        assert eng.fetch_page(n - 1_001, 3, [cid])[cid] == [
            f"$OK_{n - 1_001}",
            f"item_{n - 1_000}",
            f"item_{n - 999}",
        ]

        # No-op replace on large selection creates no sidecar and pushes no Undo snapshot
        undo_depth_before = len(eng._undo_stack)  # noqa: SLF001
        snap_noop, noop_cnt = eng.replace_all(
            "$OK_", "$OK_", regex=False, case_sensitive=True, selection_blocks=sel
        )
        assert noop_cnt == 0
        assert snap_noop is snap1
        assert len(eng._undo_stack) == undo_depth_before  # noqa: SLF001

        # O(1) Undo / Redo works cleanly
        eng.undo()
        assert eng.fetch_page(1_000, 1, [cid])[cid] == ["item_1000"]
        assert eng.fetch_page(1_005, 1, [cid])[cid] == ["item_f1005"]
        eng.redo()
        assert eng.fetch_page(1_000, 1, [cid])[cid] == ["$OK_1000"]


# ---------------------------------------------------------------------------
# 3. UI Integration Tests (Dialog, Phantom/Hidden Guards, Read-Only, Toolbar)
# ---------------------------------------------------------------------------


def _setup_window(
    qtbot: Any,
    tmp_path: Path,
    *,
    open_mode: str = "normal",
) -> MainWindow:
    p = tmp_path / "w.csv"
    p.write_text(
        "a;b\n" + "\n".join(f"x{i};x{i}" for i in range(10)) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    engine = CsvEngine(temp_root=tmp_path / "temp")
    win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
    qtbot.addWidget(win)
    win.load_csv_config(
        CsvImportConfig(path=p, delimiter=";", all_as_text=True),
        open_mode=open_mode,  # type: ignore[arg-type]
    )
    qtbot.waitUntil(
        lambda: win.table_model.snapshot is not None and not win._active_tasks,
        timeout=5000,
    )
    return win


def test_dialog_auto_selection_only_selection_kept_and_exact_values(
    qtbot: Any, tmp_path: Path
) -> None:
    win = _setup_window(qtbot, tmp_path)
    view = win._table_view
    model = view.model()
    snap = win.table_model.snapshot
    assert snap is not None
    c_a, c_b = snap.columns[0].col_id, snap.columns[1].col_id

    sel = QItemSelection(model.index(2, 0), model.index(4, 1))
    view.selectionModel().select(sel, QItemSelectionModel.SelectionFlag.ClearAndSelect)
    view.selectionModel().setCurrentIndex(
        model.index(2, 0), QItemSelectionModel.SelectionFlag.NoUpdate
    )
    win.open_replace_dialog()
    dlg = win._find_dialog
    assert dlg is not None
    assert dlg.is_selection_only() and not dlg.scope_combo.isEnabled()

    dlg.find_edit.setText("x")
    dlg.find_next_btn.click()
    qtbot.waitUntil(lambda: view.currentIndex().isValid(), timeout=3000)
    assert 2 <= view.currentIndex().row() <= 4
    assert len(view.get_selection_blocks()) == 1  # selection preserved

    dlg.replace_edit.setText("Q")
    dlg.replace_all_btn.click()
    qtbot.waitUntil(lambda: "ersetzt" in dlg.status_label.text(), timeout=5000)
    assert "6 Vorkommen" in dlg.status_label.text()
    # Verify exact values inside (rows 2..4) and outside (rows 0..1, 5..9) the selection
    assert _col(win._engine, c_a, 6) == ["x0", "x1", "Q2", "Q3", "Q4", "x5"]
    assert _col(win._engine, c_b, 6) == ["x0", "x1", "Q2", "Q3", "Q4", "x5"]
    dlg.close()

    view.clearSelection()
    view.selectionModel().setCurrentIndex(
        model.index(0, 0), QItemSelectionModel.SelectionFlag.NoUpdate
    )
    win.open_find_dialog()
    assert not dlg.is_selection_only() and dlg.scope_combo.isEnabled()


def test_ui_selection_blocks_excludes_phantom_cells_and_hidden_columns(
    qtbot: Any, tmp_path: Path
) -> None:
    win = _setup_window(qtbot, tmp_path)
    view = win.table_view
    model = win.table_model
    snap = model.snapshot
    assert snap is not None
    c_a, c_b = snap.columns[0].col_id, snap.columns[1].col_id

    # 1. Phantom-only selection -> empty blocks + clear status message in FindReplaceDialog
    phantom_sel = QItemSelection(model.index(11, 3), model.index(13, 5))
    view.selectionModel().select(phantom_sel, QItemSelectionModel.SelectionFlag.ClearAndSelect)
    assert view.get_selection_blocks() == []

    win.open_replace_dialog()
    dlg = win._find_dialog
    assert dlg is not None
    dlg.set_selection_only(True)
    dlg.find_edit.setText("x")
    dlg.find_next_btn.click()
    assert dlg.status_label.text() == "Keine gültigen Zellen ausgewählt."
    dlg.replace_edit.setText("Z")
    dlg.replace_all_btn.click()
    assert dlg.status_label.text() == "Keine gültigen Zellen ausgewählt."
    dlg.close()

    # 2. Mixed real + phantom selection -> clipped cleanly to real bounds (rows 8..9, cols a..b)
    mixed_sel = QItemSelection(model.index(8, 0), model.index(14, 4))
    view.selectionModel().select(mixed_sel, QItemSelectionModel.SelectionFlag.ClearAndSelect)
    assert view.get_selection_blocks() == [(slice(8, 10), [c_a, c_b])]

    # 3. Hidden column is excluded from get_selection_blocks()
    view.setColumnHidden(0, True)
    QApplication.processEvents()
    assert view.get_selection_blocks() == [(slice(8, 10), [c_b])]


def test_ui_replace_in_selection_blocked_in_read_only_mode(
    qtbot: Any, tmp_path: Path
) -> None:
    win = _setup_window(qtbot, tmp_path, open_mode="read_only")
    view = win.table_view
    model = win.table_model
    snap = model.snapshot
    assert snap is not None
    c_a = snap.columns[0].col_id

    sel = QItemSelection(model.index(0, 0), model.index(2, 1))
    view.selectionModel().select(sel, QItemSelectionModel.SelectionFlag.ClearAndSelect)
    win.open_replace_dialog()
    dlg = win._find_dialog
    assert dlg is not None
    assert dlg.is_selection_only()

    dlg.find_edit.setText("x")
    dlg.replace_edit.setText("NOPE")
    dlg.replace_all_btn.click()
    QApplication.processEvents()
    assert "Schreibgeschützt" in dlg.status_label.text()
    assert _col(win._engine, c_a, 3) == ["x0", "x1", "x2"]
    assert not win._engine.can_undo()


def test_file_toolbar_icon_only_buttons(qtbot: Any, tmp_path: Path) -> None:
    win = _setup_window(qtbot, tmp_path)
    tips = {
        win.action_open: "Öffnen (Strg+O)",
        win.action_save: "Speichern (Strg+S)",
        win.action_export: "Speichern unter / Exportieren (Strg+Umschalt+S)",
    }
    for act, tip in tips.items():
        assert not act.icon().isNull()
        assert act.toolTip() == tip
        btn = win.main_toolbar.widgetForAction(act)
        assert isinstance(btn, QToolButton)
        assert btn.toolButtonStyle().name == "ToolButtonIconOnly"
    assert win.action_open.text() == "Öffnen..."
    assert win.action_save.text() == "Speichern"
    assert win.action_export.text() == "Speichern unter"
