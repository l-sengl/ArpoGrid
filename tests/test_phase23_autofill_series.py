"""Tests for Phase 23: Calc-style Auto-Fill series (numbers, dates), Ctrl copy, and UI handle."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl
from PySide6.QtCore import QItemSelection, QItemSelectionModel, QPoint, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.dates import build_date_series_fn
from csv_editor.engine.recipe import RecipeRunner
from csv_editor.engine.types import OVERLAY_PROMOTION_THRESHOLD, CsvImportConfig
from csv_editor.ui.main_window import MainWindow


def _engine_with(
    tmp_path: Path,
    rows: list[str],
    header: str = "a",
    *,
    all_as_text: bool = True,
) -> tuple[CsvEngine, list[str]]:
    csv_file = tmp_path / "in.csv"
    csv_file.write_text(
        header + "\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    engine = CsvEngine(temp_root=tmp_path / "temp")
    snap = engine.load_csv(CsvImportConfig(path=csv_file, delimiter=";", all_as_text=all_as_text))
    return engine, [c.col_id for c in snap.columns]


def _col(engine: CsvEngine, cid: str, n: int) -> list[Any]:
    return engine.fetch_page(0, n, [cid])[cid]


# ---------------------------------------------------------------------------
# 1. Numeric Series (Single, Multi-Step, Upward, Typed Columns, Leading Zeros)
# ---------------------------------------------------------------------------


def test_single_number_counts_up_and_ctrl_copies(tmp_path: Path) -> None:
    engine, [cid] = _engine_with(tmp_path, ["1", "", "", ""])
    with engine:
        engine.auto_fill(slice(0, 1), slice(0, 4), [cid])
        assert [str(v) for v in _col(engine, cid, 4)] == ["1", "2", "3", "4"]
        engine.undo()
        engine.auto_fill(slice(0, 1), slice(0, 4), [cid], copy_only=True)
        assert [str(v) for v in _col(engine, cid, 4)] == ["1", "1", "1", "1"]


def test_number_series_float_steps_zero_negative_and_upward(tmp_path: Path) -> None:
    engine, [cid] = _engine_with(tmp_path, ["1.5", "", "", "10", "13", "", ""])
    with engine:
        engine.auto_fill(slice(0, 1), slice(0, 3), [cid])
        assert [float(v) for v in _col(engine, cid, 3)] == [1.5, 2.5, 3.5]
        engine.auto_fill(slice(3, 5), slice(3, 7), [cid])
        assert [float(v) for v in _col(engine, cid, 7)[3:]] == [10, 13, 16, 19]

    # Zero step (constant 5, 5 -> 5, 5, 5) & negative step (10, 8 -> 6, 4)
    sub = tmp_path / "steps"
    sub.mkdir()
    engine2, [c0, c1] = _engine_with(sub, ["5;10", "5;8", ";", ";"], header="z;neg")
    with engine2:
        engine2.auto_fill(slice(0, 2), slice(0, 4), [c0, c1])
        assert [int(float(v)) for v in _col(engine2, c0, 4)] == [5, 5, 5, 5]
        assert [int(float(v)) for v in _col(engine2, c1, 4)] == [10, 8, 6, 4]

    # Upward single-number fill: row 3 has "10", filling rows 0..3 yields 7, 8, 9, 10
    sub_up = tmp_path / "up"
    sub_up.mkdir()
    engine3, [cu] = _engine_with(sub_up, ["", "", "", "10"])
    with engine3:
        engine3.auto_fill(slice(3, 4), slice(0, 4), [cu])
        assert [int(float(v)) for v in _col(engine3, cu, 4)] == [7, 8, 9, 10]


def test_typed_int_and_float_columns_autofill_series(tmp_path: Path) -> None:
    engine, [c_int, c_flt] = _engine_with(
        tmp_path,
        ["10;1.5", ";", ";", ";"],
        header="qty;price",
        all_as_text=False,
    )
    with engine:
        snap = engine.current_snapshot
        assert snap.columns[0].dtype == pl.Int64()
        assert snap.columns[1].dtype == pl.Float64()

        engine.auto_fill(slice(0, 1), slice(0, 4), [c_int, c_flt])
        assert _col(engine, c_int, 4) == [10, 11, 12, 13]
        assert _col(engine, c_flt, 4) == [1.5, 2.5, 3.5, 4.5]

        engine.undo()
        engine.auto_fill(slice(0, 1), slice(0, 4), [c_int, c_flt], copy_only=True)
        assert _col(engine, c_int, 4) == [10, 10, 10, 10]
        assert _col(engine, c_flt, 4) == [1.5, 1.5, 1.5, 1.5]


def test_leading_zero_strings_keep_width(tmp_path: Path) -> None:
    engine, [cid] = _engine_with(tmp_path, ["00123", "", ""])
    with engine:
        engine.auto_fill(slice(0, 1), slice(0, 3), [cid])
        assert _col(engine, cid, 3) == ["00123", "00124", "00125"]


def test_equals_string_copied_literally_when_copy_only_true(tmp_path: Path) -> None:
    engine, [c_a, c_b] = _engine_with(
        tmp_path, ["10;", "20;", "30;"], header="a;b", all_as_text=False
    )
    with engine:
        engine.set_cells([(0, c_b, "=A1*2")])
        engine.auto_fill(slice(0, 1), slice(0, 3), [c_b], copy_only=True)
        assert _col(engine, c_b, 3) == ["=A1*2", "=A1*2", "=A1*2"]


# ---------------------------------------------------------------------------
# 2. Date Series (All Formats, Year Rollover, Weeks, Clamped Month-Ends)
# ---------------------------------------------------------------------------


def test_single_date_crosses_year_in_all_formats_and_upward(tmp_path: Path) -> None:
    cases = {
        "30.12.2025": ["30.12.2025", "31.12.2025", "01.01.2026", "02.01.2026"],
        "2025-12-30": ["2025-12-30", "2025-12-31", "2026-01-01", "2026-01-02"],
        "30/12/2025": ["30/12/2025", "31/12/2025", "01/01/2026", "02/01/2026"],
        "12/30/2025": ["12/30/2025", "12/31/2025", "01/01/2026", "01/02/2026"],
        "2025-12-30 08:15": [
            "2025-12-30 08:15",
            "2025-12-31 08:15",
            "2026-01-01 08:15",
            "2026-01-02 08:15",
        ],
    }
    for i, (src, expected) in enumerate(cases.items()):
        sub = tmp_path / f"c{i}"
        sub.mkdir()
        engine, [cid] = _engine_with(sub, [src, "", "", ""])
        with engine:
            engine.auto_fill(slice(0, 1), slice(0, 4), [cid])
            assert _col(engine, cid, 4) == expected
            engine.undo()
            engine.auto_fill(slice(0, 1), slice(0, 4), [cid], copy_only=True)
            assert _col(engine, cid, 4) == [src] * 4

    # Upward single-date fill across year boundary
    sub_up = tmp_path / "date_up"
    sub_up.mkdir()
    engine_up, [cid_up] = _engine_with(sub_up, ["", "", "01.01.2026"])
    with engine_up:
        engine_up.auto_fill(slice(2, 3), slice(0, 3), [cid_up])
        assert _col(engine_up, cid_up, 3) == ["30.12.2025", "31.12.2025", "01.01.2026"]


def test_two_dates_week_month_and_clamped_month_end_steps() -> None:
    week = build_date_series_fn(["01.01.2026", "08.01.2026"])
    assert week is not None
    assert [week(k) for k in range(4)] == ["01.01.2026", "08.01.2026", "15.01.2026", "22.01.2026"]

    month = build_date_series_fn(["01.01.2026", "01.02.2026"])
    assert month is not None
    assert [month(k) for k in range(4)] == ["01.01.2026", "01.02.2026", "01.03.2026", "01.04.2026"]

    # Clamped month-ends: 31.01. -> 28.02. -> 31.03. -> 30.04.
    clamp2 = build_date_series_fn(["31.01.2026", "28.02.2026"])
    assert clamp2 is not None
    assert [clamp2(k) for k in range(4)] == ["31.01.2026", "28.02.2026", "31.03.2026", "30.04.2026"]

    clamp3 = build_date_series_fn(["31.01.2026", "28.02.2026", "31.03.2026"])
    assert clamp3 is not None
    assert [clamp3(k) for k in range(4)] == ["31.01.2026", "28.02.2026", "31.03.2026", "30.04.2026"]

    # Leap year month-end clamping
    leap = build_date_series_fn(["31.01.2024", "29.02.2024"])
    assert leap is not None
    assert [leap(k) for k in range(4)] == ["31.01.2024", "29.02.2024", "31.03.2024", "30.04.2024"]

    # 31.10 -> 30.11 -> 31.12
    m2 = build_date_series_fn(["31.10.2026", "30.11.2026"])
    assert m2 is not None
    assert [m2(k) for k in range(3)] == ["31.10.2026", "30.11.2026", "31.12.2026"]

    # +2 month step & invalid/irregular inputs
    bi_month = build_date_series_fn(["31.01.2026", "31.03.2026"])
    assert bi_month is not None
    assert [bi_month(k) for k in range(3)] == ["31.01.2026", "31.03.2026", "31.05.2026"]
    assert build_date_series_fn(["31.01.2026", "31.02.2026"]) is None
    assert build_date_series_fn(["01.01.2026", "03.01.2026", "09.01.2026"]) is None
    assert build_date_series_fn(["hello"]) is None


# ---------------------------------------------------------------------------
# 3. Large Out-of-Core Streaming (> OVERLAY_PROMOTION_THRESHOLD) & Recipe
# ---------------------------------------------------------------------------


def test_large_number_and_date_series_stream_into_sidecar(tmp_path: Path) -> None:
    n = OVERLAY_PROMOTION_THRESHOLD + 20_000
    engine, [c_num, c_dt] = _engine_with(
        tmp_path,
        ["5;2026-01-01"] + [";"] * (n - 1),
        header="num;dt",
    )
    with engine:
        snap = engine.auto_fill(slice(0, 1), slice(0, n), [c_num, c_dt])
        # Both columns promoted to sidecar IPC files (not kept in EditOverlay)
        assert snap.columns[0].ipc_path is not None
        assert snap.columns[1].ipc_path is not None
        got_num = engine.fetch_page(n - 3, 3, [c_num])[c_num]
        assert [int(float(v)) for v in got_num] == [n + 2, n + 3, n + 4]
        got_dt = engine.fetch_page(0, 3, [c_dt])[c_dt]
        assert got_dt == ["2026-01-01", "2026-01-02", "2026-01-03"]
        # Row 365 is 2027-01-01 (2026 is not a leap year)
        assert engine.fetch_page(365, 1, [c_dt])[c_dt] == ["2027-01-01"]

        engine.undo()
        assert str(engine.fetch_page(1, 1, [c_num])[c_num][0] or "") == ""
        assert str(engine.fetch_page(1, 1, [c_dt])[c_dt][0] or "") == ""
        engine.redo()
        assert int(float(engine.fetch_page(10, 1, [c_num])[c_num][0])) == 15
        assert engine.fetch_page(10, 1, [c_dt])[c_dt] == ["2026-01-11"]


def test_recipe_persists_copy_only_true_and_false(tmp_path: Path) -> None:
    engine, [cid] = _engine_with(tmp_path, ["7", "", ""])
    with engine:
        engine.auto_fill(slice(0, 1), slice(0, 3), [cid], copy_only=True)
        recipe_copy = engine.get_active_recipe(name="fill_copy")
        engine.undo()
        engine.auto_fill(slice(0, 1), slice(0, 3), [cid], copy_only=False)
        recipe_series = engine.get_active_recipe(name="fill_series")

    steps_copy = [s for s in recipe_copy.steps if s.kind == "auto_fill"]
    assert steps_copy and steps_copy[0].params["copy_only"] is True

    src = tmp_path / "again.csv"
    src.write_text("a\n7\n\n\n", encoding="utf-8", newline="\n")

    out_copy = tmp_path / "out_copy.csv"
    RecipeRunner.run(recipe_copy, src, out_copy, temp_root=tmp_path / "rt_copy")
    lines_copy = out_copy.read_text(encoding="utf-8").splitlines()
    assert [x.strip('"') for x in lines_copy[1:4]] == ["7", "7", "7"]

    out_series = tmp_path / "out_series.csv"
    RecipeRunner.run(recipe_series, src, out_series, temp_root=tmp_path / "rt_series")
    lines_series = out_series.read_text(encoding="utf-8").splitlines()
    assert [x.strip('"') for x in lines_series[1:4]] == ["7", "8", "9"]


# ---------------------------------------------------------------------------
# 4. UI Fill-Handle Tests (Main Grid + Frozen View, with & without Ctrl)
# ---------------------------------------------------------------------------


def _mouse_evt(
    widget: Any,
    evt_type: QMouseEvent.Type,
    pos: QPoint,
    *,
    button: Qt.MouseButton = Qt.MouseButton.LeftButton,
    buttons: Qt.MouseButton = Qt.MouseButton.LeftButton,
    modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
) -> QMouseEvent:
    return QMouseEvent(
        evt_type,
        pos.toPointF(),
        widget.mapToGlobal(pos).toPointF(),
        button,
        buttons,
        modifiers,
    )


def _drag_fill_handle(
    view: Any,
    handle_pos: QPoint,
    target_pos: QPoint,
    *,
    ctrl: bool = False,
) -> None:
    mods = Qt.KeyboardModifier.ControlModifier if ctrl else Qt.KeyboardModifier.NoModifier
    view.mousePressEvent(
        _mouse_evt(view.viewport(), QMouseEvent.Type.MouseButtonPress, handle_pos, modifiers=mods)
    )
    view.mouseMoveEvent(
        _mouse_evt(view.viewport(), QMouseEvent.Type.MouseMove, target_pos, modifiers=mods)
    )
    view.mouseReleaseEvent(
        _mouse_evt(
            view.viewport(),
            QMouseEvent.Type.MouseButtonRelease,
            target_pos,
            buttons=Qt.MouseButton.NoButton,
            modifiers=mods,
        )
    )


def test_ui_fill_handle_drag_and_double_click_with_and_without_ctrl(
    qtbot: Any, tmp_path: Path
) -> None:
    csv_file = tmp_path / "ui_fill.csv"
    csv_file.write_text(
        "ref;num;datum\n"
        "R1;1;30.12.2025\n"
        "R2;;\n"
        "R3;;\n"
        "R4;;\n",
        encoding="utf-8",
        newline="\n",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.resize(900, 500)
        win.show()
        win.load_csv_config(CsvImportConfig(path=csv_file, delimiter=";", all_as_text=True))
        qtbot.waitUntil(
            lambda: win.table_model.snapshot is not None and not win._active_tasks,
            timeout=5000,
        )
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)

        view = win.table_view
        model = win.table_model
        snap = model.snapshot
        assert snap is not None
        c_num = snap.columns[1].col_id
        c_dt = snap.columns[2].col_id

        # 1. Drag fill handle on (0, 1) down to row 3 WITHOUT Ctrl -> series 1, 2, 3, 4
        sel_num = QItemSelection(model.index(0, 1), model.index(0, 1))
        view.selectionModel().select(sel_num, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        view.selectionModel().setCurrentIndex(
            model.index(0, 1), QItemSelectionModel.SelectionFlag.NoUpdate
        )
        QApplication.processEvents()
        handle = view.fill_handle_rect()
        assert handle.isValid()
        target_pt = view.visualRect(model.index(3, 1)).center()
        _drag_fill_handle(view, handle.center(), target_pt, ctrl=False)
        qtbot.waitUntil(lambda: not win._active_tasks, timeout=3000)
        assert [str(v) for v in _col(engine, c_num, 4)] == ["1", "2", "3", "4"]

        # 2. Undo, then drag WITH Ctrl -> copies "1", "1", "1", "1"
        win.perform_undo()
        QApplication.processEvents()
        view.selectionModel().select(sel_num, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        handle2 = view.fill_handle_rect()
        _drag_fill_handle(view, handle2.center(), target_pt, ctrl=True)
        qtbot.waitUntil(lambda: not win._active_tasks, timeout=3000)
        assert [str(v) for v in _col(engine, c_num, 4)] == ["1", "1", "1", "1"]

        # 3. Double-click fill handle on date cell (0, 2) WITHOUT Ctrl -> date series across year
        sel_dt = QItemSelection(model.index(0, 2), model.index(0, 2))
        view.selectionModel().select(sel_dt, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        QApplication.processEvents()
        dt_handle = view.fill_handle_rect()
        assert dt_handle.isValid()
        view.mouseDoubleClickEvent(
            _mouse_evt(
                view.viewport(),
                QMouseEvent.Type.MouseButtonDblClick,
                dt_handle.center(),
                modifiers=Qt.KeyboardModifier.NoModifier,
            )
        )
        qtbot.waitUntil(lambda: not win._active_tasks, timeout=3000)
        assert _col(engine, c_dt, 4) == [
            "30.12.2025",
            "31.12.2025",
            "01.01.2026",
            "02.01.2026",
        ]

        # 4. Undo, then double-click WITH Ctrl -> copies date unchanged
        win.perform_undo()
        QApplication.processEvents()
        view.selectionModel().select(sel_dt, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        dt_handle2 = view.fill_handle_rect()
        view.mouseDoubleClickEvent(
            _mouse_evt(
                view.viewport(),
                QMouseEvent.Type.MouseButtonDblClick,
                dt_handle2.center(),
                modifiers=Qt.KeyboardModifier.ControlModifier,
            )
        )
        qtbot.waitUntil(lambda: not win._active_tasks, timeout=3000)
        assert _col(engine, c_dt, 4) == ["30.12.2025"] * 4


def test_ui_frozen_view_fill_handle_respects_ctrl_modifier(qtbot: Any, tmp_path: Path) -> None:
    csv_file = tmp_path / "frozen_fill.csv"
    csv_file.write_text("n;b\n10;x\n;y\n;z\n", encoding="utf-8", newline="\n")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.resize(900, 400)
        win.show()
        win.load_csv_config(CsvImportConfig(path=csv_file, delimiter=";", all_as_text=True))
        qtbot.waitUntil(
            lambda: win.table_model.snapshot is not None and not win._active_tasks,
            timeout=5000,
        )
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)

        view = win.table_view
        model = win.table_model
        snap = model.snapshot
        assert snap is not None
        c0 = snap.columns[0].col_id

        # Freeze first column and drag the fill handle inside the frozen overlay view
        view.freeze_columns(1)
        QApplication.processEvents()
        sel = QItemSelection(model.index(0, 0), model.index(0, 0))
        view.selectionModel().select(sel, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        QApplication.processEvents()

        fv = view.frozen_view
        fhandle = view.frozen_fill_handle_rect()
        assert fhandle.isValid()
        target_pt = fv.visualRect(model.index(2, 0)).center()

        # Without Ctrl -> 10, 11, 12
        _drag_fill_handle(fv, fhandle.center(), target_pt, ctrl=False)
        qtbot.waitUntil(lambda: not win._active_tasks, timeout=3000)
        assert [str(v) for v in _col(engine, c0, 3)] == ["10", "11", "12"]

        # Undo, then with Ctrl -> 10, 10, 10
        win.perform_undo()
        QApplication.processEvents()
        view.selectionModel().select(sel, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        fhandle2 = view.frozen_fill_handle_rect()
        _drag_fill_handle(fv, fhandle2.center(), target_pt, ctrl=True)
        qtbot.waitUntil(lambda: not win._active_tasks, timeout=3000)
        assert [str(v) for v in _col(engine, c0, 3)] == ["10", "10", "10"]
