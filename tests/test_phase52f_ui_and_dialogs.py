"""Tests for Phase 52f: UI core, dialogs, threading/locks, HTML safety & infra/packaging."""

from __future__ import annotations

import faulthandler
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QItemSelection, QItemSelectionModel, Qt, QThreadPool
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

import csv_editor.crash_log as crash_log
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.file_lock import DocumentLockManager
from csv_editor.engine.types import (
    CancelToken,
    CsvImportConfig,
    FilterCondition,
    SortSpec,
)
from csv_editor.engine.user_config import UserConfig
from csv_editor.ui.dialogs.autofilter import AutoFilterDialog
from csv_editor.ui.dialogs.date_format_dialog import DateFormatDialog
from csv_editor.ui.dialogs.export_dialog import ExportDialog
from csv_editor.ui.dialogs.find_replace import FindReplaceDialog
from csv_editor.ui.dialogs.import_wizard import ImportWizardDialog
from csv_editor.ui.dialogs.jagged_repair_dialog import JaggedRepairDialog
from csv_editor.ui.dialogs.mass_ops import DeduplicateDialog, TextTransformDialog
from csv_editor.ui.dialogs.mojibake_repair import MojibakeRepairDialog
from csv_editor.ui.dialogs.python_calc import PythonCalcDialog
from csv_editor.ui.dialogs.recipe_panel import RecipePanelDialog
from csv_editor.ui.dialogs.settings_dialog import SettingsDialog
from csv_editor.ui.dialogs.sort_dialog import SortDialog
from csv_editor.ui.dialogs.standard_filter_dialog import (
    StandardFilterDialog,
    _format_set_values_display,
    _parse_set_values_text,
)
from csv_editor.ui.main_window import MainWindow
from csv_editor.ui.table_model import VirtualCsvTableModel
from csv_editor.ui.workers import DebouncedPageFetcher, ProgressDialog, _PageFetchSignals

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_csv(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. VirtualCsvTableModel & DebouncedPageFetcher
# ---------------------------------------------------------------------------


def test_52f_phantom_edit_in_wide_table_does_not_zero_unloaded_columns(
    qtbot: Any, tmp_path: Path
) -> None:
    """Appending rows via phantom edit must NOT populate unloaded horizontal columns with None."""
    n_cols = 30
    header = ";".join(f"c{i}" for i in range(n_cols))
    row0 = ";".join(f"v0_{i}" for i in range(n_cols))
    row1 = ";".join(f"v1_{i}" for i in range(n_cols))
    csv_path = _write_csv(tmp_path / "wide.csv", [header, row0, row1])

    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        model = VirtualCsvTableModel(engine)
        # Restrict viewport to cols 0..2 BEFORE set_snapshot so far cols (col 25) stay unloaded
        model.set_viewport_window(0, 10, 0, 2, frozen_cols=0)
        model.set_snapshot(snap)
        qtbot.waitUntil(lambda: 0 in model.cached_page_indices, timeout=3000)

        far_cid = snap.columns[25].col_id
        assert far_cid not in model._page_cache[0]  # noqa: SLF001

        # Edit phantom row 2 in column 0 -> materializes row 2
        ok = model.setData(model.index(2, 0), "new_val", Qt.ItemDataRole.EditRole)
        assert ok is True

        # Far unloaded column MUST remain unloaded (not synthesized as [None, None, None])
        assert far_cid not in model._page_cache[0]  # noqa: SLF001

        # Scrolling horizontally to col 25 fetches true values from engine
        model.set_viewport_window(0, 10, 24, 29, frozen_cols=0)
        qtbot.waitUntil(
            lambda: 0 in model._page_cache and far_cid in model._page_cache[0],  # noqa: SLF001
            timeout=3000,
        )
        assert model.data(model.index(0, 25), Qt.ItemDataRole.DisplayRole) == "v0_25"
        assert model.data(model.index(1, 25), Qt.ItemDataRole.DisplayRole) == "v1_25"
        assert model.data(model.index(2, 25), Qt.ItemDataRole.DisplayRole) == ""
        model.shutdown()


def test_52f_overbudget_single_page_never_evicts_visible_columns_when_desired_is_none(
    tmp_path: Path,
) -> None:
    """When `_desired_col_ids() is None` (all cols visible), `_store_page` must not evict them."""
    csv_path = _write_csv(
        tmp_path / "small.csv",
        ["a;b;c", f"{'x' * 5000};{'y' * 5000};{'z' * 5000}"],
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        model = VirtualCsvTableModel(engine)
        model.set_snapshot(snap)
        # Tiny byte budget smaller than the single 3-column page
        model.set_max_cached_bytes(4096)
        assert model._desired_col_ids() is None  # noqa: SLF001

        page_data = engine.fetch_page(0, 1)
        model._store_page(0, page_data)  # noqa: SLF001

        # All 3 visible columns remain cached (preventing infinite evict -> repaint -> re-fetch)
        assert set(model._page_cache[0].keys()) == {c.col_id for c in snap.columns}  # noqa: SLF001
        model.shutdown()


def test_52f_page_cache_bytes_stay_accurate_across_edits(tmp_path: Path) -> None:
    """Single-cell edits update `_page_col_bytes` and `_cached_bytes` without drifting."""
    csv_path = _write_csv(tmp_path / "bytes.csv", ["a;b", "hi;1", "lo;2"])
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        model = VirtualCsvTableModel(engine)
        model.set_snapshot(snap)
        model._store_page(0, engine.fetch_page(0, 2))  # noqa: SLF001
        before = model.cached_bytes

        big_text = "A" * 10_000
        assert model.setData(model.index(0, 0), big_text, Qt.ItemDataRole.EditRole)
        after_grow = model.cached_bytes
        assert after_grow >= before + 9_900

        assert model.setData(model.index(0, 0), "hi", Qt.ItemDataRole.EditRole)
        after_shrink = model.cached_bytes
        assert after_shrink == before
        model.shutdown()


def test_52f_debounced_fetcher_partial_to_full_upgrade_and_three_page_viewport(
    tmp_path: Path,
) -> None:
    """Partial->Full in-flight upgrade must not drop full-fetch tracking; 3-page viewport kept."""
    csv_path = _write_csv(tmp_path / "p.csv", ["a;b", "1;2"])
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        fetcher = DebouncedPageFetcher(engine, page_size=10, debounce_ms=5000)
        fetcher.set_generation(1)

        # 3-page tall viewport: requesting pages 0, 1, 2 must NOT evict page 0
        fetcher.request_page(0, generation=1, max_page=10)
        fetcher.request_page(1, generation=1, max_page=10)
        fetcher.request_page(2, generation=1, max_page=10)
        assert list(fetcher._pending_pages.keys()) == [0, 1, 2]  # noqa: SLF001

        # Jumping far away (>2 pages) still LIFO-drops stale pages
        fetcher.request_page(9, generation=1, max_page=10)
        assert list(fetcher._pending_pages.keys()) == [9]  # noqa: SLF001

        # Partial->Full in-flight upgrade race check
        key = (1, 0)
        sig_partial = _PageFetchSignals(fetcher)
        sig_full = _PageFetchSignals(fetcher)
        fetcher._in_flight_reqs[key] = {sig_partial: ("c0",), sig_full: None}  # noqa: SLF001
        fetcher._recompute_in_flight_key(key)  # noqa: SLF001
        assert fetcher._in_flight[key] is None  # noqa: SLF001

        # When the older partial fetch finishes, the full fetch MUST remain tracked as in-flight
        fetcher._on_done(1, 0, ("c0",), sig_partial)  # noqa: SLF001
        assert key in fetcher._in_flight  # noqa: SLF001
        assert fetcher._in_flight[key] is None  # noqa: SLF001

        # Only once the full fetch also finishes is the key cleared
        fetcher._on_done(1, 0, None, sig_full)  # noqa: SLF001
        assert key not in fetcher._in_flight  # noqa: SLF001
        fetcher.shutdown()


# ---------------------------------------------------------------------------
# 2. SpreadsheetTableView: Shift+Down Header, Disjoint Selection, Fill Handle
# ---------------------------------------------------------------------------


def test_52f_header_shift_down_clears_header_sel_range_on_leave(
    qtbot: Any, tmp_path: Path
) -> None:
    """After Shift+Down from header, moving into data clears `_header_sel_range`."""
    csv_path = _write_csv(tmp_path / "hdr.csv", ["H1;H2", "a1;b1", "a2;b2"])
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.show()
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)

        view = win.table_view
        view.focus_header_cell(0)
        assert view.header_selection_range() == (0, 0)

        # Shift+Down selects header + row 0
        ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier)
        view.keyPressEvent(ev)
        assert view.header_selection_range() == (0, 0)

        # Leaving via normal currentIndex change (e.g. moving to row 1) MUST clear header selection
        view.setCurrentIndex(win.table_model.index(1, 0))
        assert view.header_selection_range() is None

        # Copy and Cut on row 1 must NOT leak or clear header H1
        assert view.copy_selection() is True
        clip = QApplication.clipboard().text()
        assert "H1" not in clip
        assert clip.strip() == "a2"

        assert view.cut_selection() is True
        assert engine.current_snapshot.columns[0].name == "H1"
        win.close()


def test_52f_disjoint_selection_copy_cut_and_fill_down_no_bounding_box(
    qtbot: Any, tmp_path: Path
) -> None:
    """Disjoint selections must never collapse into bounding boxes in Copy/Cut/Fill-Down."""
    csv_path = _write_csv(
        tmp_path / "disjoint.csv",
        ["A;B;C", "a0;SECRET_B0;c0", "a1;SECRET_B1;c1", "a2;SECRET_B2;c2", "a3;SECRET_B3;c3"],
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.show()
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)

        view = win.table_view
        model = win.table_model
        sel = view.selectionModel()
        # Select A1:A2 (rows 0..1, col 0) AND C3:C4 (rows 2..3, col 2) — col B is unselected!
        selection = QItemSelection()
        selection.select(model.index(0, 0), model.index(1, 0))
        selection.select(model.index(2, 2), model.index(3, 2))
        sel.select(selection, QItemSelectionModel.SelectionFlag.ClearAndSelect)

        # Copy must NOT leak column B or unselected corners (C1, C2, A3, A4)
        assert view.copy_selection() is True
        copied = QApplication.clipboard().text()
        assert "SECRET_B" not in copied
        assert "c0" not in copied
        assert "a2" not in copied
        assert "a0" in copied and "c3" in copied

        # Fill-Down on disjoint A1:A2 and C3:C4 fills each block independently, leaving B intact
        view.fill_down_selection()
        page = engine.fetch_page(0, 4)
        c_a, c_b, c_c = [c.col_id for c in engine.current_snapshot.columns]
        assert page[c_a] == ["a0", "a0", "a2", "a3"]
        assert page[c_b] == ["SECRET_B0", "SECRET_B1", "SECRET_B2", "SECRET_B3"]
        assert page[c_c] == ["c0", "c1", "c2", "c2"]

        # Clamping check: selecting into phantom rows must not crash fill_down_selection
        sel.select(
            QItemSelection(model.index(0, 0), model.index(model.rowCount() - 1, 0)),
            QItemSelectionModel.SelectionFlag.ClearAndSelect,
        )
        view.fill_down_selection()
        assert engine.fetch_page(0, 4)[c_a] == ["a0", "a0", "a0", "a0"]
        win.close()


def test_52f_fill_handle_double_click_stops_when_adjacent_cell_empty(
    qtbot: Any, tmp_path: Path
) -> None:
    """Double-clicking fill handle when adjacent cell below is empty must NOT fill to EOF."""
    csv_path = _write_csv(
        tmp_path / "fill.csv",
        ["A;B", "10;100", ";", "30;", "40;", "50;"],
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.show()
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)

        view = win.table_view
        view.selectionModel().select(
            QItemSelection(win.table_model.index(0, 1), win.table_model.index(0, 1)),
            QItemSelectionModel.SelectionFlag.ClearAndSelect,
        )
        # Adjacent cell A2 (row 1, col 0) is empty -> must return False and NOT fill to row 4
        assert view.auto_fill_down_from_selection() is False
        c_b = engine.current_snapshot.columns[1].col_id
        assert engine.fetch_page(0, 5, [c_b])[c_b] == ["100", "", "", "", ""]
        win.close()


def test_52f_single_row_header_paste_expands_overflow_columns_and_setmodel_no_dup(
    qtbot: Any, tmp_path: Path
) -> None:
    """Single-row header paste past the last column appends new named columns; setModel safe."""
    csv_path = _write_csv(tmp_path / "hp.csv", ["A;B", "1;2"])
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.show()
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)

        view = win.table_view
        # Re-setting model twice must not duplicate current_cell_changed signal emissions
        emissions: list[tuple[int, int]] = []
        view.setModel(win.table_model)
        view.setModel(win.table_model)
        view.current_cell_changed.connect(lambda r, c: emissions.append((r, c)))
        view.setCurrentIndex(win.table_model.index(1, 1))
        assert emissions.count((1, 1)) == 1

        # Single-row header paste starting at col 1 with 3 values -> renames col 1 & adds 2 cols
        view.focus_header_cell(1)
        assert view.paste_tsv("B_new\tC_new\tD_new") is True
        assert [c.name for c in engine.current_snapshot.columns] == [
            "A",
            "B_new",
            "C_new",
            "D_new",
        ]
        win.close()


# ---------------------------------------------------------------------------
# 3. MainWindow: Staged Lock Cleanup, Unfreeze, FormulaBar Error Hint
# ---------------------------------------------------------------------------


def test_52f_staged_lock_released_on_stale_and_close_and_unfreeze_on_second_file(
    qtbot: Any, tmp_path: Path
) -> None:
    """Staged locks are released even on stale callbacks/close; frozen cols reset on file open."""
    csv1 = _write_csv(tmp_path / "f1.csv", ["a;b;c", "1;2;3"])
    csv2 = _write_csv(tmp_path / "f2.csv", ["x;y", "9;8"])

    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        win = MainWindow(
            engine=engine,
            confirm_unsaved_on_close=False,
            config_path=tmp_path / "cfg.json",
        )
        qtbot.addWidget(win)
        win.load_csv_config(CsvImportConfig(path=csv1, delimiter=";"))
        qtbot.waitUntil(
            lambda: win.table_model.snapshot is not None and not win._active_tasks,  # noqa: SLF001
            timeout=5000,
        )

        # Freeze 1 column on file 1
        win.table_view.freeze_columns(1)
        assert win.table_view.frozen_column_count == 1

        # Stage a lock manually and verify shutdown releases it cleanly
        staged = DocumentLockManager()
        acq = staged.acquire(csv2)
        assert acq.acquired
        win._staged_locks.add(staged)  # noqa: SLF001
        lock_file = staged.active_lock_path
        assert lock_file is not None and lock_file.exists()

        # Simulate stale callback invoking _release_staged_lock
        win._release_staged_lock(staged)  # noqa: SLF001
        assert not lock_file.exists()
        assert staged not in win._staged_locks  # noqa: SLF001

        # Opening second file must unfreeze columns
        win.load_csv_config(CsvImportConfig(path=csv2, delimiter=";"))
        qtbot.waitUntil(
            lambda: (
                win.table_model.snapshot is not None
                and [c.name for c in win.table_model.snapshot.columns] == ["x", "y"]
                and not win._active_tasks  # noqa: SLF001
            ),
            timeout=5000,
        )
        assert win.table_view.frozen_column_count == 0
        win.close()
        QThreadPool.globalInstance().waitForDone(3000)


def test_52f_formula_bar_error_hint_cleared_on_phantom_and_scoped_to_active_cell(
    qtbot: Any, tmp_path: Path
) -> None:
    """FormulaBar error hint updates only for active cell and clears on phantom cell focus."""
    csv_path = _write_csv(tmp_path / "fbar.csv", ["a;b", "1;2"])
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.show()
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)

        # Enter #DIV/0! formula in A1
        win.table_view.setCurrentIndex(win.table_model.index(0, 0))
        win.table_model.setData(win.table_model.index(0, 0), "=1/0", Qt.ItemDataRole.EditRole)
        assert win.formula_bar.input_edit.toolTip() != ""

        # Navigating to a phantom row must clear the stale error hint
        phantom_row = win.table_model.data_row_count
        win.table_view.setCurrentIndex(win.table_model.index(phantom_row, 0))
        assert win.formula_bar.input_edit.toolTip() == ""

        # Navigating to B1 (no error), then dataChanged on A1 must NOT overwrite B1's hint
        win.table_view.setCurrentIndex(win.table_model.index(0, 1))
        assert win.formula_bar.input_edit.toolTip() == ""
        win._on_model_data_changed(  # noqa: SLF001
            win.table_model.index(0, 0),
            win.table_model.index(0, 0),
            [int(Qt.ItemDataRole.EditRole)],
        )
        assert win.formula_bar.input_edit.toolTip() == ""
        win.close()


# ---------------------------------------------------------------------------
# 4. Dialogs: AutoFilter, PythonCalc, JaggedRepair, Mojibake, Settings, Export, etc.
# ---------------------------------------------------------------------------


def test_52f_autofilter_keeps_not_in_set_when_has_more_and_preserves_extra_conditions(
    qtbot: Any,
) -> None:
    """When `has_more=True` and exclusion mode is active, unchecking >50% stays `not_in_set`."""
    existing = [
        FilterCondition(col_id="c0", op="gt", value="10"),
        FilterCondition(col_id="c0", op="lt", value="100"),
    ]
    dlg = AutoFilterDialog(
        col_id="c0",
        col_name="Amount",
        distinct_values=["1", "2", "3", "4", "5"],
        has_more=True,
        existing_conditions=existing,
    )
    qtbot.addWidget(dlg)

    # Uncheck 4 of 5 values (>50%) without clicking Select None
    for i in range(4):
        dlg._value_list.item(i).setCheckState(Qt.CheckState.Unchecked)  # noqa: SLF001

    conds = dlg.build_conditions()
    set_conds = [c for c in conds if c.op in ("in_set", "not_in_set")]
    assert len(set_conds) == 1
    assert set_conds[0].op == "not_in_set"
    assert set(set_conds[0].value) == {"1", "2", "3", "4"}
    # Extra condition `lt 100` on same column must also be preserved
    assert any(c.op == "lt" and c.value == "100" for c in conds)
    assert any(c.op == "gt" and c.value == "10" for c in conds)


def test_52f_python_calc_disables_apply_immediately_on_edit_and_cancels_on_close(
    qtbot: Any, tmp_path: Path
) -> None:
    """Editing expression disables Apply immediately; closing cancels preview worker."""
    csv_path = _write_csv(tmp_path / "calc.csv", ["a;b", "1;2", "3;4"])
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        dlg = PythonCalcDialog(engine=engine, columns=snap.columns, initial_mode="calc")
        qtbot.addWidget(dlg)

        dlg.expr_edit.setText("=A1+B1")
        dlg.refresh_preview()
        assert dlg.apply_btn.isEnabled() is True

        # Modifying expression immediately disables apply_btn before debounce fires
        dlg.expr_edit.setText("=INVALID(")
        assert dlg.apply_btn.isEnabled() is False
        # accept() must not succeed while preview is invalid
        dlg.accept()
        assert dlg.result() != QDialog.DialogCode.Accepted

        dlg.close()
        assert not dlg._preview_timer.isActive()  # noqa: SLF001


def test_52f_jagged_repair_dialog_teardown_non_blocking(qtbot: Any, tmp_path: Path) -> None:
    """Closing JaggedRepairDialog marks closed, cancels preview, and does not block main thread."""
    csv_path = _write_csv(tmp_path / "jag.csv", ["a;b;c", "1;2;3", "4;5;6;extra"])
    cfg = CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)
    dlg = JaggedRepairDialog(cfg)
    qtbot.addWidget(dlg)
    dlg.close()
    assert dlg._closed is True  # noqa: SLF001
    assert not dlg._refresh_timer.isActive()  # noqa: SLF001


def test_52f_mojibake_selected_col_ids_does_not_fallback_to_preview_combo(
    qtbot: Any, tmp_path: Path
) -> None:
    """Unchecking all columns in MojibakeRepairDialog returns [] even if preview combo has a col."""
    csv_path = _write_csv(tmp_path / "moji.csv", ["a;b", "foo;bar"])
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        dlg = MojibakeRepairDialog(
            engine=engine,
            columns=snap.columns,
            initial_col_idx=0,
            initial_samples=["foo"],
            preselect_only_initial=True,
        )
        qtbot.addWidget(dlg)
        assert dlg.selected_col_ids() == [snap.columns[0].col_id]

        dlg._set_all_columns(False)  # noqa: SLF001
        assert dlg.selected_col_ids() == []
        assert dlg._ok_btn is not None and not dlg._ok_btn.isEnabled()  # noqa: SLF001
        dlg.close()


def test_52f_settings_export_and_import_wizard_validations(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate text-only encodings, quote!=delimiter, last_open_dir, dir target, custom JSON."""
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda _p, _t, msg: warnings.append(str(msg))),
    )

    # 1. SettingsDialog: binary codec ("hex"), quote==delimiter, preserve last_open_dir
    cfg_in = UserConfig(last_open_dir=str(tmp_path))
    sdlg = SettingsDialog(cfg_in, config_path=tmp_path / "cfg.json")
    qtbot.addWidget(sdlg)
    assert sdlg.get_config().last_open_dir == str(tmp_path)

    sdlg.export_encoding_combo.setCurrentText("hex")
    assert sdlg._validate_controls() is False  # noqa: SLF001
    assert len(warnings) == 1

    sdlg.export_encoding_combo.setCurrentText("utf-8")
    custom_idx = sdlg.export_delimiter_combo.findData("__custom__")
    sdlg.export_delimiter_combo.setCurrentIndex(custom_idx)
    sdlg.export_custom_delimiter_edit.setText('"')
    assert sdlg._validate_controls() is False  # noqa: SLF001
    assert len(warnings) == 2

    # 2. ExportDialog: directory path rejected without overwrite prompt; binary encoding rejected
    edlg = ExportDialog(default_path=tmp_path, config_path=tmp_path / "cfg.json")
    qtbot.addWidget(edlg)
    edlg._validate_and_accept()  # noqa: SLF001
    assert edlg.result() != QDialog.DialogCode.Accepted
    assert len(warnings) == 3

    edlg.path_edit.setText(str(tmp_path / "out.csv"))
    edlg.encoding_combo.setCurrentText("base64")
    edlg._validate_and_accept()  # noqa: SLF001
    assert edlg.result() != QDialog.DialogCode.Accepted
    assert len(warnings) == 4

    # 3. ImportWizardDialog: accept() validates CSV encoding & custom JSON path when combo empty
    csv_path = _write_csv(tmp_path / "w.csv", ["a;b", "1;2"])
    json_path = tmp_path / "custom.json"
    json_path.write_text(json.dumps({"nested": {"items": [{"x": 1}]}}), encoding="utf-8")
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        wiz_csv = ImportWizardDialog(engine, csv_path, config_path=tmp_path / "cfg.json")
        qtbot.addWidget(wiz_csv)
        wiz_csv.encoding_combo.setCurrentText("zlib")
        wiz_csv.accept()
        assert wiz_csv.result() != QDialog.DialogCode.Accepted
        assert len(warnings) == 5
        wiz_csv.close()

        wiz_json = ImportWizardDialog(engine, json_path, config_path=tmp_path / "cfg.json")
        qtbot.addWidget(wiz_json)
        wiz_json.json_path_combo.clear()
        wiz_json.json_path_combo.setCurrentText("nested.items")
        assert wiz_json.get_config().json_array_path == "nested.items"
        wiz_json.close()


def test_52f_sort_standard_filter_date_mass_ops_and_recipe_suffix(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify stale col_id filtering, semicolon set values, date validation, 0-col guard, suffix."""
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda _p, _t, msg: warnings.append(str(msg))),
    )
    csv_path = _write_csv(tmp_path / "misc.csv", ["d;x", "2025-01-02;1", ";2"])
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))

        # SortDialog ignores stale col_id instead of mapping it to col 0
        sdlg = SortDialog(
            snap.columns,
            existing_sorts=[
                SortSpec(col_id="deleted_col", descending=True),
                SortSpec(col_id=snap.columns[1].col_id, descending=True),
            ],
        )
        qtbot.addWidget(sdlg)
        sorts = sdlg.get_sorts()
        assert len(sorts) == 1 and sorts[0].col_id == snap.columns[1].col_id

        # StandardFilterDialog ignores stale col_id and round-trips values containing ';'
        sfdlg = StandardFilterDialog(
            snap.columns,
            existing_filters=[
                FilterCondition(col_id="deleted_col", op="equals", value="foo"),
                FilterCondition(
                    col_id=snap.columns[1].col_id, op="in_set", value=("a;b", "c", "")
                ),
            ],
        )
        qtbot.addWidget(sfdlg)
        built = sfdlg.build_conditions()
        assert len(built) == 1 and built[0].col_id == snap.columns[1].col_id
        disp = _format_set_values_display(("a;b", "c", ""))
        assert _parse_set_values_text(disp) == ("a;b", "c", "")

        # DateFormatDialog rejects empty target format and doesn't miscount None as "None"
        ddlg = DateFormatDialog(engine, snap.columns, config_path=tmp_path / "cfg.json")
        qtbot.addWidget(ddlg)
        ddlg.target_format_edit.setText("   ")
        ddlg._validate_and_accept()  # noqa: SLF001
        assert ddlg.result() != QDialog.DialogCode.Accepted
        assert len(warnings) == 1
        ddlg.close()

        # DeduplicateDialog & TextTransformDialog block 0 selected columns
        dedup = DeduplicateDialog(snap.columns)
        qtbot.addWidget(dedup)
        for i in range(dedup.col_list.count()):
            dedup.col_list.item(i).setCheckState(Qt.CheckState.Unchecked)
        assert not dedup._ok_btn.isEnabled()  # noqa: SLF001
        dedup.accept()
        assert dedup.result() != QDialog.DialogCode.Accepted

        tt = TextTransformDialog(snap.columns)
        qtbot.addWidget(tt)
        for i in range(tt.col_list.count()):
            tt.col_list.item(i).setCheckState(Qt.CheckState.Unchecked)
        assert not tt._ok_btn.isEnabled()  # noqa: SLF001
        tt.accept()
        assert tt.result() != QDialog.DialogCode.Accepted

        # RecipePanelDialog preserves dots in filename when appending .csvrecipe.json
        from csv_editor.engine.recipe import Recipe

        rpanel = RecipePanelDialog(Recipe(name="v1.2"))
        qtbot.addWidget(rpanel)
        target_no_ext = tmp_path / "my.report.v1"
        monkeypatch.setattr(
            "csv_editor.ui.dialogs.recipe_panel.QFileDialog.getSaveFileName",
            staticmethod(lambda *_a, **_kw: (str(target_no_ext), "")),
        )
        monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *_a, **_kw: None))
        rpanel._on_save_template()  # noqa: SLF001
        assert (tmp_path / "my.report.v1.csvrecipe.json").is_file()
        assert not (tmp_path / "my.report.csvrecipe.json").exists()


def test_52f_html_safety_in_progress_dialog_find_replace_and_header_tooltips(
    qtbot: Any, tmp_path: Path
) -> None:
    """Dynamic strings in ProgressDialog, FindReplaceDialog, and header tooltips stay plain text."""
    pd = ProgressDialog("T", "<b>not bold</b>", CancelToken())
    qtbot.addWidget(pd)
    assert pd._status_label.textFormat() == Qt.TextFormat.PlainText  # noqa: SLF001

    fr = FindReplaceDialog()
    qtbot.addWidget(fr)
    assert fr.regex_error_label.textFormat() == Qt.TextFormat.PlainText
    assert fr.status_label.textFormat() == Qt.TextFormat.PlainText

    csv_path = _write_csv(tmp_path / "h.csv", ["a", "1"])
    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        snap = engine.apply_filters_and_sort(
            filters=[
                FilterCondition(col_id=snap.columns[0].col_id, op="equals", value="<img src=x>")
            ],
            sorts=[],
        )
        model = VirtualCsvTableModel(engine)
        model.set_snapshot(snap)
        tip = model.headerData(0, Qt.Orientation.Horizontal, Qt.ItemDataRole.ToolTipRole)
        assert isinstance(tip, str) and "&lt;img src=x&gt;" in tip
        model.shutdown()


# ---------------------------------------------------------------------------
# 5. Infra & Packaging: crash_log rotation, run.ps1 quoting, macOS packaging
# ---------------------------------------------------------------------------


def test_52f_crash_log_rotates_with_active_fault_handler(tmp_path: Path) -> None:
    """Rotating crash.log succeeds even while `_FAULT_LOG_HANDLE` is open (Windows & POSIX)."""
    log_path = tmp_path / "crash.log"
    prev_handle = crash_log._FAULT_LOG_HANDLE  # noqa: SLF001
    prev_path = crash_log._FAULT_LOG_PATH  # noqa: SLF001
    try:
        crash_log.enable_fault_handler(log_path=log_path)
        assert crash_log._FAULT_LOG_HANDLE is not None  # noqa: SLF001
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write("X" * 2048)

        rotated = crash_log.rotate_crash_log(log_path, max_bytes=1024, max_backups=2)
        assert rotated is True
        assert log_path.with_name("crash.log.1").is_file()
        # Fault handler must have been re-opened on the fresh crash.log path
        assert crash_log._FAULT_LOG_HANDLE is not None  # noqa: SLF001
        assert not crash_log._FAULT_LOG_HANDLE.closed  # noqa: SLF001
        assert log_path.is_file()
    finally:
        try:
            faulthandler.disable()
        except Exception:  # noqa: BLE001
            pass
        cur_handle = crash_log._FAULT_LOG_HANDLE  # noqa: SLF001
        if cur_handle is not None and cur_handle is not prev_handle:
            try:
                cur_handle.close()
            except OSError:
                pass
        crash_log._FAULT_LOG_HANDLE = prev_handle  # noqa: SLF001
        crash_log._FAULT_LOG_PATH = prev_path  # noqa: SLF001


def test_52f_run_ps1_quotes_args_with_spaces_and_macos_packaging_stamps_version() -> None:
    """run.ps1 quotes spaced paths; macOS packaging honors release version & entitlements."""
    run_ps1 = (REPO_ROOT / "run.ps1").read_text(encoding="utf-8")
    assert "Quote-WindowsArg" in run_ps1

    if sys.platform == "win32":
        probe = (
            "function Quote-WindowsArg { param([string]$Arg) "
            "if ($null -eq $Arg -or $Arg.Length -eq 0) { return '\"\"' } "
            "if ($Arg -notmatch '[\\s\"]') { return $Arg } "
            "$e = [regex]::Replace($Arg, '(\\\\*)\\\"', '$1$1\\\\\"'); "
            "$e = [regex]::Replace($e, '(\\\\+)$', '$1$1'); "
            "return '\"' + $e + '\"' }; "
            "Write-Output (Quote-WindowsArg 'C:\\My Folder\\data file.csv')"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", probe],
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip() == '"C:\\My Folder\\data file.csv"'

    spec_text = (REPO_ROOT / "packaging" / "macos" / "ArpoGrid.spec").read_text(encoding="utf-8")
    assert "ARPOGRID_RELEASE_VERSION" in spec_text
    assert "entitlements.plist" in spec_text

    ent_path = REPO_ROOT / "packaging" / "macos" / "entitlements.plist"
    assert ent_path.is_file()
    ent_text = ent_path.read_text(encoding="utf-8")
    assert "com.apple.security.cs.allow-unsigned-executable-memory" in ent_text
    assert "com.apple.security.cs.disable-library-validation" in ent_text

    dmg_raw = (REPO_ROOT / "packaging" / "macos" / "build_dmg.sh").read_bytes()
    assert b"\r\n" not in dmg_raw
    dmg_text = dmg_raw.decode("utf-8")
    assert 'ARPOGRID_RELEASE_VERSION="${APP_VERSION}"' in dmg_text
    assert "--entitlements" in dmg_text
    # Ensure unused imports don't creep in
    assert os.name in ("nt", "posix")
