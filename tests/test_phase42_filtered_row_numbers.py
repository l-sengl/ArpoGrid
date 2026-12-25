"""Phase 42 tests: LibreOffice-style unfiltered row numbers in filter-only mode & Ctrl+G."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush
from PySide6.QtWidgets import QApplication, QInputDialog

from csv_editor.engine._arrow_utils import (
    BASE_ROW_IDX_COL,
    ROW_ID_WITH_BASE_IDX_SCHEMA,
    write_view_row_id_chunks_with_base_idx,
)
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import (
    BATCH_SIZE,
    INSERTED_ROW_BIT,
    CsvImportConfig,
    FilterCondition,
    SortSpec,
)
from csv_editor.i18n import set_language, t
from csv_editor.ui.main_window import MainWindow
from csv_editor.ui.table_model import VirtualCsvTableModel
from csv_editor.ui.table_view import SpreadsheetTableView


def _write_numbered_csv(path: Path, n_rows: int = 50) -> Path:
    lines = ["id;tag;val"]
    for i in range(1, n_rows + 1):
        tag = "keep" if i in (1, 5, 11, 20, 42) or (i > 50 and i % 3 == 0) else "skip"
        lines.append(f"{i};{tag};{i * 10}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Engine Tests: Unfiltered Row Numbers & O(log N) Lookup
# ---------------------------------------------------------------------------


def test_filter_only_unfiltered_row_numbers_without_base_row_ids(tmp_path: Path) -> None:
    """Filter-only without prior row edits stores 0 extra columns and returns exact 1-based rows."""
    csv_path = _write_numbered_csv(tmp_path / "simple.csv", n_rows=50)
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_id, c_tag = snap0.columns[0].col_id, snap0.columns[1].col_id

        snap_f = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_tag, op="equals", value="keep")], []
        )
        assert snap_f.base_row_ids_path is None
        assert snap_f.view_row_ids_path is not None
        # Zero extra bytes: view_row_ids schema still has only 1 column ("row_id")
        reader = engine._temp_store.open_reader(snap_f.view_row_ids_path)  # noqa: SLF001
        assert len(reader.schema) == 1
        assert reader.schema.field(0).name == "row_id"

        data, _forms, row_nums = engine.fetch_page_bundle(0, 20, [c_id])
        assert data[c_id] == [1, 5, 11, 20, 42]
        assert row_nums == [1, 5, 11, 20, 42]

        # Active sort (with or without filter) -> row_nums is None (sequential 1..N)
        snap_fs = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_tag, op="equals", value="keep")],
            [SortSpec(col_id=c_id, descending=True)],
        )
        assert snap_fs.visible_rows == 5
        _d_s, _f_s, row_nums_sorted = engine.fetch_page_bundle(0, 20, [c_id])
        assert row_nums_sorted is None

        # Unfiltered -> row_nums is None
        engine.apply_filters_and_sort([], [])
        _d_u, _f_u, row_nums_unfilt = engine.fetch_page_bundle(0, 20, [c_id])
        assert row_nums_unfilt is None


def test_filter_only_with_deletes_and_inserted_rows_never_exposes_inserted_bit(
    tmp_path: Path,
) -> None:
    """After deleting & inserting rows, filter-only uses base_row_idx and never shows 2147483649."""
    csv_path = _write_numbered_csv(tmp_path / "edits.csv", n_rows=20)
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_id, c_tag = snap0.columns[0].col_id, snap0.columns[1].col_id

        # Delete unfiltered rows 2..4 (0-based 1..3) -> remaining IDs: 1, 5, 6, ..., 20
        engine.delete_visual_rows([slice(1, 4)])
        # Insert 2 synthetic rows (INSERTED_ROW_BIT) at position 1 (unfiltered rows 2 & 3)
        engine.insert_rows(1, count=2)
        engine.set_cells([(1, c_tag, "keep"), (1, c_id, 901), (2, c_tag, "skip")])

        # Unfiltered table now has:
        # row 1: id=1 (keep)
        # row 2: id=901 (keep, INSERTED_ROW_BIT!)
        # row 3: skip (INSERTED_ROW_BIT)
        # row 4: id=5 (keep)
        # row 10: id=11 (keep)
        # row 19: id=20 (keep)
        snap_f = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_tag, op="equals", value="keep")], []
        )
        assert snap_f.base_row_ids_path is not None
        assert snap_f.view_row_ids_path is not None
        reader = engine._temp_store.open_reader(snap_f.view_row_ids_path)  # noqa: SLF001
        assert reader.schema == ROW_ID_WITH_BASE_IDX_SCHEMA
        assert reader.schema.get_field_index(BASE_ROW_IDX_COL) == 1

        data, _forms, row_nums = engine.fetch_page_bundle(0, 20, [c_id])
        assert data[c_id] == [1, 901, 5, 11, 20]
        assert row_nums == [1, 2, 4, 10, 19]
        assert all(n < INSERTED_ROW_BIT for n in row_nums)

        # Now delete a visible row WHILE filtered (delete visual row 1 -> unfiltered row 2)
        engine.delete_visual_rows([slice(1, 2)])
        data2, _f2, row_nums2 = engine.fetch_page_bundle(0, 20, [c_id])
        assert data2[c_id] == [1, 5, 11, 20]
        assert row_nums2 == [1, 3, 9, 18]

        # Materialize a phantom row WHILE filtered -> appended at total_rows + 1
        cur_total = engine.current_snapshot.total_rows
        cur_vis = engine.current_snapshot.visible_rows
        engine.materialize_and_set_cells([(cur_vis, 0, 999)])
        data3, _f3, row_nums3 = engine.fetch_page_bundle(0, 20, [c_id])
        assert data3[c_id] == [1, 5, 11, 20, 999]
        assert row_nums3 == [1, 3, 9, 18, cur_total + 1]
        assert all(n < INSERTED_ROW_BIT for n in row_nums3)

        # Insert a row WHILE filtered -> preserves strict base_row_idx monotonicity (Phase 44)
        # and never exposes INSERTED_ROW_BIT: inserted at visual row 1 (unfiltered row 3), shifting
        # subsequent unfiltered row numbers by +1.
        engine.insert_rows(1, count=1)
        _d4, _f4, row_nums4 = engine.fetch_page_bundle(0, 20, [c_id])
        assert row_nums4 == [1, 3, 4, 10, 19, cur_total + 2]
        assert all(n < INSERTED_ROW_BIT for n in row_nums4)


def test_filter_only_row_numbers_stay_synced_after_nth_delete_and_dedup(tmp_path: Path) -> None:
    """delete_every_nth_row (both modes) and deduplicate preserve accurate unfiltered row nums."""
    csv_path = tmp_path / "sync.csv"
    lines = ["k;tag"]
    for i in range(1, 13):
        # Duplicate keys for dedup test: rows 1..6 match rows 7..12
        k = (i - 1) % 6 + 1
        tag = "yes" if i in (2, 4, 6, 8, 10, 12) else "no"
        lines.append(f"{k};{tag}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_k, c_tag = snap0.columns[0].col_id, snap0.columns[1].col_id

        engine.apply_filters_and_sort([FilterCondition(col_id=c_tag, op="equals", value="yes")], [])
        assert engine.fetch_page_bundle(0, 20)[2] == [2, 4, 6, 8, 10, 12]

        # Delete every 2nd visible row starting at offset 0 (removes original rows 2, 6, 10)
        engine.delete_every_nth_row(n=2, offset=0, on_visible_only=True)
        # Remaining unfiltered: [1, 3, 4, 5, 7, 8, 9, 11, 12] -> 4 is #3, 8 is #6, 12 is #9
        assert engine.fetch_page_bundle(0, 20)[2] == [3, 6, 9]

        # Undo & test on_visible_only=False (deletes base 0,2,4,6,8,10 -> 1-based odd rows!)
        engine.undo()
        engine.delete_every_nth_row(n=2, offset=0, on_visible_only=False)
        # Remaining unfiltered rows are original even rows [2, 4, 6, 8, 10, 12] -> now 1..6!
        assert engine.fetch_page_bundle(0, 20)[2] == [1, 2, 3, 4, 5, 6]

        # Undo and test deduplicate while filtered (keeps first 6 rows -> visible are 2, 4, 6)
        engine.undo()
        _snap_d, removed = engine.deduplicate([c_k], keep="first")
        assert removed == 6
        assert engine.fetch_page_bundle(0, 20)[2] == [2, 4, 6]


def test_find_visual_row_for_unfiltered_row_ologn_multibatch(tmp_path: Path) -> None:
    """O(log N) binary search across multiple 65,536-row batches resolves exact & nearest rows."""
    csv_path = tmp_path / "small_seed.csv"
    csv_path.write_text("a\n1\n2\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_a = snap0.columns[0].col_id

        # Synthesize a 4-batch (250,000 visible rows) view_row_ids with base_row_idx = 0, 3, 6, ...
        # (representing 750,000 unfiltered rows where every 3rd row passed the filter)
        n_vis = 250_000
        base_indices = np.arange(0, n_vis * 3, 3, dtype=np.uint32)
        phys_ids = np.arange(0, n_vis, dtype=np.uint32) | np.uint32(INSERTED_ROW_BIT)

        view_path, written = write_view_row_id_chunks_with_base_idx(
            [(phys_ids, base_indices)], engine._temp_store, prefix="view_row_ids"  # noqa: SLF001
        )
        assert written == n_vis

        from dataclasses import replace

        fake_snap = replace(
            snap0,
            total_rows=n_vis * 3,
            visible_rows=n_vis,
            view_row_ids_path=view_path,
            active_filters=(FilterCondition(col_id=c_a, op="not_empty", value=""),),
            active_sorts=(),
        )
        engine._current_snapshot = fake_snap  # noqa: SLF001

        # Verify O(log N) batch lookups (<= 4 batch reads for 4 batches) and < 5 ms latency
        orig_get_col = engine._temp_store.get_column_batch  # noqa: SLF001
        batch_calls: list[int] = []

        def _spy_get_col(path, b_idx, col_name, *, use_cache=True):
            batch_calls.append(b_idx)
            return orig_get_col(path, b_idx, col_name, use_cache=use_cache)

        with patch.object(engine._temp_store, "get_column_batch", side_effect=_spy_get_col):  # noqa: SLF001
            # 1. Exact hit at batch boundary (visual row BATCH_SIZE -> base_idx = BATCH_SIZE * 3)
            target_boundary_1based = BATCH_SIZE * 3 + 1
            t0 = time.perf_counter()
            vis, exact, actual = engine.find_visual_row_for_unfiltered_row(target_boundary_1based)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert (vis, exact, actual) == (BATCH_SIZE, True, target_boundary_1based)
            assert elapsed_ms < 50.0  # Generous CI cap (typically < 0.5 ms)
            assert len(batch_calls) <= 4

            # 2. Hidden row right before batch 1 boundary (between batch 0 last & batch 1 first)
            # Last of batch 0: base_idx = (BATCH_SIZE - 1) * 3 -> 1-based = BATCH_SIZE*3 - 2
            # First of batch 1: base_idx = BATCH_SIZE * 3 -> 1-based = BATCH_SIZE*3 + 1
            # Target = BATCH_SIZE*3 - 1 (dist 1 left, dist 2 right -> nearest is batch 0 last!)
            batch_calls.clear()
            vis_l, exact_l, actual_l = engine.find_visual_row_for_unfiltered_row(BATCH_SIZE * 3 - 1)
            assert (vis_l, exact_l, actual_l) == (BATCH_SIZE - 1, False, BATCH_SIZE * 3 - 2)

            # Target = BATCH_SIZE*3 (dist 2 to left, dist 1 to right -> nearest is batch 1 first!)
            vis_r, exact_r, actual_r = engine.find_visual_row_for_unfiltered_row(BATCH_SIZE * 3)
            assert (vis_r, exact_r, actual_r) == (BATCH_SIZE, False, BATCH_SIZE * 3 + 1)

            # 3. Past last visible row -> clamps to last visible row
            last_1based = (n_vis - 1) * 3 + 1
            vis_end, exact_end, actual_end = engine.find_visual_row_for_unfiltered_row(999_999)
            assert (vis_end, exact_end, actual_end) == (n_vis - 1, False, last_1based)

            # 4. Exact hit near end of last batch
            vis_near, exact_near, actual_near = engine.find_visual_row_for_unfiltered_row(
                last_1based
            )
            assert (vis_near, exact_near, actual_near) == (n_vis - 1, True, last_1based)


def test_find_visual_row_empty_filter_and_sorted_mode(tmp_path: Path) -> None:
    """Empty filter returns (-1, False, 0); sorted mode clamps 1..visible_rows in O(1)."""
    csv_path = _write_numbered_csv(tmp_path / "edge.csv", n_rows=20)
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_id, c_tag = snap0.columns[0].col_id, snap0.columns[1].col_id

        # Empty filter result
        engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_tag, op="equals", value="nonexistent")], []
        )
        assert engine.find_visual_row_for_unfiltered_row(5) == (-1, False, 0)

        # Sorted + filtered -> sequential 1..visible_rows
        engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_tag, op="equals", value="keep")],
            [SortSpec(col_id=c_id, descending=True)],
        )
        assert engine.find_visual_row_for_unfiltered_row(2) == (1, True, 2)
        assert engine.find_visual_row_for_unfiltered_row(99) == (3, False, 4)


# ---------------------------------------------------------------------------
# UI Tests: Model headerData, Header Width, Ctrl+G & FormulaBar
# ---------------------------------------------------------------------------


def test_ui_vertical_header_filtered_vs_sorted_and_o1_performance(qtbot, tmp_path: Path) -> None:
    """headerData shows original numbers & blue brush in filter-only, 1..N when sorted, O(1)."""
    csv_path = _write_numbered_csv(tmp_path / "ui_hdr.csv", n_rows=50)
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_id, c_tag = snap0.columns[0].col_id, snap0.columns[1].col_id

        model = VirtualCsvTableModel(engine, page_size=16, debounce_ms=0)
        vheader_signals: list[tuple[Qt.Orientation, int, int]] = []
        model.headerDataChanged.connect(lambda o, f, last: vheader_signals.append((o, f, last)))

        # Apply filter without sort -> original rows [1, 5, 11, 20, 42]
        snap_f = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_tag, op="equals", value="keep")], []
        )
        model.set_snapshot(snap_f)
        qtbot.waitUntil(lambda: 0 in model.cached_page_indices, timeout=3000)

        assert model.is_filtered_unsorted is True
        assert any(o == Qt.Orientation.Vertical for o, _, _ in vheader_signals)

        # DisplayRole shows exact unfiltered 1-based row numbers
        assert [
            model.headerData(r, Qt.Orientation.Vertical, Qt.ItemDataRole.DisplayRole)
            for r in range(5)
        ] == ["1", "5", "11", "20", "42"]

        # ForegroundRole returns theme-compatible highlight QBrush (distinct from phantom gray)
        fg_real = model.headerData(0, Qt.Orientation.Vertical, Qt.ItemDataRole.ForegroundRole)
        fg_phantom = model.headerData(5, Qt.Orientation.Vertical, Qt.ItemDataRole.ForegroundRole)
        assert isinstance(fg_real, QBrush)
        assert isinstance(fg_phantom, QBrush)
        assert fg_real.color() != fg_phantom.color()

        # Phantom rows show total_rows + 1 + offset (51, 52, ...)
        assert model.headerData(5, Qt.Orientation.Vertical, Qt.ItemDataRole.DisplayRole) == "51"
        assert model.headerData(6, Qt.Orientation.Vertical, Qt.ItemDataRole.DisplayRole) == "52"

        # Cache-miss fallback on an unloaded page returns "…" with zero engine calls
        model._page_row_numbers.clear()  # noqa: SLF001
        with patch.object(engine, "fetch_page_bundle") as spy_bundle:
            assert (
                model.headerData(0, Qt.Orientation.Vertical, Qt.ItemDataRole.DisplayRole) == "…"
            )
            assert spy_bundle.call_count == 0

        # Restore page and verify O(1) microbenchmark (< 10 µs / call, zero I/O)
        model.invalidate_cache()
        qtbot.waitUntil(lambda: 0 in model.cached_page_indices, timeout=3000)
        assert model.cached_bytes > 0
        t0 = time.perf_counter()
        for _ in range(5000):
            model.headerData(2, Qt.Orientation.Vertical, Qt.ItemDataRole.DisplayRole)
            model.headerData(2, Qt.Orientation.Vertical, Qt.ItemDataRole.ForegroundRole)
        per_call_us = ((time.perf_counter() - t0) / 10_000) * 1_000_000.0
        assert per_call_us < 10.0

        # Switch to sorted + filtered -> 1, 2, 3, 4, 5 and ForegroundRole is None for real rows
        snap_fs = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_tag, op="equals", value="keep")],
            [SortSpec(col_id=c_id, descending=True)],
        )
        model.apply_snapshot(snap_fs)
        qtbot.waitUntil(lambda: 0 in model.cached_page_indices, timeout=3000)
        assert model.is_filtered_unsorted is False
        assert [
            model.headerData(r, Qt.Orientation.Vertical, Qt.ItemDataRole.DisplayRole)
            for r in range(5)
        ] == ["1", "2", "3", "4", "5"]
        assert model.headerData(0, Qt.Orientation.Vertical, Qt.ItemDataRole.ForegroundRole) is None


def test_vertical_header_width_fits_8_digit_numbers_when_filtered(qtbot, tmp_path: Path) -> None:
    """Vertical header width accounts for total_rows so 10000000 isn't clipped on small filters."""
    csv_path = _write_numbered_csv(tmp_path / "width.csv", n_rows=20)
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        model = VirtualCsvTableModel(engine, page_size=16, debounce_ms=0)
        view = SpreadsheetTableView()
        qtbot.addWidget(view)
        view.setModel(model)

        from dataclasses import replace

        # Simulate a 10,000,000-row table filtered down to just 3 visible rows
        big_filtered_snap = replace(
            snap0,
            total_rows=10_000_000,
            visible_rows=3,
            active_filters=(FilterCondition(col_id=snap0.columns[0].col_id, op="lt", value=4),),
            active_sorts=(),
        )
        model.set_snapshot(big_filtered_snap)
        QApplication.processEvents()

        vheader = view.verticalHeader()
        expected_min = vheader.fontMetrics().horizontalAdvance("99999999") + 16
        assert vheader.sizeHint().width() >= expected_min


def test_ctrl_g_filtered_exact_and_hidden_nearest_plus_formula_bar(qtbot, tmp_path: Path) -> None:
    """Ctrl+G jumps to exact or nearest visible unfiltered row with localized statusbar message."""
    set_language("de")
    csv_path = _write_numbered_csv(tmp_path / "goto.csv", n_rows=50)

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_id, c_tag = snap0.columns[0].col_id, snap0.columns[1].col_id

        win = MainWindow(engine=engine)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap0)
        win.show()
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)

        # Filter without sort -> visible original rows: [1, 5, 11, 20, 42]
        snap_f = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_tag, op="equals", value="keep")], []
        )
        win.table_model.set_snapshot(snap_f)
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)
        QApplication.processEvents()

        # 1. Ctrl+G exact visible row ("B11" -> visual row 2, col 1)
        with patch.object(QInputDialog, "getText", return_value=("B11", True)):
            win.open_goto_dialog()
        QApplication.processEvents()
        assert win.table_view.currentIndex() == win.table_model.index(2, 1)
        assert win.formula_bar.address_label.text() == "B11"
        assert "11" in win.formula_bar.address_label.toolTip()
        assert "3" in win.formula_bar.address_label.toolTip()

        # 2. Ctrl+G hidden row ("7" -> nearest between 5 (dist 2) and 11 (dist 4) is 5 -> vis 1)
        with patch.object(QInputDialog, "getText", return_value=("7", True)):
            win.open_goto_dialog()
        QApplication.processEvents()
        assert win.table_view.currentIndex() == win.table_model.index(1, 1)
        assert win.formula_bar.address_label.text() == "B5"
        expected_msg = t("goto.row_filtered_nearest", target=7, actual=5)
        assert win.statusBar().currentMessage() == expected_msg

        # 3. Ctrl+G hidden row ("C40" -> nearest to 42 (dist 2) -> visual row 4, col 2)
        with patch.object(QInputDialog, "getText", return_value=("C40", True)):
            win.open_goto_dialog()
        QApplication.processEvents()
        assert win.table_view.currentIndex() == win.table_model.index(4, 2)
        assert win.formula_bar.address_label.text() == "C42"
        assert win.statusBar().currentMessage() == t(
            "goto.row_filtered_nearest", target=40, actual=42
        )

        # 4. Sorted + filtered -> Ctrl+G "2" jumps to vis 1; FormulaBar shows C2 (no tip)
        snap_fs = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_tag, op="equals", value="keep")],
            [SortSpec(col_id=c_id, descending=True)],
        )
        win.table_model.apply_snapshot(snap_fs)
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)
        with patch.object(QInputDialog, "getText", return_value=("2", True)):
            win.open_goto_dialog()
        QApplication.processEvents()
        assert win.table_view.currentIndex() == win.table_model.index(1, 2)
        assert win.formula_bar.address_label.text() == "C2"
        assert win.formula_bar.address_label.toolTip() == ""

        win.close()
    set_language("de")
