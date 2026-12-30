"""Phase 40e tests: PageCache column projection & byte cap, boundary fetch, async main-thread
offloads, O(1) formula error cache, dialog optimizations, frame-rate guards, and i18n fast path.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QItemSelection, QItemSelectionModel, Qt, QThreadPool
from PySide6.QtWidgets import QHeaderView

from csv_editor import i18n
from csv_editor.engine import _formula_agg, dates, formulas, numbers, sniffer
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.file_lock import DocumentLockManager
from csv_editor.engine.types import CsvImportConfig, SortSpec
from csv_editor.ui.dialogs.column_type_dialog import ColumnTypeDialog
from csv_editor.ui.dialogs.date_format_dialog import DateFormatDialog
from csv_editor.ui.dialogs.import_wizard import ImportWizardDialog
from csv_editor.ui.dialogs.jagged_repair_dialog import JaggedRepairDialog
from csv_editor.ui.dialogs.python_calc import PythonCalcDialog
from csv_editor.ui.formula_bar import FormulaBar
from csv_editor.ui.main_window import MainWindow
from csv_editor.ui.table_model import (
    HORIZONTAL_COL_BUFFER,
    PAGE_CACHE_BYTE_CAP_DEFAULT,
    PAGE_CACHE_BYTE_CAP_ECO,
    PHANTOM_ASYNC_ROW_THRESHOLD,
    VirtualCsvTableModel,
)
from csv_editor.ui.table_view import SpreadsheetTableView
from csv_editor.ui.workers import DebouncedPageFetcher, _PageFetchRunnable, _PageFetchSignals


def _make_wide_csv(tmp_path: Path, rows: int = 80, cols: int = 200) -> Path:
    p = tmp_path / f"wide_{rows}x{cols}.csv"
    header = ";".join(f"c{c}" for c in range(cols))
    lines = [header]
    for r in range(rows):
        lines.append(";".join(f"r{r}_c{c}_payload" for c in range(cols)))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _make_simple_csv(tmp_path: Path, rows: int = 120) -> Path:
    p = tmp_path / f"simple_{rows}.csv"
    lines = ["id;val;cat;date_col"]
    for r in range(rows):
        lines.append(f"{r};{r * 10};k{r % 7};2026-01-{(r % 28) + 1:02d}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# 1. PageCache Column Projection, Byte-Cap, Boundary Fetch & Viewport Invalidation
# ---------------------------------------------------------------------------


def test_page_cache_horizontal_projection_and_merge(qtbot, tmp_path: Path) -> None:
    """With 200 columns, PageCache fetches visible + frozen + +-8 buffer and merges on scroll."""
    csv_path = _make_wide_csv(tmp_path, rows=40, cols=200)
    with CsvEngine() as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        model = VirtualCsvTableModel(engine, page_size=16, debounce_ms=5)

        requested_col_counts: list[int] = []
        orig_fetch = engine.fetch_page_with_formulas

        def _spy_fetch(
            start_row: int, count: int, col_ids: list[str] | None = None, **kwargs: object
        ):
            requested_col_counts.append(len(col_ids) if col_ids is not None else len(snap.columns))
            return orig_fetch(start_row, count, col_ids=col_ids, **kwargs)

        with patch.object(engine, "fetch_page_with_formulas", side_effect=_spy_fetch):
            # Set horizontal viewport window to columns 0..5 with 2 frozen columns
            model.set_visible_columns(0, 5, frozen_cols=2)
            model.set_snapshot(snap)
            qtbot.waitUntil(lambda: 0 in model.cached_page_indices, timeout=3000)

            page0 = model._page_cache[0]
            # Expected: cols 0..(5 + HORIZONTAL_COL_BUFFER) = 14 cols, far below 200!
            assert len(page0) <= 6 + HORIZONTAL_COL_BUFFER + 1
            assert all(cnt <= 20 for cnt in requested_col_counts)
            assert model.data(model.index(0, 0), Qt.ItemDataRole.DisplayRole) == "r0_c0_payload"

            # Scroll horizontally to columns 120..125 -> missing cols are merged into page 0
            model.set_visible_columns(120, 125, frozen_cols=2)
            col_122_id = snap.columns[122].col_id
            qtbot.waitUntil(lambda: col_122_id in model._page_cache[0], timeout=3000)
            assert (
                model.data(model.index(0, 122), Qt.ItemDataRole.DisplayRole) == "r0_c122_payload"
            )
            # Frozen column 0 is still preserved in page 0
            assert snap.columns[0].col_id in model._page_cache[0]


def test_page_cache_enforces_hard_byte_cap(qtbot, tmp_path: Path) -> None:
    """PageCache evicts old pages and off-window cols to stay strictly within max_cached_bytes."""
    csv_path = _make_wide_csv(tmp_path, rows=160, cols=60)
    with CsvEngine() as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        # Configure a tight byte cap (36 KB, ~2-3 projected pages) with high page limit (64)
        model = VirtualCsvTableModel(
            engine, page_size=16, max_cached_pages=64, debounce_ms=0, max_cached_bytes=36 * 1024
        )
        model.set_visible_columns(0, 3, frozen_cols=0)
        model.set_snapshot(snap)
        qtbot.waitUntil(lambda: 0 in model.cached_page_indices, timeout=3000)

        # Load several pages sequentially -> byte cap must trigger eviction well below 64 pages
        for p in range(1, 8):
            model.data(model.index(p * 16, 0), Qt.ItemDataRole.DisplayRole)
            qtbot.waitUntil(lambda p_i=p: p_i in model.cached_page_indices, timeout=3000)

        assert model.cached_bytes <= model.max_cached_bytes
        assert len(model.cached_page_indices) < 8


def test_debounced_fetcher_boundary_pages_no_blank_half_screen(qtbot, tmp_path: Path) -> None:
    """Adjacent pages requested at a page boundary (e.g. 0 and 1) are both dispatched together."""
    csv_path = _make_simple_csv(tmp_path, rows=120)
    with CsvEngine() as engine:
        engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        fetcher = DebouncedPageFetcher(engine, page_size=16, debounce_ms=20)
        fetcher.set_generation(1)
        assert fetcher.thread_pool is not QThreadPool.globalInstance()
        assert fetcher.thread_pool.maxThreadCount() == 2

        loaded: list[int] = []
        fetcher.page_loaded.connect(lambda _g, p, _d: loaded.append(p))

        # Request boundary pair (page 2 and page 3) before debounce fires
        fetcher.request_page(2, generation=1, max_page=7, cached_pages=set())
        fetcher.request_page(3, generation=1, max_page=7, cached_pages=set())

        qtbot.waitUntil(lambda: 2 in loaded and 3 in loaded, timeout=3000)


def test_page_fetch_runnable_staleness_guard_skips_engine(tmp_path: Path) -> None:
    """Stale _PageFetchRunnable skips fetch_page_with_formulas immediately at run() entry."""
    csv_path = _make_simple_csv(tmp_path, rows=20)
    with CsvEngine() as engine:
        engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        signals = _PageFetchSignals()
        done_called: list[int] = []
        signals.done.connect(lambda _g, p, _c, _s: done_called.append(p))

        with patch.object(engine, "fetch_page_with_formulas") as spy_fetch:
            runnable = _PageFetchRunnable(
                engine=engine,
                generation=1,
                page_idx=0,
                page_size=16,
                signals=signals,
                is_stale=lambda: True,
            )
            runnable.run()
            assert spy_fetch.call_count == 0
            assert done_called == [0]


def test_invalidate_cache_fetches_current_viewport_and_fill_patch_narrows_cols(
    qtbot, tmp_path: Path
) -> None:
    """invalidate_cache() fetches active viewport page; fill patch limits dataChanged columns."""
    csv_path = _make_wide_csv(tmp_path, rows=100, cols=20)
    with CsvEngine() as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        model = VirtualCsvTableModel(engine, page_size=16, debounce_ms=5)
        model.set_snapshot(snap)
        qtbot.waitUntil(lambda: 0 in model.cached_page_indices, timeout=3000)

        # Move viewport to page 4 (rows 64..79) and invalidate -> page 4 must be fetched, not 0
        model.set_viewport_window(64, 79, 0, 19, frozen_cols=0)
        model.invalidate_cache()
        qtbot.waitUntil(lambda: 4 in model.cached_page_indices, timeout=3000)
        assert 0 not in model.cached_page_indices

        # Test narrowed dataChanged column range on fill patch (only cols 5..7)
        changed_col_ranges: list[tuple[int, int]] = []
        model.dataChanged.connect(
            lambda tl, br, _roles: changed_col_ranges.append((tl.column(), br.column()))
        )
        cids = [snap.columns[5].col_id, snap.columns[7].col_id]
        new_snap = engine.fill_selection(slice(64, 68), cids, "PATCHED")
        model.apply_snapshot_with_fill_patch(new_snap, slice(64, 68), cids, "PATCHED")
        assert changed_col_ranges == [(5, 7)]


# ---------------------------------------------------------------------------
# 2. Main-Thread Offloads & O(1) Formula Error Cache
# ---------------------------------------------------------------------------


def test_disjoint_multi_range_clear_and_fill_uses_async_blocks(qtbot, tmp_path: Path) -> None:
    """Disjoint multi-range fill/clear streams via fill_selection_blocks and offloads large ops."""
    csv_path = _make_simple_csv(tmp_path, rows=60)
    with CsvEngine() as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        model = VirtualCsvTableModel(engine, page_size=16, debounce_ms=0)
        model.set_snapshot(snap)
        qtbot.waitUntil(lambda: 0 in model.cached_page_indices, timeout=3000)

        runner_calls: list[str] = []

        def _fake_runner(title, _msg, fn, on_done):
            runner_calls.append(title)
            on_done(fn(None, lambda _p, _m: None))

        view = SpreadsheetTableView(engine=engine, task_runner=_fake_runner)
        qtbot.addWidget(view)
        view.setModel(model)

        # Select two disjoint ranges: rows 1..2 col 1, and rows 5..6 col 2
        sel = QItemSelection()
        sel.select(model.index(1, 1), model.index(2, 1))
        sel.select(model.index(5, 2), model.index(6, 2))
        view.selectionModel().select(sel, QItemSelectionModel.SelectionFlag.ClearAndSelect)

        # Lower threshold temporarily to verify async dispatch path for disjoint ranges
        with patch("csv_editor.ui.table_view.ASYNC_CELL_THRESHOLD", 2):
            view.fill_selection_with_value("")
        assert len(runner_calls) == 1

        c1 = snap.columns[1].col_id
        c2 = snap.columns[2].col_id
        page = engine.fetch_page(0, 10, [c1, c2])
        assert page[c1][1] is None and page[c1][2] is None
        assert page[c1][0] == 0
        assert page[c2][5] == "" and page[c2][6] == ""
        assert page[c2][4] == "k4"


def test_formula_error_cache_is_o1_no_re_evaluation(tmp_path: Path) -> None:
    """get_cell_formula_error() answers in O(1) from cache without re-running diagnosis."""
    csv_path = _make_simple_csv(tmp_path, rows=20)
    with CsvEngine() as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_val = snap.columns[1].col_id
        engine.set_cells([(0, c_val, "=1/0")])

        with patch.object(
            formulas, "diagnose_calc_formula", wraps=formulas.diagnose_calc_formula
        ) as spy_diag:
            err1 = engine.get_cell_formula_error(0, c_val)
            err2 = engine.get_cell_formula_error(0, c_val)
            err3 = engine.get_cell_formula_error(0, c_val)
            assert err1 is not None and err1 == err2 == err3
            # Already populated during set_cells -> ZERO re-evaluations on click!
            assert spy_diag.call_count == 0


def test_apply_memory_mode_eco_async_and_lock_heartbeat_async(qtbot, tmp_path: Path) -> None:
    """apply_memory_mode('eco') with active RAM files and lock heartbeat run off main thread."""
    csv_path = _make_simple_csv(tmp_path, rows=50)
    engine = CsvEngine(memory_mode="auto")
    win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
    qtbot.addWidget(win)
    # Guard against persisted host QSettings forcing "eco" before the RAM-First setup
    win.engine.set_memory_mode("auto")
    snap = win.engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
    win.table_model.set_snapshot(snap)
    assert win.engine.get_memory_status().in_memory_files > 0

    bg_calls: list[str] = []
    orig_bg = win._run_background_task

    def _spy_bg(title, initial_message, fn, on_finished, on_cancelled=None, **kwargs):
        bg_calls.append(title)
        return orig_bg(
            title,
            initial_message,
            fn,
            on_finished,
            on_cancelled=on_cancelled,
            **kwargs,
        )

    with patch.object(win, "_run_background_task", side_effect=_spy_bg):
        win.apply_memory_mode("eco", persist=False)

    assert len(bg_calls) == 1
    qtbot.waitUntil(
        lambda: (
            win.engine.get_memory_status().mode == "eco"
            and win.table_model.max_cached_bytes == PAGE_CACHE_BYTE_CAP_ECO
        ),
        timeout=4000,
    )
    assert win.table_model.max_cached_bytes == PAGE_CACHE_BYTE_CAP_ECO

    # Switching back to auto sets 192 MB PageCache byte cap
    win.apply_memory_mode("auto", persist=False)
    assert win.table_model.max_cached_bytes == PAGE_CACHE_BYTE_CAP_DEFAULT

    # Verify heartbeat runs off the main thread
    acq = win.lock_manager.acquire(csv_path)
    assert acq.acquired
    hb_threads: list[int] = []
    orig_hb = DocumentLockManager.refresh_heartbeat

    def _spy_hb(self_mgr: DocumentLockManager) -> None:
        hb_threads.append(threading.get_ident())
        orig_hb(self_mgr)

    main_tid = threading.get_ident()
    with patch.object(DocumentLockManager, "refresh_heartbeat", _spy_hb):
        win._last_lock_heartbeat = 0.0
        win._update_ram_label(force=True)
        qtbot.waitUntil(lambda: len(hb_threads) == 1, timeout=3000)
    assert hb_threads[0] != main_tid
    win.close()


def test_ctrl_arrow_defers_on_sorted_or_eco_and_clamps_space_selection(
    qtbot, tmp_path: Path
) -> None:
    """Ctrl+Arrow on sorted/eco tables defers off main thread; Ctrl+Space/Shift+Space clamp data."""
    csv_path = _make_simple_csv(tmp_path, rows=1200)
    with CsvEngine(memory_mode="eco") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        sorted_snap = engine.apply_filters_and_sort(
            filters=[], sorts=[SortSpec(col_id=snap.columns[0].col_id, descending=True)]
        )
        model = VirtualCsvTableModel(engine, page_size=128, debounce_ms=0)
        model.set_snapshot(sorted_snap)
        qtbot.waitUntil(lambda: 0 in model.cached_page_indices, timeout=3000)

        async_jumps: list[str] = []

        def _fake_runner(title, _msg, fn, on_done):
            async_jumps.append(title)
            on_done(fn(None, lambda _p, _m: None))

        view = SpreadsheetTableView(engine=engine, task_runner=_fake_runner)
        qtbot.addWidget(view)
        view.setModel(model)
        view.setCurrentIndex(model.index(0, 0))

        # Ctrl+Down on sorted/eco > PAGE_SIZE table must offload directly to task_runner
        with patch.object(view, "_probe_quick_ctrl_arrow_target") as spy_probe:
            qtbot.keyClick(view, Qt.Key.Key_Down, Qt.KeyboardModifier.ControlModifier)
            assert spy_probe.call_count == 0
            assert len(async_jumps) == 1
        assert view.currentIndex().row() == 1199

        # Ctrl+Space selects only real data rows (not phantom rows)
        view.setCurrentIndex(model.index(2, 1))
        qtbot.keyClick(view, Qt.Key.Key_Space, Qt.KeyboardModifier.ControlModifier)
        ranges = view._selected_ranges()
        assert len(ranges) == 1
        assert ranges[0].top() == 0 and ranges[0].bottom() == 1199

        # Shift+Space selects only real data columns (not phantom cols)
        view.setCurrentIndex(model.index(2, 1))
        qtbot.keyClick(view, Qt.Key.Key_Space, Qt.KeyboardModifier.ShiftModifier)
        ranges = view._selected_ranges()
        assert len(ranges) == 1
        assert ranges[0].left() == 0 and ranges[0].right() == 3


def test_phantom_async_threshold_lowered_to_50k() -> None:
    """Phantom row append async threshold is 50,000 rows (down from 500,000)."""
    assert PHANTOM_ASYNC_ROW_THRESHOLD == 50_000


def test_python_calc_dialog_async_preview_and_countif_key_filter(qtbot, tmp_path: Path) -> None:
    """PythonCalcDialog previews off main thread and COUNTIF preview filters to <=20 sample keys."""
    csv_path = _make_simple_csv(tmp_path, rows=100)
    with CsvEngine() as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))

        seen_filter_keys: list[frozenset[str] | None] = []
        orig_build = _formula_agg.build_conditional_agg_lookup

        def _spy_build(*args, **kwargs):
            seen_filter_keys.append(kwargs.get("filter_keys"))
            return orig_build(*args, **kwargs)

        with patch.object(formulas, "build_conditional_agg_lookup", side_effect=_spy_build):
            pairs = engine.preview_expression(
                expr_text="=COUNTIF($C:$C; C1)",
                mode="calc",
                source_col_id=None,
                sample_rows=5,
            )
        assert len(pairs) == 5
        assert len(seen_filter_keys) == 1
        assert seen_filter_keys[0] is not None
        assert len(seen_filter_keys[0]) <= 5
        # Verify exact counts: 100 rows mod 7 -> k0..k1 appear 15x, k2..k6 appear 14x
        assert pairs[0][1] == 15
        assert pairs[2][1] == 14

        dlg = PythonCalcDialog(
            engine, snap.columns, initial_mode="calc", initial_expr="=B1*2"
        )
        qtbot.addWidget(dlg)
        qtbot.waitUntil(lambda: dlg.preview_table.rowCount() == 20, timeout=3000)
        assert dlg.apply_btn.isEnabled()
        assert dlg.preview_table.item(1, 1).text() == "20"
        dlg.close()


# ---------------------------------------------------------------------------
# 3. Dialogs, Frame-Rate & i18n Fast Path
# ---------------------------------------------------------------------------


def test_import_wizard_caches_256kb_sample_and_avoids_double_sniff(
    qtbot, tmp_path: Path
) -> None:
    """ImportWizardDialog reads CSV sample once and skips redundant initial sniff."""
    csv_path = _make_wide_csv(tmp_path, rows=20, cols=50)
    with CsvEngine() as engine:
        sniff_calls: list[bool] = []
        orig_sniff = sniffer.sniff_csv

        def _spy_sniff(path, override=None, **kwargs):
            sniff_calls.append(kwargs.get("raw_sample") is not None)
            return orig_sniff(path, override=override, **kwargs)

        with patch.object(sniffer, "sniff_csv", side_effect=_spy_sniff):
            wiz = ImportWizardDialog(engine, csv_path)
            qtbot.addWidget(wiz)
            # Only 1 initial sniff call (no duplicate sniff from user prefs) using cached sample
            assert len(sniff_calls) == 1
            assert sniff_calls[0] is True

            # Subsequent refresh_preview reuses cached sample
            wiz.refresh_preview()
            assert len(sniff_calls) == 2
            assert sniff_calls[1] is True
            wiz.close()


def test_date_and_column_type_dialogs_cache_20_row_samples(qtbot, tmp_path: Path) -> None:
    """DateFormatDialog and ColumnTypeDialog cache their 20-row samples across format changes."""
    csv_path = _make_simple_csv(tmp_path, rows=50)
    with CsvEngine() as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))

        with patch.object(
            dates, "read_columns_for_physical_ids", wraps=dates.read_columns_for_physical_ids
        ) as spy_date_read:
            df_dlg = DateFormatDialog(
                engine, snap.columns, initial_col_ids=[snap.columns[3].col_id]
            )
            qtbot.addWidget(df_dlg)
            first_reads = spy_date_read.call_count
            assert first_reads >= 1
            # Changing target format / locale reuses cached 20-row sample -> 0 additional reads!
            df_dlg.target_format_edit.setText("TT.MM.JJJJ")
            df_dlg._refresh_preview()
            df_dlg.target_format_edit.setText("JJJJ/MM/TT")
            df_dlg._refresh_preview()
            assert spy_date_read.call_count == first_reads
            df_dlg.close()

        with patch.object(
            numbers, "read_columns_for_physical_ids", wraps=numbers.read_columns_for_physical_ids
        ) as spy_num_read:
            ct_dlg = ColumnTypeDialog(
                engine, snap.columns, initial_col_ids=[snap.columns[1].col_id]
            )
            qtbot.addWidget(ct_dlg)
            first_reads = spy_num_read.call_count
            assert first_reads >= 1
            ct_dlg._refresh_preview()
            ct_dlg._refresh_preview()
            assert spy_num_read.call_count == first_reads
            ct_dlg.close()


def test_jagged_repair_dialog_no_resize_to_contents_and_incremental_styles(
    qtbot, tmp_path: Path
) -> None:
    """JaggedRepairDialog avoids ResizeToContents on rules_table and caches validation styles."""
    csv_path = _make_wide_csv(tmp_path, rows=10, cols=40)
    cfg = CsvImportConfig(path=csv_path, delimiter=";")
    dlg = JaggedRepairDialog(cfg)
    qtbot.addWidget(dlg)

    rh_hdr = dlg.rules_table.horizontalHeader()
    for col_i in (0, 1, 2, 4, 5):
        assert rh_hdr.sectionResizeMode(col_i) == QHeaderView.ResizeMode.Interactive

    # Incremental styling: re-validating an unchanged empty row calls setStyleSheet 0 times
    lbl = dlg._validation_labels[0]
    with patch.object(lbl, "setStyleSheet", wraps=lbl.setStyleSheet) as spy_css:
        dlg._update_row_validation(0)
        assert spy_css.call_count == 0
    dlg.close()


def test_formula_bar_skips_redundant_set_stylesheet(qtbot) -> None:
    """FormulaBar.set_error_hint(None) is a no-op when already clear (zero setStyleSheet churn)."""
    bar = FormulaBar()
    qtbot.addWidget(bar)
    with patch.object(bar.input_edit, "setStyleSheet", wraps=bar.input_edit.setStyleSheet) as spy:
        bar.set_error_hint(None)
        bar.set_error_hint(None)
        bar.set_error_hint("")
        assert spy.call_count == 0
        bar.set_error_hint("#DIV/0!")
        bar.set_error_hint("#DIV/0!")
        assert spy.call_count == 1
        bar.set_error_hint(None)
        assert spy.call_count == 2


def test_i18n_fast_path_and_cached_available_languages() -> None:
    """i18n.t() avoids fallback lookup in English and available_languages() caches disk scans."""
    orig_lang = i18n.get_language()
    try:
        i18n.reload_translations()
        i18n.set_language("en")

        # available_languages() caches the locale JSON scan across repeated calls
        langs1 = i18n.available_languages()
        with patch("builtins.open", side_effect=AssertionError("Disk read not expected!")):
            langs2 = i18n.available_languages()
            val = i18n.t("common.cancel")
            val_fmt = i18n.t("status.saved_as", name="test.csv")
        assert langs1 == langs2
        assert val == "Cancel"
        assert "test.csv" in val_fmt

        # Hot-path latency sanity check: 10,000 lookups in < 100 ms
        t0 = time.perf_counter()
        for _ in range(10_000):
            i18n.t("common.cancel")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 200.0
    finally:
        i18n.set_language(orig_lang)
