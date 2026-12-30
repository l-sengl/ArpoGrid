"""Phase 53a characterization tests: memory & UI behavior on giant cells and wide rows.

Measures continuous Peak-RSS (25 ms via ``PeakRssSampler``), copy factor
(Peak-RSS / cell size), TempStore spill/LRU-bypass telemetry, UI Main-Thread
blocking durations, and error propagation without modifying any production code.

Environment variables (all optional):
- ``GIANT_CELL_MB``: Giant payload size in MiB (default: ``64`` for fast regular runs;
  opt-in larger sweeps e.g. ``128``, ``256``, ``512``).
- ``GIANT_CELL_EXTREME``: Set to ``1`` to run the opt-in ``> 2^31`` byte (> 2 GiB)
  subprocess characterization test (Gang 2 ``csv.Error`` + Gang 1 Polars/Rust abort check).
- ``GIANT_CELL_REPORT_JSON``: Optional path to append JSON-lines metric records for
  collecting structured benchmark tables.
"""

from __future__ import annotations

import csv
import gc
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import psutil
import pyarrow as pa
import pytest
from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtWidgets import QApplication

from csv_editor.engine._giant_cell_guards import (
    POLARS_PRESCAN_HEADROOM_DIVISOR,
    POLARS_PRESCAN_MIN_BYTES,
    available_ram_headroom_bytes,
)
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.importer import _choose_fast_import_backend
from csv_editor.engine.types import (
    DISPLAY_TRUNCATION_CHARS,
    CsvExportConfig,
    CsvImportConfig,
    MemoryMode,
    SortSpec,
)
from csv_editor.ui._text_safety import MAX_EDITOR_TEXT_LENGTH
from csv_editor.ui.main_window import MainWindow
from csv_editor.ui.workers import TaskWorker

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from benchmark_suite import PeakRssSampler  # noqa: E402
from generate_giant_cell_csv import (  # noqa: E402
    BYTES_PER_MIB,
    GiantCellFileInfo,
    generate_giant_cell_csv,
)


def _giant_cell_mb() -> float:
    return float(os.environ.get("GIANT_CELL_MB", "64"))


def _giant_ui_cell_mb() -> float:
    """Default UI test cell size (MiB).

    Qt's QStyledItemDelegate shapes the full DisplayRole string on the Main Thread
    (~1.5 s per MiB), so a 64 MiB cell freezes offscreen Qt for > 3 minutes. Defaulting
    to 1 MiB keeps the regular suite fast (~5 s) while still characterizing the freeze.
    """
    return float(os.environ.get("GIANT_UI_CELL_MB", "1"))


def _record_metric(record: dict[str, Any]) -> None:
    """Emit a structured metric line to stdout and optional JSONL report file."""
    print(f"[PHASE53A] {json.dumps(record, ensure_ascii=False)}")
    report_path = os.environ.get("GIANT_CELL_REPORT_JSON")
    if report_path:
        p = Path(report_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _files_byte_identical(path_a: Path, path_b: Path, chunk_size: int = BYTES_PER_MIB) -> bool:
    """Streaming O(1)-RAM byte-for-byte file comparison."""
    if path_a.stat().st_size != path_b.stat().st_size:
        return False
    with open(path_a, "rb") as fa, open(path_b, "rb") as fb:
        while True:
            ba = fa.read(chunk_size)
            bb = fb.read(chunk_size)
            if ba != bb:
                return False
            if not ba:
                return True


def _verify_giant_value(val: Any, expected_bytes: int) -> None:
    """Assert giant string length and boundary markers without copying it."""
    assert isinstance(val, str), f"Expected str, got {type(val).__name__}"
    assert len(val) == expected_bytes, f"len={len(val)} != expected={expected_bytes}"
    if expected_bytes > 32:
        assert val.startswith("GIANT_START:")
        assert val.endswith(":GIANT_END")


@dataclass
class _StageMetrics:
    scenario: str
    stage: str
    memory_mode: str
    gang: str
    cell_mb: float
    chosen_backend: str | None
    elapsed_s: float
    start_rss_mb: float
    peak_rss_mb: float
    end_rss_mb: float
    peak_delta_mb: float
    copy_factor_peak: float
    copy_factor_delta: float
    spilled_files: int
    in_memory_files: int
    disk_cache_bytes: int
    disk_reads: int
    disk_writes: int
    cache_budget_mb: float
    peak_temp_disk_mb: float
    status: str
    error_type: str | None = None
    error_msg: str | None = None


def _measure_stage(
    engine: CsvEngine,
    *,
    scenario: str,
    stage: str,
    memory_mode: str,
    gang: str,
    cell_mb: float,
    chosen_backend: str | None,
    fn: Any,
) -> tuple[Any, _StageMetrics]:
    """Run ``fn()`` under continuous 25 ms Peak-RSS sampling and capture telemetry."""
    gc.collect()
    pa.default_memory_pool().release_unused()
    store = engine._temp_store
    t0 = time.perf_counter()
    res: Any = None
    err_type: str | None = None
    err_msg: str | None = None
    status = "ok"
    sampler = PeakRssSampler(interval_s=0.025, watch_dir=store.session_dir)
    sampler.start()
    try:
        res = fn()
    except BaseException as exc:  # noqa: BLE001
        status = "error"
        err_type = type(exc).__name__
        err_msg = str(exc)[:300]
        raise
    finally:
        sampler.stop()
        dt = time.perf_counter() - t0
        mem = store.get_memory_status()
        disk_cache_bytes = int(store._disk_cache_bytes)
        peak_delta = max(0.0, sampler.peak_rss_mb - sampler.start_rss_mb)
        denom = max(cell_mb, 1e-6)
        metrics = _StageMetrics(
            scenario=scenario,
            stage=stage,
            memory_mode=memory_mode,
            gang=gang,
            cell_mb=round(cell_mb, 2),
            chosen_backend=chosen_backend,
            elapsed_s=round(dt, 4),
            start_rss_mb=round(sampler.start_rss_mb, 2),
            peak_rss_mb=round(sampler.peak_rss_mb, 2),
            end_rss_mb=round(sampler.end_rss_mb, 2),
            peak_delta_mb=round(peak_delta, 2),
            copy_factor_peak=round(sampler.peak_rss_mb / denom, 2),
            copy_factor_delta=round(peak_delta / denom, 2),
            spilled_files=mem.spilled_files,
            in_memory_files=mem.in_memory_files,
            disk_cache_bytes=disk_cache_bytes,
            disk_reads=mem.disk_read_count,
            disk_writes=mem.disk_write_count,
            cache_budget_mb=round(mem.cache_budget_bytes / BYTES_PER_MIB, 2),
            peak_temp_disk_mb=round(sampler.peak_temp_disk_mb, 2),
            status=status,
            error_type=err_type,
            error_msg=err_msg,
        )
        _record_metric(asdict(metrics))
    return res, metrics


@pytest.fixture(scope="module")
def giant_batch0_csv(tmp_path_factory: pytest.TempPathFactory) -> GiantCellFileInfo:
    """Shared batch-0 single giant-cell CSV for the configured ``GIANT_CELL_MB``."""
    base = tmp_path_factory.mktemp("phase53_batch0")
    cell_mb = _giant_cell_mb()
    return generate_giant_cell_csv(
        base / f"giant_batch0_{int(cell_mb)}mb.csv",
        cell_size_mb=cell_mb,
        position="batch0",
        giant_row_index=5,
        rows=128,
        quoted=False,
        embedded_newlines=False,
        mode="single_cell",
    )


def test_generator_streams_without_materializing_giant_cell(tmp_path: Path) -> None:
    """Streaming generator must keep RSS increase tiny compared to the generated giant cell."""
    cell_mb = _giant_cell_mb()
    out_csv = tmp_path / f"stream_check_{int(cell_mb)}mb.csv"

    gc.collect()
    pa.default_memory_pool().release_unused()
    with PeakRssSampler(interval_s=0.025) as sampler:
        info = generate_giant_cell_csv(
            out_csv,
            cell_size_mb=cell_mb,
            position="batch0",
            giant_row_index=3,
            rows=64,
            quoted=True,
            embedded_newlines=True,
        )

    delta_mb = max(0.0, sampler.peak_rss_mb - sampler.start_rss_mb)
    _record_metric(
        {
            "scenario": "generator_streaming",
            "stage": "generate",
            "cell_mb": cell_mb,
            "file_size_mb": round(info.file_size_bytes / BYTES_PER_MIB, 2),
            "elapsed_s": round(info.generation_seconds, 4),
            "start_rss_mb": round(sampler.start_rss_mb, 2),
            "peak_rss_mb": round(sampler.peak_rss_mb, 2),
            "peak_delta_mb": round(delta_mb, 2),
        }
    )

    assert out_csv.exists()
    assert info.file_size_bytes > info.per_cell_bytes
    # Streaming in 1 MiB chunks should never allocate anywhere near the giant cell size
    assert delta_mb < max(24.0, cell_mb * 0.45), (
        f"Generator allocated too much RAM: delta={delta_mb:.1f} MiB for {cell_mb:.1f} MiB cell"
    )


@pytest.mark.parametrize("memory_mode", ["eco", "auto"])
@pytest.mark.parametrize("gang", ["gang1", "gang2"])
def test_giant_cell_pipeline_matrix(
    giant_batch0_csv: GiantCellFileInfo,
    tmp_path: Path,
    memory_mode: MemoryMode,
    gang: Literal["gang1", "gang2"],
) -> None:
    """Characterize Import, fetch_page, atomic byte-identical Export, and Sort on a giant cell."""
    info = giant_batch0_csv
    cell_mb = info.per_cell_bytes / BYTES_PER_MIB
    assert info.giant_row_index is not None

    # Gang 1 uses UTF-8; Gang 2 is cleanly forced via ASCII encoding (not in fast-import
    # encoding allowlist, while still using C csv.reader instead of char-by-char EOL parser).
    encoding = "utf-8" if gang == "gang1" else "ascii"
    cfg = CsvImportConfig(
        path=info.path,
        delimiter=";",
        encoding=encoding,
        line_terminator="auto",
        all_as_text=True,
    )

    chosen_backend, _ = _choose_fast_import_backend(
        cfg, info.path, info.file_size_bytes, memory_mode
    )
    if gang == "gang2":
        assert chosen_backend is None, f"Expected Gang-2 routing, got {chosen_backend!r}"
    else:
        # When system has >= 256 MiB free RAM, Gang-1 backend is selected ("pyarrow" or "polars"),
        # EXCEPT when `auto`/`turbo` triggers Phase 53c's prescan_utf8_quote_safety (> max(64 MiB,
        # headroom // 12)) on a >= 4 MiB newline-free giant cell and intentionally routes to Gang 2.
        avail = psutil.virtual_memory().available
        if avail >= 256 * BYTES_PER_MIB:
            prescan_threshold = max(
                POLARS_PRESCAN_MIN_BYTES,
                available_ram_headroom_bytes(avail) // POLARS_PRESCAN_HEADROOM_DIVISOR,
            )
            if memory_mode != "eco" and info.file_size_bytes > prescan_threshold:
                assert chosen_backend in ("polars", "pyarrow", None)
            else:
                assert chosen_backend in ("polars", "pyarrow")

    scenario = f"batch0_{gang}_{memory_mode}"
    export_path = tmp_path / f"export_{scenario}.csv"
    temp_root = tmp_path / f"temp_{scenario}"

    engine = CsvEngine(temp_root=temp_root, memory_mode=memory_mode)
    session_dir = engine._temp_store.session_dir
    try:
        # 1. Import
        snap, _ = _measure_stage(
            engine,
            scenario=scenario,
            stage="import",
            memory_mode=memory_mode,
            gang=gang,
            cell_mb=cell_mb,
            chosen_backend=chosen_backend,
            fn=lambda: engine.load_csv(cfg),
        )
        assert snap.total_rows == info.total_data_rows
        assert len(snap.columns) == info.total_columns
        giant_col_id = snap.columns[info.giant_col_indices[0]].col_id

        # 2. First fetch_page on the page containing the giant cell
        page1, _ = _measure_stage(
            engine,
            scenario=scenario,
            stage="fetch_page_1",
            memory_mode=memory_mode,
            gang=gang,
            cell_mb=cell_mb,
            chosen_backend=chosen_backend,
            fn=lambda: engine.fetch_page(0, 1024),
        )
        _verify_giant_value(page1[giant_col_id][info.giant_row_index], info.per_cell_bytes)
        del page1

        # 3. Repeated fetch_page
        page2, _ = _measure_stage(
            engine,
            scenario=scenario,
            stage="fetch_page_2",
            memory_mode=memory_mode,
            gang=gang,
            cell_mb=cell_mb,
            chosen_backend=chosen_backend,
            fn=lambda: engine.fetch_page(0, 1024),
        )
        _verify_giant_value(page2[giant_col_id][info.giant_row_index], info.per_cell_bytes)
        del page2

        # 4. Atomic CSV export -> must be byte-identical to source CSV
        _measure_stage(
            engine,
            scenario=scenario,
            stage="export_csv",
            memory_mode=memory_mode,
            gang=gang,
            cell_mb=cell_mb,
            chosen_backend=chosen_backend,
            fn=lambda: engine.export_csv(
                CsvExportConfig(path=export_path, delimiter=";", line_terminator="\n"),
                only_visible=False,
            ),
        )
        assert export_path.exists()
        assert _files_byte_identical(info.path, export_path), (
            f"Exported CSV differs from original for {scenario}"
        )

        # 5. Sort on the giant-cell column
        snap_sorted, _ = _measure_stage(
            engine,
            scenario=scenario,
            stage="sort_giant_col",
            memory_mode=memory_mode,
            gang=gang,
            cell_mb=cell_mb,
            chosen_backend=chosen_backend,
            fn=lambda: engine.apply_filters_and_sort(
                filters=[],
                sorts=[SortSpec(col_id=giant_col_id, descending=False, nulls_last=True)],
            ),
        )
        assert snap_sorted.visible_rows == info.total_data_rows
        # "GIANT_START:..." sorts before "normal_val_..." in ASCII order ('G' < 'n')
        sorted_page = engine.fetch_page(0, 16, col_ids=[giant_col_id])
        _verify_giant_value(sorted_page[giant_col_id][0], info.per_cell_bytes)
        del sorted_page
    finally:
        engine.close()

    assert engine._temp_store.open_reader_count == 0
    assert not session_dir.exists()


def test_giant_cell_oversized_batch_bypasses_lru_cache(
    giant_batch0_csv: GiantCellFileInfo, tmp_path: Path
) -> None:
    """When a RecordBatch exceeds TempStore's cache budget, it spills & bypasses the LRU cache."""
    info = giant_batch0_csv
    cell_mb = info.per_cell_bytes / BYTES_PER_MIB
    assert info.giant_row_index is not None

    # Force budget strictly below batch.nbytes so fits_budget == False even at default 64 MiB
    tight_budget_mb = max(16, int(cell_mb // 2))
    assert tight_budget_mb * BYTES_PER_MIB < info.per_cell_bytes

    engine = CsvEngine(
        temp_root=tmp_path / "temp_lru_bypass",
        memory_mode="eco",
        custom_budget_mb=tight_budget_mb,
    )
    try:
        snap = engine.load_csv(
            CsvImportConfig(
                path=info.path,
                delimiter=";",
                encoding="ascii",
                line_terminator="auto",
                all_as_text=True,
            )
        )
        giant_col_id = snap.columns[info.giant_col_indices[0]].col_id
        store = engine._temp_store
        assert store.spilled_file_count >= 1
        assert store.in_memory_file_count == 0
        assert store._disk_cache_bytes == 0

        disk_reads: list[int] = []
        for attempt in range(1, 4):
            page = engine.fetch_page(0, 32, col_ids=[giant_col_id])
            _verify_giant_value(page[giant_col_id][info.giant_row_index], info.per_cell_bytes)
            del page
            disk_reads.append(store.disk_read_count)
            assert store._disk_cache_bytes == 0, (
                f"Oversized batch entered LRU cache on fetch #{attempt}: "
                f"disk_cache_bytes={store._disk_cache_bytes}"
            )

        assert disk_reads[0] < disk_reads[1] < disk_reads[2], (
            f"Expected disk reads to climb on repeated fetches of oversized batch: {disk_reads}"
        )
        _record_metric(
            {
                "scenario": "oversized_lru_bypass",
                "stage": "repeated_fetch_page",
                "cell_mb": round(cell_mb, 2),
                "budget_mb": round(store.cache_budget_bytes / BYTES_PER_MIB, 2),
                "spilled_files": store.spilled_file_count,
                "disk_cache_bytes": store._disk_cache_bytes,
                "disk_reads_sequence": disk_reads,
            }
        )
    finally:
        engine.close()


@pytest.mark.parametrize(
    ("variant", "gen_kwargs"),
    [
        ("header", {"position": "header", "rows": 64, "quoted": False, "embedded_newlines": False}),
        (
            "batch1",
            {
                "position": "batch1",
                "giant_row_index": 65_540,
                "rows": 65_600,
                "quoted": False,
                "embedded_newlines": False,
            },
        ),
        (
            "quoted_multiline",
            {
                "position": "batch0",
                "giant_row_index": 4,
                "rows": 64,
                "quoted": True,
                "embedded_newlines": True,
            },
        ),
        (
            "wide_row_64cols",
            {
                "position": "batch0",
                "giant_row_index": 4,
                "rows": 64,
                "quoted": False,
                "embedded_newlines": False,
                "mode": "wide_row",
                "wide_cols": 64,
            },
        ),
    ],
)
def test_giant_cell_positions_and_variants(
    tmp_path: Path, variant: str, gen_kwargs: dict[str, Any]
) -> None:
    """Characterize giant cells in header, batch 1+ (>65,536), quoted multiline, and wide rows."""
    cell_mb = _giant_cell_mb()
    csv_path = tmp_path / f"variant_{variant}.csv"
    export_path = tmp_path / f"export_{variant}.csv"
    info = generate_giant_cell_csv(csv_path, cell_size_mb=cell_mb, **gen_kwargs)

    cfg = CsvImportConfig(
        path=info.path,
        delimiter=";",
        encoding="utf-8",
        line_terminator="auto",
        all_as_text=True,
    )
    chosen_backend, _ = _choose_fast_import_backend(cfg, info.path, info.file_size_bytes, "auto")

    engine = CsvEngine(temp_root=tmp_path / f"temp_{variant}", memory_mode="auto")
    try:
        snap, _ = _measure_stage(
            engine,
            scenario=f"variant_{variant}",
            stage="import",
            memory_mode="auto",
            gang="gang1_auto",
            cell_mb=cell_mb,
            chosen_backend=chosen_backend,
            fn=lambda: engine.load_csv(cfg),
        )
        assert snap.total_rows == info.total_data_rows
        assert len(snap.columns) == info.total_columns

        if info.position == "header":
            giant_col = snap.columns[info.giant_col_indices[0]]
            _verify_giant_value(giant_col.name, info.per_cell_bytes)
        else:
            assert info.giant_row_index is not None
            page_start = (info.giant_row_index // 1024) * 1024
            local_idx = info.giant_row_index - page_start
            page, _ = _measure_stage(
                engine,
                scenario=f"variant_{variant}",
                stage="fetch_page",
                memory_mode="auto",
                gang="gang1_auto",
                cell_mb=cell_mb,
                chosen_backend=chosen_backend,
                fn=lambda: engine.fetch_page(page_start, 1024),
            )
            for col_i in info.giant_col_indices:
                cid = snap.columns[col_i].col_id
                val = page[cid][local_idx]
                _verify_giant_value(val, info.per_cell_bytes)
                if info.embedded_newlines:
                    assert "\n" in val
            del page

        _measure_stage(
            engine,
            scenario=f"variant_{variant}",
            stage="export_csv",
            memory_mode="auto",
            gang="gang1_auto",
            cell_mb=cell_mb,
            chosen_backend=chosen_backend,
            fn=lambda: engine.export_csv(
                CsvExportConfig(path=export_path, delimiter=";", line_terminator="\n"),
                only_visible=False,
            ),
        )
        assert export_path.exists()
        assert _files_byte_identical(info.path, export_path), (
            f"Export mismatch for variant {variant}"
        )
    finally:
        engine.close()


def test_giant_cell_ui_main_thread_blocking(qtbot: Any, tmp_path: Path) -> None:
    """Measure UI Main-Thread blocking for data(DisplayRole), repaint, formula bar, and Ctrl+C."""
    ui_cell_mb = _giant_ui_cell_mb()
    csv_path = tmp_path / f"ui_giant_{ui_cell_mb:g}mb.csv"
    info = generate_giant_cell_csv(
        csv_path,
        cell_size_mb=ui_cell_mb,
        position="batch0",
        giant_row_index=2,
        rows=32,
        quoted=False,
        embedded_newlines=False,
        mode="single_cell",
    )
    cell_mb = info.per_cell_bytes / BYTES_PER_MIB
    assert info.giant_row_index is not None
    giant_row = info.giant_row_index
    giant_col = info.giant_col_indices[0]

    engine = CsvEngine(temp_root=tmp_path / "temp_ui", memory_mode="eco")
    win: MainWindow | None = None
    try:
        snap = engine.load_csv(
            CsvImportConfig(
                path=info.path,
                delimiter=";",
                encoding="utf-8",
                line_terminator="auto",
                all_as_text=True,
            )
        )
        win = MainWindow(engine=engine)
        qtbot.addWidget(win)
        win.resize(1024, 600)
        win.table_model.set_snapshot(snap)
        win.show()
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=15_000)
        QApplication.processEvents()

        model = win.table_model
        view = win.table_view
        idx = model.index(giant_row, giant_col)

        # 1. data(DisplayRole) direct call (Phase 53c Option A: returns 4,096 + "…" preview)
        with PeakRssSampler(interval_s=0.025) as s_data:
            t0 = time.perf_counter()
            disp = model.data(idx, Qt.ItemDataRole.DisplayRole)
            dt_data_ms = (time.perf_counter() - t0) * 1000.0
        assert isinstance(disp, str)
        if info.per_cell_bytes > DISPLAY_TRUNCATION_CHARS:
            assert len(disp) == DISPLAY_TRUNCATION_CHARS + 1
            assert disp.startswith("GIANT_START:")
            assert disp.endswith("…")
        else:
            _verify_giant_value(disp, info.per_cell_bytes)
        del disp

        # 2. Viewport repaint showing the giant cell
        view.scrollTo(idx)
        QApplication.processEvents()
        with PeakRssSampler(interval_s=0.025) as s_paint:
            t0 = time.perf_counter()
            view.viewport().repaint()
            QApplication.processEvents()
            dt_paint_ms = (time.perf_counter() - t0) * 1000.0

        # 3. Formula bar sync when selecting the giant cell (async full-value load via 53c)
        with PeakRssSampler(interval_s=0.025) as s_fbar:
            t0 = time.perf_counter()
            view.setCurrentIndex(idx)
            win._on_current_cell_changed(giant_row, giant_col, report_error=False)
            QApplication.processEvents()
            dt_fbar_ms = (time.perf_counter() - t0) * 1000.0

        if info.per_cell_bytes > MAX_EDITOR_TEXT_LENGTH:
            qtbot.waitUntil(
                lambda: len(win.formula_bar.input_edit.text()) == MAX_EDITOR_TEXT_LENGTH,
                timeout=5000,
            )
            assert win.formula_bar.input_edit.isReadOnly() is True

        # 4. Ctrl+C (copy_selection) on the single giant cell (async via 53c)
        clipboard = QApplication.clipboard()
        assert clipboard is not None
        clipboard.clear()
        with PeakRssSampler(interval_s=0.025) as s_copy:
            t0 = time.perf_counter()
            copied = view.copy_selection()
            qtbot.waitUntil(
                lambda: len(clipboard.text()) >= info.per_cell_bytes, timeout=15_000
            )
            dt_copy_ms = (time.perf_counter() - t0) * 1000.0
        assert copied is True
        clip_text = clipboard.text()
        assert clip_text.endswith("\n")
        _verify_giant_value(clip_text[:-1], info.per_cell_bytes)
        del clip_text
        clipboard.clear()

        _record_metric(
            {
                "scenario": "ui_main_thread_blocking",
                "stage": "ui_ops",
                "cell_mb": round(cell_mb, 2),
                "data_display_ms": round(dt_data_ms, 3),
                "data_peak_rss_mb": round(s_data.peak_rss_mb, 2),
                "repaint_ms": round(dt_paint_ms, 3),
                "repaint_peak_rss_mb": round(s_paint.peak_rss_mb, 2),
                "formula_bar_ms": round(dt_fbar_ms, 3),
                "formula_bar_peak_rss_mb": round(s_fbar.peak_rss_mb, 2),
                "copy_ctrl_c_ms": round(dt_copy_ms, 3),
                "copy_peak_rss_mb": round(s_copy.peak_rss_mb, 2),
            }
        )
    finally:
        if win is not None:
            win.close()
        QThreadPool.globalInstance().waitForDone(5000)
        engine.close()


def test_csv_field_limit_error_propagates_via_task_worker(qtbot: Any) -> None:
    """Verify csv.Error (field larger than field limit) emits TaskWorker.signals.failed."""
    failed_messages: list[str] = []

    def _failing_import(_cancel: Any, _progress: Any) -> None:
        raise csv.Error("field larger than field limit (2147483647)")

    task = TaskWorker(_failing_import)
    task.signals.failed.connect(failed_messages.append)
    QThreadPool.globalInstance().start(task)
    qtbot.waitUntil(lambda: len(failed_messages) == 1, timeout=5000)

    assert "field larger than field limit" in failed_messages[0]


def _run_subprocess_load(
    csv_path: Path,
    temp_root: Path,
    *,
    encoding: str,
    memory_mode: MemoryMode,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Execute ``CsvEngine.load_csv`` in an isolated child process and sample its Peak-RSS."""
    code = (
        "import json, sys, traceback\n"
        "from pathlib import Path\n"
        "from csv_editor.engine.csv_engine import CsvEngine\n"
        "from csv_editor.engine.types import CsvImportConfig\n"
        "csv_path = Path(sys.argv[1])\n"
        "temp_root = Path(sys.argv[2])\n"
        "encoding = sys.argv[3]\n"
        "memory_mode = sys.argv[4]\n"
        "eng = CsvEngine(temp_root=temp_root, memory_mode=memory_mode)\n"
        "try:\n"
        "    snap = eng.load_csv(CsvImportConfig(\n"
        "        path=csv_path, delimiter=';', encoding=encoding,\n"
        "        line_terminator='auto', all_as_text=True,\n"
        "    ))\n"
        "    print('RESULT:' + json.dumps({'status': 'ok', 'rows': snap.total_rows}))\n"
        "except BaseException as exc:\n"
        "    print('RESULT:' + json.dumps({\n"
        "        'status': 'exception',\n"
        "        'error_type': type(exc).__name__,\n"
        "        'error_msg': str(exc)[:300],\n"
        "    }))\n"
        "finally:\n"
        "    eng.close()\n"
    )
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, "-c", code, str(csv_path), str(temp_root), encoding, memory_mode],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    peak_rss_bytes = 0
    ps_proc: psutil.Process | None = None
    try:
        ps_proc = psutil.Process(proc.pid)
    except psutil.Error:
        ps_proc = None

    timed_out = False
    while proc.poll() is None:
        if ps_proc is not None:
            try:
                # On Windows, venv python.exe is a small launcher stub spawning the real
                # interpreter as a child process; sum parent + descendants for true RSS.
                rss = int(ps_proc.memory_info().rss)
                for child in ps_proc.children(recursive=True):
                    try:
                        rss += int(child.memory_info().rss)
                    except psutil.Error:
                        pass
                if rss > peak_rss_bytes:
                    peak_rss_bytes = rss
            except psutil.Error:
                pass
        if (time.perf_counter() - t0) > timeout_s:
            timed_out = True
            proc.kill()
            break
        time.sleep(0.025)

    stdout, stderr = proc.communicate(timeout=10)
    dt = time.perf_counter() - t0

    parsed: dict[str, Any] | None = None
    for line in stdout.splitlines():
        if line.startswith("RESULT:"):
            parsed = json.loads(line[len("RESULT:") :])
            break

    return {
        "exit_code": proc.returncode,
        "timed_out": timed_out,
        "elapsed_s": round(dt, 3),
        "peak_rss_mb": round(peak_rss_bytes / BYTES_PER_MIB, 2),
        "result": parsed,
        "stderr_tail": stderr[-400:] if stderr else "",
    }


@pytest.mark.skipif(
    os.environ.get("GIANT_CELL_EXTREME") != "1",
    reason="Opt-in extreme test (> 2^31 bytes). Set GIANT_CELL_EXTREME=1 to run.",
)
def test_giant_cell_extreme_over_2gib_opt_in(tmp_path: Path) -> None:
    """Characterize > 2^31 byte cell via Gang 2 (csv.Error) and Gang 1 (subprocess abort check)."""
    extreme_bytes = (1 << 31) + 1024  # 2,147,484,672 bytes (> csv.field_size_limit 2^31 - 1)
    csv_path = tmp_path / "giant_over_2gib.csv"
    try:
        info = generate_giant_cell_csv(
            csv_path,
            cell_size_bytes=extreme_bytes,
            position="batch0",
            giant_row_index=1,
            rows=4,
            quoted=False,
            embedded_newlines=False,
        )
        assert info.per_cell_bytes == extreme_bytes

        # Sub-case A: Gang 2 (csv.reader) in isolated subprocess
        res_g2 = _run_subprocess_load(
            csv_path,
            tmp_path / "temp_ext_g2",
            encoding="ascii",
            memory_mode="eco",
            timeout_s=180.0,
        )
        _record_metric(
            {
                "scenario": "extreme_over_2gib_gang2_eco",
                "cell_mb": round(extreme_bytes / BYTES_PER_MIB, 3),
                **res_g2,
            }
        )
        # Either cleanly raises RowMemoryLimitError, csv.Error, or MemoryError
        if res_g2["result"] is not None:
            assert res_g2["result"]["status"] == "exception"
            assert res_g2["result"]["error_type"] in (
                "RowMemoryLimitError",
                "Error",
                "MemoryError",
                "ArrowMemoryError",
            )

        # Sub-case B: Gang 1 (Polars / auto) in isolated subprocess -> captures possible Rust abort
        res_g1 = _run_subprocess_load(
            csv_path,
            tmp_path / "temp_ext_g1",
            encoding="utf-8",
            memory_mode="auto",
            timeout_s=180.0,
        )
        _record_metric(
            {
                "scenario": "extreme_over_2gib_gang1_auto",
                "cell_mb": round(extreme_bytes / BYTES_PER_MIB, 3),
                **res_g1,
            }
        )
        assert res_g1["timed_out"] is False
    finally:
        if csv_path.exists():
            csv_path.unlink()
