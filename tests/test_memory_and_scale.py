"""Phase 7 tests: 1M-5M row RSS memory budget (< 750 MB), Windows handle cleanup, and shortcuts."""

from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

import psutil
from PySide6.QtCore import Qt, QThreadPool

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.temp_store import cleanup_stale_sessions
from csv_editor.engine.types import (
    CsvExportConfig,
    CsvImportConfig,
    FilterCondition,
    SortSpec,
)
from csv_editor.ui.main_window import MainWindow

# Allow importing the standalone torture generator from tools/
_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from benchmark_suite import PeakRssSampler  # noqa: E402
from generate_torture_csv import generate_torture_csv  # noqa: E402

RSS_HARD_LIMIT_MB: float = 750.0


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def test_memory_and_scale_full_pipeline_under_750mb(tmp_path: Path) -> None:
    """Full pipeline on TORTURE_ROWS (default 1M; stress 5M) staying < 750 MB Peak RSS.

    Uses continuous 25 ms background Peak-RSS sampling *during* every operation so transient
    in-flight memory spikes cannot hide behind post-operation `gc.collect()`.
    """
    rows = int(os.environ.get("TORTURE_ROWS", "1000000"))
    csv_path = tmp_path / f"torture_{rows}.csv"
    export_path = tmp_path / f"export_{rows}.csv"
    temp_root = tmp_path / "temp_store"

    generate_torture_csv(csv_path, rows=rows, delimiter=b";", inject_chaos=True)
    assert csv_path.exists()

    rss_log: list[tuple[str, float, float]] = []

    def _run_checked(stage: str, fn):
        with PeakRssSampler(interval_s=0.025) as sampler:
            res = fn()
        peak_mb = sampler.peak_rss_mb
        end_mb = sampler.end_rss_mb
        rss_log.append((stage, round(peak_mb, 1), round(end_mb, 1)))
        assert peak_mb < RSS_HARD_LIMIT_MB, (
            f"Continuous Peak-RSS limit exceeded during stage {stage!r}: "
            f"peak={peak_mb:.1f} MB (end={end_mb:.1f} MB) >= {RSS_HARD_LIMIT_MB:.1f} MB "
            f"(samples={sampler.samples_count}, history={rss_log})"
        )
        return res

    engine = CsvEngine(temp_root=temp_root)
    session_dir = engine._temp_store.session_dir
    assert session_dir.exists()

    try:
        # 1. Streaming import of torture CSV
        snap_loaded = _run_checked(
            "load_csv",
            lambda: engine.load_csv(
                CsvImportConfig(
                    path=csv_path,
                    delimiter=";",
                    encoding="utf-8",
                    line_terminator="auto",
                )
            ),
        )
        assert snap_loaded.total_rows == rows

        # Resolve key column IDs from torture CSV:
        # 0:id, 1:artikel_nr, 2:kunde, 3:land, 4:netto_preis (col E), 5:menge, 6:status
        col_price_id = snap_loaded.columns[4].col_id
        col_status_id = snap_loaded.columns[6].col_id

        # 2. Insert a target column and run vectorized Calc Auto-Fill across all rows
        snap_with_brutto = engine.insert_column(len(snap_loaded.columns), "brutto_calc")
        brutto_cid = snap_with_brutto.columns[-1].col_id
        engine.set_cells([(0, brutto_cid, "=WENN(E1>50; RUNDEN(E1*1.19; 2); 0)")])
        snap_filled = _run_checked(
            "auto_fill",
            lambda: engine.auto_fill(
                source_rows=slice(0, 1),
                target_rows=slice(0, snap_with_brutto.visible_rows),
                col_ids=[brutto_cid],
            ),
        )
        assert snap_filled.columns[-1].ipc_path is not None

        # 3. Filter status == "FEHLER" + sort by netto_preis DESC
        snap_filtered = _run_checked(
            "apply_filters_and_sort",
            lambda: engine.apply_filters_and_sort(
                filters=[FilterCondition(col_id=col_status_id, op="equals", value="FEHLER")],
                sorts=[SortSpec(col_id=col_price_id, descending=True, nulls_last=True)],
            ),
        )
        assert 0 < snap_filtered.visible_rows < rows

        # 4. Delete filtered rows via UInt32 row mask (no string column rewrite!)
        snap_deleted = _run_checked(
            "delete_filtered_rows",
            lambda: engine.delete_filtered_rows(keep_instead_of_delete=False),
        )
        assert snap_deleted.total_rows == rows - snap_filtered.visible_rows
        assert snap_deleted.active_filters == ()

        # 5. Undo & Redo in O(1)
        snap_undo = _run_checked("undo", engine.undo)
        assert snap_undo.total_rows == rows

        snap_redo = _run_checked("redo", engine.redo)
        assert snap_redo.total_rows == snap_deleted.total_rows

        # 6. Streaming CSV export
        _run_checked(
            "export_csv",
            lambda: engine.export_csv(
                CsvExportConfig(path=export_path, delimiter=";", line_terminator="\n"),
                only_visible=False,
            ),
        )
        assert export_path.exists() and export_path.stat().st_size > 0
    finally:
        # 7. Deterministic close -> 0 open handles and session temp dir completely deleted
        engine.close()

    assert engine._temp_store.open_reader_count == 0
    assert not session_dir.exists(), f"Session temp dir leaked on disk: {session_dir}"
    gc.collect()
    final_rss = _rss_mb()
    assert final_rss < RSS_HARD_LIMIT_MB, (
        f"Post-close RSS exceeded limit: {final_rss:.1f} MB >= {RSS_HARD_LIMIT_MB:.1f} MB"
    )


def test_temp_store_cleanup_stale_sessions(tmp_path: Path) -> None:
    """Orphaned dead-PID session folders older than threshold are removed; live/fresh kept."""
    dead_pid = 999_999_999
    old_dead_dir = tmp_path / f"csv_editor_{dead_pid}_dead00000001"
    fresh_dead_dir = tmp_path / f"csv_editor_{dead_pid}_fresh0000002"
    alive_dir = tmp_path / f"csv_editor_{os.getpid()}_alive0000003"
    unrelated_dir = tmp_path / "other_folder"

    for d in (old_dead_dir, fresh_dead_dir, alive_dir, unrelated_dir):
        d.mkdir(parents=True)
        (d / "dummy.arrow").write_bytes(b"123")

    # Backdate old_dead_dir by 48 hours
    old_mtime = time.time() - (48 * 3600)
    os.utime(old_dead_dir, (old_mtime, old_mtime))

    removed = cleanup_stale_sessions(temp_root=tmp_path, min_age_seconds=24 * 3600)
    assert old_dead_dir.resolve() in removed
    assert not old_dead_dir.exists()
    assert fresh_dead_dir.exists()
    assert alive_dir.exists()
    assert unrelated_dir.exists()


def test_calc_navigation_shortcuts_and_drag_drop_enabled(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = tmp_csv_dir / "shortcuts.csv"
    lines = ["a;b;c"] + [f"{i};x{i};y{i}" for i in range(10)]
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        win = MainWindow(engine=engine)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.show()
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)

        assert win.acceptDrops() is True
        view = win.table_view
        model = win.table_model

        view.setCurrentIndex(model.index(3, 1))

        # Home -> (3, 0), End -> (3, 2)
        qtbot.keyClick(view, Qt.Key.Key_Home)
        assert view.currentIndex() == model.index(3, 0)
        qtbot.keyClick(view, Qt.Key.Key_End)
        assert view.currentIndex() == model.index(3, 2)

        # Ctrl+End -> (9, 2), Ctrl+Home -> (0, 0)
        qtbot.keyClick(view, Qt.Key.Key_End, Qt.KeyboardModifier.ControlModifier)
        assert view.currentIndex() == model.index(9, 2)
        qtbot.keyClick(view, Qt.Key.Key_Home, Qt.KeyboardModifier.ControlModifier)
        assert view.currentIndex() == model.index(0, 0)

        # Ctrl+Space selects entire real data column 0 (clamped to data rows, excluding phantom)
        qtbot.keyClick(view, Qt.Key.Key_Space, Qt.KeyboardModifier.ControlModifier)
        col_ranges = view._selected_ranges()
        assert len(col_ranges) == 1
        assert col_ranges[0].left() == 0 and col_ranges[0].right() == 0
        assert col_ranges[0].top() == 0 and col_ranges[0].bottom() == 9

        # Shift+Space selects entire real data row 2 (clamped to data cols, excluding phantom)
        view.setCurrentIndex(model.index(2, 1))
        qtbot.keyClick(view, Qt.Key.Key_Space, Qt.KeyboardModifier.ShiftModifier)
        row_ranges = view._selected_ranges()
        assert len(row_ranges) == 1
        assert row_ranges[0].top() == 2 and row_ranges[0].bottom() == 2
        assert row_ranges[0].left() == 0 and row_ranges[0].right() == 2

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)
