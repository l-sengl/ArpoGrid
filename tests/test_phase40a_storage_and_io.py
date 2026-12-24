"""Phase 40a tests: TempStore resolve cache, multi-column batch reads, lock decoupling,
per-file reader refcounting, cached Row-ID reads, 16-column groups, OOC budgets & overlay.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pytest

from csv_editor.engine import _arrow_utils, exporter, importer, temp_store
from csv_editor.engine._out_of_core import compute_ooc_key_budget_bytes, sort_key_batches_hybrid
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.overlay import (
    GLOBAL_OVERLAY_LIMIT_AUTO,
    GLOBAL_OVERLAY_LIMIT_ECO,
    EditOverlay,
    global_overlay_limit_for_mode,
    promote_overlay_column,
    promote_oversized_columns,
)
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    CancelToken,
    ColumnRef,
    CsvExportConfig,
    CsvImportConfig,
    FilterCondition,
    OperationCancelledError,
    SortSpec,
)

# ---------------------------------------------------------------------------
# 1. TempStore Path.resolve() Cache & RAM-Hit Latency
# ---------------------------------------------------------------------------


def test_temp_store_resolve_cache_ram_hit_latency_and_cleanup(tmp_path: Path) -> None:
    """RAM-hit get_column_batch avoids Win32 Path.resolve() syscalls (< 50 us avg) & cleans up."""
    with TempStore(temp_root=tmp_path, memory_mode="auto") as store:
        p = store.next_path("fast", ".arrow")
        schema = pa.schema([pa.field("c0", pa.int64()), pa.field("c1", pa.string())])
        with store.create_writer(p, schema) as w:
            w.write_batch(
                pa.RecordBatch.from_arrays(
                    [
                        pa.array(range(100), type=pa.int64()),
                        pa.array(["x"] * 100, type=pa.string()),
                    ],
                    schema=schema,
                )
            )

        # Warm up + verify alias path maps cleanly
        alias_path = store.session_dir / "." / p.name
        assert store.get_column_batch(alias_path, 0, "c0").to_pylist()[:3] == [0, 1, 2]
        assert p in store._resolved_cache  # noqa: SLF001
        assert alias_path in store._resolved_cache  # noqa: SLF001

        # Benchmark 2,000 RAM-hit lookups (baseline was ~1,217 us/call on Windows)
        n_calls = 2_000
        t0 = time.perf_counter()
        for _ in range(n_calls):
            arr = store.get_column_batch(p, 0, "c0")
        elapsed_us = ((time.perf_counter() - t0) * 1_000_000.0) / n_calls
        assert len(arr) == 100
        assert elapsed_us < 50.0, f"RAM-hit latency too high: {elapsed_us:.1f} us/call"

        # Cleanup on remove_file must drop canonical path & alias from _resolved_cache
        store.remove_file(p)
        assert p not in store._resolved_cache  # noqa: SLF001
        assert alias_path not in store._resolved_cache  # noqa: SLF001

        # Cleanup on release_unreferenced
        p2 = store.next_path("fast2", ".arrow")
        with store.create_writer(p2, schema) as w2:
            w2.write_batch(
                pa.RecordBatch.from_arrays(
                    [pa.array([1], type=pa.int64()), pa.array(["y"], type=pa.string())],
                    schema=schema,
                )
            )
        assert p2 in store._resolved_cache  # noqa: SLF001
        store.release_unreferenced(set())
        assert p2 not in store._resolved_cache  # noqa: SLF001


# ---------------------------------------------------------------------------
# 2. Multi-Column Batch Read (get_columns_batch) & 30-Col Eco Export
# ---------------------------------------------------------------------------


def test_30_column_eco_export_and_stats_single_read_per_batch(tmp_path: Path) -> None:
    """30-col eco export (2 batches) & Polars reads perform exactly 1 disk read per batch."""
    n_cols = 30
    n_rows = BATCH_SIZE + 500
    csv_in = tmp_path / "wide30.csv"
    header = ";".join(f"h{i}" for i in range(n_cols))
    row_tpl = ";".join(str(i) for i in range(n_cols))
    with open(csv_in, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(header + "\n")
        block = (row_tpl + "\n") * 1000
        full, rem = divmod(n_rows, 1000)
        for _ in range(full):
            fh.write(block)
        for _ in range(rem):
            fh.write(row_tpl + "\n")

    with CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_in, delimiter=";"))
        assert len(snap.columns) == n_cols
        # <= 32 cols -> single base IPC file with 2 batches
        assert len({c.ipc_path for c in snap.columns}) == 1
        ipc_path = snap.columns[0].ipc_path
        assert ipc_path is not None
        assert eng._temp_store.open_reader(ipc_path).num_record_batches == 2  # noqa: SLF001

        # 1) Full 30-col export in eco mode -> MUST be exactly 2 disk reads (not 60!)
        reads_before = eng._temp_store.disk_read_count  # noqa: SLF001
        csv_out = tmp_path / "out30.csv"
        eng.export_csv(CsvExportConfig(path=csv_out, delimiter=";", line_terminator="\n"))
        reads_after = eng._temp_store.disk_read_count  # noqa: SLF001
        assert reads_after - reads_before == 2
        assert csv_out.stat().st_size == csv_in.stat().st_size

        # 2) read_columns_as_polars_frame(..., use_cache=False) contiguous -> 2 disk reads
        reads_before = eng._temp_store.disk_read_count  # noqa: SLF001
        df = exporter.read_columns_as_polars_frame(
            snap.columns, range(0, n_rows), eng._temp_store, use_cache=False  # noqa: SLF001
        )
        reads_after = eng._temp_store.disk_read_count  # noqa: SLF001
        assert df.height == n_rows and df.width == n_cols
        assert reads_after - reads_before == 2

        # 3) read_columns_as_polars_frame scattered across both batches -> 2 disk reads
        scattered_ids = np.array([10, BATCH_SIZE + 5, 20, BATCH_SIZE + 10], dtype=np.uint32)
        reads_before = eng._temp_store.disk_read_count  # noqa: SLF001
        df_sc = exporter.read_columns_as_polars_frame(
            snap.columns, scattered_ids, eng._temp_store, use_cache=False  # noqa: SLF001
        )
        reads_after = eng._temp_store.disk_read_count  # noqa: SLF001
        assert df_sc.height == 4 and df_sc.width == n_cols
        assert reads_after - reads_before == 2

        # 4) compute_selection_stats across all 30 columns in eco -> 2 disk reads
        reads_before = eng._temp_store.disk_read_count  # noqa: SLF001
        stats = eng.compute_selection_stats(
            [slice(0, n_rows)], [c.col_id for c in snap.columns]
        )
        reads_after = eng._temp_store.disk_read_count  # noqa: SLF001
        assert stats.cell_count == n_rows * n_cols
        assert reads_after - reads_before == 2


# ---------------------------------------------------------------------------
# 3. Cached Row-ID Reads & NumPy resolve_visual_rows
# ---------------------------------------------------------------------------


def test_row_ids_scroll_pages_single_cached_disk_read_and_numpy_resolve(tmp_path: Path) -> None:
    """10 scroll pages inside spilled Batch 2 of row_ids perform <= 1 disk read."""
    n_rows = 2 * BATCH_SIZE + 20_000
    with TempStore(temp_root=tmp_path, memory_mode="eco") as store:
        def _gen():
            for start in range(0, n_rows, BATCH_SIZE):
                end = min(n_rows, start + BATCH_SIZE)
                yield np.arange(n_rows - start - 1, n_rows - end - 1, -1, dtype=np.uint32)

        row_ids_path, total = _arrow_utils.write_row_id_chunks(_gen(), store, prefix="view")
        assert total == n_rows
        assert store.spilled_file_count == 1

        # Scroll 10 consecutive 1,024-row pages inside Batch 2 (baseline was 20 disk reads!)
        reads_before = store.disk_read_count
        for page in range(10):
            start = 2 * BATCH_SIZE + page * 1024
            ids_list = exporter.read_row_ids_slice(row_ids_path, start, 1024, store)
            assert len(ids_list) == 1024
            assert ids_list[0] == n_rows - start - 1
            assert ids_list[-1] == n_rows - (start + 1023) - 1
        reads_after = store.disk_read_count
        assert reads_after - reads_before <= 1

        # NumPy variant hits the exact same cached Batch 2 -> 0 additional reads
        reads_before_np = store.disk_read_count
        arr_np = exporter.read_row_ids_slice_numpy(row_ids_path, 2 * BATCH_SIZE + 500, 1024, store)
        assert store.disk_read_count == reads_before_np
        assert arr_np.dtype == np.uint32
        assert int(arr_np[0]) == n_rows - (2 * BATCH_SIZE + 500) - 1

        # resolve_visual_rows across single-batch and multi-batch indices via NumPy indexing
        from csv_editor.engine.types import TableSnapshot

        snap = TableSnapshot(
            description="test",
            physical_row_count=n_rows,
            columns=(),
            base_row_ids_path=None,
            total_rows=n_rows,
            view_row_ids_path=row_ids_path,
            visible_rows=n_rows,
        )
        # Single-batch in already-cached Batch 2 -> 0 extra disk reads
        reads_before_res = store.disk_read_count
        vrows_b2 = [2 * BATCH_SIZE + 7, 2 * BATCH_SIZE + 999, 2 * BATCH_SIZE + 7]
        resolved_b2 = _arrow_utils.resolve_visual_rows(snap, vrows_b2, store)
        assert store.disk_read_count == reads_before_res
        assert resolved_b2 == [n_rows - v - 1 for v in vrows_b2]

        # Multi-batch resolve across Batches 0, 1, 2
        vrows_multi = [5, BATCH_SIZE + 42, 2 * BATCH_SIZE + 123, 0]
        resolved_multi = _arrow_utils.resolve_visual_rows(snap, vrows_multi, store)
        assert resolved_multi == [n_rows - v - 1 for v in vrows_multi]


# ---------------------------------------------------------------------------
# 4. Non-Blocking Status, Two-Phase Spill & Per-File Reader Refcounting
# ---------------------------------------------------------------------------


def test_get_memory_status_is_non_blocking_under_lock_contention(tmp_path: Path) -> None:
    """get_memory_status() returns immediately even while another thread holds TempStore._lock."""
    with TempStore(temp_root=tmp_path, memory_mode="auto") as store:
        acquired = threading.Event()
        release = threading.Event()

        def _hold_lock() -> None:
            with store._lock:  # noqa: SLF001
                acquired.set()
                release.wait(timeout=2.0)

        t = threading.Thread(target=_hold_lock)
        t.start()
        try:
            assert acquired.wait(timeout=1.0)
            t0 = time.perf_counter()
            status = store.get_memory_status()
            elapsed = time.perf_counter() - t0
            assert status.mode == "auto"
            assert elapsed < 0.1, f"get_memory_status blocked for {elapsed:.3f}s"
        finally:
            release.set()
            t.join(timeout=2.0)


def test_two_phase_spill_releases_global_lock_during_disk_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two-phase spill performs LZ4 disk writes outside TempStore._lock."""
    with TempStore(temp_root=tmp_path, memory_mode="auto") as store:
        p = store.next_path("spill_test", ".arrow")
        schema = pa.schema([pa.field("x", pa.int64())])
        with store.create_writer(p, schema) as w:
            w.write_batch(pa.RecordBatch.from_arrays([pa.array(range(1000))], schema=schema))

        assert store.in_memory_file_count == 1
        other_thread_acquired_lock = False
        orig_osfile = pa.OSFile

        def _checking_osfile(*args: object, **kwargs: object) -> pa.OSFile:
            nonlocal other_thread_acquired_lock
            res: list[bool] = []

            def _probe() -> None:
                got = store._lock.acquire(blocking=False)  # noqa: SLF001
                if got:
                    store._lock.release()  # noqa: SLF001
                res.append(got)

            probe_t = threading.Thread(target=_probe)
            probe_t.start()
            probe_t.join(timeout=1.0)
            other_thread_acquired_lock = bool(res and res[0])
            return orig_osfile(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(pa, "OSFile", _checking_osfile)
        store.ensure_on_disk(p)
        assert other_thread_acquired_lock is True
        assert store.in_memory_file_count == 0
        assert store.spilled_file_count == 1


def test_per_file_refcounting_no_unrelated_stall_and_eviction_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Per-file refcounting avoids unrelated close_reader stalls & transparently re-opens."""
    monkeypatch.setattr(temp_store, "MAX_OPEN_READERS", 4)
    schema = pa.schema([pa.field("v", pa.int64())])

    with TempStore(temp_root=tmp_path, memory_mode="eco") as store:
        paths: list[Path] = []
        for i in range(6):
            p = store.next_path(f"f{i}", ".arrow")
            with store.create_writer(p, schema) as w:
                w.write_batch(pa.RecordBatch.from_arrays([pa.array([i, i + 10])], schema=schema))
            paths.append(p)

        # Open all 6 -> MAX_OPEN_READERS=4 evicts oldest idle handles (paths[0], paths[1])
        readers = [store.open_reader(p) for p in paths]
        assert store.open_reader_count <= 4

        # Reading from evicted reader[0] must transparently re-open without RuntimeError!
        assert readers[0].get_batch(0).column(0).to_pylist() == [0, 10]
        assert store.open_reader_count <= 4

        # Active read on paths[0] must NOT stall close_reader(paths[5]) or release_unreferenced!
        entry0 = store._open_readers[paths[0]]  # noqa: SLF001
        assert entry0.try_acquire()
        try:
            t0 = time.perf_counter()
            store.close_reader(paths[5])
            removed = store.release_unreferenced(set(paths[:5]))
            elapsed = time.perf_counter() - t0
            assert elapsed < 0.25, f"Unrelated close_reader/GC stalled for {elapsed:.3f}s"
            assert paths[5] in removed

            # Active entry0 (refcount > 0) must NOT be evicted even when opening extra files
            extra_paths: list[Path] = []
            for j in range(5):
                ep = store.next_path(f"extra{j}", ".arrow")
                with store.create_writer(ep, schema) as w:
                    w.write_batch(pa.RecordBatch.from_arrays([pa.array([j])], schema=schema))
                store.open_reader(ep)
                extra_paths.append(ep)
            assert paths[0] in store._open_readers  # noqa: SLF001
            assert not entry0.os_file.closed
        finally:
            entry0.release()

        # Explicit close_reader(paths[1]) MUST raise RuntimeError on stale reader[1]
        r1 = store.open_reader(paths[1])
        store.close_reader(paths[1])
        with pytest.raises(RuntimeError):
            r1.get_batch(0)


# ---------------------------------------------------------------------------
# 5. 16-Column Groups for Wide Tables (> 32 Columns)
# ---------------------------------------------------------------------------


def test_wide_table_16_column_groups_gang1_and_gang2_and_projection(tmp_path: Path) -> None:
    """Tables > 32 cols split into 16-col groups in Gang-1 & Gang-2; filter reads only 1 group."""
    n_cols = 40
    n_rows = 300
    csv_utf8 = tmp_path / "wide40_utf8.csv"
    csv_cp1252 = tmp_path / "wide40_cp1252.csv"
    header = ";".join(f"col{i}" for i in range(n_cols))
    lines = [header]
    for r in range(n_rows):
        lines.append(";".join(f"{r}_{c}" if c != 35 else str(r) for c in range(n_cols)))
    text = "\n".join(lines) + "\n"
    csv_utf8.write_text(text, encoding="utf-8")
    csv_cp1252.write_bytes(text.encode("cp1252"))

    # Gang-1 (UTF-8) -> 40 cols -> ceil(40/16) == 3 groups (16 + 16 + 8)
    with CsvEngine(temp_root=tmp_path / "t1", memory_mode="eco") as eng1:
        snap1 = eng1.load_csv(CsvImportConfig(path=csv_utf8, delimiter=";", all_as_text=False))
        group_paths = [c.ipc_path for c in snap1.columns]
        distinct_groups = list(dict.fromkeys(group_paths))
        assert len(distinct_groups) == 3
        assert all(p is not None and p.name.startswith("base_g") for p in distinct_groups)
        assert len(set(group_paths[0:16])) == 1
        assert len(set(group_paths[16:32])) == 1
        assert len(set(group_paths[32:40])) == 1

        # Filtering ONLY column 35 (in group 2) reads ONLY group 2 -> 1 disk read!
        reads_before = eng1._temp_store.disk_read_count  # noqa: SLF001
        filtered = eng1.apply_filters_and_sort(
            [FilterCondition(col_id="c35", op="gte", value="250")], []
        )
        reads_after = eng1._temp_store.disk_read_count  # noqa: SLF001
        assert filtered.visible_rows == 50
        assert reads_after - reads_before == 1

        page = eng1.fetch_page(0, 3)
        assert page["c0"] == ["250_0", "251_0", "252_0"]
        assert page["c35"] == [250, 251, 252]

    # Gang-2 (cp1252) -> also 3 groups (16 + 16 + 8)
    with CsvEngine(temp_root=tmp_path / "t2", memory_mode="eco") as eng2:
        snap2 = eng2.load_csv(
            CsvImportConfig(path=csv_cp1252, encoding="cp1252", delimiter=";", all_as_text=False)
        )
        distinct_g2 = list(dict.fromkeys(c.ipc_path for c in snap2.columns))
        assert len(distinct_g2) == 3
        assert all(p is not None and p.name.startswith("base_g") for p in distinct_g2)
        page2 = eng2.fetch_page(0, 2)
        assert page2["c35"] == [0, 1]
        assert page2["c39"] == ["0_39", "1_39"]


def test_wide_table_group_scoped_widening_and_cancel_cleanup(tmp_path: Path) -> None:
    """Widening in Batch 1+ rewrites ONLY the affected 16-col group; cancel leaves 0 files."""
    n_cols = 40
    csv_path = tmp_path / "widen40.csv"
    header = ";".join(f"h{i}" for i in range(n_cols))
    rows = [header]
    # Batch 0 (rows 0..7): all integers, with a >53-bit ID in col 36!
    for r in range(8):
        vals = [str(r) for _ in range(n_cols)]
        vals[36] = "9007199254740993"  # 2^53 + 1
        rows.append(";".join(vals))
    # Batch 1 (rows 8..15): col 35 widens Int64->Float64, col 36 widens Int64(>53b)->String
    for r in range(8, 16):
        vals = [str(r) for _ in range(n_cols)]
        vals[35] = f"{r}.5"
        vals[36] = f"{r}.25"
        rows.append(";".join(vals))
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    with TempStore(temp_root=tmp_path / "tw", memory_mode="eco") as store:
        # Use cp1250 to exercise Gang-2 directly (cp1252 uses Gang-1 PyArrow streaming since 40b)
        cfg = CsvImportConfig(path=csv_path, encoding="cp1250", delimiter=";", all_as_text=False)
        snap = importer.import_csv_to_ipc(cfg, store, batch_size=8, memory_mode="eco")
        # Groups 0 & 1 should keep base_g0_0000 and base_g1_0001; only group 2 got rewritten!
        g0 = snap.columns[0].ipc_path
        g1 = snap.columns[16].ipc_path
        g2 = snap.columns[32].ipc_path
        assert g0 is not None and g0.name == "base_g0_0000.arrow"
        assert g1 is not None and g1.name == "base_g1_0001.arrow"
        assert g2 is not None and g2.name.startswith("base_g2_") and g2.name != "base_g2_0002.arrow"
        assert snap.columns[35].dtype == pl.Float64
        assert snap.columns[36].dtype == pl.String  # >53-bit ID protected!

        data = exporter.read_columns_for_physical_ids(
            [snap.columns[35], snap.columns[36]], list(range(16)), store
        )
        assert data["c35"][0] == 0.0 and data["c35"][8] == 8.5
        assert data["c36"][0] == "9007199254740993" and data["c36"][8] == "8.25"

    # Cancellation mid-import must leave 0 orphaned base_g* files on disk
    with TempStore(temp_root=tmp_path / "tc", memory_mode="eco") as store_c:
        cancel = CancelToken()
        cancel.cancel()
        with pytest.raises(OperationCancelledError):
            importer.import_csv_to_ipc(
                CsvImportConfig(path=csv_path, encoding="cp1252", delimiter=";"),
                store_c,
                cancel=cancel,
                batch_size=8,
                memory_mode="eco",
            )
        remaining = [f for f in store_c.session_dir.iterdir() if f.is_file()]
        assert remaining == []


# ---------------------------------------------------------------------------
# 6. Coordinated OOC Budgets, Global Overlay Cap, Vectorized Promote & CoW Formulas
# ---------------------------------------------------------------------------


def test_ooc_budget_coordination_and_read_cache_eviction(tmp_path: Path) -> None:
    """POLARS_OOC_MEMORY_BUDGET_MB & compute_ooc_key_budget_bytes coordinate with TempStore."""
    with TempStore(temp_root=tmp_path, memory_mode="turbo", custom_budget_mb=1024) as store:
        assert int(os.environ["POLARS_OOC_MEMORY_BUDGET_MB"]) == 256
        empty_ooc = compute_ooc_key_budget_bytes(store)

        # Fill a significant portion of TempStore RAM with an in-memory file
        p = store.next_path("big", ".arrow")
        schema = pa.schema([pa.field("v", pa.int64())])
        with store.create_writer(p, schema) as w:
            for _ in range(16):
                w.write_batch(
                    pa.RecordBatch.from_arrays(
                        [pa.array(np.arange(BATCH_SIZE, dtype=np.int64))], schema=schema
                    )
                )
        assert store.in_memory_bytes > 0
        # When remaining headroom drops, compute_ooc_key_budget_bytes stays bounded
        assert compute_ooc_key_budget_bytes(store) <= empty_ooc

    # Eco mode: clean read cache is evicted before OOC sort key accumulation
    with TempStore(temp_root=tmp_path / "eco", memory_mode="eco") as store_eco:
        p_eco = store_eco.next_path("src", ".arrow")
        schema = pa.schema([pa.field("c0", pa.int64())])
        with store_eco.create_writer(p_eco, schema) as w:
            w.write_batch(pa.RecordBatch.from_arrays([pa.array([3, 1, 2])], schema=schema))
        # Populate _block_cache
        _ = store_eco.get_column_batch(p_eco, 0, "c0", use_cache=True)
        assert store_eco._disk_cache_bytes > 0  # noqa: SLF001

        col_ref = ColumnRef("c0", "c0", p_eco, "c0", pl.Int64())
        key_df = pl.DataFrame(
            {"__row_id__": pl.Series([0, 1, 2], dtype=pl.UInt32), "c0": [3, 1, 2]}
        )
        view_p, count, _used_ooc = sort_key_batches_hybrid(
            [key_df],
            [SortSpec("c0")],
            ["c0"],
            {"c0": col_ref},
            EditOverlay(),
            store_eco,
            lambda chunks: _arrow_utils.write_row_id_chunks(chunks, store_eco, prefix="view"),
        )
        assert count == 3
        assert store_eco._disk_cache_bytes == 0  # noqa: SLF001
        store_eco.remove_file(view_p)


def test_global_overlay_limit_and_vectorized_promote_and_cow_formulas(tmp_path: Path) -> None:
    """Global overlay cap promotes largest columns; vectorized promote keeps exact parity; CoW."""
    assert global_overlay_limit_for_mode("eco") == GLOBAL_OVERLAY_LIMIT_ECO == 200_000
    assert global_overlay_limit_for_mode("auto") == GLOBAL_OVERLAY_LIMIT_AUTO == 1_000_000
    assert global_overlay_limit_for_mode("turbo") == GLOBAL_OVERLAY_LIMIT_AUTO == 1_000_000

    with TempStore(temp_root=tmp_path, memory_mode="eco") as store:
        schema = pa.schema(
            [
                pa.field("c0", pa.int64()),
                pa.field("c1", pa.float64()),
                pa.field("c2", pa.bool_()),
                pa.field("c3", pa.int64()),
            ]
        )
        p = store.next_path("base", ".arrow")
        with store.create_writer(p, schema) as w:
            w.write_batch(
                pa.RecordBatch.from_arrays(
                    [
                        pa.array([10, 20, 30, 40, 50], type=pa.int64()),
                        pa.array([1.5, 2.0, None, 4.25, 5.0], type=pa.float64()),
                        pa.array([True, False, None, True, False], type=pa.bool_()),
                        pa.array([1, 9007199254740993, 3, 4, 5], type=pa.int64()),
                    ],
                    schema=schema,
                )
            )
        cols = (
            ColumnRef("c0", "c0", p, "c0", pl.Int64()),
            ColumnRef("c1", "c1", p, "c1", pl.Float64()),
            ColumnRef("c2", "c2", p, "c2", pl.Boolean()),
            ColumnRef("c3", "c3", p, "c3", pl.Int64()),
        )

        # Global cap test: each column <= 4 (below per-col threshold=10), total=10 > global=5
        ov = EditOverlay(
            {
                "c0": {0: 100, 1: 200, 2: 300, 3: 400},
                "c1": {0: "txt", 1: "more", 2: "vals"},
                "c2": {0: "yes", 1: "no"},
                "c3": {0: 1.5},  # Int64 (>53-bit present in col) + float edit -> must widen String!
            }
        )
        new_cols, new_ov = promote_oversized_columns(
            cols,
            physical_row_count=5,
            overlay=ov,
            temp_store=store,
            threshold=10,
            global_threshold=5,
        )
        # c0 (4 edits) and c1 (3 edits) promoted -> remaining total = 3 <= 5
        assert new_ov.total_edit_count() <= 5
        assert "c0" not in new_ov and "c1" not in new_ov
        assert new_cols[0].ipc_path != p and new_cols[1].ipc_path != p
        assert new_cols[2].ipc_path == p

        # Promote c2 (Boolean -> String) & c3 (Int64 >53-bit + Float -> String) directly
        c2_new, ov_after_c2 = promote_overlay_column(new_cols[2], 5, new_ov, store)
        c3_new, ov_after_c3 = promote_overlay_column(new_cols[3], 5, ov_after_c2, store)
        assert ov_after_c3.total_edit_count() == 0

        res = exporter.read_columns_for_physical_ids(
            [new_cols[0], new_cols[1], c2_new, c3_new], [0, 1, 2, 3, 4], store
        )
        assert res["c0"] == [100, 200, 300, 400, 50]
        # Float 2.0 -> "2.0" parity preserved!
        assert res["c1"] == ["txt", "more", "vals", "4.25", "5.0"]
        # Bool True/False -> "True"/"False" parity preserved!
        assert res["c2"] == ["yes", "no", None, "True", "False"]
        # >53-bit Int64 preserved losslessly as String!
        assert res["c3"] == ["1.5", "9007199254740993", "3", "4", "5"]

    # CoW drop_formulas_for_edits: untouched column dicts are shared by identity
    cur_f = {"c0": {0: "=A1+1", 1: "=A2+1"}, "c1": {0: "=B1*2"}, "c2": {5: "=C6"}}
    assert _arrow_utils.drop_formulas_for_edits(cur_f, {"c0": [99]}) is None
    updated_f = _arrow_utils.drop_formulas_for_edits(cur_f, {"c0": [0]})
    assert updated_f is not None
    assert updated_f["c0"] == {1: "=A2+1"}
    assert updated_f["c0"] is not cur_f["c0"]
    assert updated_f["c1"] is cur_f["c1"]
    assert updated_f["c2"] is cur_f["c2"]
