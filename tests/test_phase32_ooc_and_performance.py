"""Phase 32 tests: Zero-Copy Arrow/Polars Reader, Polars 2.2 OOC Sort/Dedup,
Dynamic RAM Budget, Linux tmpfs Fallback, Lock-Audit & Non-Blocking EditRole.
"""

from __future__ import annotations

import ast
import math
import os
import posixpath
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pytest
from PySide6.QtCore import Qt, QThreadPool

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.exporter import (
    read_columns_as_polars_frame,
    read_columns_for_physical_ids,
    read_row_ids_slice,
)
from csv_editor.engine.operations import apply_filters_and_sort_op, deduplicate_op
from csv_editor.engine.temp_store import (
    ECO_CACHE_BUDGET_BYTES,
    MIN_CACHE_BUDGET_BYTES,
    OS_RAM_RESERVE_BYTES,
    TempStore,
    compute_cache_budget_bytes,
    is_tmpfs_path,
    resolve_default_temp_root,
)
from csv_editor.engine.types import (
    BATCH_SIZE,
    CancelToken,
    CsvImportConfig,
    FilterCondition,
    OperationCancelledError,
    SortSpec,
)
from csv_editor.ui.main_window import MainWindow
from csv_editor.ui.table_model import VirtualCsvTableModel

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from benchmark_suite import PeakRssSampler  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Zero-Copy Arrow/Polars Batch Reader & UI Pure-Python Boundary
# ---------------------------------------------------------------------------


def test_read_columns_as_polars_frame_parity_contiguous_scattered_overlay_inserted(
    tmp_path: Path,
) -> None:
    """Verify exact parity across contiguous, multi-batch, scattered, overlay & inserted rows."""
    n_rows = BATCH_SIZE + 120
    csv_path = tmp_path / "reader_parity.csv"
    with open(csv_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("id;label;price\n")
        for i in range(n_rows):
            fh.write(f"{i};item_{i % 100};{i * 0.25:.2f}\n")

    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="eco") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        # Insert an empty column (ipc_path=None) and 2 synthetic rows (INSERTED_ROW_BIT)
        snap = eng.insert_column(len(snap.columns), "notes")
        snap = eng.insert_rows(2, count=2)
        c_id, c_label, c_price, c_notes = (c.col_id for c in snap.columns)

        # Apply sparse edits: same-type, mixed-type (string in Int64), None, synthetic rows
        snap = eng.set_cells(
            [
                (0, c_id, "MIXED_TEXT"),
                (2, c_label, "inserted_row_A"),
                (2, c_notes, "note_on_inserted"),
                (3, c_price, 999.5),
                (BATCH_SIZE + 5, c_label, "second_batch_edit"),
                (BATCH_SIZE + 5, c_notes, "note_second_batch"),
                (BATCH_SIZE + 10, c_price, None),
            ]
        )
        overlay = eng._get_overlay_for(snap)
        store = eng._temp_store

        # (a) Contiguous slice spanning BATCH_SIZE boundary (pure base IDs)
        contig_range = range(BATCH_SIZE - 15, BATCH_SIZE + 25)
        df_contig = read_columns_as_polars_frame(
            snap.columns, contig_range, store, overlay=overlay, row_id_col="__row_id__"
        )
        py_contig = read_columns_for_physical_ids(
            snap.columns, contig_range, store, overlay=overlay
        )
        assert df_contig["__row_id__"].to_list() == list(contig_range)
        for col in snap.columns:
            assert df_contig[col.col_id].to_list() == py_contig[col.col_id]

        # (b) Contiguous NumPy uint32 array
        np_contig = np.arange(10, 50, dtype=np.uint32)
        df_np = read_columns_as_polars_frame(snap.columns, np_contig, store, overlay=overlay)
        py_np = read_columns_for_physical_ids(
            snap.columns, np_contig.tolist(), store, overlay=overlay
        )
        for col in snap.columns:
            assert df_np[col.col_id].to_list() == py_np[col.col_id]

        # (c) Single-batch scattered IDs (exercises single-batch pc.take fast path)
        single_scattered = np.array([100, 5, 50, 1, 999, 0], dtype=np.uint32)
        df_single = read_columns_as_polars_frame(
            snap.columns, single_scattered, store, overlay=overlay
        )
        py_single = read_columns_for_physical_ids(
            snap.columns, single_scattered.tolist(), store, overlay=overlay
        )
        for col in snap.columns:
            expected = py_single[col.col_id]
            got = df_single[col.col_id].to_list()
            if col.col_id == c_id:
                # Mixed string edit in Int64 column promotes batch to pl.String
                assert got == [None if v is None else str(v) for v in expected]
            else:
                assert got == expected

        # (d) Multi-batch scattered + INSERTED_ROW_BIT rows + out-of-bounds physical ID
        assert snap.base_row_ids_path is not None
        first_10_pids = read_row_ids_slice(snap.base_row_ids_path, 0, 10, store)
        mixed_pids = [
            BATCH_SIZE + 10,
            first_10_pids[2],  # INSERTED_ROW_BIT row 0
            BATCH_SIZE + 5,
            first_10_pids[3],  # INSERTED_ROW_BIT row 1
            0,
            BATCH_SIZE - 1,
            n_rows + 50,  # out-of-bounds physical ID -> must pad with None
        ]
        df_mixed = read_columns_as_polars_frame(
            snap.columns, np.array(mixed_pids, dtype=np.uint32), store, overlay=overlay
        )
        py_mixed = read_columns_for_physical_ids(snap.columns, mixed_pids, store, overlay=overlay)
        for col in snap.columns:
            expected = py_mixed[col.col_id]
            got = df_mixed[col.col_id].to_list()
            if col.col_id == c_id:
                assert got == [None if v is None else str(v) for v in expected]
            else:
                assert got == expected

        # (e) UI boundary: fetch_page() MUST still return plain Python lists only
        page = eng.fetch_page(0, 5)
        assert isinstance(page, dict)
        for cid, col_vals in page.items():
            assert isinstance(cid, str)
            assert type(col_vals) is list
            for v in col_vals:
                assert not isinstance(v, (pa.Array, pa.Scalar, pl.Series))


def test_read_columns_as_polars_frame_zero_copy_uses_from_arrow(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Contiguous reader path feeds Arrow arrays directly to `pl.from_arrow` (no Python lists)."""
    csv_path = tmp_path / "zero_copy.csv"
    csv_path.write_text("a;b\n" + "".join(f"{i};val_{i}\n" for i in range(500)), encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="turbo", custom_budget_mb=64) as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        arrow_inputs: list[type[Any]] = []
        orig_from_arrow = pl.from_arrow

        def _spy_from_arrow(data: Any, *args: Any, **kwargs: Any) -> Any:
            arrow_inputs.append(type(data))
            return orig_from_arrow(data, *args, **kwargs)

        def _forbid_py_reader(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("read_columns_for_physical_ids must not be called")

        monkeypatch.setattr(pl, "from_arrow", _spy_from_arrow)
        monkeypatch.setattr(
            "csv_editor.engine.exporter.read_columns_for_physical_ids", _forbid_py_reader
        )
        df = read_columns_as_polars_frame(
            snap.columns, range(0, 500), eng._temp_store, overlay=None
        )
        assert len(arrow_inputs) == 1
        assert all(
            issubclass(tp, (pa.Array, pa.ChunkedArray, pa.RecordBatch, pa.Table))
            for tp in arrow_inputs
        )
        assert df.height == 500
        assert df.get_column(snap.columns[0].col_id).sum() == sum(range(500))


# ---------------------------------------------------------------------------
# 2. Dynamic Available-RAM Budget & Linux tmpfs Detection
# ---------------------------------------------------------------------------


def test_compute_cache_budget_bytes_respects_os_reserve() -> None:
    """Budget scales from available RAM and leaves >= 512 MB OS reserve across all profiles."""
    mb = 1024 * 1024
    gb = 1024 * mb

    # Very tight RAM (< 512 MB available): collapses safely to MIN_CACHE_BUDGET_BYTES
    for mode in ("eco", "auto", "turbo"):
        assert compute_cache_budget_bytes(mode, available_bytes=300 * mb) == MIN_CACHE_BUDGET_BYTES

    # Borderline tight RAM (600 MB available -> only 88 MB above 512 MB OS reserve)
    for mode in ("eco", "auto", "turbo"):
        b = compute_cache_budget_bytes(mode, available_bytes=600 * mb)
        assert b <= 600 * mb - OS_RAM_RESERVE_BYTES
        assert b == 88 * mb

    # 2 GB available -> eco=128 MB, auto=60% (~1228 MB), turbo=min(78%, avail-512MB)=1536 MB
    eco_2g = compute_cache_budget_bytes("eco", available_bytes=2 * gb)
    auto_2g = compute_cache_budget_bytes("auto", available_bytes=2 * gb)
    turbo_2g = compute_cache_budget_bytes("turbo", available_bytes=2 * gb)
    assert eco_2g == ECO_CACHE_BUDGET_BYTES
    assert auto_2g == int(2 * gb * 0.60)
    assert turbo_2g == 2 * gb - OS_RAM_RESERVE_BYTES
    assert eco_2g < auto_2g < turbo_2g <= 2 * gb - OS_RAM_RESERVE_BYTES

    # 16 GB available -> eco capped at 128 MB, auto ~60%, turbo ~78%
    eco_16g = compute_cache_budget_bytes("eco", available_bytes=16 * gb)
    auto_16g = compute_cache_budget_bytes("auto", available_bytes=16 * gb)
    turbo_16g = compute_cache_budget_bytes("turbo", available_bytes=16 * gb)
    assert eco_16g == ECO_CACHE_BUDGET_BYTES
    assert auto_16g == int(16 * gb * 0.60)
    assert turbo_16g == int(16 * gb * 0.78)
    assert turbo_16g <= 16 * gb - OS_RAM_RESERVE_BYTES

    # Explicit custom_budget_mb is honored up to safe_avail (available - OS reserve)
    assert compute_cache_budget_bytes("turbo", custom_budget_mb=4096, available_bytes=16 * gb) == (
        4096 * mb
    )
    assert compute_cache_budget_bytes("turbo", custom_budget_mb=4096, available_bytes=2 * gb) == (
        2 * gb - OS_RAM_RESERVE_BYTES
    )
    assert compute_cache_budget_bytes("eco", custom_budget_mb=1, available_bytes=16 * gb) == 1 * mb


def test_linux_tmpfs_detection_and_real_disk_fallback(tmp_path: Path) -> None:
    """Detect Linux `tmpfs`/`ramfs` mounts from `/proc/mounts` and fall back to real disk."""
    real_disk_home = tmp_path / "real_disk_home"
    real_disk_home.mkdir()
    real_disk_home_norm = posixpath.normpath(
        (
            os.path.realpath(str(real_disk_home))
            if sys.platform.startswith("linux")
            else str(real_disk_home)
        ).replace("\\", "/")
    )
    real_disk_mount = real_disk_home_norm.replace(" ", "\\040")

    mounts = tmp_path / "proc_mounts"
    mounts.write_text(
        "/dev/nvme0n1p2 / ext4 rw,relatime 0 0\n"
        "tmpfs /tmp tmpfs rw,nosuid,nodev,size=4096M 0 0\n"
        "ramfs /mnt/ram\\040disk ramfs rw 0 0\n"
        "/dev/nvme0n1p3 /var/tmp xfs rw,relatime 0 0\n"
        "/dev/nvme0n1p4 /home ext4 rw,relatime 0 0\n"
        f"/dev/nvme0n1p5 {real_disk_mount} ext4 rw,relatime 0 0\n",
        encoding="utf-8",
    )

    assert is_tmpfs_path(Path("/tmp"), proc_mounts_path=mounts) is True
    assert is_tmpfs_path(Path("/tmp/sub/dir"), proc_mounts_path=mounts) is True
    assert is_tmpfs_path(Path("/mnt/ram disk/foo"), proc_mounts_path=mounts) is True
    assert is_tmpfs_path(Path("/var/tmp"), proc_mounts_path=mounts) is False
    assert (
        is_tmpfs_path(Path("/home/alice/.cache/ArpoGrid/tmp"), proc_mounts_path=mounts) is False
    )

    # Linux with /tmp on tmpfs -> picks writable XDG/home cache dir on real disk first
    cache_candidate = real_disk_home / ".cache" / "ArpoGrid" / "tmp"
    assert is_tmpfs_path(cache_candidate, proc_mounts_path=mounts) is False
    chosen = resolve_default_temp_root(
        None,
        platform_name="linux",
        proc_mounts_path=mounts,
        default_temp_dir=Path("/tmp"),
        linux_fallback_candidates=(cache_candidate, Path("/var/tmp")),
    )
    assert chosen == cache_candidate

    # If first candidate is also on tmpfs -> skips to /var/tmp
    chosen2 = resolve_default_temp_root(
        None,
        platform_name="linux",
        proc_mounts_path=mounts,
        default_temp_dir=Path("/tmp"),
        linux_fallback_candidates=(Path("/tmp/cache"), Path("/var/tmp")),
    )
    assert chosen2 == Path("/var/tmp")

    # Non-Linux platforms keep default temp dir untouched
    chosen_win = resolve_default_temp_root(
        None,
        platform_name="win32",
        proc_mounts_path=mounts,
        default_temp_dir=Path("/tmp"),
        linux_fallback_candidates=(Path("/var/tmp"),),
    )
    assert chosen_win == Path("/tmp")

    # Explicit temp_root is always respected
    explicit = tmp_path / "custom_root"
    assert resolve_default_temp_root(explicit, platform_name="linux", proc_mounts_path=mounts) == (
        explicit
    )


def test_temp_store_sets_and_restores_polars_ooc_env(tmp_path: Path) -> None:
    """TempStore directs POLARS_TEMP_DIR / OOC vars to session dir and restores on close."""
    prev_temp = os.environ.get("POLARS_TEMP_DIR")
    prev_spill = os.environ.get("POLARS_OOC_SPILL_DIR")
    prev_budget = os.environ.get("POLARS_OOC_MEMORY_BUDGET_MB")

    store = TempStore(temp_root=tmp_path, memory_mode="eco")
    try:
        assert Path(os.environ["POLARS_TEMP_DIR"]) == store.polars_temp_dir
        assert Path(os.environ["POLARS_OOC_SPILL_DIR"]) == store.polars_temp_dir
        assert 32 <= int(os.environ["POLARS_OOC_MEMORY_BUDGET_MB"]) <= 96

        store.set_memory_mode("turbo", custom_budget_mb=1024)
        # Phase 40a dual-budget coordination: max(128, min(512, budget_mb // 4))
        assert int(os.environ["POLARS_OOC_MEMORY_BUDGET_MB"]) == 256
    finally:
        store.close_all()

    assert os.environ.get("POLARS_TEMP_DIR") == prev_temp
    assert os.environ.get("POLARS_OOC_SPILL_DIR") == prev_spill
    assert os.environ.get("POLARS_OOC_MEMORY_BUDGET_MB") == prev_budget
    assert not store.session_dir.exists()


# ---------------------------------------------------------------------------
# 3. Hybrid Out-of-Core Sort & Dedup Parity, Cancel & Windows Cleanup
# ---------------------------------------------------------------------------


def test_sort_ram_vs_polars_ooc_vs_run_merge_bit_identical_parity(tmp_path: Path) -> None:
    """All 3 sort paths (RAM-First, Polars 2.2 OOC, Run-Merge) produce bit-identical results."""
    n_rows = BATCH_SIZE + 500
    csv_path = tmp_path / "sort_parity.csv"
    cats = ["Beta", "Alpha", "", "Gamma", "Alpha", ""]
    dates = ["15.03.2024", "02.01.2023", "", "29.11.2025", "15.03.2024", "01.07.2022"]
    with open(csv_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("id;cat;datum;preis;tie_val\n")
        for i in range(n_rows):
            price_str = "" if i % 17 == 0 else f"{((i * 37) % 500) * 0.5:.2f}"
            fh.write(f"{i};{cats[i % len(cats)]};{dates[i % len(dates)]};{price_str};{i % 7}\n")

    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="auto") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        snap = eng.insert_rows(3, count=2)
        c_id, c_cat, c_date, c_price, c_tie = (c.col_id for c in snap.columns)

        # Mix overlay edits: text in numeric column, NaN, inf, date edit, synthetic row values
        snap = eng.set_cells(
            [
                (0, c_cat, "Alpha"),
                (3, c_cat, "Alpha"),
                (3, c_date, "05.05.2024"),
                (3, c_price, 12.5),
                (4, c_cat, ""),
                (4, c_price, "NOT_A_NUM"),
                (BATCH_SIZE + 10, c_price, float("nan")),
                (BATCH_SIZE + 11, c_price, float("inf")),
                (BATCH_SIZE + 12, c_price, float("-inf")),
                (BATCH_SIZE + 13, c_cat, None),
            ]
        )
        overlay = eng._get_overlay_for(snap)
        store = eng._temp_store

        sort_cases = [
            # Multi-column text + numeric + tie stability (maintain_order=True)
            (
                [],
                [
                    SortSpec(col_id=c_cat, descending=False, nulls_last=True),
                    SortSpec(col_id=c_price, descending=True, nulls_last=True),
                ],
            ),
            # Descending text + nulls_first + ascending numeric
            (
                [],
                [
                    SortSpec(col_id=c_cat, descending=True, nulls_last=False),
                    SortSpec(col_id=c_price, descending=False, nulls_last=False),
                ],
            ),
            # German date column sort + filter combination
            (
                [FilterCondition(col_id=c_tie, op="lte", value=4)],
                [
                    SortSpec(col_id=c_date, descending=False, nulls_last=True),
                    SortSpec(col_id=c_tie, descending=True, nulls_last=True),
                ],
            ),
        ]

        for filters, sorts in sort_cases:
            snap_ram = apply_filters_and_sort_op(
                snap,
                filters,
                sorts,
                overlay,
                store,
                ooc_threshold_bytes=10**9,
            )
            snap_polars_ooc = apply_filters_and_sort_op(
                snap,
                filters,
                sorts,
                overlay,
                store,
                ooc_threshold_bytes=1,
                ooc_strategy="polars_ooc",
            )
            snap_run_merge = apply_filters_and_sort_op(
                snap,
                filters,
                sorts,
                overlay,
                store,
                ooc_threshold_bytes=1,
                ooc_strategy="run_merge",
            )

            assert (
                snap_ram.visible_rows
                == snap_polars_ooc.visible_rows
                == snap_run_merge.visible_rows
            )
            assert snap_ram.view_row_ids_path is not None
            assert snap_polars_ooc.view_row_ids_path is not None
            assert snap_run_merge.view_row_ids_path is not None

            ids_ram = read_row_ids_slice(
                snap_ram.view_row_ids_path, 0, snap_ram.visible_rows, store
            )
            ids_polars = read_row_ids_slice(
                snap_polars_ooc.view_row_ids_path, 0, snap_polars_ooc.visible_rows, store
            )
            ids_merge = read_row_ids_slice(
                snap_run_merge.view_row_ids_path, 0, snap_run_merge.visible_rows, store
            )
            assert ids_polars == ids_ram, f"Polars OOC mismatch for sorts={sorts}"
            assert ids_merge == ids_ram, f"Run-Merge mismatch for sorts={sorts}"

            store.remove_file(snap_ram.view_row_ids_path)
            store.remove_file(snap_polars_ooc.view_row_ids_path)
            store.remove_file(snap_run_merge.view_row_ids_path)

        # Confirm zero leftover sort_keys / sort_run scratch files in session_dir
        leftovers = [
            p.name
            for p in store.session_dir.glob("*.arrow")
            if p.name.startswith(("sort_keys_", "sort_run_"))
        ]
        assert leftovers == []


def test_deduplicate_ram_vs_polars_ooc_parity_and_cleanup(tmp_path: Path) -> None:
    """Deduplicate RAM-First vs Polars 2.2 OOC yields identical surviving row IDs & order."""
    n_rows = BATCH_SIZE + 250
    csv_path = tmp_path / "dedup_parity.csv"
    with open(csv_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("k1;k2;payload\n")
        for i in range(n_rows):
            k1 = "" if i % 11 == 0 else f"K{i % 200}"
            k2 = f"{i % 5}"
            fh.write(f"{k1};{k2};row_{i}\n")

    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="auto") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        c_k1, c_k2, c_pay = (c.col_id for c in snap.columns)
        # Add None vs "" distinctness + mixed overlay edit
        snap = eng.set_cells([(0, c_k1, None), (1, c_k1, ""), (BATCH_SIZE + 3, c_k2, "MIXED")])
        overlay = eng._get_overlay_for(snap)
        store = eng._temp_store

        for keep in ("first", "last"):
            snap_ram, rem_ram = deduplicate_op(
                snap,
                [c_k1, c_k2],
                keep,  # type: ignore[arg-type]
                overlay,
                store,
                ooc_threshold_bytes=10**9,
            )
            snap_ooc, rem_ooc = deduplicate_op(
                snap,
                [c_k1, c_k2],
                keep,  # type: ignore[arg-type]
                overlay,
                store,
                ooc_threshold_bytes=1,
            )
            assert rem_ooc == rem_ram > 0
            assert snap_ooc.total_rows == snap_ram.total_rows
            assert snap_ram.base_row_ids_path is not None
            assert snap_ooc.base_row_ids_path is not None
            ids_ram = read_row_ids_slice(snap_ram.base_row_ids_path, 0, snap_ram.total_rows, store)
            ids_ooc = read_row_ids_slice(snap_ooc.base_row_ids_path, 0, snap_ooc.total_rows, store)
            assert ids_ooc == ids_ram

            store.remove_file(snap_ram.base_row_ids_path)
            store.remove_file(snap_ooc.base_row_ids_path)

        # No-duplicates case on unique payload column returns unchanged snapshot with 0 temp leaks
        snap_noop, rem_noop = deduplicate_op(
            snap, [c_pay], "first", overlay, store, ooc_threshold_bytes=1
        )
        assert rem_noop == 0
        assert snap_noop is snap

        leftovers = [p.name for p in store.session_dir.glob("dedup_keys_*.arrow")]
        assert leftovers == []


@pytest.mark.parametrize("strategy", ["polars_ooc", "run_merge"])
def test_ooc_sort_and_dedup_cancel_cleans_up_temp_files_without_winerror32(
    tmp_path: Path, strategy: str
) -> None:
    """Cooperative cancellation mid-OOC cleans up all scratch IPC files cleanly on Windows."""
    n_rows = BATCH_SIZE * 2 + 100
    csv_path = tmp_path / f"cancel_{strategy}.csv"
    with open(csv_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("id;txt\n")
        for i in range(n_rows):
            fh.write(f"{i};payload_{(i * 97) % 10000:05d}_{'X' * 30}\n")

    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="eco") as eng:
        session_dir = eng._temp_store.session_dir
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        c_txt = snap.columns[1].col_id
        overlay = eng._get_overlay_for(snap)
        store = eng._temp_store

        token = CancelToken()

        def _cancel_midway(pct: int, _msg: str) -> None:
            if pct >= 50:
                token.cancel()

        with pytest.raises(OperationCancelledError):
            apply_filters_and_sort_op(
                snap,
                [],
                [SortSpec(col_id=c_txt, descending=False)],
                overlay,
                store,
                cancel=token,
                progress=_cancel_midway,
                ooc_threshold_bytes=1,
                ooc_strategy=strategy,  # type: ignore[arg-type]
            )

        leftovers = [
            p.name
            for p in session_dir.glob("*.arrow")
            if p.name.startswith(("sort_keys_", "sort_run_", "view_row_ids_"))
        ]
        assert leftovers == []

        # Also test dedup cancellation
        token2 = CancelToken()

        def _cancel_dedup(pct: int, _msg: str) -> None:
            if pct >= 50:
                token2.cancel()

        with pytest.raises(OperationCancelledError):
            deduplicate_op(
                snap,
                [c_txt],
                "first",
                overlay,
                store,
                cancel=token2,
                progress=_cancel_dedup,
                ooc_threshold_bytes=1,
            )

        dedup_leftovers = [
            p.name
            for p in session_dir.glob("*.arrow")
            if p.name.startswith(("dedup_keys_", "rows_"))
        ]
        assert dedup_leftovers == []

    assert not session_dir.exists()


def test_ooc_eco_sort_bounded_continuous_peak_rss(tmp_path: Path) -> None:
    """Forced OOC eco multi-column long-text sort stays bounded under continuous Peak-RSS."""
    n_rows = 200_000
    csv_path = tmp_path / "ooc_rss.csv"
    with open(csv_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("id;land;beschreibung;preis\n")
        for i in range(n_rows):
            fh.write(
                f"{i};L{i % 5};"
                f"DESC_{(i * 31) % 997:03d}_{'A' * 80}_{i:07d};"
                f"{(i % 1000) * 1.1:.2f}\n"
            )

    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="eco") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        c_land = snap.columns[1].col_id
        c_desc = snap.columns[2].col_id
        c_price = snap.columns[3].col_id
        overlay = eng._get_overlay_for(snap)

        with PeakRssSampler(interval_s=0.025) as sampler:
            sorted_snap = apply_filters_and_sort_op(
                snap,
                [],
                [
                    SortSpec(col_id=c_land, descending=False, nulls_last=True),
                    SortSpec(col_id=c_desc, descending=False, nulls_last=True),
                    SortSpec(col_id=c_price, descending=True, nulls_last=True),
                ],
                overlay,
                eng._temp_store,
                ooc_threshold_bytes=4 * 1024 * 1024,  # force multi-run OOC spill
            )

        assert sorted_snap.visible_rows == n_rows
        assert sampler.peak_rss_mb < 750.0, f"Peak RSS too high: {sampler.peak_rss_mb:.1f} MB"
        leftovers = [
            p.name
            for p in eng._temp_store.session_dir.glob("*.arrow")
            if p.name.startswith(("sort_keys_", "sort_run_"))
        ]
        assert leftovers == []


# ---------------------------------------------------------------------------
# 4. Lock-Audit (Non-Blocking Concurrent Reads) & Non-Blocking EditRole
# ---------------------------------------------------------------------------


def test_csv_engine_heavy_ops_do_not_hold_lock_during_computation(tmp_path: Path) -> None:
    """Heavy CsvEngine operations must release `self._lock` while computing batches."""
    csv_path = tmp_path / "lock_audit.csv"
    with open(csv_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("a;b;c\n")
        for i in range(2_000):
            fh.write(f"{i};{i * 2};txt_{i}\n")

    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="auto") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        c_a, c_b, c_c = (c.col_id for c in snap.columns)
        eng.set_cells([(0, c_c, "=A1+B1")])

        def _assert_non_blocking_during(op_fn: Any) -> None:
            entered = threading.Event()
            release = threading.Event()
            errors: list[BaseException] = []

            def _progress(pct: int, _msg: str) -> None:
                if pct < 100 and not entered.is_set():
                    entered.set()
                    release.wait(timeout=3.0)

            def _worker() -> None:
                try:
                    op_fn(_progress)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            th = threading.Thread(target=_worker, daemon=True)
            th.start()
            assert entered.wait(timeout=3.0), "Worker never reached progress callback"

            # Verify another thread can read snapshot & fetch_page WITHOUT blocking on self._lock!
            t0 = time.perf_counter()
            acquired = eng._lock.acquire(blocking=False)
            if acquired:
                eng._lock.release()
            cur = eng.current_snapshot
            page = eng.fetch_page(0, 5, [c_a])
            _ = eng.can_undo()
            dt = time.perf_counter() - t0

            release.set()
            th.join(timeout=5.0)
            assert not errors, f"Worker raised: {errors}"
            assert acquired, "CsvEngine._lock was held during heavy batch computation!"
            assert cur is not None and len(page[c_a]) == 5
            assert dt < 1.0

        # 1. auto_fill
        _assert_non_blocking_during(
            lambda prog: eng.auto_fill(slice(0, 1), slice(0, 100), [c_c], progress=prog)
        )
        # 2. fill_selection
        _assert_non_blocking_during(
            lambda prog: eng.fill_selection(slice(0, 100), [c_b], "42", progress=prog)
        )
        # 3. paste_tsv_block
        tsv = "\n".join(f"{i}\t{i}" for i in range(20)) + "\n"
        _assert_non_blocking_during(
            lambda prog: eng.paste_tsv_block(0, 0, tsv, progress=prog)
        )
        # 4. delete_visual_rows
        _assert_non_blocking_during(
            lambda prog: eng.delete_visual_rows([slice(10, 20)], progress=prog)
        )


def test_table_model_edit_role_never_blocks_main_thread_and_loads_formulas_async(
    qtbot: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`VirtualCsvTableModel.data(..., EditRole)` performs ZERO sync engine I/O on main thread."""
    csv_path = tmp_path / "nonblocking_editrole.csv"
    csv_path.write_text(
        "a;b;out\n" + "".join(f"{i};{i * 10};0\n" for i in range(3_500)),
        encoding="utf-8",
    )

    main_tid = threading.get_ident()
    main_thread_engine_calls: list[str] = []

    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="eco") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        c_out = snap.columns[2].col_id
        # Put a formula on row 2500 (page 2 — NOT prefetched alongside page 0/1)
        snap = eng.set_cells([(2500, c_out, "=A2501+B2501")])

        model = VirtualCsvTableModel(engine=eng, debounce_ms=0)
        model.set_snapshot(snap)
        qtbot.waitUntil(lambda: 0 in model.cached_page_indices, timeout=3000)
        QThreadPool.globalInstance().waitForDone(2000)
        assert 2 not in model.cached_page_indices

        # Instrument engine methods to flag ANY synchronous call from the Qt main thread
        orig_fetch_page = eng.fetch_page
        orig_fetch_bundle = eng.fetch_page_bundle

        def _checked_fetch(*args: Any, **kwargs: Any) -> Any:
            if threading.get_ident() == main_tid:
                main_thread_engine_calls.append("fetch_page")
            return orig_fetch_page(*args, **kwargs)

        def _checked_bundle(*args: Any, **kwargs: Any) -> Any:
            if threading.get_ident() == main_tid:
                main_thread_engine_calls.append("fetch_page_bundle")
            return orig_fetch_bundle(*args, **kwargs)

        monkeypatch.setattr(eng, "fetch_page", _checked_fetch)
        monkeypatch.setattr(eng, "fetch_page_bundle", _checked_bundle)

        # Query uncached row 2500 (page 2) for DisplayRole & EditRole -> must NOT block main thread
        idx_2500_out = model.index(2500, 2)
        idx_2500_a = model.index(2500, 0)
        assert model.data(idx_2500_out, Qt.ItemDataRole.EditRole) == ""
        assert model.data(idx_2500_a, Qt.ItemDataRole.EditRole) == ""
        assert model.data(idx_2500_a, Qt.ItemDataRole.DisplayRole) == ""
        assert main_thread_engine_calls == [], (
            f"Main-thread blocking calls detected in data(): {main_thread_engine_calls}"
        )

        # Once background page 2 finishes loading, EditRole & DisplayRole serve literal values
        qtbot.waitUntil(lambda: 2 in model.cached_page_indices, timeout=3000)
        assert model.data(idx_2500_out, Qt.ItemDataRole.EditRole) == "=A2501+B2501"
        assert model.data(idx_2500_out, Qt.ItemDataRole.DisplayRole) == "=A2501+B2501"
        assert model.data(idx_2500_a, Qt.ItemDataRole.EditRole) == "2500"
        assert main_thread_engine_calls == []

        # Also verify MainWindow formula bar refreshes automatically when jumping to uncached row
        win = MainWindow(engine=eng)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.show()
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)
        win.table_view.setCurrentIndex(win.table_model.index(2500, 2))
        qtbot.waitUntil(
            lambda: win.formula_bar.input_edit.text() == "=A2501+B2501",
            timeout=3000,
        )
        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


# ---------------------------------------------------------------------------
# 5. Architecture & Encapsulation Guards
# ---------------------------------------------------------------------------


def test_phase32_architecture_boundaries_preserved() -> None:
    """Verify engine/ is PySide6-free, ui/ is pyarrow-free, and IPC I/O stays in temp_store.py."""
    repo_root = Path(__file__).resolve().parents[1]
    engine_dir = repo_root / "src" / "csv_editor" / "engine"
    ui_dir = repo_root / "src" / "csv_editor" / "ui"

    for py_file in engine_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("PySide6"), f"PySide6 in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("PySide6"), f"PySide6 in {py_file}"

        if py_file.name != "temp_store.py":
            src_txt = py_file.read_text(encoding="utf-8")
            assert "pa.OSFile(" not in src_txt, f"Direct pa.OSFile in {py_file}"
            assert "pa.ipc.new_file(" not in src_txt, f"Direct pa.ipc.new_file in {py_file}"
            assert "pa.ipc.open_file(" not in src_txt, f"Direct pa.ipc.open_file in {py_file}"

    for py_file in ui_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("pyarrow"), f"pyarrow in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("pyarrow"), f"pyarrow in {py_file}"


def test_vectorized_formula_sidecar_zero_copy_widening_and_errors(tmp_path: Path) -> None:
    """Zero-copy formula sidecar writer handles Int64, Float64 widening, and #DIV/0! cleanly."""
    n_rows = BATCH_SIZE + 50
    csv_path = tmp_path / "formula_zero_copy.csv"
    with open(csv_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("x;y\n")
        for i in range(n_rows):
            # Batch 0: exact ints; Batch 1: introduces decimal + division by zero!
            y = 0 if i == BATCH_SIZE + 5 else (2 if i < BATCH_SIZE else 3)
            fh.write(f"{i * 2};{y}\n")

    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="eco") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        snap = eng.apply_expression_column(
            target_col_name="ratio",
            overwrite_col_id=None,
            expr_text="=A1/B1",
            mode="calc",
            error_policy="error_code",
        )
        c_ratio = snap.columns[-1].col_id
        first = eng.fetch_page(0, 3, [c_ratio])[c_ratio]
        around_err = eng.fetch_page(BATCH_SIZE + 4, 3, [c_ratio])[c_ratio]
        # Widened to String because row BATCH_SIZE + 5 produced #DIV/0!
        assert first == ["0", "1", "2"]
        assert around_err[1] == "#DIV/0!"
        assert math.isclose(float(around_err[0]), (2 * (BATCH_SIZE + 4)) / 3.0, rel_tol=1e-6)
