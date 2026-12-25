"""Phase 43 tests: Storage, Lock, GC & Concurrency-Lifecycle Hardening."""

from __future__ import annotations

import errno
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

from csv_editor.engine._polars_bootstrap import (
    bootstrap_polars_ooc_env,
    resolve_disk_temp_root_stdlib,
)
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.file_lock import (
    DocumentLockManager,
    FileFingerprint,
    _read_lock_info,
    _takeover_guard_path,
    capture_file_fingerprint,
    has_external_modification,
    lock_path_for,
)
from csv_editor.engine.temp_store import TempStore, resolve_default_temp_root
from csv_editor.engine.types import (
    MAX_UNDO_STEPS,
    CancelToken,
    ConcurrentModificationError,
    CsvImportConfig,
    FilterCondition,
    OperationCancelledError,
    SortSpec,
)


def _write_csv(path: Path, header: str, rows: list[str]) -> Path:
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


def _make_batch(n: int = 100, col_name: str = "a") -> pa.RecordBatch:
    return pa.RecordBatch.from_arrays(
        [pa.array([f"val_{i:06d}_" + ("x" * 64) for i in range(n)], type=pa.string())],
        schema=pa.schema([pa.field(col_name, pa.string())]),
    )


def _write_stale_lock(csv_path: Path, token: str = "stale_tok_001") -> Path:
    lpath = lock_path_for(csv_path.resolve())
    payload = {
        "owner_user": "dead_user",
        "hostname": DocumentLockManager()._hostname,  # noqa: SLF001
        "pid": 999_999_991,
        "acquired_at": "2020-01-01T00:00:00",
        "heartbeat_at": time.time() - 3600.0,
        "token": token,
    }
    lpath.write_text(json.dumps(payload), encoding="utf-8")
    return lpath


# ---------------------------------------------------------------------------
# 1. Atomic Stale-Lock Takeover, Safe release() & st_ino Fingerprint
# ---------------------------------------------------------------------------


def test_parallel_stale_lock_takeover_exactly_one_winner(tmp_path: Path) -> None:
    """N concurrent contenders racing on a stale lockfile produce at most one winner."""
    csv_path = _write_csv(tmp_path / "race.csv", "a,b", ["1,2"])
    lpath = _write_stale_lock(csv_path)
    guard_path = _takeover_guard_path(lpath)

    n_threads = 8
    barrier = threading.Barrier(n_threads)
    managers = [DocumentLockManager() for _ in range(n_threads)]
    results: list[Any] = [None] * n_threads

    def _worker(idx: int) -> None:
        barrier.wait(timeout=5.0)
        results[idx] = managers[idx].acquire(csv_path)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=10.0)

    winners = [i for i, r in enumerate(results) if r is not None and r.acquired]
    losers = [i for i, r in enumerate(results) if r is not None and not r.acquired]
    assert len(winners) == 1
    assert len(losers) == n_threads - 1

    winner_mgr = managers[winners[0]]
    disk_info = _read_lock_info(lpath)
    assert disk_info is not None
    assert disk_info.token == winner_mgr._token  # noqa: SLF001
    assert not guard_path.exists()

    for idx in losers:
        res = results[idx]
        assert res.conflict is not None
        assert res.conflict.token == disk_info.token

    winner_mgr.release()
    assert not lpath.exists()


def test_takeover_guard_stale_recovery_and_active_guard_respect(tmp_path: Path) -> None:
    """Stale .takeover guard (>10 s) is recovered; fresh .takeover guard blocks takeover."""
    csv_path = _write_csv(tmp_path / "guard.csv", "a", ["1"])
    lpath = _write_stale_lock(csv_path, token="stale_guard_tok")
    guard_path = _takeover_guard_path(lpath)

    # Active (fresh) guard prevents clobbering
    guard_path.write_text("12345:0\n", encoding="utf-8")
    mgr_blocked = DocumentLockManager()
    res_blocked = mgr_blocked.acquire(csv_path)
    assert res_blocked.acquired is False
    assert guard_path.exists()

    # Age the guard past 10 s -> stale recovery succeeds and cleans up guard
    old_ts = time.time() - 30.0
    os.utime(guard_path, (old_ts, old_ts))
    mgr_ok = DocumentLockManager()
    res_ok = mgr_ok.acquire(csv_path)
    assert res_ok.acquired is True
    assert not guard_path.exists()
    mgr_ok.release()


def test_release_never_deletes_corrupt_or_foreign_lockfile(tmp_path: Path) -> None:
    """`release()` verifies exact token/PID ownership and never unlinks corrupt/foreign locks."""
    csv_path = _write_csv(tmp_path / "rel.csv", "a", ["1"])
    lpath = lock_path_for(csv_path.resolve())

    # Case 1: Lockfile replaced by corrupt/unreadable content (info is None)
    mgr1 = DocumentLockManager()
    assert mgr1.acquire(csv_path).acquired is True
    lpath.write_text("{not valid json!!!", encoding="utf-8")
    mgr1.release()
    assert lpath.exists(), "release() must not delete unreadable/corrupt lockfiles"
    lpath.unlink()

    # Case 2: Lockfile replaced by another owner's token
    mgr2 = DocumentLockManager()
    assert mgr2.acquire(csv_path).acquired is True
    foreign = {
        "owner_user": "other",
        "hostname": "other-host",
        "pid": os.getpid(),
        "acquired_at": "2026-01-01T00:00:00",
        "heartbeat_at": time.time(),
        "token": "foreign_token_xyz",
    }
    lpath.write_text(json.dumps(foreign), encoding="utf-8")
    mgr2.release()
    assert lpath.exists(), "release() must not delete foreign lockfiles"
    lpath.unlink()


def test_file_fingerprint_inode_detection_and_backwards_compat(tmp_path: Path) -> None:
    """`FileFingerprint` detects inode changes with 0 content reads (backwards-compatible)."""
    csv_path = _write_csv(tmp_path / "fp.csv", "a,b", ["1,2"])
    fp = capture_file_fingerprint(csv_path)
    assert fp is not None
    assert has_external_modification(csv_path, fp) is False

    # Backwards-compatible 2-arg construction (ino=None)
    legacy_fp = FileFingerprint(mtime_ns=fp.mtime_ns, size_bytes=fp.size_bytes)
    assert legacy_fp.ino is None
    assert has_external_modification(csv_path, legacy_fp) is False

    # Inode mismatch with identical mtime_ns and size_bytes is detected
    if fp.ino is not None and fp.ino > 0:
        different_ino_fp = FileFingerprint(
            mtime_ns=fp.mtime_ns,
            size_bytes=fp.size_bytes,
            ino=fp.ino + 1,
        )
        assert has_external_modification(csv_path, different_ino_fp) is True


# ---------------------------------------------------------------------------
# 2. Writer Spill Reservation, ENOSPC, Polars-2.2 Bootstrap & Linux tmpfs Warn
# ---------------------------------------------------------------------------


def test_writer_spill_keeps_reservation_until_ram_cleared_and_bounds_parallel_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_switch_to_disk_spill` keeps `_reserved_bytes` booked until `_ram_batches.clear()`."""
    batch = _make_batch(500)
    b_bytes = int(batch.nbytes)

    with TempStore(temp_root=tmp_path, cleanup_stale=False, memory_mode="auto") as store:
        # Tight budget: fits 2 batches total, 3rd triggers spill
        store._cache_budget_bytes = b_bytes * 2 + 1024  # noqa: SLF001

        entered_spill = threading.Event()
        allow_finish_spill = threading.Event()
        observed_during_spill: dict[str, int] = {}

        orig_record = store._record_disk_write  # noqa: SLF001
        first_call = True

        def _hook_record() -> None:
            nonlocal first_call
            if first_call:
                first_call = False
                observed_during_spill["reserved"] = store._writer_reserved_bytes  # noqa: SLF001
                entered_spill.set()
                allow_finish_spill.wait(timeout=5.0)
            orig_record()

        monkeypatch.setattr(store, "_record_disk_write", _hook_record)

        p1 = store.next_path("w1")
        p2 = store.next_path("w2")
        w1 = store.create_writer(p1, batch.schema)
        w1.write_batch(batch)
        w1.write_batch(batch)
        assert w1._reserved_bytes == b_bytes * 2  # noqa: SLF001

        err_holder: list[BaseException] = []

        def _trigger_w1_spill() -> None:
            try:
                w1.write_batch(batch)  # Exceeds budget -> calls _switch_to_disk_spill
                w1.close()
            except BaseException as exc:  # noqa: BLE001
                err_holder.append(exc)

        t1 = threading.Thread(target=_trigger_w1_spill)
        t1.start()
        assert entered_spill.wait(timeout=5.0)

        # While w1 is flushing RAM batches to disk, reservation must still be active!
        assert observed_during_spill["reserved"] == b_bytes * 2
        assert w1._reserved_bytes == b_bytes * 2  # noqa: SLF001
        assert len(w1._ram_batches) == 2  # noqa: SLF001

        # Concurrent writer w2 cannot steal budget while w1 still holds RAM batches
        w2 = store.create_writer(p2, batch.schema)
        w2.write_batch(batch)
        # w2 had to spill immediately because budget was still reserved by w1
        assert w2._ipc_writer is not None  # noqa: SLF001
        w2.close()

        allow_finish_spill.set()
        t1.join(timeout=5.0)
        assert not err_holder
        assert store._writer_reserved_bytes == 0  # noqa: SLF001
        assert store.open_reader(p1).num_record_batches == 3
        assert store.open_reader(p2).num_record_batches == 1


def test_enospc_spill_preserves_ram_copy_and_writer_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`ENOSPC` during RAM-to-disk spill preserves RAM copy & writer reservation until abort."""
    batch = _make_batch(100)

    with TempStore(temp_root=tmp_path, cleanup_stale=False, memory_mode="auto") as store:
        # Part A: committed RAM file stays intact when disk spill fails with ENOSPC
        p_ram = store.next_path("ram_ok")
        with store.create_writer(p_ram, batch.schema) as w:
            w.write_batch(batch)
        assert not store.is_path_spilled(p_ram)

        def _raise_enospc(*_args: Any, **_kwargs: Any) -> int:
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(store, "_write_batches_to_disk_lz4", _raise_enospc)
        with pytest.raises(OSError) as exc_info:
            store.ensure_on_disk(p_ram)
        assert exc_info.value.errno == errno.ENOSPC
        assert not store.is_path_spilled(p_ram)
        assert store.open_reader(p_ram).get_batch(0).num_rows == 100

        # Part B: ManagedIpcWriter._switch_to_disk_spill keeps reservation & batches on ENOSPC
        p_w = store.next_path("w_enospc")
        w2 = store.create_writer(p_w, batch.schema)
        w2.write_batch(batch)
        prev_res = w2._reserved_bytes  # noqa: SLF001
        assert prev_res > 0

        monkeypatch.setattr(pa, "OSFile", _raise_enospc)
        with pytest.raises(OSError) as exc2:
            w2._switch_to_disk_spill()  # noqa: SLF001
        assert exc2.value.errno == errno.ENOSPC
        assert w2._reserved_bytes == prev_res  # noqa: SLF001
        assert len(w2._ram_batches) == 1  # noqa: SLF001
        assert store._writer_reserved_bytes >= prev_res  # noqa: SLF001

        w2.abort()
        assert w2._reserved_bytes == 0  # noqa: SLF001
        assert store._writer_reserved_bytes == 0  # noqa: SLF001


def test_polars_ooc_pre_import_bootstrap_subprocess(tmp_path: Path) -> None:
    """Fresh subprocess proves pre-import bootstrap configures Polars 2.2 OOC budget & spill dir."""
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"memory_mode": "eco"}), encoding="utf-8")

    env = os.environ.copy()
    env["ARPOGRID_CONFIG_PATH"] = str(cfg_path)
    env["POLARS_OOC_LOG_METRICS"] = "1"
    for key in ("POLARS_TEMP_DIR", "POLARS_OOC_SPILL_DIR", "POLARS_OOC_MEMORY_BUDGET_MB"):
        env.pop(key, None)

    script = (
        "import os, sys; "
        "import csv_editor; "
        "assert 'polars' not in sys.modules, 'polars imported too early'; "
        "temp_dir = os.environ['POLARS_TEMP_DIR']; "
        "spill_dir = os.environ['POLARS_OOC_SPILL_DIR']; "
        "budget = int(os.environ['POLARS_OOC_MEMORY_BUDGET_MB']); "
        "assert temp_dir == spill_dir and os.path.isdir(spill_dir); "
        "assert 64 <= budget <= 128, f'unexpected eco budget: {budget}'; "
        "import polars as pl; "
        "df = pl.DataFrame({'a': list(range(100000)), 'b': ['x' * 64] * 100000})"
        ".lazy().sort('a', descending=True).collect(engine='streaming'); "
        "assert len(df) == 100000; "
        "print(f'BOOTSTRAPPED_DIR={spill_dir}'); "
        "print(f'BOOTSTRAPPED_BUDGET={budget}')"
    )

    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    combined = proc.stdout + "\n" + proc.stderr
    assert "spill_stats" in combined or "prefetch_stats" in combined
    spill_dir_line = next(
        line for line in proc.stdout.splitlines() if line.startswith("BOOTSTRAPPED_DIR=")
    )
    spill_dir = Path(spill_dir_line.split("=", 1)[1].strip())
    # Process-scoped bootstrap spill dir was cleaned up on process exit via atexit
    assert not spill_dir.exists()


def test_linux_tmpfs_fallback_logs_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """When only a Linux tmpfs fallback remains, both resolvers warn cleanly without raising."""
    mounts = tmp_path / "proc_mounts"
    mounts.write_text("tmpfs /tmp tmpfs rw,nosuid,nodev 0 0\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        res1 = resolve_default_temp_root(
            platform_name="linux",
            proc_mounts_path=mounts,
            default_temp_dir=Path("/tmp"),
            linux_fallback_candidates=(Path("/tmp/sub1"), Path("/tmp/sub2")),
        )
        res2 = resolve_disk_temp_root_stdlib(
            platform_name="linux",
            proc_mounts_path=mounts,
            default_temp_dir=Path("/tmp"),
            linux_fallback_candidates=(Path("/tmp/sub1"),),
        )

    assert res1 == Path("/tmp")
    assert res2 == Path("/tmp")
    tmpfs_warnings = [r.message for r in caplog.records if "tmpfs" in r.message.lower()]
    assert len(tmpfs_warnings) >= 2

    # Smoke-test bootstrap_polars_ooc_env respects existing env vars unless force=True
    res_env = bootstrap_polars_ooc_env(temp_root=tmp_path)
    assert res_env["POLARS_OOC_MEMORY_BUDGET_MB"]


# ---------------------------------------------------------------------------
# 3. Targeted GC Fast-Path, 0-Leak Cases & Atomic Writer-to-Commit Staging
# ---------------------------------------------------------------------------


def test_set_cells_fast_path_skips_gc_and_zero_leaks_on_all_gc_triggers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ordinary `set_cells` does not call `release_unreferenced`; all 5 GC cases have 0 leaks."""
    csv_path = _write_csv(tmp_path / "gc.csv", "a,b", [f"{i},v{i}" for i in range(20)])

    with CsvEngine(temp_root=tmp_path, memory_mode="eco") as engine:
        engine.load_csv(CsvImportConfig(path=csv_path, delimiter=","))
        col_a = engine.current_snapshot.columns[0].col_id

        gc_calls = 0
        orig_release = engine._temp_store.release_unreferenced

        def _counting_release(refs: set[Path]) -> list[Path]:
            nonlocal gc_calls
            gc_calls += 1
            return orig_release(refs)

        monkeypatch.setattr(engine._temp_store, "release_unreferenced", _counting_release)

        # Ordinary overlay edits must NOT trigger release_unreferenced / iterdir
        for i in range(5):
            engine.set_cells([(i, col_a, f"edited_{i}")])
        assert gc_calls == 0

        # Case 1: Redo discard triggers GC and removes discarded filter view file
        snap_filtered = engine.apply_filters_and_sort(
            [FilterCondition(col_id=col_a, op="contains", value="edited")], []
        )
        view_p = snap_filtered.view_row_ids_path
        assert view_p is not None and view_p.exists()
        engine.undo()
        assert view_p.exists()  # Still on redo stack
        gc_before = gc_calls
        engine.set_cells([(0, col_a, "branch_edit")])
        assert gc_calls > gc_before
        assert not view_p.exists()

        # Case 2: MAX_UNDO_STEPS overflow cleans up oldest evicted snapshot file
        snap_old = engine.apply_filters_and_sort(
            [FilterCondition(col_id=col_a, op="contains", value="1")], []
        )
        old_view = snap_old.view_row_ids_path
        assert old_view is not None and old_view.exists()
        # Reset filter so subsequent snapshots no longer reference `old_view`
        engine.apply_filters_and_sort([], [])
        assert old_view.exists()  # Still referenced by undo stack
        for step in range(MAX_UNDO_STEPS + 2):
            engine.set_cells([(0, col_a, f"step_{step}")])
        assert not old_view.exists()

        # Case 3: clear_history() cleans up historical view files
        snap_hist = engine.apply_filters_and_sort(
            [FilterCondition(col_id=col_a, op="contains", value="2")], []
        )
        hist_view = snap_hist.view_row_ids_path
        assert hist_view is not None and hist_view.exists()
        engine.apply_filters_and_sort([], [])
        assert hist_view.exists()  # Still on undo stack
        engine.clear_history()
        assert not hist_view.exists()

    # Case 4 & 5: Undo disabled + delayed unpin cleans up with 0 leaks
    with CsvEngine(temp_root=tmp_path, memory_mode="eco", enable_undo=False) as engine_no_undo:
        engine_no_undo.load_csv(CsvImportConfig(path=csv_path, delimiter=","))
        col_a = engine_no_undo.current_snapshot.columns[0].col_id

        snap1 = engine_no_undo.apply_filters_and_sort(
            [FilterCondition(col_id=col_a, op="contains", value="1")], []
        )
        v1 = snap1.view_row_ids_path
        assert v1 is not None and v1.exists()

        # Hold pinned reference to snap1 while replacing it with snap2
        with engine_no_undo._pin_snapshot() as (pinned_s, _ov):  # noqa: SLF001
            assert pinned_s is snap1
            snap2 = engine_no_undo.apply_filters_and_sort(
                [FilterCondition(col_id=col_a, op="contains", value="2")], []
            )
            v2 = snap2.view_row_ids_path
            assert v2 is not None and v2.exists()
            # While snap1 is pinned, v1 must stay alive
            assert v1.exists()
            assert engine_no_undo._gc_needed is True  # noqa: SLF001

        # Immediately upon delayed unpin, v1 is deterministically cleaned up while v2 stays intact
        assert not v1.exists()
        assert v2.exists()


def test_atomic_writer_close_parallel_gc_then_commit(tmp_path: Path) -> None:
    """`staging_scope()` has 0-microsecond gap between writer close and commit under parallel GC."""
    batch = _make_batch(50)
    with TempStore(temp_root=tmp_path, cleanup_stale=False, memory_mode="eco") as store:
        barrier = threading.Barrier(2)
        gc_done = threading.Event()
        errors: list[BaseException] = []

        def _aggressive_gc() -> None:
            try:
                barrier.wait(timeout=5.0)
                for _ in range(25):
                    store.release_unreferenced(set())
                    time.sleep(0.001)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
            finally:
                gc_done.set()

        gc_thread = threading.Thread(target=_aggressive_gc)
        gc_thread.start()

        committed_paths: set[Path] = set()
        with store.staging_scope() as scope:
            p = store.next_path("staged")
            w = store.create_writer(p, batch.schema)
            w.write_batch(batch)
            barrier.wait(timeout=5.0)
            w.close()
            # Wait for aggressive parallel GC iterations to run while still before commit
            gc_thread.join(timeout=5.0)
            assert not errors
            assert p.exists(), "Parallel GC must never delete a staged file before commit"
            assert store.open_reader(p).get_batch(0).num_rows == 50
            committed_paths.add(p)
            scope.mark_committed()

        # After scope exit, committed file remains intact when referenced
        store.release_unreferenced(committed_paths)
        assert p.exists()
        assert store.open_reader(p).get_batch(0).num_rows == 50


# ---------------------------------------------------------------------------
# 4. Safe _pending_deletes & Deferred Reader Close on Timeout
# ---------------------------------------------------------------------------


def test_pending_deletes_respects_keep_and_re_referenced_paths(tmp_path: Path) -> None:
    """`_retry_pending_deletes_locked` never unlinks paths in `keep` and drops them from queue."""
    batch = _make_batch(20)
    with TempStore(temp_root=tmp_path, cleanup_stale=False, memory_mode="eco") as store:
        p = store.next_path("keep_me")
        with store.create_writer(p, batch.schema) as w:
            w.write_batch(batch)
        assert p.exists()

        with store._lock:  # noqa: SLF001
            store._pending_deletes.add(p)  # noqa: SLF001

        store.release_unreferenced({p})
        assert p.exists()
        assert not store.has_pending_deletes
        assert store.open_reader(p).get_batch(0).num_rows == 20


@pytest.mark.parametrize("trigger", ["remove_file", "release_unreferenced", "close_all"])
def test_active_reader_past_timeout_defers_close_and_cleans_up_on_release(
    tmp_path: Path, trigger: str
) -> None:
    """Reader active past timeout finishes reading cleanly and closes/deletes on last release."""
    batch = _make_batch(40)
    store = TempStore(
        temp_root=tmp_path,
        cleanup_stale=False,
        memory_mode="eco",
        reader_close_timeout=0.05,
    )
    session_dir = store.session_dir
    p = store.next_path("slow_read")
    with store.create_writer(p, batch.schema) as w:
        w.write_batch(batch)
    reader = store.open_reader(p)
    entry = reader._entry  # noqa: SLF001
    assert entry is not None

    # Simulate an active in-flight reader holding refcount across the timeout
    assert entry.try_acquire() is True

    if trigger == "remove_file":
        store.remove_file(p)
    elif trigger == "release_unreferenced":
        store.release_unreferenced(set())
    else:
        store.close_all()

    # After timeout, handle must STILL be open and file/session_dir must STILL exist
    assert not entry.os_file.closed
    assert p.exists()
    if trigger == "close_all":
        assert session_dir.exists()

    # Active reader finishes reading cleanly without any crash
    with entry.io_lock:
        got = entry.ipc_reader.get_batch(0)
    assert got.num_rows == 40

    # Last release deterministically closes OSFile and unlinks file (and session_dir on close_all)
    entry.release()
    assert entry.os_file.closed
    assert not p.exists()
    if trigger == "close_all":
        assert not session_dir.exists()
    else:
        store.close_all()


# ---------------------------------------------------------------------------
# 5. Import Generation, Pre-Reset Cancel Check & Multi-Stage Rollback
# ---------------------------------------------------------------------------


def test_two_parallel_imports_reverse_completion_keeps_newer_and_cleans_older(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If import A starts first and finishes after import B, B stays active and A is cleaned up."""
    csv_a = _write_csv(tmp_path / "doc_a.csv", "col_a", ["A1", "A2", "A3"])
    csv_b = _write_csv(tmp_path / "doc_b.csv", "col_b", ["B1", "B2"])

    import csv_editor.engine.importers as importers_mod

    orig_import = importers_mod.import_to_ipc
    a_entered = threading.Event()
    allow_a_finish = threading.Event()
    a_created_paths: list[Path] = []

    def _wrapped_import(cfg: CsvImportConfig, store: TempStore, *args: Any, **kwargs: Any) -> Any:
        snap = orig_import(cfg, store, *args, **kwargs)
        if Path(cfg.path) == csv_a:
            for col in snap.columns:
                if col.ipc_path is not None:
                    a_created_paths.append(col.ipc_path)
            a_entered.set()
            allow_a_finish.wait(timeout=5.0)
        return snap

    monkeypatch.setattr(importers_mod, "import_to_ipc", _wrapped_import)

    with CsvEngine(temp_root=tmp_path, memory_mode="eco") as engine:
        a_err: list[BaseException] = []

        def _run_a() -> None:
            try:
                engine.load_csv(CsvImportConfig(path=csv_a, delimiter=","))
            except BaseException as exc:  # noqa: BLE001
                a_err.append(exc)

        th_a = threading.Thread(target=_run_a)
        th_a.start()
        assert a_entered.wait(timeout=5.0)

        # Import B starts second and completes first
        snap_b = engine.load_csv(CsvImportConfig(path=csv_b, delimiter=","))
        assert [c.name for c in snap_b.columns] == ["col_b"]

        # Release import A -> must be rejected as superseded and cleaned up
        allow_a_finish.set()
        th_a.join(timeout=5.0)

        assert len(a_err) == 1
        assert isinstance(a_err[0], ConcurrentModificationError)
        assert [c.name for c in engine.current_snapshot.columns] == ["col_b"]
        assert engine.current_snapshot.total_rows == 2
        for p in a_created_paths:
            assert not p.exists()


def test_cancel_immediately_before_vs_after_import_reset_and_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancel right before reset leaves active doc intact; cancel after commit stays committed."""
    csv_initial = _write_csv(tmp_path / "init.csv", "k", ["init1"])
    csv_new = _write_csv(tmp_path / "new.csv", "m", ["new1", "new2"])

    import csv_editor.engine.importers as importers_mod

    orig_import = importers_mod.import_to_ipc
    new_paths: list[Path] = []

    with CsvEngine(temp_root=tmp_path, memory_mode="eco") as engine:
        engine.load_csv(CsvImportConfig(path=csv_initial, delimiter=","))
        cancel = CancelToken()

        def _cancel_right_before_reset(
            cfg: CsvImportConfig, store: TempStore, *args: Any, **kwargs: Any
        ) -> Any:
            snap = orig_import(cfg, store, *args, **kwargs)
            for col in snap.columns:
                if col.ipc_path is not None:
                    new_paths.append(col.ipc_path)
            # Trigger cancellation right after import_to_ipc returns, before reset lock
            cancel.cancel()
            return snap

        monkeypatch.setattr(importers_mod, "import_to_ipc", _cancel_right_before_reset)
        with pytest.raises(OperationCancelledError):
            engine.load_csv(CsvImportConfig(path=csv_new, delimiter=","), cancel=cancel)

        # Initial document untouched & cancelled import's files removed
        assert [c.name for c in engine.current_snapshot.columns] == ["k"]
        for p in new_paths:
            assert not p.exists()

        # Now test cancel AFTER commit inside TaskWorker: must emit finished, not cancelled
        monkeypatch.setattr(importers_mod, "import_to_ipc", orig_import)
        from csv_editor.ui.workers import TaskWorker

        post_cancel = CancelToken()
        events: list[str] = []

        def _commit_then_cancel(tok: CancelToken, _prog: Any) -> Any:
            snap = engine.load_csv(CsvImportConfig(path=csv_new, delimiter=","), cancel=tok)
            tok.cancel()  # Cancelled AFTER commit succeeded
            return snap

        worker = TaskWorker(_commit_then_cancel, cancel_token=post_cancel)
        worker.signals.finished.connect(lambda _res: events.append("finished"))
        worker.signals.cancelled.connect(lambda: events.append("cancelled"))
        worker.signals.failed.connect(lambda err: events.append(f"failed:{err}"))
        worker.run()

        assert events == ["finished"]
        assert [c.name for c in engine.current_snapshot.columns] == ["m"]


def test_multistage_operation_cancel_leaves_zero_orphaned_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling a multi-stage operation (filter + sort) cleans up all intermediate files."""
    csv_path = _write_csv(
        tmp_path / "multi.csv",
        "g,v",
        ["a,3", "a,1", "b,2", "a,4", "c,5"],
    )
    with CsvEngine(temp_root=tmp_path, memory_mode="eco") as engine:
        engine.load_csv(CsvImportConfig(path=csv_path, delimiter=","))
        col_g = engine.current_snapshot.columns[0].col_id
        col_v = engine.current_snapshot.columns[1].col_id

        before_files = set(engine._temp_store.session_dir.glob("*.arrow"))  # noqa: SLF001

        import csv_editor.engine.operations as ops_mod

        orig_sort = ops_mod.sort_key_batches_hybrid
        cancel = CancelToken()

        def _cancel_in_stage2(*args: Any, **kwargs: Any) -> Any:
            # Stage 1 (non_unique aggregate filter) has already created & closed its IPC file!
            cancel.cancel()
            return orig_sort(*args, **kwargs)

        monkeypatch.setattr(ops_mod, "sort_key_batches_hybrid", _cancel_in_stage2)

        with pytest.raises(OperationCancelledError):
            engine.apply_filters_and_sort(
                [FilterCondition(col_id=col_g, op="non_unique", value="")],
                [SortSpec(col_id=col_v, descending=False)],
                cancel=cancel,
            )

        after_files = set(engine._temp_store.session_dir.glob("*.arrow"))  # noqa: SLF001
        assert after_files == before_files


# ---------------------------------------------------------------------------
# 6. Safe CsvEngine.close(), Active Writer Drain & UI Shutdown / Guards
# ---------------------------------------------------------------------------


def test_engine_close_drains_pinned_reader_and_store_close_waits_for_active_writer(
    tmp_path: Path,
) -> None:
    """`CsvEngine.close()` drains pinned readers; `TempStore.close_all()` awaits active writers."""
    csv_path = _write_csv(tmp_path / "close_test.csv", "a", ["x", "y", "z"])

    # Part A: CsvEngine.close() drains pinned snapshot without deadlocking
    engine = CsvEngine(temp_root=tmp_path, memory_mode="eco")
    engine.load_csv(CsvImportConfig(path=csv_path, delimiter=","))
    session_dir = engine._temp_store.session_dir  # noqa: SLF001

    pinned_ready = threading.Event()
    release_pin = threading.Event()
    read_result: list[Any] = []

    def _pinned_reader() -> None:
        with engine._pin_snapshot() as (snap, ov):  # noqa: SLF001
            pinned_ready.set()
            release_pin.wait(timeout=5.0)
            from csv_editor.engine import _arrow_utils

            page = _arrow_utils.fetch_page_from_snapshot(snap, ov, engine._temp_store, 0, 10)
            read_result.append(page)

    th_r = threading.Thread(target=_pinned_reader)
    th_r.start()
    assert pinned_ready.wait(timeout=5.0)

    close_done = threading.Event()

    def _run_close() -> None:
        engine.close(timeout=5.0)
        close_done.set()

    th_c = threading.Thread(target=_run_close)
    th_c.start()
    time.sleep(0.05)
    assert not close_done.is_set(), "close() should wait for active pinned reader"

    release_pin.set()
    th_r.join(timeout=5.0)
    th_c.join(timeout=5.0)
    assert close_done.is_set()
    assert len(read_result) == 1
    assert not session_dir.exists()

    # Part B: TempStore.close_all() with an active disk writer past timeout never deletes dir early
    batch = _make_batch(30)
    store = TempStore(
        temp_root=tmp_path,
        cleanup_stale=False,
        memory_mode="eco",
        reader_close_timeout=0.05,
    )
    sdir = store.session_dir
    p = store.next_path("active_w")
    writer = store.create_writer(p, batch.schema, force_disk=True)
    writer.write_batch(batch)

    store.close_all()
    # Writer is still active -> _active_writers preserved and session_dir still exists
    assert p in store._active_writers  # noqa: SLF001
    assert sdir.exists()

    # Writer finishes writing and closes cleanly without crashing, then session_dir is removed
    writer.write_batch(batch)
    writer.close()
    assert not sdir.exists()


def test_gui_generation_guard_and_fetcher_drain_on_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qapp: Any
) -> None:
    """Stale `_run_background_task` callbacks are ignored; close drains `DebouncedPageFetcher`."""
    from PySide6.QtWidgets import QMessageBox

    from csv_editor.ui.main_window import MainWindow

    csv_path = _write_csv(tmp_path / "ui_guard.csv", "a,b", [f"{i},row_{i}" for i in range(50)])

    critical_calls: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        lambda *_args, **_kwargs: critical_calls.append("critical"),
    )

    win = MainWindow(confirm_unsaved_on_close=False)
    try:
        win.engine.load_csv(CsvImportConfig(path=csv_path, delimiter=","))
        win._model.set_snapshot(win.engine.current_snapshot)  # noqa: SLF001

        # 1. Stale finished & failed callbacks after document switch must not mutate UI
        started_ok = threading.Event()
        release_ok = threading.Event()
        started_fail = threading.Event()
        release_fail = threading.Event()
        callback_hits: list[str] = []

        win._run_background_task(  # noqa: SLF001
            title="t1",
            initial_message="m1",
            fn=lambda _c, _p: (started_ok.set(), release_ok.wait(timeout=5.0), "ok")[2],
            on_finished=lambda _res: callback_hits.append("finished"),
            modal=False,
        )
        win._run_background_task(  # noqa: SLF001
            title="t2",
            initial_message="m2",
            fn=lambda _c, _p: (
                started_fail.set(),
                release_fail.wait(timeout=5.0),
                (_ for _ in ()).throw(RuntimeError("boom")),
            ),
            on_finished=lambda _res: callback_hits.append("finished_fail"),
            on_failed=lambda _err: callback_hits.append("failed"),
            modal=False,
        )
        assert started_ok.wait(timeout=5.0)
        assert started_fail.wait(timeout=5.0)

        # Switch to a new document while both tasks are still running
        win.new_document()
        release_ok.set()
        release_fail.set()

        deadline = time.monotonic() + 5.0
        while win._active_tasks and time.monotonic() < deadline:  # noqa: SLF001
            qapp.processEvents()
            time.sleep(0.01)
        qapp.processEvents()

        assert callback_hits == []
        assert critical_calls == []

        # 2. Close drains DebouncedPageFetcher BEFORE closing engine
        win.engine.load_csv(CsvImportConfig(path=csv_path, delimiter=","))
        win._model.set_snapshot(win.engine.current_snapshot)  # noqa: SLF001

        fetch_entered = threading.Event()
        fetch_finished = threading.Event()
        orig_fetch = win.engine.fetch_page_with_formulas
        order: list[str] = []

        def _slow_fetch(*args: Any, **kwargs: Any) -> Any:
            fetch_entered.set()
            time.sleep(0.08)
            res = orig_fetch(*args, **kwargs)
            order.append("fetch_done")
            fetch_finished.set()
            return res

        orig_close = win.engine.close

        def _tracked_close(*args: Any, **kwargs: Any) -> None:
            order.append("engine_close")
            orig_close(*args, **kwargs)

        monkeypatch.setattr(win.engine, "fetch_page_with_formulas", _slow_fetch)
        monkeypatch.setattr(win.engine, "close", _tracked_close)

        win._model._fetcher._debounce_ms = 0  # noqa: SLF001
        win._model._fetcher.request_page(  # noqa: SLF001
            0, win._model._generation, 0  # noqa: SLF001
        )
        assert fetch_entered.wait(timeout=5.0)

        win.close()
        assert fetch_finished.is_set()
        assert order == ["fetch_done", "engine_close"]
    finally:
        if not win._is_closing:  # noqa: SLF001
            win.close()
