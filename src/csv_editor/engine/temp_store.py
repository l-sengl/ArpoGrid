"""Spillable RAM-First Arrow IPC store with LZ4 disk overflow and Windows-safe handles.

Architecture:
- Within the configured byte budget (`"auto"` / `"turbo"` on workstations & Amazon WorkSpaces),
  newly written 65,536-row `RecordBatch` streams stay purely in RAM (`0` disk writes in `%TEMP%`).
- When total cached/buffered bytes exceed `_cache_budget_bytes` (e.g. `"eco"` mode on 8 GB laptops
  or multi-GB overflow), `TempStore` automatically spills the oldest in-memory streams (or the
  active stream itself) to disk using `pa.ipc.IpcWriteOptions(compression="lz4")`.
- Disk readers always use managed `pa.OSFile` handles (never `mmap`) so Windows never raises
  `PermissionError: [WinError 32]` during Undo garbage collection.
"""

from __future__ import annotations

import atexit
import gc
import logging
import os
import re
import shutil
import threading
import time
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import psutil
import pyarrow as pa
import pyarrow.ipc as pa_ipc

from csv_editor.engine._polars_bootstrap import (
    is_tmpfs_path_stdlib,
    mkdir_private,
    resolve_disk_temp_root_stdlib,
)
from csv_editor.engine.types import MemoryMode, MemoryStatus

_logger = logging.getLogger(__name__)

_SESSION_DIR_RE = re.compile(r"^csv_editor_(\d+)_[0-9a-fA-F]+$")
_BOOTSTRAP_SPILL_DIR_RE = re.compile(r"^arpogrid_polars_ooc_(\d+)_[0-9a-fA-F]+$")
STALE_SESSION_MIN_AGE_SECONDS: float = 24 * 3600.0
OS_RAM_RESERVE_BYTES: int = 512 * 1024 * 1024
ECO_CACHE_BUDGET_BYTES: int = 128 * 1024 * 1024
MIN_CACHE_BUDGET_BYTES: int = 1 * 1024 * 1024
_PROC_HANDLE = psutil.Process(os.getpid())
MAX_OPEN_READERS: int = 128

_POLARS_ENV_LOCK = threading.Lock()
_POLARS_ENV_STACK: list[tuple[int, dict[str, str]]] = []
_POLARS_ENV_ORIGINAL: dict[str, str | None] | None = None


def _atexit_close_store(store_ref: weakref.ReferenceType[TempStore]) -> None:
    store = store_ref()
    if store is not None:
        try:
            store.close_all()
        except Exception:  # noqa: BLE001
            pass


def _lz4_ipc_write_options() -> pa_ipc.IpcWriteOptions:
    """Return LZ4-compressed IPC write options (graceful fallback if codec unavailable)."""
    if pa.Codec.is_available("lz4_frame"):
        return pa_ipc.IpcWriteOptions(compression="lz4")
    return pa_ipc.IpcWriteOptions(compression=None)


def _psutil_disk_mounts() -> list[tuple[str, str]]:
    """Fallback mount table via `psutil.disk_partitions` when `/proc/mounts` is unavailable."""
    try:
        return [
            (part.mountpoint.replace("\\", "/"), (part.fstype or "").lower())
            for part in psutil.disk_partitions(all=True)
        ]
    except (psutil.Error, OSError):
        return []


def is_tmpfs_path(
    path: Path,
    *,
    proc_mounts_path: Path | None = None,
) -> bool:
    """Return True if `path` resides on a RAM-backed Linux `tmpfs`/`ramfs` mount."""
    return is_tmpfs_path_stdlib(
        path,
        proc_mounts_path=proc_mounts_path,
        fallback_mounts=_psutil_disk_mounts,
    )


def resolve_default_temp_root(
    temp_root: Path | None = None,
    *,
    platform_name: str | None = None,
    proc_mounts_path: Path | None = None,
    default_temp_dir: Path | None = None,
    linux_fallback_candidates: tuple[Path, ...] | None = None,
) -> Path:
    """Resolve the TempStore root directory, avoiding Linux RAM-backed `tmpfs` `/tmp` mounts."""
    return resolve_disk_temp_root_stdlib(
        temp_root=temp_root,
        platform_name=platform_name,
        proc_mounts_path=proc_mounts_path,
        default_temp_dir=default_temp_dir,
        linux_fallback_candidates=linux_fallback_candidates,
        is_tmpfs_fn=is_tmpfs_path,
    )


def compute_cache_budget_bytes(
    mode: MemoryMode,
    custom_budget_mb: int | None = None,
    *,
    available_bytes: int | None = None,
) -> int:
    """Calculate the byte budget from *currently available* RAM minus a 512 MB OS reserve.

    - `"eco"`: conservative budget (`<= 128 MB` and `<= 35 %` of available RAM), strictly
      bounded by `available - 512 MB` (unless overridden smaller via `custom_budget_mb`).
    - `"auto"`: ~60 % of available RAM, strictly leaving at least `512 MB` OS reserve.
    - `"turbo"`: ~78 % of available RAM (leaving `>= 512 MB` OS reserve), or the user's
      explicit `custom_budget_mb` override when configured.
    """
    if available_bytes is not None:
        avail = max(0, int(available_bytes))
    else:
        try:
            avail = int(psutil.virtual_memory().available)
        except (psutil.Error, OSError):
            avail = 2 * 1024 * 1024 * 1024

    safe_avail = max(0, avail - OS_RAM_RESERVE_BYTES)

    if mode == "eco":
        eco_dynamic = min(ECO_CACHE_BUDGET_BYTES, int(avail * 0.35), safe_avail)
        if custom_budget_mb is not None and custom_budget_mb > 0:
            requested = max(MIN_CACHE_BUDGET_BYTES, custom_budget_mb * 1024 * 1024)
            return max(MIN_CACHE_BUDGET_BYTES, min(ECO_CACHE_BUDGET_BYTES, requested, safe_avail))
        return max(MIN_CACHE_BUDGET_BYTES, eco_dynamic)

    if mode == "turbo":
        if custom_budget_mb is not None and custom_budget_mb > 0:
            requested = max(MIN_CACHE_BUDGET_BYTES, custom_budget_mb * 1024 * 1024)
            return max(MIN_CACHE_BUDGET_BYTES, min(requested, safe_avail))
        target = int(avail * 0.78)
        return max(MIN_CACHE_BUDGET_BYTES, min(target, safe_avail))

    # "auto": ~60% of currently available RAM while always reserving >= 512 MB for the OS
    target = int(avail * 0.60)
    return max(MIN_CACHE_BUDGET_BYTES, min(target, safe_avail))


def _pid_is_alive(pid: int) -> bool:
    """Return True if process `pid` currently exists (uses `psutil` when available)."""
    if pid <= 0:
        return False
    try:
        return bool(psutil.pid_exists(pid))
    except (psutil.Error, OSError):
        pass

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def cleanup_stale_sessions(
    temp_root: Path | None = None,
    min_age_seconds: float = STALE_SESSION_MIN_AGE_SECONDS,
) -> list[Path]:
    """Remove orphaned `csv_editor_<dead_pid>_*` and `arpogrid_polars_ooc_<dead_pid>_*` dirs."""
    base_root = resolve_default_temp_root(temp_root)
    if not base_root.exists():
        return []

    now = time.time()
    current_pid = os.getpid()
    removed: list[Path] = []

    try:
        entries = list(base_root.iterdir())
    except OSError:
        return []

    for entry in entries:
        if not entry.is_dir():
            continue
        match = _SESSION_DIR_RE.match(entry.name) or _BOOTSTRAP_SPILL_DIR_RE.match(entry.name)
        if match is None:
            continue
        pid = int(match.group(1))
        if pid == current_pid or _pid_is_alive(pid):
            continue
        if min_age_seconds > 0:
            try:
                age = now - entry.stat().st_mtime
            except OSError:
                continue
            if age < min_age_seconds:
                continue
        shutil.rmtree(entry, ignore_errors=True)
        if not entry.exists():
            removed.append(entry.resolve())

    return removed


_RELEASE_UNUSED_THRESHOLD_BYTES: int = 16 * 1024 * 1024


class _DiskReaderEntry:
    """Per-file OSFile reader state with isolated refcounting (no global TempStore stall)."""

    __slots__ = (
        "path",
        "os_file",
        "ipc_reader",
        "managed",
        "io_lock",
        "ref_lock",
        "ref_cond",
        "refcount",
        "closed",
        "closing",
        "evicted",
        "deferred_close",
        "deferred_unlink",
        "on_deferred_closed",
        "os_file_closed",
    )

    def __init__(
        self,
        path: Path,
        os_file: pa.OSFile,
        ipc_reader: pa_ipc.RecordBatchFileReader,
        managed: ManagedIpcReader,
        io_lock: threading.RLock,
    ) -> None:
        self.path = path
        self.os_file = os_file
        self.ipc_reader = ipc_reader
        self.managed = managed
        self.io_lock = io_lock
        self.ref_lock = threading.Lock()
        self.ref_cond = threading.Condition(self.ref_lock)
        self.refcount: int = 0
        self.closed: bool = False
        self.closing: bool = False
        self.evicted: bool = False
        self.deferred_close: bool = False
        self.deferred_unlink: bool = False
        self.on_deferred_closed: Callable[[_DiskReaderEntry], None] | None = None
        self.os_file_closed: bool = False

    def try_acquire(self) -> bool:
        with self.ref_lock:
            if self.closed or self.closing:
                return False
            self.refcount += 1
            return True

    def release(self) -> None:
        should_close = False
        cb: Callable[[_DiskReaderEntry], None] | None = None
        with self.ref_lock:
            self.refcount = max(0, self.refcount - 1)
            if self.refcount == 0 and self.closing:
                self.ref_cond.notify_all()
                if self.deferred_close:
                    should_close = True
                    self.deferred_close = False
                    cb = self.on_deferred_closed
                    self.on_deferred_closed = None
        if should_close:
            self.close_os_file()
            if cb is not None:
                cb(self)

    def try_mark_evicted_if_idle(self) -> bool:
        with self.ref_lock:
            if self.refcount > 0:
                return False
            self.closing = True
            self.closed = True
            self.evicted = True
            return True

    def mark_closing_and_wait(
        self,
        timeout: float = 5.0,
        *,
        defer_on_timeout: bool = True,
        unlink_on_defer: bool = False,
        on_deferred_closed: Callable[[_DiskReaderEntry], None] | None = None,
    ) -> bool:
        with self.ref_lock:
            self.closing = True
            self.closed = True
            if self.refcount == 0:
                return True
            deadline = time.monotonic() + max(0.0, float(timeout))
            while self.refcount > 0:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    if defer_on_timeout:
                        self.deferred_close = True
                        if unlink_on_defer:
                            self.deferred_unlink = True
                        if on_deferred_closed is not None:
                            self.on_deferred_closed = on_deferred_closed
                    return False
                self.ref_cond.wait(timeout=min(0.05, rem))
            return True

    def close_os_file(self) -> None:
        with self.ref_lock:
            if self.os_file_closed:
                return
            self.os_file_closed = True
        if not self.os_file.closed:
            try:
                self.os_file.close()
            except OSError:
                pass


class StagingScope:
    """Transactional staging handle for `TempStore.staging_scope()`."""

    def __init__(self, store: TempStore) -> None:
        self._store = store
        self._pinned_paths: list[Path] = []
        self._created_paths: list[Path] = []
        self._created_set: set[Path] = set()
        self._committed: bool = False
        self._rolled_back: bool = False

    @property
    def created_paths(self) -> tuple[Path, ...]:
        return tuple(self._created_paths)

    @property
    def committed(self) -> bool:
        return self._committed

    def _record_created(self, resolved: Path) -> None:
        if resolved not in self._created_set:
            self._created_set.add(resolved)
            self._created_paths.append(resolved)

    def _record_pin(self, resolved: Path) -> None:
        self._pinned_paths.append(resolved)

    def mark_committed(self) -> None:
        """Mark the operation as committed so scope exit only unpins without rolling back."""
        self._committed = True

    def rollback(self) -> None:
        """Remove all paths created in this scope (idempotent)."""
        if self._rolled_back or self._committed:
            return
        self._rolled_back = True
        for path in list(self._created_paths):
            try:
                self._store.remove_file(path)
            except Exception:  # noqa: BLE001
                pass


class ManagedIpcReader:
    """Unified thread-safe RecordBatch reader serving transparently from RAM or OSFile IPC."""

    __slots__ = (
        "_schema",
        "_ram_batches",
        "_ipc_reader",
        "_io_lock",
        "_store",
        "_os_file",
        "_path",
        "_entry",
        "_num_batches",
        "_batch0_rows",
    )

    def __init__(
        self,
        schema: pa.Schema,
        ram_batches: tuple[pa.RecordBatch, ...] | None = None,
        ipc_reader: pa_ipc.RecordBatchFileReader | None = None,
        *,
        io_lock: threading.RLock | None = None,
        store: TempStore | None = None,
        os_file: pa.OSFile | None = None,
        path: Path | None = None,
        entry: _DiskReaderEntry | None = None,
        batch0_rows: int | None = None,
    ) -> None:
        self._schema = schema
        self._ram_batches = ram_batches
        self._ipc_reader = ipc_reader
        self._io_lock = io_lock
        self._store = store
        self._os_file = os_file
        self._path = path
        self._entry = entry
        if ram_batches is not None:
            self._num_batches: int = len(ram_batches)
            self._batch0_rows: int | None = (
                ram_batches[0].num_rows if ram_batches else 0
            )
        else:
            self._num_batches = int(ipc_reader.num_record_batches) if ipc_reader is not None else 0
            self._batch0_rows = batch0_rows if batch0_rows is not None else (
                0 if self._num_batches == 0 else None
            )

    @property
    def schema(self) -> pa.Schema:
        return self._schema

    @property
    def num_record_batches(self) -> int:
        return self._num_batches

    @property
    def batch0_rows(self) -> int:
        """Lazily cached row count of RecordBatch 0 (0 extra disk reads once known)."""
        cached = self._batch0_rows
        if cached is not None:
            return cached
        if self._ram_batches is not None:
            val = self._ram_batches[0].num_rows if self._ram_batches else 0
            self._batch0_rows = val
            return val
        if self._num_batches == 0:
            self._batch0_rows = 0
            return 0
        if self._store is not None and self._path is not None and len(self._schema) > 0:
            col0 = self._store.get_column_batch(
                self._path, 0, self._schema.field(0).name, use_cache=True
            )
            val = len(col0)
            self._batch0_rows = val
            return val
        val = int(self.get_batch(0).num_rows)
        self._batch0_rows = val
        return val

    def get_batch(self, idx: int) -> pa.RecordBatch:
        if self._ram_batches is not None:
            return self._ram_batches[idx]

        entry = self._entry
        if entry is not None:
            if not entry.try_acquire():
                if entry.evicted and self._store is not None and self._path is not None:
                    entry = self._store._reopen_disk_entry_acquired(self._path, self)  # noqa: SLF001
                else:
                    raise RuntimeError("IPC reader file handle has been closed.")
            try:
                with entry.io_lock:
                    if entry.os_file.closed:
                        raise RuntimeError("IPC reader file handle has been closed.")
                    return entry.ipc_reader.get_batch(idx)
            finally:
                entry.release()

        assert self._ipc_reader is not None
        if self._io_lock is not None:
            with self._io_lock:
                if self._os_file is not None and self._os_file.closed:
                    raise RuntimeError("IPC reader file handle has been closed.")
                return self._ipc_reader.get_batch(idx)
        return self._ipc_reader.get_batch(idx)


class ManagedIpcWriter:
    """Write-back Arrow RecordBatch writer: buffers in RAM up to budget, else spills via LZ4."""

    def __init__(
        self,
        store: TempStore,
        resolved_path: Path,
        schema: pa.Schema,
        *,
        force_disk: bool = False,
        staging_scope: StagingScope | None = None,
    ) -> None:
        self._store = store
        self._path = resolved_path
        self._schema = schema
        self._force_disk = bool(force_disk)
        self._staging_scope = staging_scope
        self._ram_batches: list[pa.RecordBatch] = []
        self._reserved_bytes: int = 0
        self._first_batch_rows: int | None = None
        self._max_batch_bytes: int = 0
        self._out_file: pa.OSFile | None = None
        self._ipc_writer: pa_ipc.RecordBatchFileWriter | None = None
        self._closed = False
        self._aborted = False

    def _switch_to_disk_spill(self) -> None:
        """Open physical LZ4 IPC file on disk, flush any buffered RAM batches, and free RAM."""
        if self._ipc_writer is not None:
            return

        out_file = pa.OSFile(str(self._path), "wb")
        ipc_writer: pa_ipc.RecordBatchFileWriter | None = None
        try:
            ipc_writer = pa_ipc.new_file(
                out_file,
                self._schema,
                options=_lz4_ipc_write_options(),
            )
            for b in self._ram_batches:
                ipc_writer.write_batch(b)
                self._store._record_disk_write()  # noqa: SLF001
        except BaseException:
            if ipc_writer is not None:
                try:
                    ipc_writer.close()
                except (pa.ArrowException, OSError):
                    pass
            if not out_file.closed:
                try:
                    out_file.close()
                except OSError:
                    pass
            try:
                self._path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        self._ram_batches.clear()
        freed_bytes = self._reserved_bytes
        if freed_bytes > 0:
            self._store._release_writer_reservation(freed_bytes)  # noqa: SLF001
            self._reserved_bytes = 0
        if freed_bytes >= _RELEASE_UNUSED_THRESHOLD_BYTES:
            pa.default_memory_pool().release_unused()
        self._out_file = out_file
        self._ipc_writer = ipc_writer

    def write_batch(self, batch: pa.RecordBatch) -> None:
        """Append one RecordBatch to RAM buffer (Auto/Turbo) or LZ4 disk stream (Eco/Overflow)."""
        if self._closed or self._aborted:
            raise RuntimeError("ManagedIpcWriter is already closed.")

        if self._first_batch_rows is None:
            self._first_batch_rows = int(batch.num_rows)
        b_bytes = int(batch.nbytes)
        if b_bytes > self._max_batch_bytes:
            self._max_batch_bytes = b_bytes

        if self._ipc_writer is not None:
            self._ipc_writer.write_batch(batch)
            self._store._record_disk_write()  # noqa: SLF001
            return

        if self._force_disk or self._store.memory_mode == "eco":
            self._switch_to_disk_spill()
            assert self._ipc_writer is not None
            self._ipc_writer.write_batch(batch)
            self._store._record_disk_write()  # noqa: SLF001
            return

        if self._store._try_reserve_writer_bytes(b_bytes, active_path=self._path):  # noqa: SLF001
            self._ram_batches.append(batch)
            self._reserved_bytes += b_bytes
            return

        # Budget exceeded -> spill buffered + subsequent batches to LZ4 disk file
        self._switch_to_disk_spill()
        assert self._ipc_writer is not None
        self._ipc_writer.write_batch(batch)
        self._store._record_disk_write()  # noqa: SLF001

    def close(self) -> None:
        """Commit buffered batches into RAM store or finalize the spilled LZ4 file."""
        if self._closed or self._aborted:
            return
        self._closed = True
        finished_writer = False

        try:
            if self._ipc_writer is None and (
                self._force_disk or self._store.memory_mode == "eco"
            ):
                self._switch_to_disk_spill()

            if self._ipc_writer is not None:
                try:
                    self._ipc_writer.close()
                finally:
                    if self._out_file is not None and not self._out_file.closed:
                        self._out_file.close()
                    self._ipc_writer = None
                    self._out_file = None
                self._store._record_file_max_batch_bytes(self._path, self._max_batch_bytes)  # noqa: SLF001
                self._store._register_spilled_file(  # noqa: SLF001
                    self._path,
                    batch0_rows=self._first_batch_rows,
                    staging_scope=self._staging_scope,
                    finish_writer=True,
                )
                finished_writer = True
                return

            batches_tuple = tuple(self._ram_batches)
            total_bytes = self._reserved_bytes
            self._ram_batches.clear()
            self._reserved_bytes = 0
            self._store._record_file_max_batch_bytes(self._path, self._max_batch_bytes)  # noqa: SLF001
            self._store._commit_in_memory_file(  # noqa: SLF001
                self._path,
                self._schema,
                batches_tuple,
                total_bytes,
                batch0_rows=self._first_batch_rows,
                staging_scope=self._staging_scope,
                finish_writer=True,
            )
            finished_writer = True
        finally:
            if not finished_writer:
                if self._reserved_bytes > 0:
                    self._store._release_writer_reservation(self._reserved_bytes)  # noqa: SLF001
                    self._reserved_bytes = 0
                self._store._unregister_active_writer(self._path)  # noqa: SLF001

    def abort(self) -> None:
        """Discard uncommitted RAM batches or partial disk file on error/cancellation."""
        if self._aborted:
            return
        self._aborted = True
        self._closed = True
        try:
            if self._reserved_bytes > 0:
                self._store._release_writer_reservation(self._reserved_bytes)  # noqa: SLF001
                self._reserved_bytes = 0
            self._ram_batches.clear()
            if self._ipc_writer is not None:
                try:
                    self._ipc_writer.close()
                except (pa.ArrowException, OSError):
                    pass
                self._ipc_writer = None
            if self._out_file is not None:
                if not self._out_file.closed:
                    try:
                        self._out_file.close()
                    except OSError:
                        pass
                self._out_file = None
            self._store.remove_file(self._path)
        finally:
            self._store._unregister_active_writer(self._path)  # noqa: SLF001

    def __enter__(self) -> ManagedIpcWriter:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if exc_type is not None:
            self.abort()
        else:
            self.close()


class TempStore:
    """Manages RAM-First Arrow RecordBatches and LZ4-spilled IPC files for one session."""

    def __init__(
        self,
        temp_root: Path | None = None,
        cleanup_stale: bool = True,
        memory_mode: MemoryMode = "eco",
        custom_budget_mb: int | None = None,
        *,
        reader_close_timeout: float = 5.0,
    ) -> None:
        base_root = resolve_default_temp_root(temp_root)
        base_root.mkdir(parents=True, exist_ok=True)
        if cleanup_stale:
            cleanup_stale_sessions(temp_root=base_root)
        session_name = f"csv_editor_{os.getpid()}_{uuid.uuid4().hex[:12]}"
        raw_session_dir = base_root / session_name
        mkdir_private(raw_session_dir)
        self._session_dir = raw_session_dir.resolve()
        raw_polars_dir = self._session_dir / "_polars_ooc"
        mkdir_private(raw_polars_dir)
        self._polars_temp_dir = raw_polars_dir.resolve()

        self._lock = threading.RLock()
        self._spill_cond = threading.Condition(self._lock)
        self._local = threading.local()
        self._reader_close_timeout: float = max(0.0, float(reader_close_timeout))
        self._counter = 0
        self._path_id_by_path: dict[Path, int] = {}
        self._tracked_files: set[Path] = set()
        self._spilled_files: set[Path] = set()
        self._spilling_paths: set[Path] = set()
        self._active_writers: set[Path] = set()
        self._active_polars_queries: int = 0
        self._protected_paths: dict[Path, int] = {}
        self._pending_deletes: set[Path] = set()
        self._deferred_close_readers: set[_DiskReaderEntry] = set()
        self._resolved_cache: dict[Path, Path] = {}
        self._resolved_aliases: dict[Path, list[Path]] = {}
        self._file_batch0_rows: dict[Path, int] = {}
        self._file_max_batch_bytes: dict[Path, int] = {}
        self._open_readers: OrderedDict[Path, _DiskReaderEntry] = OrderedDict()
        self._closed = False
        self._store_id = id(self)
        self_ref = weakref.ref(self)
        self._atexit_cb = lambda: _atexit_close_store(self_ref)
        atexit.register(self._atexit_cb)

        # Adaptive RAM-First store + Disk-read LRU block cache
        self._memory_mode: MemoryMode = memory_mode
        self._custom_budget_mb: int | None = custom_budget_mb
        self._cache_budget_bytes: int = compute_cache_budget_bytes(memory_mode, custom_budget_mb)
        self._saved_polars_env: dict[str, str | None] = {}
        self._applied_polars_env: dict[str, str] = {}
        self._configure_polars_ooc_env_locked()

        # Unspilled files living 100% in RAM: path -> (schema, batches, total_bytes, reader)
        self._in_memory_files: OrderedDict[
            Path, tuple[pa.Schema, tuple[pa.RecordBatch, ...], int, ManagedIpcReader]
        ] = OrderedDict()
        self._in_memory_bytes: int = 0

        # Read-cached blocks from spilled disk files: (path, batch_idx) -> (batch, nbytes)
        self._block_cache: OrderedDict[tuple[Path, int], tuple[pa.RecordBatch, int]] = OrderedDict()
        self._disk_cache_bytes: int = 0

        # Bytes currently reserved by active in-flight ManagedIpcWriters
        self._writer_reserved_bytes: int = 0

        self._cache_hits: int = 0
        self._cache_misses: int = 0
        self._disk_reads: int = 0
        self._disk_writes: int = 0
        self._last_status_snapshot: tuple[MemoryMode, int, int, int, int, int, int, int, int] = (
            memory_mode,
            0,
            self._cache_budget_bytes,
            0,
            0,
            0,
            0,
            0,
            0,
        )

    @property
    def _total_used_bytes_locked(self) -> int:
        return self._in_memory_bytes + self._disk_cache_bytes + self._writer_reserved_bytes

    def _refresh_status_snapshot_locked(self) -> tuple[
        MemoryMode, int, int, int, int, int, int, int, int
    ]:
        snap = (
            self._memory_mode,
            self._total_used_bytes_locked,
            self._cache_budget_bytes,
            self._cache_hits,
            self._cache_misses,
            len(self._in_memory_files),
            len(self._spilled_files),
            self._disk_reads,
            self._disk_writes,
        )
        self._last_status_snapshot = snap
        return snap

    def _resolve_path(self, path: Path) -> Path:
        """Resolve `path` via fast in-memory cache, avoiding repeated Win32 `Path.resolve()`."""
        cached = self._resolved_cache.get(path)
        if cached is not None:
            return cached
        with self._lock:
            cached = self._resolved_cache.get(path)
            if cached is not None:
                return cached
            if (
                path in self._tracked_files
                or path in self._in_memory_files
                or path in self._spilled_files
            ):
                self._resolved_cache[path] = path
                return path
        resolved = path.resolve()
        with self._lock:
            if not self._closed:
                self._resolved_cache[path] = resolved
                if resolved != path:
                    self._resolved_cache[resolved] = resolved
                    aliases = self._resolved_aliases.get(resolved)
                    if aliases is None:
                        self._resolved_aliases[resolved] = [path]
                    elif path not in aliases:
                        aliases.append(path)
        return resolved

    def _evict_resolved_cache_locked(self, resolved: Path) -> None:
        self._resolved_cache.pop(resolved, None)
        self._file_batch0_rows.pop(resolved, None)
        self._file_max_batch_bytes.pop(resolved, None)
        aliases = self._resolved_aliases.pop(resolved, None)
        if aliases:
            for alias in aliases:
                self._resolved_cache.pop(alias, None)

    @property
    def memory_mode(self) -> MemoryMode:
        with self._lock:
            return self._memory_mode

    @property
    def cache_budget_bytes(self) -> int:
        with self._lock:
            return self._cache_budget_bytes

    @property
    def in_memory_bytes(self) -> int:
        """Total bytes currently held by unspilled RAM-First Arrow IPC files."""
        with self._lock:
            return self._in_memory_bytes

    @property
    def disk_read_count(self) -> int:
        """Total physical disk batch reads performed on spilled Arrow IPC files."""
        with self._lock:
            return self._disk_reads

    @property
    def disk_write_count(self) -> int:
        """Total physical disk batch writes performed when spilling Arrow IPC files."""
        with self._lock:
            return self._disk_writes

    @property
    def spilled_file_count(self) -> int:
        """Number of logical `.arrow` files currently spilled to disk."""
        with self._lock:
            return len(self._spilled_files)

    @property
    def in_memory_file_count(self) -> int:
        """Number of logical `.arrow` files residing purely in RAM (0 disk writes)."""
        with self._lock:
            return len(self._in_memory_files)

    def is_path_spilled(self, path: Path) -> bool:
        """Return True if `path` is backed by a spilled disk IPC file rather than RAM."""
        resolved = self._resolve_path(path)
        with self._lock:
            if resolved in self._in_memory_files:
                return False
            return resolved in self._spilled_files or resolved.exists()

    def evict_read_cache(self) -> int:
        """Drop all clean read-cached disk blocks (0 disk writes) and release unused Arrow RAM."""
        with self._lock:
            freed = self._disk_cache_bytes
            if self._block_cache:
                self._block_cache.clear()
                self._disk_cache_bytes = 0
                self._refresh_status_snapshot_locked()
        if freed > 0:
            pa.default_memory_pool().release_unused()
        return freed

    def _configure_polars_ooc_env_locked(self) -> None:
        """Direct Polars 2.2 temp/OOC spill files to real disk with conservative dual-budget."""
        global _POLARS_ENV_ORIGINAL
        budget_mb = int(self._cache_budget_bytes // (1024 * 1024))
        if self._memory_mode == "eco":
            ooc_budget_mb = max(32, min(96, budget_mb // 2))
        else:
            ooc_budget_mb = max(128, min(512, budget_mb // 4))
        desired = {
            "POLARS_TEMP_DIR": str(self._polars_temp_dir),
            "POLARS_OOC_SPILL_DIR": str(self._polars_temp_dir),
            "POLARS_OOC_MEMORY_BUDGET_MB": str(ooc_budget_mb),
        }
        with _POLARS_ENV_LOCK:
            if _POLARS_ENV_ORIGINAL is None:
                _POLARS_ENV_ORIGINAL = {k: os.environ.get(k) for k in desired}
            # Replace existing stack entry for this store or push a new one
            updated = False
            for idx, (sid, _vals) in enumerate(_POLARS_ENV_STACK):
                if sid == self._store_id:
                    _POLARS_ENV_STACK[idx] = (self._store_id, desired)
                    updated = True
                    break
            if not updated:
                _POLARS_ENV_STACK.append((self._store_id, desired))
            for key, val in desired.items():
                os.environ[key] = val
            self._applied_polars_env = dict(desired)

    def _restore_polars_ooc_env_locked(self) -> None:
        """Restore Polars env vars cleanly across multiple concurrent TempStore instances."""
        global _POLARS_ENV_ORIGINAL
        with _POLARS_ENV_LOCK:
            _POLARS_ENV_STACK[:] = [
                (sid, vals) for sid, vals in _POLARS_ENV_STACK if sid != self._store_id
            ]
            if _POLARS_ENV_STACK:
                _top_sid, top_vals = _POLARS_ENV_STACK[-1]
                for key, val in top_vals.items():
                    os.environ[key] = val
            elif _POLARS_ENV_ORIGINAL is not None:
                for key, prev_val in _POLARS_ENV_ORIGINAL.items():
                    if prev_val is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = prev_val
                _POLARS_ENV_ORIGINAL = None
        self._applied_polars_env.clear()
        self._saved_polars_env.clear()

    def set_memory_mode(
        self,
        mode: MemoryMode,
        custom_budget_mb: int | None = None,
    ) -> MemoryStatus:
        """Switch memory profile and spill/evict excess blocks outside the global lock."""
        new_budget = compute_cache_budget_bytes(mode, custom_budget_mb)
        with self._lock:
            self._memory_mode = mode
            self._custom_budget_mb = custom_budget_mb
            self._cache_budget_bytes = new_budget
            self._configure_polars_ooc_env_locked()
            self._refresh_status_snapshot_locked()

        if mode == "eco":
            while True:
                with self._lock:
                    candidate = next(
                        (p for p in self._in_memory_files if p not in self._spilling_paths),
                        None,
                    )
                    if candidate is None:
                        if self._spilling_paths:
                            self._spill_cond.wait(timeout=0.05)
                            continue
                        break
                self._spill_in_memory_file(candidate)

        self._evict_down_to(new_budget)
        if mode == "eco":
            pa.default_memory_pool().release_unused()
        return self.get_memory_status()

    def get_memory_status(self) -> MemoryStatus:
        """Return live RSS and store/cache telemetry without ever blocking the caller thread."""
        try:
            rss = int(_PROC_HANDLE.memory_info().rss)
        except (psutil.Error, OSError):
            rss = 0
        if self._lock.acquire(blocking=False):
            try:
                snap = self._refresh_status_snapshot_locked()
            finally:
                self._lock.release()
        else:
            snap = self._last_status_snapshot
        return MemoryStatus(
            mode=snap[0],
            rss_bytes=rss,
            cache_used_bytes=snap[1],
            cache_budget_bytes=snap[2],
            hit_count=snap[3],
            miss_count=snap[4],
            in_memory_files=snap[5],
            spilled_files=snap[6],
            disk_read_count=snap[7],
            disk_write_count=snap[8],
        )

    # ------------------------------------------------------------------
    # Internal Spill-to-Disk & Budget Accounting Helpers
    # ------------------------------------------------------------------

    def _record_file_max_batch_bytes(self, resolved: Path, max_bytes: int) -> None:
        with self._lock:
            if not self._closed:
                self._file_max_batch_bytes[resolved] = max(0, int(max_bytes))

    def max_batch_bytes_for_paths(self, paths: Iterable[Path]) -> int:
        """Return the largest single RecordBatch byte size across unique IPC ``paths``."""
        unique_resolved: set[Path] = set()
        for p in paths:
            unique_resolved.add(self._resolve_path(p))
        if not unique_resolved:
            return 0
        with self._lock:
            return max((self._file_max_batch_bytes.get(p, 0) for p in unique_resolved), default=0)

    def sum_max_batch_bytes_for_paths(self, paths: Iterable[Path]) -> int:
        """Return the sum of largest single RecordBatch byte sizes across unique IPC ``paths``."""
        unique_resolved: set[Path] = set()
        for p in paths:
            unique_resolved.add(self._resolve_path(p))
        if not unique_resolved:
            return 0
        with self._lock:
            return sum(self._file_max_batch_bytes.get(p, 0) for p in unique_resolved)

    def _record_disk_write(self) -> None:
        with self._lock:
            self._disk_writes += 1

    def _can_remove_closed_session_dir_locked(self) -> bool:
        return (
            self._closed
            and not self._active_writers
            and not self._spilling_paths
            and not self._deferred_close_readers
        )

    def _cleanup_closed_session_dir(self) -> None:
        with self._lock:
            if not self._can_remove_closed_session_dir_locked():
                return
            self._retry_pending_deletes_locked()
            if self._deferred_close_readers or self._active_writers or self._spilling_paths:
                return
            self._pending_deletes.clear()
        shutil.rmtree(self._session_dir, ignore_errors=True)

    def _has_active_reader_for_path_locked(self, resolved: Path) -> bool:
        if resolved in self._open_readers:
            return True
        return any(entry.path == resolved for entry in self._deferred_close_readers)

    def _on_deferred_reader_closed(self, entry: _DiskReaderEntry) -> None:
        """Called by `_DiskReaderEntry.release()` once the last reader exits after timeout."""
        cleanup_dir = False
        with self._lock:
            self._deferred_close_readers.discard(entry)
            resolved = entry.path
            should_unlink = entry.deferred_unlink or (resolved in self._pending_deletes)
            protected = (
                resolved in self._active_writers
                or resolved in self._protected_paths
                or resolved in self._spilling_paths
                or resolved in self._in_memory_files
            )
            if (
                should_unlink
                and not protected
                and not self._has_active_reader_for_path_locked(resolved)
                and resolved.parent == self._session_dir
            ):
                self._try_unlink_path_locked(resolved)
            self._spill_cond.notify_all()
            cleanup_dir = self._can_remove_closed_session_dir_locked()
        if cleanup_dir:
            self._cleanup_closed_session_dir()

    def _close_reader_entry(
        self,
        entry: _DiskReaderEntry,
        *,
        unlink_on_defer: bool,
    ) -> bool:
        """Wait up to `_reader_close_timeout` for `entry` to go idle; defer close if still busy."""
        with self._lock:
            self._deferred_close_readers.add(entry)
        closed_now = entry.mark_closing_and_wait(
            timeout=self._reader_close_timeout,
            defer_on_timeout=True,
            unlink_on_defer=unlink_on_defer,
            on_deferred_closed=self._on_deferred_reader_closed,
        )
        if closed_now:
            entry.close_os_file()
            with self._lock:
                self._deferred_close_readers.discard(entry)
                self._spill_cond.notify_all()
            return True
        return False

    def _transfer_writer_to_scope_locked(
        self,
        resolved: Path,
        staging_scope: StagingScope | None,
    ) -> None:
        """Atomically move `resolved` from `_active_writers` into `_protected_paths`."""
        if staging_scope is not None:
            self._protected_paths[resolved] = self._protected_paths.get(resolved, 0) + 1
            staging_scope._record_pin(resolved)  # noqa: SLF001
        self._active_writers.discard(resolved)
        self._spill_cond.notify_all()

    def _register_spilled_file(
        self,
        resolved: Path,
        *,
        batch0_rows: int | None = None,
        staging_scope: StagingScope | None = None,
        finish_writer: bool = False,
    ) -> None:
        cleanup_dir = False
        with self._lock:
            if self._closed:
                self._try_unlink_path_locked(resolved)
                if finish_writer:
                    self._active_writers.discard(resolved)
                    self._spill_cond.notify_all()
                cleanup_dir = self._can_remove_closed_session_dir_locked()
            else:
                self._spilled_files.add(resolved)
                self._tracked_files.add(resolved)
                self._resolved_cache[resolved] = resolved
                if batch0_rows is not None:
                    self._file_batch0_rows[resolved] = batch0_rows
                if finish_writer:
                    self._transfer_writer_to_scope_locked(resolved, staging_scope)
                self._refresh_status_snapshot_locked()
        if cleanup_dir:
            self._cleanup_closed_session_dir()

    def _unregister_active_writer(self, resolved: Path) -> None:
        cleanup_dir = False
        with self._lock:
            self._active_writers.discard(resolved)
            self._spill_cond.notify_all()
            cleanup_dir = self._can_remove_closed_session_dir_locked()
        if cleanup_dir:
            self._cleanup_closed_session_dir()

    @property
    def has_pending_deletes(self) -> bool:
        """Return True if any spilled disk files are awaiting deferred deletion."""
        with self._lock:
            return bool(self._pending_deletes)

    def has_unreferenced_tracked_paths(self, referenced_paths: set[Path]) -> bool:
        """Fast in-memory check (0 filesystem I/O) for unreferenced tracked/RAM/spilled paths."""
        keep = {self._resolve_path(p) for p in referenced_paths}
        with self._lock:
            keep.update(self._active_writers)
            keep.update(self._protected_paths.keys())
            keep.update(self._spilling_paths)
            for p in self._tracked_files:
                if p not in keep:
                    return True
            for p in self._in_memory_files:
                if p not in keep:
                    return True
            for p in self._spilled_files:
                if p not in keep:
                    return True
            for p in self._open_readers:
                if p not in keep:
                    return True
            for p, _idx in self._block_cache:
                if p not in keep:
                    return True
            return False

    def active_staging_scope(self) -> StagingScope | None:
        """Return the current thread's innermost active `StagingScope`, or None."""
        scopes: list[StagingScope] | None = getattr(self._local, "staging_scopes", None)
        return scopes[-1] if scopes else None

    @contextmanager
    def staging_scope(self) -> Iterator[StagingScope]:
        """Transactional scope: atomically pins completed writers and rolls back on failure."""
        scope = StagingScope(self)
        scopes: list[StagingScope] | None = getattr(self._local, "staging_scopes", None)
        if scopes is None:
            scopes = []
            self._local.staging_scopes = scopes
        scopes.append(scope)
        exc_occurred = False
        try:
            yield scope
        except BaseException:
            exc_occurred = True
            raise
        finally:
            if scopes and scopes[-1] is scope:
                scopes.pop()
            elif scope in scopes:
                scopes.remove(scope)

            parent_scope = scopes[-1] if scopes else None
            if (
                not exc_occurred
                and not scope._committed  # noqa: SLF001
                and not scope._rolled_back  # noqa: SLF001
                and parent_scope is not None
            ):
                # Hand pins and created files over to enclosing staging scope with 0 gap
                for p in scope._created_paths:  # noqa: SLF001
                    parent_scope._record_created(p)  # noqa: SLF001
                for p in scope._pinned_paths:  # noqa: SLF001
                    parent_scope._record_pin(p)  # noqa: SLF001
                scope._created_paths.clear()  # noqa: SLF001
                scope._created_set.clear()  # noqa: SLF001
                scope._pinned_paths.clear()  # noqa: SLF001
            else:
                if scope._pinned_paths:  # noqa: SLF001
                    with self._lock:
                        for p in scope._pinned_paths:  # noqa: SLF001
                            cur = self._protected_paths.get(p, 0) - 1
                            if cur <= 0:
                                self._protected_paths.pop(p, None)
                            else:
                                self._protected_paths[p] = cur
                    scope._pinned_paths.clear()  # noqa: SLF001

                if exc_occurred and not scope._committed:  # noqa: SLF001
                    scope.rollback()

    @contextmanager
    def pin_paths(self, *paths: Path) -> Iterator[None]:
        """Protect scratch/in-flight paths from `release_unreferenced()` until exiting."""
        resolved = [self._resolve_path(Path(p)) for p in paths]
        with self._lock:
            for p in resolved:
                self._protected_paths[p] = self._protected_paths.get(p, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                for p in resolved:
                    cur = self._protected_paths.get(p, 0) - 1
                    if cur <= 0:
                        self._protected_paths.pop(p, None)
                    else:
                        self._protected_paths[p] = cur

    def _try_unlink_path_locked(self, path: Path) -> bool:
        """Unlink a spilled file, deferring Windows `PermissionError` to retry later."""
        try:
            path.unlink(missing_ok=True)
            self._pending_deletes.discard(path)
            return True
        except PermissionError:
            self._pending_deletes.add(path)
            return False

    def _retry_pending_deletes_locked(self, keep: set[Path] | None = None) -> None:
        if not self._pending_deletes:
            return
        for path in list(self._pending_deletes):
            if keep is not None and path in keep:
                self._pending_deletes.discard(path)
                continue
            if (
                path in self._active_writers
                or path in self._protected_paths
                or path in self._spilling_paths
                or path in self._in_memory_files
            ):
                self._pending_deletes.discard(path)
                continue
            if self._has_active_reader_for_path_locked(path):
                # Keep queued in `_pending_deletes` until the last reader releases
                continue
            try:
                path.unlink(missing_ok=True)
                self._pending_deletes.discard(path)
            except OSError:
                pass

    def _release_writer_reservation(self, nbytes: int) -> None:
        with self._lock:
            self._writer_reserved_bytes = max(0, self._writer_reserved_bytes - nbytes)

    def _try_reserve_writer_bytes(self, nbytes: int, active_path: Path | None = None) -> bool:
        with self._lock:
            if self._closed:
                raise RuntimeError("TempStore has already been closed.")
            if self._total_used_bytes_locked + nbytes <= self._cache_budget_bytes:
                self._writer_reserved_bytes += nbytes
                return True
            target_after_evict = self._cache_budget_bytes - nbytes
            if target_after_evict < 0:
                return False
        # Evict/spill outside global lock so UI/readers stay unblocked during LZ4 disk writes
        self._evict_down_to(target_after_evict, exclude_path=active_path)
        with self._lock:
            if self._closed:
                raise RuntimeError("TempStore has already been closed.")
            if self._total_used_bytes_locked + nbytes <= self._cache_budget_bytes:
                self._writer_reserved_bytes += nbytes
                return True
            return False

    def _commit_in_memory_file(
        self,
        resolved: Path,
        schema: pa.Schema,
        batches: tuple[pa.RecordBatch, ...],
        total_bytes: int,
        *,
        batch0_rows: int | None = None,
        staging_scope: StagingScope | None = None,
        finish_writer: bool = False,
    ) -> None:
        cleanup_dir = False
        need_eco_spill = False
        need_evict = False
        budget = 0
        with self._lock:
            self._writer_reserved_bytes = max(0, self._writer_reserved_bytes - total_bytes)
            if self._closed:
                if finish_writer:
                    self._active_writers.discard(resolved)
                    self._spill_cond.notify_all()
                cleanup_dir = self._can_remove_closed_session_dir_locked()
            else:
                eff_b0 = (
                    batch0_rows
                    if batch0_rows is not None
                    else (batches[0].num_rows if batches else 0)
                )
                managed = ManagedIpcReader(
                    schema=schema,
                    ram_batches=batches,
                    path=resolved,
                    batch0_rows=eff_b0,
                )
                self._in_memory_files[resolved] = (schema, batches, total_bytes, managed)
                self._in_memory_files.move_to_end(resolved)
                self._in_memory_bytes += total_bytes
                self._tracked_files.add(resolved)
                self._resolved_cache[resolved] = resolved
                self._file_batch0_rows[resolved] = eff_b0
                if finish_writer:
                    self._transfer_writer_to_scope_locked(resolved, staging_scope)
                need_eco_spill = self._memory_mode == "eco"
                budget = self._cache_budget_bytes
                need_evict = self._total_used_bytes_locked > budget
                self._refresh_status_snapshot_locked()
        if cleanup_dir:
            self._cleanup_closed_session_dir()
            return
        if need_eco_spill:
            self._spill_in_memory_file(resolved)
        if need_evict:
            self._evict_down_to(budget)

    @staticmethod
    def _write_batches_to_disk_lz4(
        resolved: Path,
        schema: pa.Schema,
        batches: tuple[pa.RecordBatch, ...],
    ) -> int:
        """Write `batches` to `resolved` as an LZ4-compressed IPC file (lock-free)."""
        out_file: pa.OSFile | None = None
        writer: pa_ipc.RecordBatchFileWriter | None = None
        written = 0
        try:
            out_file = pa.OSFile(str(resolved), "wb")
            writer = pa_ipc.new_file(
                out_file,
                schema,
                options=_lz4_ipc_write_options(),
            )
            for b in batches:
                writer.write_batch(b)
                written += 1
            writer.close()
            writer = None
            out_file.close()
            out_file = None
            return written
        except BaseException:
            if writer is not None:
                try:
                    writer.close()
                except (pa.ArrowException, OSError):
                    pass
            if out_file is not None and not out_file.closed:
                try:
                    out_file.close()
                except OSError:
                    pass
            try:
                resolved.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _spill_in_memory_file(self, resolved: Path) -> bool:
        """Two-phase disk spill: writes LZ4 file outside `_lock`, then commits atomically."""
        with self._lock:
            while resolved in self._spilling_paths:
                self._spill_cond.wait(timeout=0.05)
            entry = self._in_memory_files.get(resolved)
            if entry is None:
                return False
            schema, batches, _nbytes, _managed = entry
            self._spilling_paths.add(resolved)
            self._protected_paths[resolved] = self._protected_paths.get(resolved, 0) + 1

        written = 0
        try:
            written = self._write_batches_to_disk_lz4(resolved, schema, batches)
        except BaseException:
            cleanup_dir = False
            with self._lock:
                self._spilling_paths.discard(resolved)
                cur = self._protected_paths.get(resolved, 0) - 1
                if cur <= 0:
                    self._protected_paths.pop(resolved, None)
                else:
                    self._protected_paths[resolved] = cur
                self._spill_cond.notify_all()
                if self._closed:
                    self._try_unlink_path_locked(resolved)
                    cleanup_dir = self._can_remove_closed_session_dir_locked()
            if cleanup_dir:
                self._cleanup_closed_session_dir()
            raise

        freed_bytes = 0
        cleanup_dir = False
        closed_abort = False
        with self._lock:
            self._disk_writes += written
            self._spilling_paths.discard(resolved)
            cur = self._protected_paths.get(resolved, 0) - 1
            if cur <= 0:
                self._protected_paths.pop(resolved, None)
            else:
                self._protected_paths[resolved] = cur
            self._spill_cond.notify_all()

            if self._closed:
                self._try_unlink_path_locked(resolved)
                cleanup_dir = self._can_remove_closed_session_dir_locked()
                closed_abort = True
            else:
                popped = self._in_memory_files.pop(resolved, None)
                if popped is not None:
                    freed_bytes = popped[2]
                    self._in_memory_bytes = max(0, self._in_memory_bytes - freed_bytes)
                self._spilled_files.add(resolved)
                self._tracked_files.add(resolved)
                if resolved not in self._file_batch0_rows:
                    self._file_batch0_rows[resolved] = batches[0].num_rows if batches else 0
                self._refresh_status_snapshot_locked()

        if closed_abort:
            if cleanup_dir:
                self._cleanup_closed_session_dir()
            return False

        if freed_bytes >= _RELEASE_UNUSED_THRESHOLD_BYTES:
            pa.default_memory_pool().release_unused()
        return True

    def _spill_in_memory_file_locked(self, resolved: Path) -> bool:
        """Backwards-compatible locked spill helper; keeps RAM copy intact on disk error."""
        entry = self._in_memory_files.get(resolved)
        if entry is None:
            return False
        schema, batches, _nbytes, _managed = entry
        try:
            written = self._write_batches_to_disk_lz4(resolved, schema, batches)
        except BaseException:
            try:
                resolved.unlink(missing_ok=True)
            except OSError:
                self._pending_deletes.add(resolved)
            raise

        self._disk_writes += written
        popped = self._in_memory_files.pop(resolved, None)
        if popped is not None:
            self._in_memory_bytes = max(0, self._in_memory_bytes - popped[2])
        self._spilled_files.add(resolved)
        self._tracked_files.add(resolved)
        if resolved not in self._file_batch0_rows:
            self._file_batch0_rows[resolved] = batches[0].num_rows if batches else 0
        self._refresh_status_snapshot_locked()
        return True

    def _evict_clean_blocks_locked(self, target_bytes: int) -> int:
        freed = 0
        while self._total_used_bytes_locked > target_bytes and self._block_cache:
            _k, (_arr, nbytes) = self._block_cache.popitem(last=False)
            self._disk_cache_bytes = max(0, self._disk_cache_bytes - nbytes)
            freed += nbytes
        return freed

    def _evict_down_to(
        self,
        target_bytes: int,
        exclude_path: Path | None = None,
    ) -> None:
        """Evict clean read-cache blocks and spill oldest RAM files outside `_lock`."""
        freed_cache = 0
        spilled_any = False
        while True:
            with self._lock:
                freed_cache += self._evict_clean_blocks_locked(target_bytes)
                if self._total_used_bytes_locked <= target_bytes or not self._in_memory_files:
                    self._refresh_status_snapshot_locked()
                    break
                candidate = next(
                    (
                        p
                        for p in self._in_memory_files
                        if p != exclude_path and p not in self._spilling_paths
                    ),
                    None,
                )
                if candidate is None:
                    has_other_spilling = any(
                        p != exclude_path for p in self._spilling_paths
                    )
                    if has_other_spilling:
                        self._spill_cond.wait(timeout=0.05)
                        continue
                    self._refresh_status_snapshot_locked()
                    break
            if self._spill_in_memory_file(candidate):
                spilled_any = True

        if spilled_any or freed_cache >= _RELEASE_UNUSED_THRESHOLD_BYTES:
            pa.default_memory_pool().release_unused()

    def _evict_path_locked(self, resolved: Path) -> None:
        ram_entry = self._in_memory_files.pop(resolved, None)
        if ram_entry is not None:
            self._in_memory_bytes = max(0, self._in_memory_bytes - ram_entry[2])

        if self._block_cache:
            to_remove = [k for k in self._block_cache if k[0] == resolved]
            for k in to_remove:
                _arr, nbytes = self._block_cache.pop(k)
                self._disk_cache_bytes = max(0, self._disk_cache_bytes - nbytes)

    # ------------------------------------------------------------------
    # Public Writer, Reader & Column-Batch Access
    # ------------------------------------------------------------------

    def create_writer(
        self,
        path: Path,
        schema: pa.Schema,
        *,
        force_disk: bool = False,
    ) -> ManagedIpcWriter:
        """Create a RAM-First / LZ4-spillable RecordBatch writer for `path`.

        Pass `force_disk=True` for out-of-core scratch files that must be physically
        written on disk (e.g. for Polars `pl.scan_ipc(...)`).
        """
        resolved = self._resolve_path(path)
        active_scope = self.active_staging_scope()
        with self._lock:
            if self._closed:
                raise RuntimeError("TempStore has already been closed.")
            self._tracked_files.add(resolved)
            self._active_writers.add(resolved)
        if active_scope is not None:
            active_scope._record_created(resolved)  # noqa: SLF001
        return ManagedIpcWriter(
            self,
            resolved,
            schema,
            force_disk=force_disk,
            staging_scope=active_scope,
        )

    def ensure_on_disk(self, path: Path) -> Path:
        """Guarantee `path` is physically flushed to disk as an LZ4 Arrow IPC file."""
        resolved = self._resolve_path(path)
        with self._lock:
            if self._closed:
                raise RuntimeError("TempStore has already been closed.")
            need_spill = resolved in self._in_memory_files or resolved in self._spilling_paths
        if need_spill:
            self._spill_in_memory_file(resolved)
        return resolved

    def get_columns_batch(
        self,
        path: Path,
        batch_idx: int,
        col_names: Sequence[str],
        *,
        use_cache: bool = True,
    ) -> list[pa.Array]:
        """Read multiple columns from one RecordBatch with at most 1 disk read / LZ4 decode."""
        if not col_names:
            return []
        resolved = self._resolve_path(path)
        entry: _DiskReaderEntry | None = None
        col_indices: list[int] = []
        key = (resolved, batch_idx)

        with self._lock:
            if self._closed:
                raise RuntimeError("TempStore has already been closed.")

            # 1. Check unspilled RAM-First files
            ram_entry = self._in_memory_files.get(resolved)
            if ram_entry is not None:
                if use_cache:
                    self._in_memory_files.move_to_end(resolved)
                    self._cache_hits += 1
                schema, batches, _nbytes, _managed = ram_entry
                batch = batches[batch_idx]
                out_ram: list[pa.Array] = []
                for col_name in col_names:
                    col_idx = schema.get_field_index(col_name)
                    if col_idx < 0:
                        raise KeyError(f"Column {col_name!r} not found in {resolved.name}")
                    out_ram.append(batch.column(col_idx))
                return out_ram

            # 2. Check LRU block cache for spilled disk files
            if use_cache:
                cached = self._block_cache.get(key)
                if cached is not None:
                    self._block_cache.move_to_end(key)
                    self._cache_hits += 1
                    batch = cached[0]
                    schema = batch.schema
                    out_cached: list[pa.Array] = []
                    for col_name in col_names:
                        col_idx = schema.get_field_index(col_name)
                        if col_idx < 0:
                            raise KeyError(f"Column {col_name!r} not found in {resolved.name}")
                        out_cached.append(batch.column(col_idx))
                    return out_cached

            # 3. Acquire per-file disk reader refcount under `_lock`, then do I/O lock-free
            entry = self._open_disk_ipc_reader_locked(resolved)
            schema = entry.ipc_reader.schema
            for col_name in col_names:
                col_idx = schema.get_field_index(col_name)
                if col_idx < 0:
                    raise KeyError(f"Column {col_name!r} not found in {resolved.name}")
                col_indices.append(col_idx)
            if not entry.try_acquire():
                raise RuntimeError("IPC reader file handle has been closed.")
            self._cache_misses += 1
            self._disk_reads += 1

        try:
            with entry.io_lock:
                if entry.os_file.closed:
                    raise RuntimeError("IPC reader file handle has been closed.")
                batch = entry.ipc_reader.get_batch(batch_idx)
        finally:
            entry.release()

        if batch_idx == 0:
            entry.managed._batch0_rows = int(batch.num_rows)  # noqa: SLF001

        result = [batch.column(i) for i in col_indices]

        if use_cache:
            nbytes = int(batch.nbytes)
            with self._lock:
                budget = self._cache_budget_bytes
                fits_budget = (not self._closed) and (nbytes <= budget)
                need_evict = fits_budget and (self._total_used_bytes_locked + nbytes > budget)
            if need_evict:
                self._evict_down_to(budget - nbytes)
            if fits_budget:
                with self._lock:
                    if (
                        not self._closed
                        and resolved in self._spilled_files
                        and self._total_used_bytes_locked + nbytes <= self._cache_budget_bytes
                    ):
                        prev = self._block_cache.pop(key, None)
                        if prev is not None:
                            self._disk_cache_bytes = max(0, self._disk_cache_bytes - prev[1])
                        self._block_cache[key] = (batch, nbytes)
                        self._disk_cache_bytes += nbytes
                        if batch_idx == 0:
                            self._file_batch0_rows[resolved] = int(batch.num_rows)
                        self._refresh_status_snapshot_locked()
        return result

    def get_column_batch(
        self,
        path: Path,
        batch_idx: int,
        col_name: str,
        *,
        use_cache: bool = True,
    ) -> pa.Array:
        """Read one column from one RecordBatch, serving from RAM store or LRU disk cache."""
        resolved = self._resolve_path(path)
        with self._lock:
            if self._closed:
                raise RuntimeError("TempStore has already been closed.")

            # Fast-path 1: unspilled RAM-First files
            ram_entry = self._in_memory_files.get(resolved)
            if ram_entry is not None:
                if use_cache:
                    self._in_memory_files.move_to_end(resolved)
                    self._cache_hits += 1
                schema, batches, _nbytes, _managed = ram_entry
                col_idx = schema.get_field_index(col_name)
                if col_idx < 0:
                    raise KeyError(f"Column {col_name!r} not found in {resolved.name}")
                return batches[batch_idx].column(col_idx)

            # Fast-path 2: LRU disk block cache hit
            if use_cache:
                key = (resolved, batch_idx)
                cached = self._block_cache.get(key)
                if cached is not None:
                    self._block_cache.move_to_end(key)
                    self._cache_hits += 1
                    batch = cached[0]
                    col_idx = batch.schema.get_field_index(col_name)
                    if col_idx < 0:
                        raise KeyError(f"Column {col_name!r} not found in {resolved.name}")
                    return batch.column(col_idx)

        return self.get_columns_batch(resolved, batch_idx, (col_name,), use_cache=use_cache)[0]

    @property
    def session_dir(self) -> Path:
        """Return the unique session temporary directory."""
        return self._session_dir

    @property
    def polars_temp_dir(self) -> Path:
        """Return the dedicated session subdirectory used for Polars OOC spill files."""
        return self._polars_temp_dir

    @property
    def open_reader_count(self) -> int:
        """Return the number of currently open OSFile-backed IPC readers."""
        with self._lock:
            return len(self._open_readers)

    def _is_within_session_dir(self, resolved: Path) -> bool:
        try:
            resolved.relative_to(self._session_dir)
            return resolved != self._session_dir
        except ValueError:
            return False

    @contextmanager
    def gc_watermark(self, max_path_id: int | None) -> Iterator[None]:
        """Thread-local upper path-id bound for race-free unlocked `release_unreferenced()`."""
        prev = getattr(self._local, "gc_max_path_id", None)
        self._local.gc_max_path_id = max_path_id
        try:
            yield
        finally:
            self._local.gc_max_path_id = prev

    def snapshot_gc_barrier(self) -> tuple[int, set[Path]]:
        """Capture `(next_path_id, in_flight_paths)` for race-free unlocked GC."""
        with self._lock:
            in_flight: set[Path] = set(self._active_writers)
            in_flight.update(self._protected_paths.keys())
            in_flight.update(self._spilling_paths)
            return self._counter, in_flight

    @contextmanager
    def polars_ooc_query(self) -> Iterator[None]:
        """Track an active Polars OOC streaming query so `_polars_ooc/` spill files stay intact."""
        with self._lock:
            self._active_polars_queries += 1
        try:
            yield
        finally:
            with self._lock:
                self._active_polars_queries = max(0, self._active_polars_queries - 1)

    def next_path(self, prefix: str = "base", suffix: str = ".arrow") -> Path:
        """Allocate a new strictly monotonically increasing immutable logical path."""
        active_scope = self.active_staging_scope()
        with self._lock:
            if self._closed:
                raise RuntimeError("TempStore has already been closed.")
            path_id = self._counter
            filename = f"{prefix}_{path_id:04d}{suffix}"
            if "/" not in filename and "\\" not in filename and ".." not in filename:
                path = self._session_dir / filename
            else:
                path = (self._session_dir / filename).resolve()
            if path.parent != self._session_dir or not self._is_within_session_dir(path):
                raise ValueError(f"TempStore path escapes session directory: {filename!r}")
            self._counter = path_id + 1
            self._path_id_by_path[path] = path_id
            self._tracked_files.add(path)
            self._resolved_cache[path] = path
            if active_scope is not None:
                self._protected_paths[path] = self._protected_paths.get(path, 0) + 1
        if active_scope is not None:
            active_scope._record_created(path)  # noqa: SLF001
            active_scope._record_pin(path)  # noqa: SLF001
        return path

    def _evict_idle_readers_locked(self) -> None:
        """Evict oldest idle (`refcount == 0`) OSFile readers to stay under MAX_OPEN_READERS."""
        if len(self._open_readers) < MAX_OPEN_READERS:
            return
        to_close: list[_DiskReaderEntry] = []
        for old_path, old_entry in list(self._open_readers.items()):
            if len(self._open_readers) < MAX_OPEN_READERS:
                break
            if old_entry.try_mark_evicted_if_idle():
                self._open_readers.pop(old_path, None)
                to_close.append(old_entry)
        for old_entry in to_close:
            old_entry.close_os_file()

    def _open_disk_ipc_reader_locked(
        self,
        resolved: Path,
        *,
        reuse_managed: ManagedIpcReader | None = None,
    ) -> _DiskReaderEntry:
        existing = self._open_readers.get(resolved)
        if existing is not None:
            if not existing.closed and not existing.os_file.closed:
                self._open_readers.move_to_end(resolved)
                return existing
            self._open_readers.pop(resolved, None)

        self._evict_idle_readers_locked()

        os_file = pa.OSFile(str(resolved), "rb")
        try:
            reader = pa_ipc.open_file(os_file)
        except BaseException:
            os_file.close()
            raise

        io_lock = threading.RLock()
        if reuse_managed is not None:
            managed = reuse_managed
        else:
            managed = ManagedIpcReader(
                schema=reader.schema,
                ipc_reader=reader,
                io_lock=io_lock,
                store=self,
                os_file=os_file,
                path=resolved,
                batch0_rows=self._file_batch0_rows.get(resolved),
            )
        entry = _DiskReaderEntry(
            path=resolved,
            os_file=os_file,
            ipc_reader=reader,
            managed=managed,
            io_lock=io_lock,
        )
        managed._entry = entry  # noqa: SLF001
        managed._ipc_reader = reader  # noqa: SLF001
        managed._os_file = os_file  # noqa: SLF001
        managed._io_lock = io_lock  # noqa: SLF001
        self._open_readers[resolved] = entry
        self._open_readers.move_to_end(resolved)
        self._spilled_files.add(resolved)
        return entry

    def _reopen_disk_entry_acquired(
        self,
        resolved: Path,
        managed: ManagedIpcReader,
    ) -> _DiskReaderEntry:
        """Transparently re-open a reader evicted by MAX_OPEN_READERS and acquire refcount."""
        with self._lock:
            if self._closed or (resolved not in self._spilled_files and not resolved.exists()):
                raise RuntimeError("IPC reader file handle has been closed.")
            entry = self._open_disk_ipc_reader_locked(resolved, reuse_managed=managed)
            if not entry.try_acquire():
                raise RuntimeError("IPC reader file handle has been closed.")
            return entry

    def open_reader(self, path: Path) -> ManagedIpcReader:
        """Return a cached ManagedIpcReader backed by RAM or pa.OSFile (never mmap)."""
        resolved = self._resolve_path(path)
        with self._lock:
            if self._closed:
                raise RuntimeError("TempStore has already been closed.")
            ram_entry = self._in_memory_files.get(resolved)
            if ram_entry is not None:
                self._in_memory_files.move_to_end(resolved)
                _schema, _batches, _nbytes, managed = ram_entry
                return managed

            entry = self._open_disk_ipc_reader_locked(resolved)
            return entry.managed

    def close_reader(self, path: Path) -> None:
        """Deterministically close the OSFile handle for `path` without stalling unrelated files."""
        resolved = self._resolve_path(path)
        with self._lock:
            entry = self._open_readers.pop(resolved, None)
        if entry is not None:
            self._close_reader_entry(entry, unlink_on_defer=False)

    def remove_file(self, path: Path) -> None:
        """Drop any RAM batches, close any open reader, and unlink spilled disk file."""
        resolved = self._resolve_path(path)
        in_session = self._is_within_session_dir(resolved)
        with self._lock:
            while resolved in self._spilling_paths:
                self._spill_cond.wait(timeout=0.05)
            self._evict_path_locked(resolved)
            entry = self._open_readers.pop(resolved, None)
        closed_now = True
        if entry is not None:
            closed_now = self._close_reader_entry(
                entry,
                unlink_on_defer=in_session,
            )
        with self._lock:
            if in_session:
                has_spilled = resolved in self._spilled_files or resolved.exists()
                still_reading = (not closed_now) or self._has_active_reader_for_path_locked(
                    resolved
                )
                if has_spilled:
                    if still_reading:
                        if resolved.exists():
                            self._pending_deletes.add(resolved)
                    else:
                        self._try_unlink_path_locked(resolved)
            self._spilled_files.discard(resolved)
            self._tracked_files.discard(resolved)
            self._path_id_by_path.pop(resolved, None)
            self._evict_resolved_cache_locked(resolved)
            self._refresh_status_snapshot_locked()

    def _cleanup_polars_spill_dir(self, keep: set[Path]) -> list[Path]:
        """Remove unused spill files/dirs inside `_polars_ooc/` without deleting the folder."""
        cleaned: list[Path] = []
        polars_dir = self._polars_temp_dir
        if not polars_dir.exists():
            return cleaned
        try:
            children = list(polars_dir.iterdir())
        except OSError:
            return cleaned
        for child in children:
            try:
                resolved_child = child.resolve()
            except OSError:
                continue
            if resolved_child in keep or not self._is_within_session_dir(resolved_child):
                continue
            try:
                if resolved_child.is_dir() and not resolved_child.is_symlink():
                    shutil.rmtree(resolved_child, ignore_errors=True)
                    if not resolved_child.exists():
                        cleaned.append(resolved_child)
                else:
                    resolved_child.unlink(missing_ok=True)
                    if not resolved_child.exists():
                        cleaned.append(resolved_child)
            except OSError:
                pass
        return cleaned

    def release_unreferenced(
        self,
        referenced_paths: set[Path],
        *,
        max_path_id: int | None = None,
    ) -> list[Path]:
        """Free unreferenced RAM streams, close readers, and delete unreferenced disk files."""
        keep = {self._resolve_path(p) for p in referenced_paths}
        eff_max_path_id = (
            max_path_id
            if max_path_id is not None
            else getattr(self._local, "gc_max_path_id", None)
        )
        removed: list[Path] = []
        to_close: list[tuple[Path, _DiskReaderEntry | None, bool, bool]] = []
        can_clean_polars_dir = False

        with self._lock:
            keep.update(self._active_writers)
            keep.update(self._protected_paths.keys())
            keep.update(self._spilling_paths)
            self._retry_pending_deletes_locked(keep=keep)
            can_clean_polars_dir = (
                not self._closed
                and not self._spilling_paths
                and not self._active_writers
                and self._active_polars_queries == 0
            )

            candidates: set[Path] = set(self._tracked_files)
            candidates.update(self._in_memory_files.keys())
            candidates.update(self._spilled_files)
            candidates.update(self._open_readers.keys())
            candidates.update(k[0] for k in self._block_cache)
            if not self._closed and self._session_dir.exists():
                try:
                    for child in self._session_dir.iterdir():
                        if child.is_file():
                            resolved_child = self._resolved_cache.get(child)
                            if resolved_child is None:
                                resolved_child = child.resolve()
                            candidates.add(resolved_child)
                except OSError:
                    pass

            for path in sorted(candidates):
                if path in keep:
                    continue
                if eff_max_path_id is not None:
                    pid_num = self._path_id_by_path.get(path)
                    if pid_num is not None and pid_num >= eff_max_path_id:
                        continue
                was_spilled = path in self._spilled_files
                was_tracked_or_on_disk = (
                    path in self._in_memory_files
                    or was_spilled
                    or path.exists()
                )
                self._evict_path_locked(path)
                entry = self._open_readers.pop(path, None)
                to_close.append((path, entry, was_spilled, was_tracked_or_on_disk))

        closed_map: dict[Path, bool] = {}
        for path, entry, _was_spilled, _was_tracked in to_close:
            if entry is not None:
                closed_map[path] = self._close_reader_entry(
                    entry,
                    unlink_on_defer=(path.parent == self._session_dir),
                )
            else:
                closed_map[path] = True

        with self._lock:
            for path, _entry, was_spilled, was_tracked_or_on_disk in to_close:
                if (
                    path in self._active_writers
                    or path in self._protected_paths
                    or path in self._spilling_paths
                    or path in self._in_memory_files
                ):
                    continue
                closed_now = closed_map.get(path, True)
                still_reading = (not closed_now) or self._has_active_reader_for_path_locked(path)
                if path.parent == self._session_dir:
                    if was_spilled or path.exists():
                        if still_reading:
                            if path.exists():
                                self._pending_deletes.add(path)
                        else:
                            self._try_unlink_path_locked(path)
                    if was_tracked_or_on_disk:
                        removed.append(path)
                self._spilled_files.discard(path)
                self._tracked_files.discard(path)
                self._path_id_by_path.pop(path, None)
                self._evict_resolved_cache_locked(path)
            self._refresh_status_snapshot_locked()

        if can_clean_polars_dir:
            removed.extend(self._cleanup_polars_spill_dir(keep))

        if removed:
            pa.default_memory_pool().release_unused()
        return removed

    def close_all(self) -> None:
        """Clear all RAM batches, close all OSFile handles, and remove session temp directory."""
        try:
            atexit.unregister(self._atexit_cb)
        except Exception:  # noqa: BLE001
            pass
        entries: list[_DiskReaderEntry] = []
        with self._lock:
            if self._closed:
                return
            self._closed = True
            deadline = time.monotonic() + self._reader_close_timeout
            while self._spilling_paths or self._active_writers:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._spill_cond.wait(timeout=min(0.05, rem))
            self._in_memory_files.clear()
            self._in_memory_bytes = 0
            self._block_cache.clear()
            self._disk_cache_bytes = 0
            self._writer_reserved_bytes = 0
            entries = list(self._open_readers.values())
            self._open_readers.clear()
            self._spilled_files.clear()
            self._tracked_files.clear()
            self._path_id_by_path.clear()
            self._protected_paths.clear()
            self._resolved_cache.clear()
            self._resolved_aliases.clear()
            self._file_batch0_rows.clear()
            self._refresh_status_snapshot_locked()

        for entry in entries:
            self._close_reader_entry(
                entry,
                unlink_on_defer=(entry.path.parent == self._session_dir),
            )

        with self._lock:
            self._retry_pending_deletes_locked()
            self._restore_polars_ooc_env_locked()
            can_remove_dir = self._can_remove_closed_session_dir_locked()
            if can_remove_dir:
                self._pending_deletes.clear()

        gc.collect()
        pa.default_memory_pool().release_unused()
        if can_remove_dir:
            shutil.rmtree(self._session_dir, ignore_errors=True)

    def __enter__(self) -> TempStore:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close_all()
