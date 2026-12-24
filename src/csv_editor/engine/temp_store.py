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
import os
import posixpath
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import psutil
import pyarrow as pa
import pyarrow.ipc as pa_ipc

from csv_editor.engine.types import MemoryMode, MemoryStatus

_SESSION_DIR_RE = re.compile(r"^csv_editor_(\d+)_[0-9a-fA-F]+$")
_MOUNT_OCTAL_RE = re.compile(r"\\([0-7]{3})")
STALE_SESSION_MIN_AGE_SECONDS: float = 24 * 3600.0
OS_RAM_RESERVE_BYTES: int = 512 * 1024 * 1024
ECO_CACHE_BUDGET_BYTES: int = 128 * 1024 * 1024
MIN_CACHE_BUDGET_BYTES: int = 1 * 1024 * 1024
_TMPFS_FS_TYPES: frozenset[str] = frozenset({"tmpfs", "ramfs"})
_PROC_HANDLE = psutil.Process(os.getpid())
MAX_OPEN_READERS: int = 128

_POLARS_ENV_LOCK = threading.Lock()
_POLARS_ENV_STACK: list[tuple[int, dict[str, str]]] = []
_POLARS_ENV_ORIGINAL: dict[str, str | None] | None = None


def _mkdir_private(path: Path) -> None:
    """Create a directory atomically with private `0o700` permissions on POSIX."""
    if os.name == "posix":
        os.mkdir(path, 0o700)
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass
    else:
        os.mkdir(path)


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


def _unescape_mount_path(raw: str) -> str:
    """Decode octal escape sequences (e.g. `\\040` for space) in `/proc/mounts` paths."""
    return _MOUNT_OCTAL_RE.sub(lambda m: chr(int(m.group(1), 8)), raw)


def _normalize_mount_check_path(path: Path, *, use_posix_raw: bool) -> str:
    raw = str(path)
    if use_posix_raw:
        return posixpath.normpath(raw.replace("\\", "/"))
    try:
        resolved = os.path.realpath(raw)
    except OSError:
        resolved = os.path.abspath(raw)
    return posixpath.normpath(resolved.replace("\\", "/"))


def _match_mount_fstype(target_norm: str, mounts: list[tuple[str, str]]) -> str | None:
    """Return the filesystem type of the longest matching mountpoint prefix for `target_norm`."""
    best_len = -1
    best_fs: str | None = None
    for mp_raw, fstype in mounts:
        mp = posixpath.normpath(mp_raw)
        if mp == "/":
            matched = target_norm.startswith("/")
            mp_len = 1
        else:
            mp_clean = mp.rstrip("/")
            matched = target_norm == mp_clean or target_norm.startswith(mp_clean + "/")
            mp_len = len(mp_clean)
        if matched and mp_len > best_len:
            best_len = mp_len
            best_fs = fstype
    return best_fs


def is_tmpfs_path(
    path: Path,
    *,
    proc_mounts_path: Path | None = None,
) -> bool:
    """Return True if `path` resides on a RAM-backed Linux `tmpfs`/`ramfs` mount."""
    use_posix_raw = proc_mounts_path is not None and not sys.platform.startswith("linux")
    target_norm = _normalize_mount_check_path(path, use_posix_raw=use_posix_raw)
    mounts_file = proc_mounts_path if proc_mounts_path is not None else Path("/proc/mounts")

    mounts: list[tuple[str, str]] = []
    try:
        with open(mounts_file, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 3:
                    mounts.append((_unescape_mount_path(parts[1]), parts[2].lower()))
    except OSError:
        if proc_mounts_path is not None:
            return False
        try:
            for part in psutil.disk_partitions(all=True):
                mounts.append((part.mountpoint.replace("\\", "/"), (part.fstype or "").lower()))
        except (psutil.Error, OSError):
            return False

    fstype = _match_mount_fstype(target_norm, mounts)
    return fstype in _TMPFS_FS_TYPES


def resolve_default_temp_root(
    temp_root: Path | None = None,
    *,
    platform_name: str | None = None,
    proc_mounts_path: Path | None = None,
    default_temp_dir: Path | None = None,
    linux_fallback_candidates: tuple[Path, ...] | None = None,
) -> Path:
    """Resolve the TempStore root directory, avoiding Linux RAM-backed `tmpfs` `/tmp` mounts."""
    if temp_root is not None:
        return Path(temp_root)

    base_tmp = (
        Path(default_temp_dir)
        if default_temp_dir is not None
        else Path(tempfile.gettempdir())
    )
    plat = sys.platform if platform_name is None else platform_name
    if not plat.startswith("linux"):
        return base_tmp

    if not is_tmpfs_path(base_tmp, proc_mounts_path=proc_mounts_path):
        return base_tmp

    if linux_fallback_candidates is not None:
        candidates = linux_fallback_candidates
    else:
        xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
        cache_base = Path(xdg_cache) if xdg_cache else (Path.home() / ".cache")
        candidates = (cache_base / "ArpoGrid" / "tmp", Path("/var/tmp"))

    for cand in candidates:
        if is_tmpfs_path(cand, proc_mounts_path=proc_mounts_path):
            continue
        # Only create/test disk writability when running on real Linux or explicit test dirs
        if proc_mounts_path is not None and not sys.platform.startswith("linux"):
            return cand
        try:
            cand.mkdir(parents=True, exist_ok=True)
            if os.access(cand, os.W_OK):
                return cand
        except OSError:
            continue

    return base_tmp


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
    """Remove orphaned `csv_editor_<dead_pid>_*` session directories left by crashes."""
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
        match = _SESSION_DIR_RE.match(entry.name)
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


class ManagedIpcReader:
    """Unified thread-safe RecordBatch reader serving transparently from RAM or OSFile IPC."""

    __slots__ = ("_schema", "_ram_batches", "_ipc_reader", "_io_lock", "_store", "_os_file")

    def __init__(
        self,
        schema: pa.Schema,
        ram_batches: tuple[pa.RecordBatch, ...] | None = None,
        ipc_reader: pa_ipc.RecordBatchFileReader | None = None,
        *,
        io_lock: threading.RLock | None = None,
        store: TempStore | None = None,
        os_file: pa.OSFile | None = None,
    ) -> None:
        self._schema = schema
        self._ram_batches = ram_batches
        self._ipc_reader = ipc_reader
        self._io_lock = io_lock
        self._store = store
        self._os_file = os_file

    @property
    def schema(self) -> pa.Schema:
        return self._schema

    @property
    def num_record_batches(self) -> int:
        if self._ram_batches is not None:
            return len(self._ram_batches)
        assert self._ipc_reader is not None
        if self._io_lock is not None:
            with self._io_lock:
                return int(self._ipc_reader.num_record_batches)
        return int(self._ipc_reader.num_record_batches)

    def get_batch(self, idx: int) -> pa.RecordBatch:
        if self._ram_batches is not None:
            return self._ram_batches[idx]
        assert self._ipc_reader is not None
        store = self._store
        if store is not None:
            store._begin_reader_op(self._os_file)  # noqa: SLF001
        try:
            if self._io_lock is not None:
                with self._io_lock:
                    if self._os_file is not None and self._os_file.closed:
                        raise RuntimeError("IPC reader file handle has been closed.")
                    return self._ipc_reader.get_batch(idx)
            return self._ipc_reader.get_batch(idx)
        finally:
            if store is not None:
                store._end_reader_op()  # noqa: SLF001


class ManagedIpcWriter:
    """Write-back Arrow RecordBatch writer: buffers in RAM up to budget, else spills via LZ4."""

    def __init__(
        self,
        store: TempStore,
        resolved_path: Path,
        schema: pa.Schema,
        *,
        force_disk: bool = False,
    ) -> None:
        self._store = store
        self._path = resolved_path
        self._schema = schema
        self._force_disk = bool(force_disk)
        self._ram_batches: list[pa.RecordBatch] = []
        self._reserved_bytes: int = 0
        self._out_file: pa.OSFile | None = None
        self._ipc_writer: pa_ipc.RecordBatchFileWriter | None = None
        self._closed = False
        self._aborted = False

    def _switch_to_disk_spill(self) -> None:
        """Open physical LZ4 IPC file on disk, flush any buffered RAM batches, and free RAM."""
        if self._ipc_writer is not None:
            return
        if self._reserved_bytes > 0:
            self._store._release_writer_reservation(self._reserved_bytes)  # noqa: SLF001
            self._reserved_bytes = 0

        out_file = pa.OSFile(str(self._path), "wb")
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
            out_file.close()
            self._path.unlink(missing_ok=True)
            raise

        self._ram_batches.clear()
        self._out_file = out_file
        self._ipc_writer = ipc_writer

    def write_batch(self, batch: pa.RecordBatch) -> None:
        """Append one RecordBatch to RAM buffer (Auto/Turbo) or LZ4 disk stream (Eco/Overflow)."""
        if self._closed or self._aborted:
            raise RuntimeError("ManagedIpcWriter is already closed.")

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

        b_bytes = int(batch.nbytes)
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
                self._store._register_spilled_file(self._path)  # noqa: SLF001
                return

            batches_tuple = tuple(self._ram_batches)
            total_bytes = self._reserved_bytes
            self._ram_batches.clear()
            self._reserved_bytes = 0
            self._store._commit_in_memory_file(  # noqa: SLF001
                self._path,
                self._schema,
                batches_tuple,
                total_bytes,
            )
        finally:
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
        finally:
            self._store._unregister_active_writer(self._path)  # noqa: SLF001
        self._store.remove_file(self._path)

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
    ) -> None:
        base_root = resolve_default_temp_root(temp_root)
        base_root.mkdir(parents=True, exist_ok=True)
        if cleanup_stale:
            cleanup_stale_sessions(temp_root=base_root)
        session_name = f"csv_editor_{os.getpid()}_{uuid.uuid4().hex[:12]}"
        raw_session_dir = base_root / session_name
        _mkdir_private(raw_session_dir)
        self._session_dir = raw_session_dir.resolve()
        raw_polars_dir = self._session_dir / "_polars_ooc"
        _mkdir_private(raw_polars_dir)
        self._polars_temp_dir = raw_polars_dir.resolve()

        self._lock = threading.RLock()
        self._read_cond = threading.Condition(self._lock)
        self._active_reader_ops: int = 0
        self._counter = 0
        self._tracked_files: set[Path] = set()
        self._spilled_files: set[Path] = set()
        self._active_writers: set[Path] = set()
        self._protected_paths: dict[Path, int] = {}
        self._pending_deletes: set[Path] = set()
        self._open_readers: OrderedDict[
            Path, tuple[pa.OSFile, pa_ipc.RecordBatchFileReader, ManagedIpcReader]
        ] = OrderedDict()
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

    @property
    def _total_used_bytes_locked(self) -> int:
        return self._in_memory_bytes + self._disk_cache_bytes + self._writer_reserved_bytes

    @property
    def memory_mode(self) -> MemoryMode:
        with self._lock:
            return self._memory_mode

    @property
    def cache_budget_bytes(self) -> int:
        with self._lock:
            return self._cache_budget_bytes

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

    def _configure_polars_ooc_env_locked(self) -> None:
        """Direct Polars 2.2 temp/OOC spill files to real disk inside this session folder."""
        global _POLARS_ENV_ORIGINAL
        ooc_budget_mb = max(128, int(self._cache_budget_bytes // (1024 * 1024)))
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
        """Switch memory profile and immediately spill/evict excess blocks if budget shrank."""
        new_budget = compute_cache_budget_bytes(mode, custom_budget_mb)
        with self._lock:
            self._memory_mode = mode
            self._custom_budget_mb = custom_budget_mb
            self._cache_budget_bytes = new_budget
            self._configure_polars_ooc_env_locked()
            if mode == "eco":
                while self._in_memory_files:
                    oldest = next(iter(self._in_memory_files))
                    self._spill_in_memory_file_locked(oldest)
            self._evict_to_budget_locked()
            if mode == "eco":
                pa.default_memory_pool().release_unused()
            return self.get_memory_status()

    def get_memory_status(self) -> MemoryStatus:
        """Return live RSS, RAM store/cache usage, budget, hit/miss, and spill counters."""
        try:
            rss = int(_PROC_HANDLE.memory_info().rss)
        except (psutil.Error, OSError):
            rss = 0
        with self._lock:
            used = self._in_memory_bytes + self._disk_cache_bytes + self._writer_reserved_bytes
            return MemoryStatus(
                mode=self._memory_mode,
                rss_bytes=rss,
                cache_used_bytes=used,
                cache_budget_bytes=self._cache_budget_bytes,
                hit_count=self._cache_hits,
                miss_count=self._cache_misses,
                in_memory_files=len(self._in_memory_files),
                spilled_files=len(self._spilled_files),
                disk_read_count=self._disk_reads,
                disk_write_count=self._disk_writes,
            )

    # ------------------------------------------------------------------
    # Internal Spill-to-Disk & Budget Accounting Helpers
    # ------------------------------------------------------------------

    def _record_disk_write(self) -> None:
        with self._lock:
            self._disk_writes += 1

    def _register_spilled_file(self, resolved: Path) -> None:
        with self._lock:
            self._spilled_files.add(resolved)
            self._tracked_files.add(resolved)

    def _unregister_active_writer(self, resolved: Path) -> None:
        with self._lock:
            self._active_writers.discard(resolved)

    def _begin_reader_op(self, os_file: pa.OSFile | None) -> None:
        with self._lock:
            if self._closed or (os_file is not None and os_file.closed):
                raise RuntimeError("TempStore reader handle is closed.")
            self._active_reader_ops += 1

    def _end_reader_op(self) -> None:
        with self._lock:
            self._active_reader_ops = max(0, self._active_reader_ops - 1)
            if self._active_reader_ops == 0:
                self._read_cond.notify_all()

    def _wait_for_active_readers_locked(self, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while self._active_reader_ops > 0:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            self._read_cond.wait(timeout=min(0.05, rem))

    @contextmanager
    def pin_paths(self, *paths: Path) -> Iterator[None]:
        """Protect scratch/in-flight paths from `release_unreferenced()` until exiting."""
        resolved = [Path(p).resolve() for p in paths]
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

    def _retry_pending_deletes_locked(self) -> None:
        if not self._pending_deletes:
            return
        for path in list(self._pending_deletes):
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
            self._evict_down_to_locked(target_after_evict, exclude_path=active_path)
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
    ) -> None:
        with self._lock:
            self._writer_reserved_bytes = max(0, self._writer_reserved_bytes - total_bytes)
            if self._closed:
                return
            managed = ManagedIpcReader(schema=schema, ram_batches=batches)
            self._in_memory_files[resolved] = (schema, batches, total_bytes, managed)
            self._in_memory_files.move_to_end(resolved)
            self._in_memory_bytes += total_bytes
            self._tracked_files.add(resolved)
            if self._memory_mode == "eco":
                self._spill_in_memory_file_locked(resolved)
            self._evict_to_budget_locked()

    def _spill_in_memory_file_locked(self, resolved: Path) -> bool:
        """Write an unspilled RAM file out to disk with LZ4; keeps RAM copy intact on error."""
        entry = self._in_memory_files.get(resolved)
        if entry is None:
            return False
        schema, batches, nbytes, _managed = entry

        out_file: pa.OSFile | None = None
        writer: pa_ipc.RecordBatchFileWriter | None = None
        try:
            out_file = pa.OSFile(str(resolved), "wb")
            writer = pa_ipc.new_file(
                out_file,
                schema,
                options=_lz4_ipc_write_options(),
            )
            for b in batches:
                writer.write_batch(b)
                self._disk_writes += 1
            writer.close()
            writer = None
            out_file.close()
            out_file = None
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
                self._pending_deletes.add(resolved)
            raise

        # Disk spill succeeded completely -> now safely release RAM entry
        popped = self._in_memory_files.pop(resolved, None)
        if popped is not None:
            self._in_memory_bytes = max(0, self._in_memory_bytes - popped[2])
        self._spilled_files.add(resolved)
        self._tracked_files.add(resolved)
        return True

    def _evict_down_to_locked(
        self,
        target_bytes: int,
        exclude_path: Path | None = None,
    ) -> None:
        # 1. Evict clean read-cached disk blocks first (0 disk writes!)
        while self._total_used_bytes_locked > target_bytes and self._block_cache:
            _k, (_arr, nbytes) = self._block_cache.popitem(last=False)
            self._disk_cache_bytes = max(0, self._disk_cache_bytes - nbytes)

        # 2. Spill oldest unspilled in-memory files to LZ4 Arrow IPC on disk
        while self._total_used_bytes_locked > target_bytes and self._in_memory_files:
            candidate = next(
                (p for p in self._in_memory_files if p != exclude_path),
                None,
            )
            if candidate is None:
                break
            self._spill_in_memory_file_locked(candidate)

    def _evict_to_budget_locked(self) -> None:
        self._evict_down_to_locked(self._cache_budget_bytes)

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
        resolved = path.resolve()
        with self._lock:
            if self._closed:
                raise RuntimeError("TempStore has already been closed.")
            self._tracked_files.add(resolved)
            self._active_writers.add(resolved)
        return ManagedIpcWriter(self, resolved, schema, force_disk=force_disk)

    def ensure_on_disk(self, path: Path) -> Path:
        """Guarantee `path` is physically flushed to disk as an LZ4 Arrow IPC file."""
        resolved = path.resolve()
        with self._lock:
            if self._closed:
                raise RuntimeError("TempStore has already been closed.")
            if resolved in self._in_memory_files:
                self._spill_in_memory_file_locked(resolved)
            return resolved

    def get_column_batch(
        self,
        path: Path,
        batch_idx: int,
        col_name: str,
        *,
        use_cache: bool = True,
    ) -> pa.Array:
        """Read one column from one RecordBatch, serving from RAM store or LRU disk cache."""
        resolved = path.resolve()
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
                col_idx = schema.get_field_index(col_name)
                if col_idx < 0:
                    raise KeyError(f"Column {col_name!r} not found in {resolved.name}")
                return batches[batch_idx].column(col_idx)

            # 2. Check LRU block cache for spilled disk files
            key = (resolved, batch_idx)
            if use_cache:
                cached = self._block_cache.get(key)
                if cached is not None:
                    self._block_cache.move_to_end(key)
                    self._cache_hits += 1
                    batch = cached[0]
                    col_idx = batch.schema.get_field_index(col_name)
                    if col_idx < 0:
                        raise KeyError(f"Column {col_name!r} not found in {resolved.name}")
                    return batch.column(col_idx)

            # 3. Read physical RecordBatch from disk via OSFile reader
            self._cache_misses += 1
            self._disk_reads += 1
            ipc_reader, _managed = self._open_disk_ipc_reader_locked(resolved)
            col_idx = ipc_reader.schema.get_field_index(col_name)
            if col_idx < 0:
                raise KeyError(f"Column {col_name!r} not found in {resolved.name}")
            batch = ipc_reader.get_batch(batch_idx)
            if use_cache:
                nbytes = int(batch.nbytes)
                if nbytes <= self._cache_budget_bytes:
                    target = self._cache_budget_bytes - nbytes
                    if self._total_used_bytes_locked > target:
                        self._evict_down_to_locked(target)
                    if self._total_used_bytes_locked + nbytes <= self._cache_budget_bytes:
                        self._block_cache[key] = (batch, nbytes)
                        self._disk_cache_bytes += nbytes
            return batch.column(col_idx)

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

    def next_path(self, prefix: str = "base", suffix: str = ".arrow") -> Path:
        """Allocate a new strictly monotonically increasing immutable logical path."""
        with self._lock:
            if self._closed:
                raise RuntimeError("TempStore has already been closed.")
            filename = f"{prefix}_{self._counter:04d}{suffix}"
            self._counter += 1
            path = (self._session_dir / filename).resolve()
            self._tracked_files.add(path)
            return path

    def _open_disk_ipc_reader_locked(
        self, resolved: Path
    ) -> tuple[pa_ipc.RecordBatchFileReader, ManagedIpcReader]:
        existing = self._open_readers.get(resolved)
        if existing is not None:
            os_file, reader, managed = existing
            if not os_file.closed:
                self._open_readers.move_to_end(resolved)
                return reader, managed
            self._open_readers.pop(resolved, None)

        # Enforce LRU handle cap when no reader op is mid-flight to prevent EMFILE
        while len(self._open_readers) >= MAX_OPEN_READERS and self._active_reader_ops == 0:
            _old_path, (old_file, _old_reader, _old_managed) = self._open_readers.popitem(
                last=False
            )
            if not old_file.closed:
                try:
                    old_file.close()
                except OSError:
                    pass

        os_file = pa.OSFile(str(resolved), "rb")
        try:
            reader = pa_ipc.open_file(os_file)
        except BaseException:
            os_file.close()
            raise

        managed = ManagedIpcReader(
            schema=reader.schema,
            ipc_reader=reader,
            io_lock=threading.RLock(),
            store=self,
            os_file=os_file,
        )
        self._open_readers[resolved] = (os_file, reader, managed)
        self._open_readers.move_to_end(resolved)
        self._spilled_files.add(resolved)
        return reader, managed

    def open_reader(self, path: Path) -> ManagedIpcReader:
        """Return a cached ManagedIpcReader backed by RAM or pa.OSFile (never mmap)."""
        resolved = path.resolve()
        with self._lock:
            if self._closed:
                raise RuntimeError("TempStore has already been closed.")
            ram_entry = self._in_memory_files.get(resolved)
            if ram_entry is not None:
                self._in_memory_files.move_to_end(resolved)
                _schema, _batches, _nbytes, managed = ram_entry
                return managed

            _ipc_reader, managed = self._open_disk_ipc_reader_locked(resolved)
            return managed

    def close_reader(self, path: Path) -> None:
        """Deterministically close the OSFile handle for `path` if currently open."""
        resolved = path.resolve()
        with self._lock:
            entry = self._open_readers.pop(resolved, None)
            if entry is not None:
                self._wait_for_active_readers_locked()
                os_file, _reader, _managed = entry
                if not os_file.closed:
                    os_file.close()

    def remove_file(self, path: Path) -> None:
        """Drop any RAM batches, close any open reader, and unlink spilled disk file."""
        resolved = path.resolve()
        with self._lock:
            self._evict_path_locked(resolved)
            self.close_reader(resolved)
            if resolved in self._spilled_files or resolved.exists():
                self._try_unlink_path_locked(resolved)
            self._spilled_files.discard(resolved)
            self._tracked_files.discard(resolved)

    def release_unreferenced(self, referenced_paths: set[Path]) -> list[Path]:
        """Free unreferenced RAM streams, close readers, and delete unreferenced disk files."""
        keep = {p.resolve() for p in referenced_paths}
        removed: list[Path] = []

        with self._lock:
            self._retry_pending_deletes_locked()
            keep.update(self._active_writers)
            keep.update(self._protected_paths.keys())

            candidates: set[Path] = set(self._tracked_files)
            candidates.update(self._in_memory_files.keys())
            candidates.update(self._spilled_files)
            candidates.update(self._open_readers.keys())
            candidates.update(k[0] for k in self._block_cache)
            if self._session_dir.exists():
                for child in self._session_dir.iterdir():
                    if child.is_file():
                        candidates.add(child.resolve())

            for path in sorted(candidates):
                if path in keep:
                    continue
                was_tracked_or_on_disk = (
                    path in self._in_memory_files
                    or path in self._spilled_files
                    or path.exists()
                )
                self._evict_path_locked(path)
                self.close_reader(path)
                if path.parent == self._session_dir:
                    if path in self._spilled_files or path.exists():
                        self._try_unlink_path_locked(path)
                    if was_tracked_or_on_disk:
                        removed.append(path)
                self._spilled_files.discard(path)
                self._tracked_files.discard(path)

        if removed:
            pa.default_memory_pool().release_unused()
        return removed

    def close_all(self) -> None:
        """Clear all RAM batches, close all OSFile handles, and remove session temp directory."""
        try:
            atexit.unregister(self._atexit_cb)
        except Exception:  # noqa: BLE001
            pass
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._wait_for_active_readers_locked()
            self._in_memory_files.clear()
            self._in_memory_bytes = 0
            self._block_cache.clear()
            self._disk_cache_bytes = 0
            self._writer_reserved_bytes = 0
            for os_file, _reader, _managed in list(self._open_readers.values()):
                if not os_file.closed:
                    try:
                        os_file.close()
                    except OSError:
                        pass
            self._open_readers.clear()
            self._spilled_files.clear()
            self._tracked_files.clear()
            self._active_writers.clear()
            self._protected_paths.clear()
            self._retry_pending_deletes_locked()
            self._pending_deletes.clear()
            self._restore_polars_ooc_env_locked()

        gc.collect()
        pa.default_memory_pool().release_unused()
        shutil.rmtree(self._session_dir, ignore_errors=True)

    def __enter__(self) -> TempStore:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close_all()
