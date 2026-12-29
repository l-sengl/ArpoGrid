"""Cooperative LibreOffice-style lockfiles and external-modification fingerprints.

100% Qt-free engine module for safe multi-instance CSV access on local disks and
network shares (SMB / AWS WorkSpaces).
"""

from __future__ import annotations

import atexit
import datetime
import getpass
import json
import os
import socket
import stat
import threading
import time
import uuid
import weakref
from dataclasses import dataclass
from pathlib import Path

import psutil

DEFAULT_STALE_HEARTBEAT_SECONDS: float = 300.0
TAKEOVER_GUARD_STALE_SECONDS: float = 10.0
MAX_LOCK_FILE_BYTES: int = 64 * 1024


class ExternalModificationError(RuntimeError):
    """Raised when a target file changed on disk between open and atomic save."""


@dataclass(frozen=True, slots=True)
class FileLockInfo:
    """Metadata stored inside `.~csv_editor.<filename>.lock#`."""

    owner_user: str
    hostname: str
    pid: int
    acquired_at: str
    heartbeat_at: float
    lock_path: Path
    token: str = ""


@dataclass(frozen=True, slots=True)
class FileFingerprint:
    """Lightweight disk state fingerprint used to detect external modifications."""

    mtime_ns: int
    size_bytes: int
    ino: int | None = None


@dataclass(frozen=True, slots=True)
class LockAcquireResult:
    """Outcome of `DocumentLockManager.acquire(...)`."""

    acquired: bool
    conflict: FileLockInfo | None = None
    read_only_dir: bool = False
    lock_path: Path | None = None


def lock_path_for(csv_path: Path) -> Path:
    """Return the hidden LibreOffice-style lockfile path adjacent to `csv_path`."""
    resolved = Path(csv_path)
    return resolved.parent / f".~csv_editor.{resolved.name}.lock#"


def capture_file_fingerprint(path: Path | None) -> FileFingerprint | None:
    """Capture `(st_mtime_ns, st_size, st_ino)` for `path`, or `None` if it does not exist."""
    if path is None:
        return None
    try:
        st = Path(path).stat()
        ino_val = int(st.st_ino) if st.st_ino and st.st_ino > 0 else None
        return FileFingerprint(mtime_ns=st.st_mtime_ns, size_bytes=st.st_size, ino=ino_val)
    except OSError:
        return None


def has_external_modification(
    path: Path | None,
    expected_fp: FileFingerprint | None,
) -> bool:
    """Return True if `path` on disk changed since `expected_fp` was captured."""
    if path is None or expected_fp is None:
        return False
    current = capture_file_fingerprint(path)
    if current is None:
        # File was deleted or moved externally since opening
        return True
    if (
        current.mtime_ns != expected_fp.mtime_ns
        or current.size_bytes != expected_fp.size_bytes
    ):
        return True
    if (
        expected_fp.ino is not None
        and expected_fp.ino > 0
        and current.ino is not None
        and current.ino > 0
        and current.ino != expected_fp.ino
    ):
        return True
    return False


def _current_user() -> str:
    try:
        return getpass.getuser()
    except (OSError, KeyError, ImportError):
        return os.environ.get("USER") or os.environ.get("USERNAME") or "unknown"


def _current_hostname() -> str:
    try:
        return socket.gethostname()
    except OSError:
        return "localhost"


def _open_nofollow_flags() -> int:
    return int(getattr(os, "O_NOFOLLOW", 0)) | int(getattr(os, "O_BINARY", 0))


def _json_str_field(raw: object, default: str) -> str:
    if isinstance(raw, str):
        return raw
    if raw is None:
        return default
    return str(raw)


def _read_lock_info(lock_path: Path) -> FileLockInfo | None:
    try:
        fd = os.open(str(lock_path), os.O_RDONLY | _open_nofollow_flags())
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_LOCK_FILE_BYTES:
            return None
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 8192)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_LOCK_FILE_BYTES:
                return None
            chunks.append(chunk)
        raw = b"".join(chunks).decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            return None
        return FileLockInfo(
            owner_user=_json_str_field(data.get("owner_user"), "unknown"),
            hostname=_json_str_field(data.get("hostname"), "unknown"),
            pid=int(data.get("pid", -1)),
            acquired_at=_json_str_field(data.get("acquired_at"), ""),
            heartbeat_at=float(data.get("heartbeat_at", 0.0)),
            lock_path=lock_path,
            token=_json_str_field(data.get("token"), ""),
        )
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
        TypeError,
        AttributeError,
    ):
        return None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _takeover_guard_path(lock_path: Path) -> Path:
    """Return the short-lived exclusive guard file path used to serialize stale takeover."""
    return lock_path.parent / f".{lock_path.name}.takeover"


def _try_acquire_takeover_guard(
    guard_path: Path,
    *,
    stale_seconds: float = TAKEOVER_GUARD_STALE_SECONDS,
) -> bool:
    """Atomically create an exclusive stale-takeover guard file (`O_CREAT | O_EXCL | O_NOFOLLOW`).

    Recovers stale guard files older than `stale_seconds` (left behind by crashed processes).
    """
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | _open_nofollow_flags()
    for attempt in range(2):
        try:
            fd = os.open(str(guard_path), flags, 0o600)
        except FileExistsError:
            if attempt > 0:
                return False
            try:
                st = os.lstat(guard_path)
            except FileNotFoundError:
                continue
            except OSError:
                return False
            if not stat.S_ISREG(st.st_mode):
                return False
            if (time.time() - st.st_mtime) <= stale_seconds:
                return False
            try:
                guard_path.unlink(missing_ok=True)
            except OSError:
                return False
            continue
        except OSError:
            return False

        try:
            payload = f"{os.getpid()}:{time.time():.6f}\n".encode("ascii")
            view = memoryview(payload)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
        except OSError:
            pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass
        return True
    return False


def _write_lock_file_atomic(lock_path: Path, raw: bytes) -> None:
    """Atomically write `raw` to `lock_path` via a sibling `.part` file with `O_NOFOLLOW`."""
    tmp_path = lock_path.parent / f".{lock_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part"
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | _open_nofollow_flags()
    fd = os.open(str(tmp_path), flags, 0o600)
    try:
        try:
            view = memoryview(raw)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
            try:
                os.fsync(fd)
            except OSError:
                pass
        finally:
            os.close(fd)
        for attempt in range(5):
            try:
                os.replace(tmp_path, lock_path)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 4:
                    raise
                time.sleep(0.005 * (attempt + 1))
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _is_lock_stale(
    info: FileLockInfo | None,
    lock_path: Path,
    *,
    local_hostname: str,
    stale_heartbeat_seconds: float,
) -> bool:
    """Return True if an existing lock belongs to a dead local PID or expired heartbeat."""
    now = time.time()
    if info is None:
        # Corrupt or half-written lockfile: only treat as stale if older than 5 seconds.
        # Use os.lstat() so symlinks are never followed or mistaken for stale regular lockfiles.
        try:
            st = os.lstat(lock_path)
            if stat.S_ISLNK(st.st_mode):
                return False
            age = now - st.st_mtime
            return age > 5.0
        except OSError:
            return True

    if info.hostname == local_hostname:
        if info.pid <= 0:
            return True
        try:
            if not psutil.pid_exists(info.pid):
                return True
        except (psutil.Error, OSError):
            pass

    if info.heartbeat_at > 0 and (now - info.heartbeat_at) > stale_heartbeat_seconds:
        return True

    return False


_ACTIVE_MANAGERS: weakref.WeakSet[DocumentLockManager] = weakref.WeakSet()


def _cleanup_all_locks_at_exit() -> None:
    for mgr in list(_ACTIVE_MANAGERS):
        try:
            mgr.release()
        except Exception:  # noqa: BLE001
            pass


atexit.register(_cleanup_all_locks_at_exit)


class DocumentLockManager:
    """Manages a single cooperative document lockfile for one editor window/session."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._lock_path: Path | None = None
        self._target_path: Path | None = None
        self._token: str = ""
        self._acquired_at: str = ""
        self._owner_user: str = _current_user()
        self._hostname: str = _current_hostname()
        self._pid: int = os.getpid()
        _ACTIVE_MANAGERS.add(self)

    @property
    def active_lock_path(self) -> Path | None:
        with self._lock:
            return self._lock_path

    @property
    def locked_target_path(self) -> Path | None:
        with self._lock:
            return self._target_path

    @property
    def is_holding_lock(self) -> bool:
        with self._lock:
            return self._lock_path is not None

    def _invalidate_local_state(self) -> None:
        self._lock_path = None
        self._target_path = None
        self._token = ""

    def _owns_disk_lock(self, lock_path: Path) -> bool:
        if not self._token:
            return False
        existing = _read_lock_info(lock_path)
        return (
            existing is not None
            and bool(existing.token)
            and existing.token == self._token
            and existing.pid == self._pid
        )

    def check_foreign_lock(
        self,
        csv_path: Path,
        *,
        stale_heartbeat_seconds: float = DEFAULT_STALE_HEARTBEAT_SECONDS,
    ) -> FileLockInfo | None:
        """Return active `FileLockInfo` if `csv_path` is locked by another session, else None."""
        with self._lock:
            target = Path(csv_path).resolve()
            lpath = lock_path_for(target)
            if not lpath.exists() and not lpath.is_symlink():
                if self._lock_path == lpath:
                    self._invalidate_local_state()
                return None
            existing = _read_lock_info(lpath)
            if (
                existing is not None
                and existing.token
                and existing.token == self._token
                and existing.pid == self._pid
            ):
                return None
            # Disk lock does not belong to us anymore — drop stale in-memory state if it matched.
            if self._lock_path == lpath:
                self._invalidate_local_state()
            if _is_lock_stale(
                existing,
                lpath,
                local_hostname=self._hostname,
                stale_heartbeat_seconds=stale_heartbeat_seconds,
            ):
                return None
            return existing or FileLockInfo(
                owner_user="unbekannt",
                hostname="unbekannt",
                pid=-1,
                acquired_at="",
                heartbeat_at=0.0,
                lock_path=lpath,
            )

    def _serialize_payload(
        self,
        now_ts: float,
        *,
        acquired_at: str | None = None,
        token: str | None = None,
    ) -> bytes:
        payload = {
            "owner_user": self._owner_user,
            "hostname": self._hostname,
            "pid": self._pid,
            "acquired_at": self._acquired_at if acquired_at is None else acquired_at,
            "heartbeat_at": now_ts,
            "token": self._token if token is None else token,
        }
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def _try_create_exclusive(self, lock_path: Path) -> None:
        now_ts = time.time()
        new_acquired_at = datetime.datetime.now().isoformat(timespec="seconds")
        new_token = uuid.uuid4().hex
        raw = self._serialize_payload(now_ts, acquired_at=new_acquired_at, token=new_token)
        fd = os.open(
            str(lock_path),
            os.O_CREAT | os.O_EXCL | os.O_WRONLY | _open_nofollow_flags(),
            0o600,
        )
        try:
            view = memoryview(raw)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
            try:
                os.fsync(fd)
            except OSError:
                pass
        finally:
            os.close(fd)
        self._acquired_at = new_acquired_at
        self._token = new_token

    def acquire(
        self,
        csv_path: Path,
        *,
        stale_heartbeat_seconds: float = DEFAULT_STALE_HEARTBEAT_SECONDS,
    ) -> LockAcquireResult:
        """Atomically acquire the cooperative lockfile for `csv_path`.

        - Always verifies on-disk ownership before reusing an existing lock.
        - Stale lock takeover uses atomic `.part` replacement + post-replace token verification
          to prevent deleting a concurrently acquired fresh lock.
        """
        with self._lock:
            return self._acquire_locked(
                csv_path, stale_heartbeat_seconds=stale_heartbeat_seconds
            )

    def _acquire_locked(
        self,
        csv_path: Path,
        *,
        stale_heartbeat_seconds: float = DEFAULT_STALE_HEARTBEAT_SECONDS,
    ) -> LockAcquireResult:
        target = Path(csv_path).resolve()
        lpath = lock_path_for(target)

        if self._lock_path == lpath and self._target_path == target:
            if self._owns_disk_lock(lpath):
                self.refresh_heartbeat()
                if self._lock_path == lpath:
                    return LockAcquireResult(acquired=True, lock_path=lpath)
            else:
                self._invalidate_local_state()

        # Release any previously held lock on another file
        self.release()

        for attempt in range(2):
            try:
                self._try_create_exclusive(lpath)
                self._lock_path = lpath
                self._target_path = target
                return LockAcquireResult(acquired=True, lock_path=lpath)
            except FileExistsError:
                existing = _read_lock_info(lpath)
                if attempt == 0 and _is_lock_stale(
                    existing,
                    lpath,
                    local_hostname=self._hostname,
                    stale_heartbeat_seconds=stale_heartbeat_seconds,
                ):
                    stale_token = existing.token if existing is not None else ""
                    try:
                        st_before = os.lstat(lpath)
                        stale_sig: tuple[int, int, int] | None = (
                            st_before.st_ino,
                            st_before.st_mtime_ns,
                            st_before.st_size,
                        )
                    except OSError:
                        stale_sig = None

                    guard_path = _takeover_guard_path(lpath)
                    if _try_acquire_takeover_guard(guard_path):
                        try:
                            # Re-verify under exclusive guard that lock still matches stale state
                            try:
                                st_now = os.lstat(lpath)
                            except FileNotFoundError:
                                # Stale lock disappeared while acquiring guard -> create fresh lock
                                try:
                                    self._try_create_exclusive(lpath)
                                    self._lock_path = lpath
                                    self._target_path = target
                                    return LockAcquireResult(acquired=True, lock_path=lpath)
                                except FileExistsError:
                                    self._token = ""
                                    existing = _read_lock_info(lpath)
                                    st_now = None
                            except OSError:
                                self._token = ""
                                existing = _read_lock_info(lpath)
                                st_now = None

                            if st_now is not None:
                                cur_existing = _read_lock_info(lpath)
                                cur_token = cur_existing.token if cur_existing is not None else ""
                                cur_sig = (st_now.st_ino, st_now.st_mtime_ns, st_now.st_size)
                                still_same_stale = (
                                    (not stale_token or cur_token == stale_token)
                                    and (stale_sig is None or cur_sig == stale_sig)
                                    and _is_lock_stale(
                                        cur_existing,
                                        lpath,
                                        local_hostname=self._hostname,
                                        stale_heartbeat_seconds=stale_heartbeat_seconds,
                                    )
                                )
                                if still_same_stale:
                                    now_ts = time.time()
                                    self._acquired_at = datetime.datetime.now().isoformat(
                                        timespec="seconds"
                                    )
                                    self._token = uuid.uuid4().hex
                                    raw = self._serialize_payload(now_ts)
                                    _write_lock_file_atomic(lpath, raw)
                                    if self._owns_disk_lock(lpath):
                                        self._lock_path = lpath
                                        self._target_path = target
                                        return LockAcquireResult(acquired=True, lock_path=lpath)
                                    self._token = ""
                                existing = _read_lock_info(lpath)
                        except OSError:
                            self._token = ""
                            existing = _read_lock_info(lpath)
                        finally:
                            try:
                                guard_path.unlink(missing_ok=True)
                            except OSError:
                                pass
                    else:
                        # Another contender owns the takeover guard; briefly let it finish writing
                        for _ in range(10):
                            if not guard_path.exists():
                                break
                            time.sleep(0.005)
                        existing = _read_lock_info(lpath)

                return LockAcquireResult(
                    acquired=False,
                    conflict=existing
                    or FileLockInfo(
                        owner_user="unbekannt",
                        hostname="unbekannt",
                        pid=-1,
                        acquired_at="",
                        heartbeat_at=0.0,
                        lock_path=lpath,
                    ),
                    lock_path=lpath,
                )
            except PermissionError:
                return LockAcquireResult(
                    acquired=False,
                    read_only_dir=True,
                    lock_path=lpath,
                )
            except OSError:
                return LockAcquireResult(
                    acquired=False,
                    read_only_dir=True,
                    lock_path=lpath,
                )

        return LockAcquireResult(acquired=False, lock_path=lpath)

    def refresh_heartbeat(self) -> None:
        """Atomically update `heartbeat_at` if we still own the lockfile, else invalidate.

        Serializes with concurrent stale-lock takeover via `_takeover_guard_path` and verifies
        on-disk ownership after writing so a resumed session never overwrites a taken-over lock.
        """
        with self._lock:
            lpath = self._lock_path
            if lpath is None:
                return
            guard_path = _takeover_guard_path(lpath)
            if not _try_acquire_takeover_guard(guard_path):
                # Takeover is concurrently in progress (or dir unavailable); never blindly clobber.
                if not self._owns_disk_lock(lpath):
                    self._invalidate_local_state()
                return
            try:
                info = _read_lock_info(lpath)
                if (
                    info is None
                    or not info.token
                    or info.token != self._token
                    or info.pid != self._pid
                ):
                    self._invalidate_local_state()
                    return
                try:
                    _write_lock_file_atomic(lpath, self._serialize_payload(time.time()))
                except OSError:
                    return
                if not self._owns_disk_lock(lpath):
                    self._invalidate_local_state()
            finally:
                try:
                    guard_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def release(self) -> None:
        """Release the currently held lockfile, verifying ownership token/PID first."""
        with self._lock:
            lpath = self._lock_path
            token = self._token
            self._lock_path = None
            self._target_path = None
            self._token = ""
            if lpath is None or not token:
                return
            try:
                info = _read_lock_info(lpath)
                if (
                    info is not None
                    and bool(info.token)
                    and info.token == token
                    and info.pid == self._pid
                ):
                    lpath.unlink(missing_ok=True)
            except OSError:
                pass
