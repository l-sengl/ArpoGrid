"""Cross-platform crash logging & unhandled exception hook (PySide6-free).

Provides persistent crash logs with size-based rotation in the standard
per-user OS log directory so GUI users running a console-less Windows/macOS
bundle never lose tracebacks on startup or runtime crashes.
"""

from __future__ import annotations

import datetime
import faulthandler
import os
import sys
import threading
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from csv_editor import __version__

MAX_CRASH_LOG_BYTES: int = 1_048_576  # 1 MiB per log file
MAX_CRASH_LOG_BACKUPS: int = 3

_CRASH_LOG_LOCK = threading.RLock()
_FAULT_LOG_HANDLE: TextIO | None = None
_FAULT_LOG_PATH: Path | None = None


def get_crash_log_path() -> Path:
    """Return the path to the persistent crash log file in a per-user OS log directory."""
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Logs" / "ArpoGrid"
    elif sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            base = Path(local_app_data) / "ArpoGrid" / "logs"
        else:
            base = Path.home() / "AppData" / "Local" / "ArpoGrid" / "logs"
    else:
        xdg_state = os.environ.get("XDG_STATE_HOME", "").strip()
        if xdg_state:
            base = Path(xdg_state) / "ArpoGrid" / "logs"
        else:
            base = Path.home() / ".local" / "state" / "ArpoGrid" / "logs"
    return base / "crash.log"


def _open_private_append(path: Path) -> TextIO:
    """Open `path` for appending with private user-only permissions (`0o700` dir, `0o600` file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        try:
            os.chmod(path.parent, 0o700)
        except OSError:
            pass
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(str(path), flags, 0o600)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        return os.fdopen(fd, "a", encoding="utf-8")
    return open(path, "a", encoding="utf-8")


def rotate_crash_log(
    path: Path,
    *,
    max_bytes: int = MAX_CRASH_LOG_BYTES,
    max_backups: int = MAX_CRASH_LOG_BACKUPS,
) -> bool:
    """Rotate `path` when its size reaches or exceeds `max_bytes`.

    Temporarily disables and closes `_FAULT_LOG_HANDLE` when rotating the active
    faulthandler target (preventing Windows `WinError 32` and POSIX writes into
    the rotated `.1` inode), then re-opens it on the fresh log path.
    Returns True when a rotation was performed, False otherwise. Never raises on I/O errors.
    """
    global _FAULT_LOG_HANDLE, _FAULT_LOG_PATH
    if max_bytes <= 0:
        return False
    reopen_fault_handle = False
    try:
        with _CRASH_LOG_LOCK:
            if not path.is_file():
                return False
            if path.stat().st_size < max_bytes:
                return False
            # Release active faulthandler file handle on the same path before unlinking/replacing
            if (
                _FAULT_LOG_HANDLE is not None
                and not _FAULT_LOG_HANDLE.closed
                and _FAULT_LOG_PATH is not None
            ):
                try:
                    same_target = _FAULT_LOG_PATH.resolve() == path.resolve()
                except OSError:
                    same_target = _FAULT_LOG_PATH == path
                if same_target:
                    reopen_fault_handle = True
                    try:
                        faulthandler.disable()
                    except (RuntimeError, ValueError):
                        pass
                    try:
                        _FAULT_LOG_HANDLE.close()
                    except OSError:
                        pass
                    _FAULT_LOG_HANDLE = None
                    _FAULT_LOG_PATH = None

            if max_backups <= 0:
                path.unlink(missing_ok=True)
                return True

            oldest = path.with_name(f"{path.name}.{max_backups}")
            try:
                oldest.unlink(missing_ok=True)
            except OSError:
                pass

            for idx in range(max_backups - 1, 0, -1):
                src = path.with_name(f"{path.name}.{idx}")
                dst = path.with_name(f"{path.name}.{idx + 1}")
                if src.exists():
                    os.replace(src, dst)

            os.replace(path, path.with_name(f"{path.name}.1"))
            return True
    except OSError:
        return False
    finally:
        if reopen_fault_handle:
            with _CRASH_LOG_LOCK:
                try:
                    _FAULT_LOG_HANDLE = _open_private_append(path)
                    _FAULT_LOG_PATH = path
                    faulthandler.enable(file=_FAULT_LOG_HANDLE, all_threads=True)
                except (OSError, RuntimeError, ValueError):
                    if _FAULT_LOG_HANDLE is not None:
                        try:
                            _FAULT_LOG_HANDLE.close()
                        except OSError:
                            pass
                    _FAULT_LOG_HANDLE = None
                    _FAULT_LOG_PATH = None


def write_crash_entry(
    exc_type: type[BaseException],
    exc_value: BaseException,
    exc_tb: Any,
    *,
    context: str = "",
    log_path: Path | None = None,
    max_bytes: int = MAX_CRASH_LOG_BYTES,
    max_backups: int = MAX_CRASH_LOG_BACKUPS,
) -> tuple[Path, str]:
    """Format and append a full traceback entry to the crash log safely.

    Never raises if the target log path is unwritable.
    Returns `(resolved_log_path, formatted_traceback)`.
    """
    resolved = log_path if log_path is not None else get_crash_log_path()
    tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    ts = datetime.datetime.now().isoformat(timespec="seconds")
    ctx_suffix = f" [{context}]" if context else ""
    header = f"\n=== Crash {ts} (ArpoGrid {__version__}, PID {os.getpid()}){ctx_suffix} ===\n"
    entry = f"{header}{tb_text}\n"

    try:
        rotate_crash_log(resolved, max_bytes=max_bytes, max_backups=max_backups)
        with _open_private_append(resolved) as fh:
            fh.write(entry)
    except OSError:
        pass

    return resolved, tb_text


def enable_fault_handler(log_path: Path | None = None) -> None:
    """Enable Python's `faulthandler` into the crash log without raising on I/O errors."""
    global _FAULT_LOG_HANDLE, _FAULT_LOG_PATH
    resolved = log_path if log_path is not None else get_crash_log_path()
    with _CRASH_LOG_LOCK:
        try:
            rotate_crash_log(resolved)
            if _FAULT_LOG_HANDLE is not None and not _FAULT_LOG_HANDLE.closed:
                try:
                    faulthandler.disable()
                except (RuntimeError, ValueError):
                    pass
                try:
                    _FAULT_LOG_HANDLE.close()
                except OSError:
                    pass
                _FAULT_LOG_HANDLE = None
                _FAULT_LOG_PATH = None
            fh = _open_private_append(resolved)
            try:
                faulthandler.enable(file=fh, all_threads=True)
            except (OSError, RuntimeError, ValueError):
                try:
                    fh.close()
                except OSError:
                    pass
                raise
            _FAULT_LOG_HANDLE = fh
            _FAULT_LOG_PATH = resolved
        except (OSError, RuntimeError, ValueError):
            _FAULT_LOG_HANDLE = None
            _FAULT_LOG_PATH = None


def install_crash_hook(
    *,
    on_exception: Callable[[BaseException, Path, str], None] | None = None,
    log_path: Path | None = None,
    enable_faulthandler: bool = True,
) -> None:
    """Install a global `sys.excepthook` (and optional `faulthandler`) writing to the crash log."""
    if enable_faulthandler:
        enable_fault_handler(log_path=log_path)

    def _excepthook(
        exc_type: type[BaseException], exc_value: BaseException, exc_tb: Any
    ) -> None:
        resolved, tb_text = write_crash_entry(
            exc_type,
            exc_value,
            exc_tb,
            context="unhandled",
            log_path=log_path,
        )
        if sys.stderr is not None:
            try:
                print(tb_text, file=sys.stderr)
            except OSError:
                pass
        if on_exception is not None:
            try:
                on_exception(exc_value, resolved, tb_text)
            except Exception:  # noqa: BLE001
                pass

    sys.excepthook = _excepthook
