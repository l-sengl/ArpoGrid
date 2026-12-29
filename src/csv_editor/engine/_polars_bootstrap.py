"""Pure-stdlib pre-import bootstrap for Polars 2.2+ out-of-core environment variables.

Polars 2.2 initializes `POLARS_TEMP_DIR`, `POLARS_OOC_SPILL_DIR`, and
`POLARS_OOC_MEMORY_BUDGET_MB` via a `OnceLock` on the first `import polars`.
Therefore this module MUST NOT import `polars`, `pyarrow`, `PySide6`, `numpy`,
or `psutil` — it uses only the Python standard library so it can run safely
at package/entrypoint startup before any engine or UI import.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import posixpath
import re
import shutil
import sys
import tempfile
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

_logger = logging.getLogger(__name__)

_CONFIG_ENV_VAR = "ARPOGRID_CONFIG_PATH"
_TMPFS_FS_TYPES: frozenset[str] = frozenset({"tmpfs", "ramfs"})
_MOUNT_OCTAL_RE = re.compile(r"\\([0-7]{3})")
_VALID_MEMORY_MODES: frozenset[str] = frozenset({"eco", "auto", "turbo"})

_BOOTSTRAP_LOCK = threading.Lock()
_BOOTSTRAP_SPILL_DIR: Path | None = None
_ATEXIT_REGISTERED = False


def mkdir_private(path: Path) -> None:
    """Create a directory atomically with private `0o700` permissions on POSIX."""
    if os.name == "posix":
        os.mkdir(path, 0o700)
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass
    else:
        os.mkdir(path)


_mkdir_private = mkdir_private


def _unescape_mount_path(raw: str) -> str:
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
        if matched and mp_len >= best_len:
            best_len = mp_len
            best_fs = fstype
    return best_fs


def is_tmpfs_path_stdlib(
    path: Path,
    *,
    proc_mounts_path: Path | None = None,
    fallback_mounts: Callable[[], Sequence[tuple[str, str]]] | None = None,
) -> bool:
    """Return True if `path` resides on a Linux RAM-backed `tmpfs`/`ramfs` mount (stdlib-only)."""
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
        if proc_mounts_path is not None or fallback_mounts is None:
            return False
        mounts.extend(fallback_mounts())

    fstype = _match_mount_fstype(target_norm, mounts)
    return fstype in _TMPFS_FS_TYPES


def resolve_disk_temp_root_stdlib(
    temp_root: Path | None = None,
    *,
    platform_name: str | None = None,
    proc_mounts_path: Path | None = None,
    default_temp_dir: Path | None = None,
    linux_fallback_candidates: tuple[Path, ...] | None = None,
    is_tmpfs_fn: Callable[..., bool] | None = None,
) -> Path:
    """Resolve a real-disk temporary root directory without importing heavy libraries."""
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

    check_tmpfs = is_tmpfs_path_stdlib if is_tmpfs_fn is None else is_tmpfs_fn
    if not check_tmpfs(base_tmp, proc_mounts_path=proc_mounts_path):
        return base_tmp

    if linux_fallback_candidates is not None:
        candidates = linux_fallback_candidates
    else:
        xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
        cache_base = Path(xdg_cache) if xdg_cache else (Path.home() / ".cache")
        candidates = (cache_base / "ArpoGrid" / "tmp", Path("/var/tmp"))

    for cand in candidates:
        if check_tmpfs(cand, proc_mounts_path=proc_mounts_path):
            continue
        if proc_mounts_path is not None and not sys.platform.startswith("linux"):
            return cand
        try:
            cand.mkdir(parents=True, exist_ok=True)
            if os.access(cand, os.W_OK):
                return cand
        except OSError:
            continue

    _logger.warning(
        "Linux temp root %s is on RAM-backed tmpfs and no writable disk fallback "
        "was found; disk spilling may consume RAM.",
        base_tmp,
    )
    return base_tmp


def _default_config_path_stdlib() -> Path:
    override = os.environ.get(_CONFIG_ENV_VAR, "").strip()
    if override:
        return Path(override)

    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA", "").strip()
        base = Path(appdata) if appdata else (Path.home() / "AppData" / "Roaming")
        return base / "ArpoGrid" / "config.json"

    if sys.platform == "darwin":
        native = Path.home() / "Library" / "Application Support" / "ArpoGrid" / "config.json"
        if native.is_file():
            return native
        xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
        legacy = (Path(xdg) if xdg else (Path.home() / ".config")) / "ArpoGrid" / "config.json"
        if legacy.is_file():
            return legacy
        dot_cfg = Path.home() / ".config" / "ArpoGrid" / "config.json"
        if dot_cfg.is_file():
            return dot_cfg
        return native

    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".config")
    return base / "ArpoGrid" / "config.json"


def read_memory_profile_stdlib(
    config_path: Path | None = None,
) -> tuple[str, int | None]:
    """Read `(memory_mode, custom_budget_mb)` from user config (fallback `('auto', None)`)."""
    target = Path(config_path) if config_path is not None else _default_config_path_stdlib()
    if not target.is_file():
        return "auto", None
    try:
        with open(target, encoding="utf-8") as fh:
            raw = fh.read(1_048_576)
        parsed = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return "auto", None
    if not isinstance(parsed, Mapping):
        return "auto", None

    mode_raw = parsed.get("memory_mode")
    mode = mode_raw if isinstance(mode_raw, str) and mode_raw in _VALID_MEMORY_MODES else "auto"

    custom_raw = parsed.get("memory_custom_budget_mb")
    custom_mb: int | None = None
    if isinstance(custom_raw, int) and not isinstance(custom_raw, bool) and custom_raw > 0:
        custom_mb = custom_raw
    return mode, custom_mb


def compute_polars_ooc_budget_mb(mode: str, custom_budget_mb: int | None = None) -> int:
    """Compute conservative `POLARS_OOC_MEMORY_BUDGET_MB` for the selected memory profile."""
    if mode == "eco":
        if custom_budget_mb is not None and custom_budget_mb > 0:
            return max(64, min(128, custom_budget_mb))
        return 96
    if mode == "turbo":
        if custom_budget_mb is not None and custom_budget_mb > 0:
            return max(128, min(1024, custom_budget_mb // 4))
        return 512
    # "auto"
    if custom_budget_mb is not None and custom_budget_mb > 0:
        return max(128, min(512, custom_budget_mb // 4))
    return 256


_BOOTSTRAP_DIR_PREFIX = "arpogrid_polars_ooc_"


def _cleanup_bootstrap_spill_dir() -> None:
    global _BOOTSTRAP_SPILL_DIR
    with _BOOTSTRAP_LOCK:
        target = _BOOTSTRAP_SPILL_DIR
        _BOOTSTRAP_SPILL_DIR = None
    if target is not None and target.name.startswith(_BOOTSTRAP_DIR_PREFIX):
        shutil.rmtree(target, ignore_errors=True)


def bootstrap_polars_ooc_env(
    *,
    config_path: Path | None = None,
    temp_root: Path | None = None,
    force: bool = False,
) -> dict[str, str]:
    """Configure Polars 2.2+ OOC env vars via `os.environ.setdefault` before `import polars`.

    - Creates a single private process-scoped spill directory on real disk (cleaned via `atexit`).
    - Reads saved `memory_mode` from user config (fallback `"auto"`).
    - Never overwrites user/test-provided environment variables unless `force=True`.
    """
    global _BOOTSTRAP_SPILL_DIR, _ATEXIT_REGISTERED

    mode, custom_mb = read_memory_profile_stdlib(config_path)
    ooc_budget_mb = compute_polars_ooc_budget_mb(mode, custom_mb)

    need_dir = (
        force
        or "POLARS_TEMP_DIR" not in os.environ
        or "POLARS_OOC_SPILL_DIR" not in os.environ
    )

    spill_dir_str: str | None = None
    if need_dir:
        with _BOOTSTRAP_LOCK:
            if _BOOTSTRAP_SPILL_DIR is None or not _BOOTSTRAP_SPILL_DIR.exists() or force:
                base_root = resolve_disk_temp_root_stdlib(temp_root=temp_root)
                created_dir: Path | None = None
                try:
                    base_root.mkdir(parents=True, exist_ok=True)
                    candidate = (
                        base_root
                        / f"{_BOOTSTRAP_DIR_PREFIX}{os.getpid()}_{uuid.uuid4().hex[:8]}"
                    )
                    mkdir_private(candidate)
                    created_dir = candidate.resolve()
                except OSError:
                    created_dir = None

                if created_dir is not None:
                    prev_dir = _BOOTSTRAP_SPILL_DIR
                    _BOOTSTRAP_SPILL_DIR = created_dir
                    if (
                        prev_dir is not None
                        and prev_dir != _BOOTSTRAP_SPILL_DIR
                        and prev_dir.name.startswith(_BOOTSTRAP_DIR_PREFIX)
                    ):
                        shutil.rmtree(prev_dir, ignore_errors=True)
                    if not _ATEXIT_REGISTERED:
                        atexit.register(_cleanup_bootstrap_spill_dir)
                        _ATEXIT_REGISTERED = True
                    spill_dir_str = str(_BOOTSTRAP_SPILL_DIR)
                else:
                    # Never register `base_root` (e.g. %TEMP% or /var/tmp) for atexit rmtree!
                    spill_dir_str = str(base_root)
            else:
                spill_dir_str = str(_BOOTSTRAP_SPILL_DIR)

    if force:
        if spill_dir_str is not None:
            os.environ["POLARS_TEMP_DIR"] = spill_dir_str
            os.environ["POLARS_OOC_SPILL_DIR"] = spill_dir_str
        os.environ["POLARS_OOC_MEMORY_BUDGET_MB"] = str(ooc_budget_mb)
    else:
        if spill_dir_str is not None:
            os.environ.setdefault("POLARS_TEMP_DIR", spill_dir_str)
            os.environ.setdefault("POLARS_OOC_SPILL_DIR", spill_dir_str)
        os.environ.setdefault("POLARS_OOC_MEMORY_BUDGET_MB", str(ooc_budget_mb))

    return {
        "POLARS_TEMP_DIR": os.environ.get("POLARS_TEMP_DIR", ""),
        "POLARS_OOC_SPILL_DIR": os.environ.get("POLARS_OOC_SPILL_DIR", ""),
        "POLARS_OOC_MEMORY_BUDGET_MB": os.environ.get("POLARS_OOC_MEMORY_BUDGET_MB", ""),
    }
