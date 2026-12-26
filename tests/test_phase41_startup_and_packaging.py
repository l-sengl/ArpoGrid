"""Tests for Phase 41: StartupSplash, Lazy-Startup, Crash Logging & Windows CLI Packaging."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtWidgets import QWidget

import csv_editor.crash_log as crash_log
import csv_editor.main as app_main
from csv_editor import __version__
from csv_editor.i18n import t
from csv_editor.ui.splash import StartupSplash, is_offscreen_platform

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Static Import Discipline (PySide6-free crash_log, engine-free splash)
# ---------------------------------------------------------------------------


def _collect_imported_modules(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    return imported


def test_crash_log_has_no_pyside6_import() -> None:
    imported = _collect_imported_modules(REPO_ROOT / "src" / "csv_editor" / "crash_log.py")
    assert not any(mod == "PySide6" or mod.startswith("PySide6.") for mod in imported)


def test_splash_module_has_no_engine_polars_or_pyarrow_imports() -> None:
    splash_file = REPO_ROOT / "src" / "csv_editor" / "ui" / "splash.py"
    tree = ast.parse(splash_file.read_text(encoding="utf-8"), filename=str(splash_file))
    top_level: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level.add(node.module)

    for forbidden in ("polars", "pyarrow", "csv_editor.engine", "csv_editor.ui.main_window"):
        assert not any(m == forbidden or m.startswith(f"{forbidden}.") for m in top_level), (
            f"Forbidden top-level import {forbidden!r} found in splash.py"
        )


# ---------------------------------------------------------------------------
# 2. Headless CLI Lazy-Import Verification (--version & run)
# ---------------------------------------------------------------------------


def test_cli_version_and_run_do_not_import_pyside6(tmp_path: Path) -> None:
    # 1) --version
    probe_version = (
        "import sys, csv_editor.main as m; "
        "rc = m.main(['--version']); "
        "assert rc == 0; "
        "assert not any(k == 'PySide6' or k.startswith('PySide6.') for k in sys.modules)"
    )
    res_ver = subprocess.run(
        [sys.executable, "-c", probe_version],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ver.returncode == 0, res_ver.stderr
    assert f"ArpoGrid {__version__}" in res_ver.stdout

    # 2) headless `run`
    in_csv = tmp_path / "in.csv"
    out_csv = tmp_path / "out.csv"
    recipe = tmp_path / "r.csvrecipe.json"
    in_csv.write_text("id;name\n1;alice\n", encoding="utf-8")
    recipe.write_text(
        '{"version":1,"name":"t","import_config":{"delimiter":";","encoding":"utf-8","has_header":true},'
        '"export_config":{"delimiter":";","encoding":"utf-8","include_header":true},'
        '"steps":[{"kind":"trim","params":{"cols":["name"],"mode":"upper"},"label":"up","enabled":true}]}',
        encoding="utf-8",
    )
    probe_run = (
        "import sys, csv_editor.main as m; "
        f"rc = m.main(['run', {str(recipe)!r}, '--input', {str(in_csv)!r}, "
        f"'--output', {str(out_csv)!r}]); "
        "assert rc == 0; "
        "assert not any(k == 'PySide6' or k.startswith('PySide6.') for k in sys.modules)"
    )
    res_run = subprocess.run(
        [sys.executable, "-c", probe_run],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_run.returncode == 0, res_run.stderr
    assert "ALICE" in out_csv.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. StartupSplash Lifecycle (normal finish & startup error cleanup)
# ---------------------------------------------------------------------------


def test_startup_splash_status_and_finish(qtbot: Any) -> None:
    splash = StartupSplash()
    qtbot.addWidget(splash)
    assert splash.status_text == t("startup.starting")

    splash.show()
    splash.set_status(t("startup.loading_engine"), progress=0.5)
    assert splash.status_text == t("startup.loading_engine")

    dummy_win = QWidget()
    qtbot.addWidget(dummy_win)
    dummy_win.show()
    splash.finish(dummy_win)
    assert not splash.isVisible()

    # safe_close must be idempotent
    splash.safe_close()
    dummy_win.close()


def test_run_app_closes_splash_on_success_and_on_error(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import csv_editor.ui.main_window as mw_mod

    monkeypatch.setattr(mw_mod, "install_exception_hook", lambda: None)

    # Case A: normal startup closes splash after window.show()
    created_windows: list[mw_mod.MainWindow] = []
    orig_init = mw_mod.MainWindow.__init__

    def _capture_init(self: mw_mod.MainWindow, *args: object, **kwargs: object) -> None:
        kwargs.setdefault("confirm_unsaved_on_close", False)
        kwargs.setdefault("config_path", tmp_path / "cfg.json")
        orig_init(self, *args, **kwargs)
        created_windows.append(self)

    monkeypatch.setattr(mw_mod.MainWindow, "__init__", _capture_init)

    splash_ok = StartupSplash()
    qtbot.addWidget(splash_ok)
    splash_ok.show()

    rc = mw_mod.run_app(splash=splash_ok, manage_event_loop=False)
    assert rc == 0
    assert not splash_ok.isVisible()
    assert len(created_windows) == 1
    win = created_windows[0]
    qtbot.addWidget(win)
    win.close()

    # Case B: MainWindow raises during startup -> splash is closed deterministically
    def _boom_init(self: mw_mod.MainWindow, *args: object, **kwargs: object) -> None:
        raise RuntimeError("simulated startup crash")

    monkeypatch.setattr(mw_mod.MainWindow, "__init__", _boom_init)

    splash_err = StartupSplash()
    qtbot.addWidget(splash_err)
    splash_err.show()

    with pytest.raises(RuntimeError, match="simulated startup crash"):
        mw_mod.run_app(splash=splash_err, manage_event_loop=False)
    assert not splash_err.isVisible()


def test_main_gui_startup_exception_writes_crash_log_and_returns_1(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import csv_editor.ui.main_window as mw_mod

    log_file = tmp_path / "logs" / "crash.log"
    monkeypatch.setattr(crash_log, "get_crash_log_path", lambda: log_file)
    monkeypatch.setattr(crash_log, "enable_fault_handler", lambda **kw: None)
    monkeypatch.setattr(mw_mod, "install_exception_hook", lambda: None)

    def _failing_run_app(*args: object, **kwargs: object) -> int:
        raise RuntimeError("boom during gui startup")

    monkeypatch.setattr(mw_mod, "run_app", _failing_run_app)

    # Keep sys.excepthook intact after test
    orig_hook = sys.excepthook
    try:
        rc = app_main.main([])
    finally:
        sys.excepthook = orig_hook

    assert rc == 1
    assert log_file.is_file()
    content = log_file.read_text(encoding="utf-8")
    assert "boom during gui startup" in content
    assert "[startup]" in content


# ---------------------------------------------------------------------------
# 4. Crash-Log Paths, Rotation & Unwritable-Path Safety
# ---------------------------------------------------------------------------


def test_crash_log_platform_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    # macOS
    monkeypatch.setattr(sys, "platform", "darwin")
    expected_mac = tmp_path / "Library" / "Logs" / "ArpoGrid" / "crash.log"
    assert crash_log.get_crash_log_path() == expected_mac

    # Windows with LOCALAPPDATA
    monkeypatch.setattr(sys, "platform", "win32")
    local_app = tmp_path / "LocalApp"
    monkeypatch.setenv("LOCALAPPDATA", str(local_app))
    assert crash_log.get_crash_log_path() == local_app / "ArpoGrid" / "logs" / "crash.log"

    # Linux default (~/.local/state/ArpoGrid/logs/crash.log) & XDG_STATE_HOME
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    assert (
        crash_log.get_crash_log_path()
        == tmp_path / ".local" / "state" / "ArpoGrid" / "logs" / "crash.log"
    )
    xdg = tmp_path / "xdg_state"
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg))
    assert crash_log.get_crash_log_path() == xdg / "ArpoGrid" / "logs" / "crash.log"


def test_crash_log_write_rotation_and_unwritable_safety(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "crash.log"

    # First write creates the file with full traceback
    try:
        raise ValueError("first failure")
    except ValueError as exc:
        resolved, tb_text = crash_log.write_crash_entry(
            type(exc), exc, exc.__traceback__, context="test", log_path=log_file, max_bytes=200
        )

    assert resolved == log_file
    assert "ValueError: first failure" in tb_text
    assert "ValueError: first failure" in log_file.read_text(encoding="utf-8")

    # Second write triggers rotation because first entry > 200 bytes
    try:
        raise KeyError("second failure")
    except KeyError as exc:
        crash_log.write_crash_entry(
            type(exc),
            exc,
            exc.__traceback__,
            context="test",
            log_path=log_file,
            max_bytes=200,
            max_backups=2,
        )

    backup_1 = log_file.with_name("crash.log.1")
    assert backup_1.is_file()
    assert "first failure" in backup_1.read_text(encoding="utf-8")
    assert "second failure" in log_file.read_text(encoding="utf-8")

    # Unwritable path (regular file used as parent directory) must never raise
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file", encoding="utf-8")
    impossible_path = blocker / "sub" / "crash.log"
    resolved_bad, tb_bad = crash_log.write_crash_entry(
        RuntimeError, RuntimeError("no crash on io error"), None, log_path=impossible_path
    )
    assert resolved_bad == impossible_path
    assert "no crash on io error" in tb_bad


def test_install_crash_hook_writes_log_and_invokes_callback(tmp_path: Path) -> None:
    log_file = tmp_path / "hook_crash.log"
    seen: list[tuple[str, Path]] = []

    orig_hook = sys.excepthook
    try:
        crash_log.install_crash_hook(
            on_exception=lambda exc, path, _tb: seen.append((str(exc), path)),
            log_path=log_file,
            enable_faulthandler=False,
        )
        try:
            raise ZeroDivisionError("hook boom")
        except ZeroDivisionError as exc:
            sys.excepthook(type(exc), exc, exc.__traceback__)
    finally:
        sys.excepthook = orig_hook

    assert log_file.is_file()
    assert "ZeroDivisionError: hook boom" in log_file.read_text(encoding="utf-8")
    assert seen == [("hook boom", log_file)]


def test_offscreen_platform_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    assert is_offscreen_platform() is True


def test_create_gui_application_instantiates_arpogrid_application_in_fresh_process(
    tmp_path: Path,
) -> None:
    """Regression: `ArpoGridApplication.__init__` must handle ChildAdded events cleanly."""
    sample = tmp_path / "sample.csv"
    sample.write_text("a,b\n1,2\n", encoding="utf-8")
    probe = (
        "import os, sys; "
        "os.environ['QT_QPA_PLATFORM'] = 'offscreen'; "
        "from pathlib import Path; "
        "from PySide6.QtGui import QFileOpenEvent; "
        "from csv_editor.ui.splash import ArpoGridApplication, create_gui_application; "
        "app, created = create_gui_application(['ArpoGrid']); "
        "assert created is True; "
        "assert isinstance(app, ArpoGridApplication); "
        f"ev = QFileOpenEvent({str(sample)!r}); "
        "assert app.event(ev) is True; "
        f"assert app.file_open_controller.pending_files == (Path({str(sample)!r}),); "
        "app.quit()"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "SystemError" not in res.stderr
    assert "AttributeError" not in res.stderr


# ---------------------------------------------------------------------------
# 5. Windows Packaging Spec, Build Script & run.ps1 Verification
# ---------------------------------------------------------------------------


def test_windows_spec_defines_gui_and_cli_exes_without_tkinter() -> None:
    spec_path = REPO_ROOT / "packaging" / "windows" / "ArpoGrid.spec"
    source = spec_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(spec_path))

    exe_configs: dict[str, dict[str, Any]] = {}
    collect_args: list[str] = []
    excludes_list: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "EXE":
                kw_map: dict[str, Any] = {}
                for kw in node.keywords:
                    if kw.arg and isinstance(kw.value, ast.Constant):
                        kw_map[kw.arg] = kw.value.value
                if "name" in kw_map:
                    exe_configs[str(kw_map["name"])] = kw_map
            elif node.func.id == "COLLECT":
                for arg in node.args:
                    if isinstance(arg, ast.Name):
                        collect_args.append(arg.id)
            elif node.func.id == "Analysis":
                for kw in node.keywords:
                    if kw.arg == "excludes" and isinstance(kw.value, ast.List):
                        for elt in kw.value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                excludes_list.append(elt.value)
            elif node.func.id == "Splash":
                pytest.fail("PyInstaller Tk Splash must NOT be used in ArpoGrid.spec")

    assert "ArpoGrid" in exe_configs
    assert exe_configs["ArpoGrid"].get("console") is False
    assert exe_configs["ArpoGrid"].get("exclude_binaries") is True

    assert "ArpoGrid-cli" in exe_configs
    assert exe_configs["ArpoGrid-cli"].get("console") is True
    assert exe_configs["ArpoGrid-cli"].get("exclude_binaries") is True

    assert "exe" in collect_args and "exe_cli" in collect_args
    assert "tkinter" in excludes_list


def test_windows_build_script_and_run_ps1_support_cli_and_noconsole() -> None:
    build_ps1 = (REPO_ROOT / "packaging" / "windows" / "build_windows.ps1").read_text(
        encoding="utf-8"
    )
    for token in ("ArpoGrid-cli.exe", "--version", "$CliExe", '"run"'):
        assert token in build_ps1, f"Missing {token!r} in build_windows.ps1"

    run_ps1 = (REPO_ROOT / "run.ps1").read_text(encoding="utf-8")
    for token in ("[switch]$NoConsole", "pythonw.exe", "python.exe", "csv_editor.main"):
        assert token in run_ps1, f"Missing {token!r} in run.ps1"
