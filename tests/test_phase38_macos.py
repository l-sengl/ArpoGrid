"""Tests for Phase 38: macOS integration, QFileOpenEvent, MenuRole, modifiers & packaging."""

from __future__ import annotations

import ast
import importlib.util
import json
import struct
import sys
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtGui import QAction, QFileOpenEvent, QKeyEvent, QKeySequence
from PySide6.QtWidgets import QMessageBox

import csv_editor.main as app_main
from csv_editor import __version__
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import CsvImportConfig
from csv_editor.engine.user_config import (
    CONFIG_ENV_VAR,
    UserConfig,
    default_config_path,
    load_user_config,
    save_user_config,
)
from csv_editor.ui.main_window import (
    FileOpenEventController,
    MainWindow,
    is_supported_open_file,
)
from csv_editor.ui.table_view import (
    _is_column_select_space_modifier,
    _is_copy_fill_modifier,
    _is_fill_selection_enter_modifier,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. macOS UserConfig Path & Legacy Fallback
# ---------------------------------------------------------------------------


def test_macos_default_config_path_and_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    expected = tmp_path / "Library" / "Application Support" / "PolarsGrid" / "config.json"
    assert default_config_path() == expected

    # Explicit environment variable override must still win on macOS
    override = tmp_path / "custom" / "override.json"
    monkeypatch.setenv(CONFIG_ENV_VAR, str(override))
    assert default_config_path() == override


def test_macos_load_config_legacy_fallback_and_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    # Create legacy ~/.config/PolarsGrid/config.json before Application Support exists
    legacy_path = tmp_path / ".config" / "PolarsGrid" / "config.json"
    legacy_cfg = UserConfig(export_delimiter=",", memory_mode="turbo", import_trim_whitespace=True)
    save_user_config(legacy_cfg, path=legacy_path)

    # Reading without explicit path falls back cleanly to legacy ~/.config
    loaded = load_user_config()
    assert loaded == legacy_cfg

    # Saving without explicit path writes to native Application Support location
    saved_path = save_user_config(UserConfig(export_delimiter="\t", memory_mode="eco"))
    native_path = tmp_path / "Library" / "Application Support" / "PolarsGrid" / "config.json"
    assert saved_path == native_path
    assert native_path.is_file()

    # Once native config exists, it takes priority over legacy ~/.config
    loaded_native = load_user_config()
    assert loaded_native.export_delimiter == "\t"
    assert loaded_native.memory_mode == "eco"


# ---------------------------------------------------------------------------
# 2. CLI Argument Parsing (macOS -psn_* & --version without Qt)
# ---------------------------------------------------------------------------


def test_extract_initial_file_ignores_macos_psn_and_flags() -> None:
    assert app_main._extract_initial_file([]) is None
    assert app_main._extract_initial_file(["-psn_0_1234567"]) is None
    assert app_main._extract_initial_file(["-psn_0_1234567", "/tmp/data.csv"]) == Path(
        "/tmp/data.csv"
    )
    assert app_main._extract_initial_file(["--some-flag", "report.xlsx"]) == Path("report.xlsx")


def test_cli_version_flag_outputs_version_headless(capsys: pytest.CaptureFixture[str]) -> None:
    rc = app_main.main(["--version"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out == f"PolarsGrid {__version__}"


def test_main_module_has_no_top_level_pyside6_import() -> None:
    main_py = REPO_ROOT / "src" / "csv_editor" / "main.py"
    tree = ast.parse(main_py.read_text(encoding="utf-8"), filename=str(main_py))
    top_level_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_imports.add(node.module.split(".")[0])
    assert "PySide6" not in top_level_imports


# ---------------------------------------------------------------------------
# 3. Finder / Dock QFileOpenEvent Handling
# ---------------------------------------------------------------------------


def test_is_supported_open_file_all_formats() -> None:
    for name in (
        "a.csv",
        "a.TSV",
        "a.txt",
        "a.xlsx",
        "a.xlsm",
        "a.xls",
        "a.xlsb",
        "a.ods",
        "a.json",
        "a.jsonl",
        "a.ndjson",
        "a.xml",
        "clean.csvrecipe.json",
    ):
        assert is_supported_open_file(Path(name)), f"Expected {name} to be supported"

    for unsupported in ("photo.png", "archive.zip", "app.exe", "notes.pdf"):
        assert not is_supported_open_file(Path(unsupported))


def test_qfileopenevent_queues_before_window_and_dispatches_on_attach(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_file = tmp_path / "finder_open.csv"
    csv_file.write_text("a;b\n1;2\n", encoding="utf-8")

    controller = FileOpenEventController()
    emitted: list[Path] = []
    controller.file_open_requested.connect(emitted.append)

    # Event arrives before MainWindow exists (macOS cold launch from Finder)
    ev = QFileOpenEvent(str(csv_file))
    assert controller.handle_event(ev) is True
    assert ev.isAccepted()
    assert emitted == [csv_file]
    assert controller.pending_files == (csv_file,)

    # Attach MainWindow and verify queued file is dispatched
    opened: list[Path] = []
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        win = MainWindow(
            engine=engine,
            confirm_unsaved_on_close=False,
            config_path=tmp_path / "cfg.json",
        )
        qtbot.addWidget(win)
        monkeypatch.setattr(win, "open_csv_with_wizard", lambda p: opened.append(Path(p)))

        controller.attach_main_window(win)
        assert controller.pending_files == ()
        qtbot.waitUntil(lambda: opened == [csv_file], timeout=2000)


def test_qfileopenevent_live_delivery_via_qt_event_system_and_recipe(
    qtbot: Any, qapp: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xml_file = tmp_path / "items.xml"
    xml_file.write_text("<root><row><id>1</id></row></root>", encoding="utf-8")
    recipe_file = tmp_path / "pipeline.csvrecipe.json"
    recipe_file.write_text(
        json.dumps({"version": 1, "name": "test", "steps": []}), encoding="utf-8"
    )
    bad_file = tmp_path / "ignore.png"
    bad_file.write_bytes(b"\x89PNG")

    opened_data: list[Path] = []
    opened_recipes: list[Path] = []

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        win = MainWindow(
            engine=engine,
            confirm_unsaved_on_close=False,
            config_path=tmp_path / "cfg.json",
        )
        qtbot.addWidget(win)
        monkeypatch.setattr(win, "open_csv_with_wizard", lambda p: opened_data.append(Path(p)))
        monkeypatch.setattr(
            win, "_load_and_open_recipe_file", lambda p: opened_recipes.append(Path(p))
        )

        controller = FileOpenEventController(win)
        controller.attach_main_window(win)
        qapp.installEventFilter(controller)
        try:
            ev_xml = QFileOpenEvent(str(xml_file))
            QCoreApplication.sendEvent(qapp, ev_xml)
            assert ev_xml.isAccepted()
            qtbot.waitUntil(lambda: opened_data == [xml_file], timeout=2000)

            ev_recipe = QFileOpenEvent(str(recipe_file))
            QCoreApplication.sendEvent(qapp, ev_recipe)
            assert ev_recipe.isAccepted()
            qtbot.waitUntil(lambda: opened_recipes == [recipe_file], timeout=2000)

            # Unsupported extension & missing file must not be accepted
            ev_bad = QFileOpenEvent(str(bad_file))
            assert controller.handle_event(ev_bad) is False
            ev_missing = QFileOpenEvent(str(tmp_path / "missing.csv"))
            assert controller.handle_event(ev_missing) is False
        finally:
            qapp.removeEventFilter(controller)


# ---------------------------------------------------------------------------
# 4. macOS MenuRole, About Dialog & Replace Shortcut
# ---------------------------------------------------------------------------


def test_mainwindow_macos_menu_roles_and_about_dialog(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    about_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "about",
        staticmethod(lambda _parent, title, text: about_calls.append((title, text))),
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        win = MainWindow(
            engine=engine,
            confirm_unsaved_on_close=False,
            config_path=tmp_path / "cfg.json",
        )
        qtbot.addWidget(win)

        assert win.action_settings.menuRole() == QAction.MenuRole.PreferencesRole
        assert win.action_exit.menuRole() == QAction.MenuRole.QuitRole
        assert win.action_about.menuRole() == QAction.MenuRole.AboutRole

        win.action_about.trigger()
        assert len(about_calls) == 1
        assert __version__ in about_calls[0][1]


def test_mainwindow_replace_shortcut_avoids_macos_cmd_h(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        win = MainWindow(
            engine=engine,
            confirm_unsaved_on_close=False,
            config_path=tmp_path / "cfg.json",
        )
        qtbot.addWidget(win)
        assert win.action_replace.shortcut() == QKeySequence("Alt+Ctrl+F")


# ---------------------------------------------------------------------------
# 5. macOS Modifier Handling in SpreadsheetTableView
# ---------------------------------------------------------------------------


def test_table_view_macos_modifier_helpers() -> None:
    no_mod = Qt.KeyboardModifier.NoModifier
    ctrl = Qt.KeyboardModifier.ControlModifier
    alt = Qt.KeyboardModifier.AltModifier
    meta = Qt.KeyboardModifier.MetaModifier

    # Copy-only fill handle: Ctrl on Win/Linux; Cmd (Control) OR Option (Alt) on macOS
    assert _is_copy_fill_modifier(ctrl, platform="win32") is True
    assert _is_copy_fill_modifier(alt, platform="win32") is False
    assert _is_copy_fill_modifier(alt, platform="linux") is False
    assert _is_copy_fill_modifier(ctrl, platform="darwin") is True
    assert _is_copy_fill_modifier(alt, platform="darwin") is True
    assert _is_copy_fill_modifier(no_mod, platform="darwin") is False

    # Fill selection on Enter: Ctrl on Win/Linux; Cmd OR Control (Meta) on macOS
    assert _is_fill_selection_enter_modifier(ctrl, platform="win32") is True
    assert _is_fill_selection_enter_modifier(meta, platform="win32") is False
    assert _is_fill_selection_enter_modifier(meta, platform="darwin") is True

    # Column select on Space: Ctrl on Win/Linux; Cmd OR Control (Meta) on macOS
    assert _is_column_select_space_modifier(ctrl, platform="linux") is True
    assert _is_column_select_space_modifier(meta, platform="linux") is False
    assert _is_column_select_space_modifier(meta, platform="darwin") is True


def test_table_view_macos_control_space_selects_column(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("a;b\n1;2\n3;4\n", encoding="utf-8")

    monkeypatch.setattr(sys, "platform", "darwin")
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_file, delimiter=";"))
        win = MainWindow(
            engine=engine,
            confirm_unsaved_on_close=False,
            config_path=tmp_path / "cfg.json",
        )
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        tv = win.table_view
        tv.setCurrentIndex(win.table_model.index(0, 1))

        # macOS Control+Space arrives as Qt MetaModifier + Key_Space
        ev = QKeyEvent(
            QKeyEvent.Type.KeyPress,
            Qt.Key.Key_Space,
            Qt.KeyboardModifier.MetaModifier,
            " ",
        )
        tv.keyPressEvent(ev)
        assert ev.isAccepted()
        selected_cols = {idx.column() for idx in tv.selectionModel().selectedIndexes()}
        selected_rows = {idx.row() for idx in tv.selectionModel().selectedIndexes()}
        assert selected_cols == {1}
        assert {0, 1}.issubset(selected_rows)


# ---------------------------------------------------------------------------
# 6. macOS Packaging Assets (.spec, .icns, build_dmg.sh, GitHub Actions)
# ---------------------------------------------------------------------------


def _assert_valid_icns(path: Path) -> None:
    raw = path.read_bytes()
    assert len(raw) >= 16
    magic, total_len = struct.unpack(">4sI", raw[:8])
    assert magic == b"icns"
    assert total_len == len(raw)

    offset = 8
    found_types: list[bytes] = []
    while offset < len(raw):
        ostype, chunk_len = struct.unpack(">4sI", raw[offset : offset + 8])
        assert chunk_len > 8
        payload = raw[offset + 8 : offset + chunk_len]
        assert payload.startswith(b"\x89PNG\r\n\x1a\n")
        found_types.append(ostype)
        offset += chunk_len
    assert offset == len(raw)
    assert {b"icp4", b"icp5", b"ic07", b"ic08", b"ic09", b"ic10"}.issubset(set(found_types))


def test_macos_icns_asset_and_generator(tmp_path: Path) -> None:
    icns_path = REPO_ROOT / "packaging" / "macos" / "PolarsGrid.icns"
    assert icns_path.is_file()
    _assert_valid_icns(icns_path)

    gen_script = REPO_ROOT / "packaging" / "macos" / "generate_icon.py"
    spec = importlib.util.spec_from_file_location("polarsgrid_gen_icon", gen_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_icns = tmp_path / "test_out.icns"
    mod.build_icns(out_icns)
    _assert_valid_icns(out_icns)


def test_macos_pyinstaller_spec_and_build_scripts() -> None:
    spec_path = REPO_ROOT / "packaging" / "macos" / "PolarsGrid.spec"
    spec_text = spec_path.read_text(encoding="utf-8")
    # Valid Python syntax
    ast.parse(spec_text, filename=str(spec_path))
    for required in (
        "PolarsGrid.app",
        "CFBundleDocumentTypes",
        "NSHighResolutionCapable",
        "csv_editor/locales",
        "PolarsGrid.icns",
        '"xlsx"',
        '"ods"',
        '"jsonl"',
        '"xml"',
        '"csv"',
    ):
        assert required in spec_text, f"Missing {required!r} in PolarsGrid.spec"

    dmg_script = REPO_ROOT / "packaging" / "macos" / "build_dmg.sh"
    dmg_raw = dmg_script.read_bytes()
    assert b"\r\n" not in dmg_raw, "build_dmg.sh must use LF line endings for macOS bash"
    dmg_text = dmg_raw.decode("utf-8")
    assert dmg_text.startswith("#!/usr/bin/env bash\n")
    for token in (
        "PolarsGrid.spec",
        "plutil -lint",
        "run --help",
        "hdiutil create",
        "codesign",
        "notarytool",
        "stapler",
    ):
        assert token in dmg_text

    workflow_path = REPO_ROOT / ".github" / "workflows" / "release-macos.yml"
    wf_raw = workflow_path.read_bytes()
    assert b"\r\n" not in wf_raw, "release-macos.yml must use LF line endings"
    wf_text = wf_raw.decode("utf-8")
    for token in (
        "macos-14",
        "workflow_dispatch",
        "ruff check",
        "pytest",
        "packaging/macos/build_dmg.sh",
        "APPLE_DEVELOPER_ID",
        "APPLE_CERT_P12",
        "APPLE_APP_PASSWORD",
        "actions/upload-artifact",
    ):
        assert token in wf_text
