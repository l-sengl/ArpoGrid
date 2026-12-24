"""Tests for Phase 26: Persistent UserConfig, 'Als Standard speichern' & SettingsDialog."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QSettings, QThreadPool
from PySide6.QtWidgets import QMessageBox

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import CsvExportConfig, CsvImportConfig
from csv_editor.engine.user_config import (
    CONFIG_ENV_VAR,
    FORBIDDEN_IMPORT_DIALECT_KEYS,
    UserConfig,
    default_config_path,
    load_user_config,
    reset_user_config,
    save_user_config,
)
from csv_editor.ui.dialogs.date_format_dialog import DateFormatDialog
from csv_editor.ui.dialogs.export_dialog import ExportDialog
from csv_editor.ui.dialogs.import_wizard import ImportWizardDialog
from csv_editor.ui.dialogs.settings_dialog import SettingsDialog
from csv_editor.ui.dialogs.text_to_cols import TextToColumnsDialog
from csv_editor.ui.main_window import MainWindow

# ---------------------------------------------------------------------------
# 1. Architectural Boundaries (engine Qt-free, ui pyarrow-free)
# ---------------------------------------------------------------------------


def _imported_top_level_modules(file_path: Path) -> set[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_architecture_isolation_user_config_and_settings_dialog() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "csv_editor"
    engine_imports = _imported_top_level_modules(root / "engine" / "user_config.py")
    assert "PySide6" not in engine_imports

    ui_imports = _imported_top_level_modules(root / "ui" / "dialogs" / "settings_dialog.py")
    assert "pyarrow" not in ui_imports


# ---------------------------------------------------------------------------
# 2. UserConfig: Paths, Atomic JSON Roundtrip, Fault Tolerance & Reset
# ---------------------------------------------------------------------------


def test_default_config_path_platform_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)

    # Windows (%APPDATA%)
    win_appdata = tmp_path / "Roaming"
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", str(win_appdata))
    assert default_config_path() == win_appdata / "ArpoGrid" / "config.json"

    # Linux ($XDG_CONFIG_HOME)
    linux_xdg = tmp_path / "xdg_cfg"
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(linux_xdg))
    assert default_config_path() == linux_xdg / "ArpoGrid" / "config.json"

    # Explicit environment override
    custom_path = tmp_path / "override.json"
    monkeypatch.setenv(CONFIG_ENV_VAR, str(custom_path))
    assert default_config_path() == custom_path


def test_user_config_roundtrip_atomic_write_and_no_dialect_keys(tmp_path: Path) -> None:
    cfg_path = tmp_path / "nested" / "config.json"

    custom = UserConfig(
        import_all_as_text=False,
        import_trim_whitespace=True,
        import_has_header=False,
        import_date_target_format="TT.MM.JJJJ",
        export_delimiter=",",
        export_encoding="utf-8-sig",
        export_quote_char="'",
        export_line_terminator="\n",
        export_include_header=False,
        memory_mode="turbo",
        memory_custom_budget_mb=4096,
        number_display_format="german",
        text_to_cols_trim_whitespace=True,
        date_dialog_target_format="JJJJ-MM-TT",
        date_dialog_locale="en",
    )

    written_path = save_user_config(custom, path=cfg_path)
    assert written_path == cfg_path
    assert cfg_path.is_file()
    # Atomic write must not leave stray .part files behind
    assert list(cfg_path.parent.glob("*.part")) == []

    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    # Strict Sniffer Guarantee: no per-file dialect keys may ever be persisted
    assert FORBIDDEN_IMPORT_DIALECT_KEYS.isdisjoint(raw.keys())

    reloaded = load_user_config(cfg_path)
    assert reloaded == custom

    # Reset restores factory defaults and writes valid JSON
    reset_cfg = reset_user_config(cfg_path)
    assert reset_cfg == UserConfig()
    assert load_user_config(cfg_path) == UserConfig()


def test_user_config_fault_tolerant_loading(tmp_path: Path) -> None:
    # 1. Missing file -> clean defaults
    missing = tmp_path / "does_not_exist.json"
    assert load_user_config(missing) == UserConfig()

    # 2. Corrupt / truncated JSON -> clean defaults, never raises
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{broken json: [1, 2", encoding="utf-8")
    assert load_user_config(corrupt) == UserConfig()

    # 3. Non-dict JSON root -> clean defaults
    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2, 3]", encoding="utf-8")
    assert load_user_config(list_json) == UserConfig()

    # 4. Partial / invalid values & unknown/forbidden keys -> valid keys kept, bad keys defaulted
    mixed = tmp_path / "mixed.json"
    mixed.write_text(
        json.dumps(
            {
                "import_trim_whitespace": True,
                "import_all_as_text": "not_a_bool",
                "export_delimiter": "TOO_LONG",
                "export_encoding": "nonexistent_codec_xyz",
                "export_line_terminator": "\t",
                "memory_mode": "hyperdrive",
                "memory_custom_budget_mb": True,  # bool must not be accepted as int!
                "number_display_format": "german",
                "date_dialog_locale": "fr",
                "unknown_future_key": 12345,
                "delimiter": "|",
                "encoding": "cp1252",
            }
        ),
        encoding="utf-8",
    )
    loaded = load_user_config(mixed)
    defaults = UserConfig()
    assert loaded.import_trim_whitespace is True
    assert loaded.import_all_as_text == defaults.import_all_as_text
    assert loaded.export_delimiter == defaults.export_delimiter
    assert loaded.export_encoding == defaults.export_encoding
    assert loaded.export_line_terminator == defaults.export_line_terminator
    assert loaded.memory_mode == defaults.memory_mode
    assert loaded.memory_custom_budget_mb is None
    assert loaded.number_display_format == "german"
    assert loaded.date_dialog_locale == defaults.date_dialog_locale


# ---------------------------------------------------------------------------
# 3. ImportWizardDialog: 'Als Standard speichern' & Sniffer Guarantee
# ---------------------------------------------------------------------------


def test_import_wizard_save_default_and_sniffer_protection(
    qtbot: Any, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "user_cfg.json"

    # File 1: Semicolon + CP1252 + CRLF
    csv1 = tmp_path / "semicolon_cp1252.csv"
    csv1.write_bytes(
        "PLZ;Stadt;Datum\r\n"
        "  00123  ;  München  ;  01.03.2026  \r\n".encode("cp1252")
    )

    # File 2: Comma + UTF-8 + LF + single-quoted text
    csv2 = tmp_path / "comma_utf8.csv"
    csv2.write_text(
        "Code,Name,Wert\n"
        "  007  ,'  Alpha, Beta  ',  42  \n"
        "  008  ,'  Gamma  ',  99  \n",
        encoding="utf-8",
        newline="\n",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as eng:
        wiz1 = ImportWizardDialog(eng, csv1, config_path=cfg_path)
        qtbot.addWidget(wiz1)

        assert wiz1.save_default_button.text() == "Als Standard speichern"
        assert "automatisch" in wiz1.save_default_button.toolTip().lower()

        # Change stable user preferences AND file-specific dialect controls
        wiz1.all_as_text_check.setChecked(False)
        wiz1.trim_whitespace_check.setChecked(True)
        wiz1.has_header_check.setChecked(False)
        wiz1.skip_rows_spin.setValue(3)
        dt_idx = wiz1.date_target_format_combo.findData("TT.MM.JJJJ")
        assert dt_idx >= 0
        wiz1.date_target_format_combo.setCurrentIndex(dt_idx)

        saved_events: list[UserConfig] = []
        wiz1.defaults_saved.connect(saved_events.append)
        wiz1.save_default_button.click()

        assert len(saved_events) == 1
        assert "gespeichert" in wiz1.save_default_status_label.text().lower()
        wiz1.close()

        # Verify persisted JSON strictly excludes dialect fields
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert FORBIDDEN_IMPORT_DIALECT_KEYS.isdisjoint(raw.keys())
        assert raw["import_all_as_text"] is False
        assert raw["import_trim_whitespace"] is True
        assert raw["import_has_header"] is False
        assert raw["import_date_target_format"] == "TT.MM.JJJJ"

        # Open File 2: Sniffer MUST detect comma + utf-8 + skip_rows=0, while user prefs apply!
        wiz2 = ImportWizardDialog(eng, csv2, config_path=cfg_path)
        qtbot.addWidget(wiz2)

        cfg2 = wiz2.get_config()
        # Sniffed per-file dialect NOT overwritten:
        assert cfg2.delimiter == ","
        assert cfg2.encoding == "utf-8"
        assert cfg2.skip_rows == 0
        # Saved stable user preferences ARE applied:
        assert cfg2.all_as_text is False
        assert cfg2.trim_whitespace is True
        assert cfg2.has_header is False
        assert cfg2.import_date_target_format == "TT.MM.JJJJ"
        # Live preview already reflects trimmed values + generated headers (has_header=False)
        assert wiz2.preview_table.rowCount() == 3
        assert wiz2.preview_table.item(1, 0).text() == "007"
        assert wiz2.preview_table.item(1, 2).text() == "42"
        wiz2.close()


# ---------------------------------------------------------------------------
# 4. ExportDialog, TextToColumnsDialog & DateFormatDialog Defaults
# ---------------------------------------------------------------------------


def test_export_dialog_save_default_and_initial_config_precedence(
    qtbot: Any, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "export_cfg.json"
    out_csv = tmp_path / "out.csv"

    dlg1 = ExportDialog(default_path=out_csv, config_path=cfg_path)
    qtbot.addWidget(dlg1)
    assert dlg1.save_default_button.text() == "Als Standard speichern"

    # Configure non-default export preferences and save as default
    dlg1.delimiter_combo.setCurrentIndex(dlg1.delimiter_combo.findData(","))
    dlg1.encoding_combo.setCurrentIndex(dlg1.encoding_combo.findText("utf-8-sig"))
    dlg1.quote_combo.setCurrentIndex(dlg1.quote_combo.findData("'"))
    dlg1.eol_combo.setCurrentIndex(dlg1.eol_combo.findData("\n"))
    dlg1.include_header_check.setChecked(False)
    dlg1.save_default_button.click()
    assert "gespeichert" in dlg1.save_default_status_label.text().lower()
    dlg1.close()

    # Fresh ExportDialog without initial_config (e.g. new CSV) loads stored defaults
    dlg2 = ExportDialog(default_path=out_csv, config_path=cfg_path)
    qtbot.addWidget(dlg2)
    cfg2 = dlg2.get_config()
    assert cfg2.delimiter == ","
    assert cfg2.encoding == "utf-8-sig"
    assert cfg2.quote_char == "'"
    assert cfg2.line_terminator == "\n"
    assert cfg2.include_header is False
    dlg2.close()

    # ExportDialog WITH explicit initial_config (existing file dialect) preserves initial_config
    explicit = CsvExportConfig(
        path=out_csv,
        encoding="cp1252",
        delimiter="|",
        quote_char='"',
        line_terminator="\r\n",
        include_header=True,
    )
    dlg3 = ExportDialog(default_path=out_csv, initial_config=explicit, config_path=cfg_path)
    qtbot.addWidget(dlg3)
    cfg3 = dlg3.get_config()
    assert cfg3.delimiter == "|"
    assert cfg3.encoding == "cp1252"
    assert cfg3.line_terminator == "\r\n"
    assert cfg3.include_header is True
    dlg3.close()


def test_tool_dialogs_apply_saved_user_config_defaults(qtbot: Any, tmp_path: Path) -> None:
    cfg_path = tmp_path / "tools_cfg.json"
    save_user_config(
        UserConfig(
            text_to_cols_trim_whitespace=True,
            date_dialog_target_format="JJJJ-MM-TT",
            date_dialog_locale="en",
        ),
        path=cfg_path,
    )

    csv_path = tmp_path / "tools.csv"
    csv_path.write_text(
        "Tags;Datum\n"
        "A, B, C;15.03.2026\n",
        encoding="utf-8",
        newline="\n",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))

        split_dlg = TextToColumnsDialog(eng, snap.columns, initial_col_idx=0, config_path=cfg_path)
        qtbot.addWidget(split_dlg)
        assert split_dlg.trim_whitespace_check.isChecked() is True
        assert split_dlg.preview_table.item(0, 1).text() == "B"
        assert split_dlg.preview_table.item(0, 2).text() == "C"
        split_dlg.close()

        date_dlg = DateFormatDialog(
            eng, snap.columns, initial_col_ids=[snap.columns[1].col_id], config_path=cfg_path
        )
        qtbot.addWidget(date_dlg)
        dcfg = date_dlg.get_config()
        assert dcfg.target_format == "JJJJ-MM-TT"
        assert dcfg.locale == "en"
        assert date_dlg.preview_table.item(0, 1).text() == "2026-03-15"
        date_dlg.close()


# ---------------------------------------------------------------------------
# 5. SettingsDialog & MainWindow Integration + Legacy QSettings Migration
# ---------------------------------------------------------------------------


def test_settings_dialog_edit_reset_and_json_import_export(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "settings.json"
    initial = UserConfig(
        import_all_as_text=False,
        import_trim_whitespace=True,
        export_delimiter="|",
        memory_mode="turbo",
        memory_custom_budget_mb=2048,
        number_display_format="german",
        text_to_cols_trim_whitespace=True,
        date_dialog_target_format="JJJJ-MM-TT",
        date_dialog_locale="en",
    )

    dlg = SettingsDialog(current_config=initial, config_path=cfg_path)
    qtbot.addWidget(dlg)

    assert "automatisch" in dlg.import_sniffer_hint_label.text().lower()
    assert dlg.get_config() == initial
    assert dlg.memory_budget_spin.isEnabled() is True

    # Export to JSON file & verify
    export_json = tmp_path / "team_backup.json"
    assert dlg.export_to_json(export_json) is True
    assert export_json.is_file()

    # Reset to factory defaults
    dlg.reset_button.click()
    assert dlg.get_config() == UserConfig()
    assert dlg.memory_budget_spin.isEnabled() is False

    # Re-import previously exported JSON file
    assert dlg.import_from_json(export_json) is True
    assert dlg.get_config() == initial

    # Corrupt JSON import shows warning without crashing
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("not json!", encoding="utf-8")
    warned: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _p, title, _msg: warned.append(title) or QMessageBox.StandardButton.Ok,
    )
    assert dlg.import_from_json(bad_json) is False
    assert warned == ["Import fehlgeschlagen"]
    dlg.close()


def test_main_window_settings_menu_live_apply_and_qsettings_migration(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import csv_editor.ui.main_window as mw_mod

    ini_path = tmp_path / "legacy_qsettings.ini"
    real_qsettings = QSettings

    def _isolated_settings(*_args: Any, **_kwargs: Any) -> QSettings:
        return real_qsettings(str(ini_path), real_qsettings.Format.IniFormat)

    monkeypatch.setattr(mw_mod, "QSettings", _isolated_settings)

    # Pre-populate legacy QSettings BEFORE config.json exists
    legacy = _isolated_settings()
    legacy.setValue("memory_mode", "eco")
    legacy.setValue("number_display_format", "german")
    legacy.sync()

    cfg_path = tmp_path / "app_config.json"
    assert not cfg_path.exists()

    # 1. First start migrates legacy QSettings into UserConfig + writes config.json
    with CsvEngine(temp_root=tmp_path / "t1") as eng1:
        win1 = MainWindow(engine=eng1, config_path=cfg_path)
        qtbot.addWidget(win1)

        assert cfg_path.is_file()
        assert win1.user_config.memory_mode == "eco"
        assert win1.user_config.number_display_format == "german"
        assert win1.number_display_format == "german"
        assert win1.action_mem_eco.isChecked()
        assert win1.action_num_fmt_german.isChecked()

        # Verify View -> Standard-Konfiguration... menu entry exists
        view_menus = [
            act.menu()
            for act in win1.menuBar().actions()
            if act.menu() is not None and act.text() == "&Ansicht"
        ]
        assert len(view_menus) == 1
        assert win1.action_settings in view_menus[0].actions()

        # Open SettingsDialog via menu action (mock exec to change settings & accept)
        def _fake_settings_exec(self_dlg: SettingsDialog) -> int:
            self_dlg.import_trim_whitespace_check.setChecked(True)
            self_dlg.export_delimiter_combo.setCurrentIndex(
                self_dlg.export_delimiter_combo.findData(",")
            )
            self_dlg.memory_mode_combo.setCurrentIndex(
                self_dlg.memory_mode_combo.findData("turbo")
            )
            self_dlg.memory_budget_spin.setValue(2048)
            self_dlg.number_format_combo.setCurrentIndex(
                self_dlg.number_format_combo.findData("international")
            )
            self_dlg.text_to_cols_trim_check.setChecked(True)
            return int(SettingsDialog.DialogCode.Accepted)

        monkeypatch.setattr(SettingsDialog, "exec", _fake_settings_exec)
        win1.action_settings.trigger()

        # Changes take effect immediately in MainWindow
        assert win1.number_display_format == "international"
        assert win1.action_num_fmt_international.isChecked()
        assert win1.action_mem_turbo.isChecked()
        assert win1.engine.get_memory_status().mode == "turbo"
        assert win1.user_config.import_trim_whitespace is True
        assert win1.user_config.export_delimiter == ","
        assert win1.user_config.text_to_cols_trim_whitespace is True
        QThreadPool.globalInstance().waitForDone(2000)

    # 2. Fresh MainWindow restores all persisted settings from config.json
    with CsvEngine(temp_root=tmp_path / "t2") as eng2:
        win2 = MainWindow(engine=eng2, config_path=cfg_path)
        qtbot.addWidget(win2)
        assert win2.number_display_format == "international"
        assert win2.engine.get_memory_status().mode == "turbo"
        assert win2.user_config.memory_custom_budget_mb == 2048
        assert win2.user_config.import_trim_whitespace is True
        assert win2.user_config.export_delimiter == ","
        assert win2.user_config.text_to_cols_trim_whitespace is True
        QThreadPool.globalInstance().waitForDone(2000)
