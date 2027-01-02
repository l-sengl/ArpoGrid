"""Phase 50f tests: Beta scope focus (no macOS release, first-formula notice, recalc button,
and Python/Polars code disabled by default behind an explicit toggle).
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QApplication

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import CsvImportConfig
from csv_editor.engine.user_config import UserConfig, load_user_config, save_user_config
from csv_editor.ui.dialogs.settings_dialog import SettingsDialog
from csv_editor.ui.main_window import MainWindow


def _write_csv(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


# ---------------------------------------------------------------------------
# 1. UserConfig defaults, roundtrip & SettingsDialog preservation
# ---------------------------------------------------------------------------


def test_user_config_phase50f_defaults_roundtrip_and_settings_dialog(
    qtbot, tmp_path: Path
) -> None:
    defaults = UserConfig()
    assert defaults.enable_python_code_expressions is False
    assert not hasattr(defaults, "formula_manual_recalc_notice_shown")

    cfg_path = tmp_path / "config.json"
    custom = UserConfig(enable_python_code_expressions=True)
    save_user_config(custom, path=cfg_path)
    loaded = load_user_config(cfg_path)
    assert loaded.enable_python_code_expressions is True

    # Legacy formula_manual_recalc_notice_shown key in old config.json is ignored fault-tolerantly
    legacy_map = custom.to_dict()
    legacy_map["formula_manual_recalc_notice_shown"] = True
    legacy_loaded = UserConfig.from_dict(legacy_map)
    assert legacy_loaded == custom

    # Invalid types fall back safely to False
    corrupt_map = custom.to_dict()
    corrupt_map["enable_python_code_expressions"] = 1
    sanitized = UserConfig.from_dict(corrupt_map)
    assert sanitized.enable_python_code_expressions is False

    # SettingsDialog preserves flag and resets cleanly to defaults
    dlg = SettingsDialog(custom, config_path=cfg_path)
    qtbot.addWidget(dlg)
    assert dlg.enable_python_code_check.isChecked() is True
    out = dlg.get_config()
    assert out.enable_python_code_expressions is True

    dlg.reset_to_defaults()
    assert dlg.enable_python_code_check.isChecked() is False
    assert dlg.get_config() == UserConfig()
    dlg.close()


# ---------------------------------------------------------------------------
# 2. Python/Polars code disabled by default & toggleable via menu action
# ---------------------------------------------------------------------------


def test_python_code_hidden_by_default_and_toggled_via_menu(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    csv_path = _write_csv(tmp_path / "py_toggle.csv", ["a;b", "1;2"])
    cfg_path = tmp_path / "config.json"

    with CsvEngine(temp_root=tmp_path / "tmp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        win = MainWindow(
            engine=engine,
            confirm_unsaved_on_close=False,
            config_path=cfg_path,
        )
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.resize(1200, 700)
        win.show()
        QApplication.processEvents()

        # Default: disabled & hidden everywhere
        assert win.user_config.enable_python_code_expressions is False
        assert win.action_enable_python_code.isCheckable() is True
        assert win.action_enable_python_code.isChecked() is False
        assert win.action_python_calc.isVisible() is False
        assert win.action_python_calc.isEnabled() is False
        assert win.formula_bar.calc_dialog_btn.isVisible() is False
        assert win.formula_bar.mode_combo.isVisible() is False
        assert win.formula_bar.current_mode == "fx"

        # Calling open_python_calc_dialog while disabled is strictly blocked
        opened: list[bool] = []
        import csv_editor.ui.main_window as mw_mod

        class _BoomDialog:
            def __init__(self, *args, **kwargs) -> None:
                opened.append(True)

        monkeypatch.setattr(mw_mod, "PythonCalcDialog", _BoomDialog)
        win.open_python_calc_dialog()
        assert opened == []

        # Explicitly enable via menu toggle -> visible, enabled, persisted
        win.action_enable_python_code.setChecked(True)
        QApplication.processEvents()
        assert win.user_config.enable_python_code_expressions is True
        assert load_user_config(cfg_path).enable_python_code_expressions is True
        assert win.action_python_calc.isVisible() is True
        assert win.action_python_calc.isEnabled() is True
        assert win.formula_bar.calc_dialog_btn.isVisible() is True
        assert win.formula_bar.mode_combo.isVisible() is True

        # Switch FormulaBar to 'py' then disable again -> resets to 'fx' and hides everything
        py_idx = win.formula_bar.mode_combo.findData("py")
        assert py_idx >= 0
        win.formula_bar.mode_combo.setCurrentIndex(py_idx)
        assert win.formula_bar.current_mode == "py"

        win.action_enable_python_code.setChecked(False)
        QApplication.processEvents()
        assert win.user_config.enable_python_code_expressions is False
        assert load_user_config(cfg_path).enable_python_code_expressions is False
        assert win.action_python_calc.isVisible() is False
        assert win.action_python_calc.isEnabled() is False
        assert win.formula_bar.calc_dialog_btn.isVisible() is False
        assert win.formula_bar.mode_combo.isVisible() is False
        assert win.formula_bar.current_mode == "fx"

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)
