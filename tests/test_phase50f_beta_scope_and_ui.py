"""Phase 50f tests: Beta scope focus (no macOS release, first-formula notice, recalc button,
and Python/Polars code disabled by default behind an explicit toggle).
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtWidgets import QApplication, QMessageBox, QToolButton

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import CsvImportConfig
from csv_editor.engine.user_config import UserConfig, load_user_config, save_user_config
from csv_editor.i18n import set_language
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
    assert defaults.formula_manual_recalc_notice_shown is False
    assert defaults.enable_python_code_expressions is False

    cfg_path = tmp_path / "config.json"
    custom = UserConfig(
        formula_manual_recalc_notice_shown=True,
        enable_python_code_expressions=True,
    )
    save_user_config(custom, path=cfg_path)
    loaded = load_user_config(cfg_path)
    assert loaded.formula_manual_recalc_notice_shown is True
    assert loaded.enable_python_code_expressions is True

    # Invalid types fall back safely to False
    corrupt_map = custom.to_dict()
    corrupt_map["formula_manual_recalc_notice_shown"] = "yes"
    corrupt_map["enable_python_code_expressions"] = 1
    sanitized = UserConfig.from_dict(corrupt_map)
    assert sanitized.formula_manual_recalc_notice_shown is False
    assert sanitized.enable_python_code_expressions is False

    # SettingsDialog preserves both flags and resets cleanly to defaults
    dlg = SettingsDialog(custom, config_path=cfg_path)
    qtbot.addWidget(dlg)
    assert dlg.enable_python_code_check.isChecked() is True
    out = dlg.get_config()
    assert out.enable_python_code_expressions is True
    assert out.formula_manual_recalc_notice_shown is True

    dlg.reset_to_defaults()
    assert dlg.enable_python_code_check.isChecked() is False
    assert dlg.get_config() == UserConfig()
    dlg.close()


# ---------------------------------------------------------------------------
# 2. One-time first-formula recalculation notice popup (persisted in UserConfig)
# ---------------------------------------------------------------------------


def test_first_formula_entry_shows_one_time_notice_and_persists(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    set_language("de")
    csv_path = _write_csv(tmp_path / "nums.csv", ["a;b;sum", "10;20;"])
    cfg_path = tmp_path / "config.json"

    popups: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, title, msg, *_a, **_kw: (
            popups.append((str(title), str(msg))),
            QMessageBox.StandardButton.Ok,
        )[1],
    )

    with CsvEngine(temp_root=tmp_path / "tmp1") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        win = MainWindow(
            engine=engine,
            confirm_unsaved_on_close=False,
            config_path=cfg_path,
            show_formula_recalc_notice=True,
        )
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)

        # Plain non-formula edit does NOT trigger the popup
        idx_a = win.table_model.index(0, 0)
        assert win.table_model.setData(idx_a, "15", Qt.ItemDataRole.EditRole) is True
        assert popups == []
        assert win.user_config.formula_manual_recalc_notice_shown is False

        # First formula entry triggers the popup ONCE and persists the flag
        idx_sum = win.table_model.index(0, 2)
        assert win.table_model.setData(idx_sum, "=A1+B1", Qt.ItemDataRole.EditRole) is True
        assert len(popups) == 1
        assert "F9" in popups[0][1]
        assert "Formeln neu berechnen" in popups[0][1]
        assert win.user_config.formula_manual_recalc_notice_shown is True
        assert load_user_config(cfg_path).formula_manual_recalc_notice_shown is True

        # Second formula entry (via FormulaBar) does NOT trigger a second popup
        win.table_view.setCurrentIndex(idx_sum)
        win.formula_bar.commit_requested.emit("fx", "=A1*2")
        assert len(popups) == 1

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)

    # Fresh MainWindow loading the persisted config.json never shows the notice again
    with CsvEngine(temp_root=tmp_path / "tmp2") as engine2:
        snap2 = engine2.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        win2 = MainWindow(
            engine=engine2,
            confirm_unsaved_on_close=False,
            config_path=cfg_path,
            show_formula_recalc_notice=True,
        )
        qtbot.addWidget(win2)
        win2.table_model.set_snapshot(snap2)
        assert win2.user_config.formula_manual_recalc_notice_shown is True

        idx2 = win2.table_model.index(0, 2)
        assert win2.table_model.setData(idx2, "=A1+B1", Qt.ItemDataRole.EditRole) is True
        assert len(popups) == 1  # still 1, never shown again

        win2.close()
        QThreadPool.globalInstance().waitForDone(2000)


# ---------------------------------------------------------------------------
# 3. Visible 'Formeln neu berechnen' UI button & F9 action trigger recalc
# ---------------------------------------------------------------------------


def test_recalculate_formulas_button_visible_and_triggers_recalc(
    qtbot, tmp_path: Path
) -> None:
    set_language("de")
    csv_path = _write_csv(tmp_path / "recalc.csv", ["val;out", "10;", "20;"])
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

        # Visible button in FormulaBar AND action in data toolbar with F9 tooltip
        recalc_btn = win.formula_bar.recalc_btn
        assert recalc_btn.isVisible() is True
        assert recalc_btn.isEnabled() is True
        assert recalc_btn.text() == "Formeln neu berechnen"
        assert "F9" in recalc_btn.toolTip()

        tb_btn = win.data_toolbar.widgetForAction(win.action_recalculate_formulas)
        assert isinstance(tb_btn, QToolButton)
        assert tb_btn.isVisible() is True

        # Enter a formula, spy on recalculate_formulas(), and click the FormulaBar button
        idx_out = win.table_model.index(0, 1)
        assert win.table_model.setData(idx_out, "=A1*3", Qt.ItemDataRole.EditRole) is True
        called: list[bool] = []
        orig_recalc = win.recalculate_formulas

        def _spy_recalc() -> None:
            called.append(True)
            orig_recalc()

        win.formula_bar.recalculate_formulas_requested.disconnect(win.recalculate_formulas)
        win.formula_bar.recalculate_formulas_requested.connect(_spy_recalc)

        recalc_btn.click()
        assert called == [True]
        c_out = engine.current_snapshot.columns[1].col_id
        assert engine.fetch_page(0, 1)[c_out][0] in (30, 30.0, "30")

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


# ---------------------------------------------------------------------------
# 4. Python/Polars code disabled by default & toggleable via menu action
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
