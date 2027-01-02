"""Phase 59c tests: Formulas menu, Formula Assistant hybrid preview, plain-language errors,
and 'Formula detected' grid dialog with UserConfig persistence & SettingsDialog reset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtWidgets import QApplication, QLineEdit

from csv_editor.engine import _formula_wizard_helpers as fwh
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import CsvImportConfig, FilterCondition
from csv_editor.engine.user_config import UserConfig, load_user_config, save_user_config
from csv_editor.i18n import get_language, set_language
from csv_editor.ui.dialogs import python_calc as pc_mod
from csv_editor.ui.dialogs.formula_detected_dialog import FormulaDetectedDialog
from csv_editor.ui.dialogs.python_calc import FormulaWizardDialog
from csv_editor.ui.dialogs.settings_dialog import SettingsDialog
from csv_editor.ui.main_window import MainWindow


def _write_csv(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


# ---------------------------------------------------------------------------
# 1. Headless helper tests: grid `=...` guard, normalization, live inspection
# ---------------------------------------------------------------------------


def test_is_probable_grid_formula_and_row_normalization() -> None:
    """Grid `=...` heuristic skips dividers (`===`), blanks, and re-editing `=` texts."""
    assert fwh.is_probable_grid_formula("=A1*2", "") is True
    assert fwh.is_probable_grid_formula("=WENN(A1>0; 1; 0)", "old") is True
    assert fwh.is_probable_grid_formula("=1+1", "") is True
    assert fwh.is_probable_grid_formula("=$A$1", "") is True

    # Non-triggers: dividers, bare '=', leading space after '=', existing '=' text
    for non_formula in ("", "abc", "=", "==", "===", "======", "=---", "= ", "= foo"):
        assert fwh.is_probable_grid_formula(non_formula, "") is False
    assert fwh.is_probable_grid_formula("=A1*2", "=old_text") is False
    assert fwh.is_probable_grid_formula("=updated", "=existing") is False

    # Normalization of row 5 (0-based 4) formula to row 1 while keeping absolutes intact
    assert fwh.normalize_grid_formula_to_row1("=A5*1,19", 4) == "=A1*1,19"
    assert (
        fwh.normalize_grid_formula_to_row1("=ZÄHLENWENN($A:$A; A5)", 4)
        == "=ZÄHLENWENN($A:$A; A1)"
    )
    assert fwh.normalize_grid_formula_to_row1("=A5+$B$1", 4) == "=A1+$B$1"


def test_live_inspection_rejects_cross_row_and_explains_sverweis(tmp_path: Path) -> None:
    """< 1ms live inspection catches cross-row refs and gives lookup tip for SVERWEIS/VLOOKUP."""
    orig_lang = get_language()
    try:
        set_language("de")
        csv_path = _write_csv(tmp_path / "insp.csv", ["id;price;other", "A;10;X", "B;20;Y"])
        with CsvEngine(temp_root=tmp_path / "tmp") as eng:
            snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))

            # Unknown lookup function -> helpful tip mentioning ZÄHLENWENN / template
            r_sv = fwh.inspect_expression_live("=SVERWEIS(A1; $B:$B; 1; 0)", "calc", snap.columns)
            assert r_sv.valid is False
            assert r_sv.error_message is not None
            assert "SVERWEIS" in r_sv.error_message
            assert "ZÄHLENWENN" in r_sv.error_message

            # Cross-row cell & range refs rejected immediately
            r_cr = fwh.inspect_expression_live("=A2 - A1", "calc", snap.columns)
            assert r_cr.valid is False and r_cr.error_message
            r_rg = fwh.inspect_expression_live("=SUMME(B1:B5)", "calc", snap.columns)
            assert r_rg.valid is False and r_rg.error_message

            # Valid whole-column lookup & constant global aggregate classification
            r_lk = fwh.inspect_expression_live("=ZÄHLENWENN($A:$A; A1)", "calc", snap.columns)
            assert r_lk.valid is True
            assert r_lk.uses_whole_column_or_agg is True
            assert r_lk.is_constant_or_global_agg is False
            assert r_lk.referenced_col_indices == (0,)

            r_glob = fwh.inspect_expression_live("=SUMME($B:$B)", "calc", snap.columns)
            assert r_glob.valid is True
            assert r_glob.uses_whole_column_or_agg is True
            assert r_glob.is_constant_or_global_agg is True
            assert r_glob.referenced_col_indices == (1,)
    finally:
        set_language(orig_lang)


# ---------------------------------------------------------------------------
# 2. Formulas Menu, FormulaBar Button (Always Visible) & Pre-filled Quick Entries
# ---------------------------------------------------------------------------


def test_formulas_menu_and_formula_bar_button_visible_without_python_opt_in(
    qtbot: Any, tmp_path: Path, monkeypatch: Any
) -> None:
    """Formulas menu & fx Formula Assistant button are visible to ALL users (no Python opt-in)."""
    orig_lang = get_language()
    try:
        set_language("de")
        csv_path = _write_csv(tmp_path / "menu.csv", ["id;name;code", "1;Alice;X", "2;Bob;Y"])
        cfg_path = tmp_path / "config.json"

        with CsvEngine(temp_root=tmp_path / "tmp") as eng:
            snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
            win = MainWindow(engine=eng, confirm_unsaved_on_close=False, config_path=cfg_path)
            qtbot.addWidget(win)
            win.table_model.set_snapshot(snap)
            win.resize(1200, 700)
            win.show()
            QApplication.processEvents()

            # Top-level '&Formeln' menu present; Python opt-in is OFF
            menu_titles = [a.text() for a in win.menuBar().actions()]
            assert "&Formeln" in menu_titles
            assert win.user_config.enable_python_code_expressions is False
            assert win.action_formula_wizard.isVisible() is True
            assert win.action_formula_wizard.isEnabled() is True
            assert win.action_formula_count_freq.isVisible() is True
            assert win.action_formula_lookup_col.isVisible() is True
            assert win.formula_bar.formula_wizard_btn.isVisible() is True
            assert win.formula_bar.formula_wizard_btn.isEnabled() is True
            assert "Python" not in win.formula_bar.formula_wizard_btn.text()
            assert "Polars" not in win.formula_bar.formula_wizard_btn.text()

            # Select column C (index 2) and inspect dialog opened by quick-entry 'Count Frequency'
            win.table_view.setCurrentIndex(win.table_model.index(0, 2))
            captured: list[dict[str, Any]] = []

            class _CaptureWizard(FormulaWizardDialog):
                def exec(self) -> int:
                    captured.append(
                        {
                            "title": self.windowTitle(),
                            "mode_visible": self.mode_combo.isVisibleTo(self),
                            "expr": self.expr_edit.text(),
                            "lookup_visible": self.lookup_picker_widget.isVisibleTo(self),
                            "lookup_src": self.lookup_source_combo.currentIndex(),
                            "lookup_tgt": self.lookup_target_combo.currentIndex(),
                        }
                    )
                    return int(FormulaWizardDialog.DialogCode.Rejected)

            import csv_editor.ui.main_window as mw_mod

            monkeypatch.setattr(mw_mod, "FormulaWizardDialog", _CaptureWizard)

            win.action_formula_count_freq.trigger()
            assert len(captured) == 1
            assert captured[0]["title"] == "Formel-Assistent"
            assert captured[0]["mode_visible"] is False
            assert captured[0]["expr"] == "=ZÄHLENWENN($C:$C; C1)"

            # Quick-entry 'Match Against Another Column' opens 2-column picker with C vs A!
            win.action_formula_lookup_col.trigger()
            assert len(captured) == 2
            assert captured[1]["lookup_visible"] is True
            assert captured[1]["lookup_src"] == 2
            assert captured[1]["lookup_tgt"] == 0
            assert captured[1]["expr"] == '=WENN(ZÄHLENWENN($A:$A; C1)>0; "Ja"; "Nein")'

            win.close()
            QThreadPool.globalInstance().waitForDone(2000)
    finally:
        set_language(orig_lang)


# ---------------------------------------------------------------------------
# 3. Hybrid Preview, Referenced Input Columns, Constant Card, Plain-Language Errors
# ---------------------------------------------------------------------------


def test_formula_wizard_hybrid_preview_columns_templates_and_friendly_errors(
    qtbot: Any, tmp_path: Path, monkeypatch: Any
) -> None:
    """Test live Apply unlock, large-table preview button, referenced cols, card & errors."""
    orig_lang = get_language()
    try:
        set_language("de")
        csv_path = _write_csv(
            tmp_path / "wiz.csv",
            [
                "id;qty;price;tag",
                "K1;10;2;show",
                "K2;abc;0;show",
                "K1;20;4;hide",
                "K3;30;5;show",
                "K1;40;8;show",
                "K2;50;10;show",
            ],
        )
        with CsvEngine(temp_root=tmp_path / "tmp") as eng:
            snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
            c_tag = snap.columns[3].col_id
            snap_f = eng.apply_filters_and_sort(
                [FilterCondition(col_id=c_tag, op="equals", value="show")], []
            )

            # 1. Clickable column insertion (NoFocus) & DE templates
            dlg = FormulaWizardDialog(
                eng,
                snap_f.columns,
                has_active_filters=True,
                initial_mode="calc",
                allow_code_modes=False,
                selected_col_idx=1,
            )
            qtbot.addWidget(dlg)
            dlg.show()
            assert dlg.mode_combo.isVisible() is False
            assert len(dlg.column_buttons) == 4
            assert dlg.column_buttons[1].focusPolicy() == Qt.FocusPolicy.NoFocus

            dlg.column_buttons[1].click()
            assert dlg.expr_edit.text() == "=B1"

            # Template 'if' uses German syntax & selected column B
            dlg.template_buttons["if"].click()
            assert dlg.expr_edit.text() == '=WENN(B1>0; "Ja"; "Nein")'
            # Live syntax check unlocked Apply immediately without waiting for async preview!
            assert dlg.apply_btn.isEnabled() is True

            # 2. New-column preview shows referenced input columns (B and C), NOT always column A!
            dlg.expr_edit.setText("=B1 / C1")
            dlg.refresh_preview()
            assert dlg.preview_table.columnCount() == 3
            assert dlg.preview_table.horizontalHeaderItem(0).text() == "B: qty"
            assert dlg.preview_table.horizontalHeaderItem(1).text() == "C: price"
            assert dlg.preview_table.horizontalHeaderItem(2).text() == "Ergebnis"
            # Row 0: 10 / 2 = 5
            assert dlg.preview_table.item(0, 2).text() == "5"
            # Row 1: "abc" / 0 -> plain-language text-not-number explanation (NOT bare #VALUE!)
            row1_txt = dlg.preview_table.item(1, 2).text()
            assert "abc" in row1_txt and "Zahl" in row1_txt
            assert row1_txt != "#VALUE!"

            # Division by zero plain-language tip
            dlg.expr_edit.setText("=10 / C1")
            dlg.refresh_preview()
            row1_div0 = dlg.preview_table.item(1, 1).text()
            assert "Division durch 0" in row1_div0
            assert "WENNFEHLER" in row1_div0

            # 3. Constant global aggregate shows highlighted summary card + unfiltered filter hint
            dlg.expr_edit.setText("=SUMME($C:$C)")
            assert dlg.filter_hint_label.isVisible() is True
            dlg.refresh_preview()
            assert dlg.constant_agg_card.isVisible() is True
            assert "29" in dlg.constant_agg_card.text()  # 2+0+4+5+8+10 = 29 (unfiltered!)

            # 4. Large-table hybrid preview: whole-col lookup does NOT auto-scan; button works
            monkeypatch.setattr(pc_mod, "LARGE_TABLE_PREVIEW_THRESHOLD", 3)
            with patch.object(
                eng,
                "preview_expression_detailed",
                wraps=eng.preview_expression_detailed,
            ) as spy_prev:
                dlg.expr_edit.setText("=ZÄHLENWENN($A:$A; A1)")
                assert dlg.apply_btn.isEnabled() is True
                assert dlg.large_table_hint_row.isVisible() is True
                assert dlg.preview_btn.isVisible() is True
                qtbot.wait(350)
                assert spy_prev.call_count == 0  # NO auto-scan on large table!

                # Explicit button click computes the 20-row preview
                dlg.preview_btn.click()
                qtbot.waitUntil(lambda: dlg.preview_table.rowCount() == 5, timeout=3000)
                assert spy_prev.call_count == 1
                assert dlg.preview_table.item(0, 1).text() == "3"  # K1 appears 3x unfiltered!

            dlg.close()

        # 5. English templates use ',' and English function names
        set_language("en")
        en_tpls = dict(
            (tid, f)
            for tid, _l, _t, f in fwh.build_localized_formula_templates("en", 1, 3)
        )
        assert en_tpls["concat"] == '=CONCAT(B1, " ", A1)'
        assert en_tpls["if"] == '=IF(B1>0, "Yes", "No")'
        assert en_tpls["freq"] == "=COUNTIF($B:$B, B1)"
        assert en_tpls["lookup"] == '=IF(COUNTIF($A:$A, B1)>0, "Yes", "No")'
    finally:
        set_language(orig_lang)


# ---------------------------------------------------------------------------
# 4. 'Formula Detected' Grid Dialog, Non-Triggers, UserConfig & Settings Reset
# ---------------------------------------------------------------------------


def test_formula_detected_dialog_grid_flow_non_triggers_and_settings_reset(
    qtbot: Any, tmp_path: Path, monkeypatch: Any
) -> None:
    """Manual '=...' shows FormulaDetectedDialog; non-triggers skip; SettingsDialog resets."""
    orig_lang = get_language()
    try:
        set_language("de")
        csv_path = _write_csv(
            tmp_path / "grid_eq.csv",
            ["a;b;existing_eq", "10;2;=already_eq", "20;0;plain", "30;5;plain"],
        )
        cfg_path = tmp_path / "config.json"
        assert UserConfig().prompt_formula_wizard_on_equals is True

        with CsvEngine(temp_root=tmp_path / "tmp") as eng:
            snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
            win = MainWindow(engine=eng, confirm_unsaved_on_close=False, config_path=cfg_path)
            qtbot.addWidget(win)
            win.table_model.set_snapshot(snap)
            win.resize(1000, 600)
            win.show()
            qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)

            import csv_editor.ui.main_window as mw_mod

            prompts_shown: list[str] = []
            next_behavior: dict[str, Any] = {"choice": "open_wizard", "dont_show": False}

            class _FakeDetectedDlg(FormulaDetectedDialog):
                def exec(self) -> int:
                    prompts_shown.append(self.message_label.text())
                    self.dont_show_again_check.setChecked(bool(next_behavior["dont_show"]))
                    if next_behavior["choice"] == "open_wizard":
                        self._on_open_wizard()
                    else:
                        self._on_save_as_text()
                    return int(FormulaDetectedDialog.DialogCode.Accepted)

            opened_wizard_args: list[tuple[str, int | None]] = []
            monkeypatch.setattr(mw_mod, "FormulaDetectedDialog", _FakeDetectedDlg)
            monkeypatch.setattr(
                win,
                "open_formula_wizard",
                lambda *, initial_expr="", initial_preset=None, selected_col_idx=None: (
                    opened_wizard_args.append((initial_expr, selected_col_idx))
                ),
            )

            # 1. Typing '=A3*2' on row 2 (row 3) -> Open Wizard discards edit & normalizes
            idx_2_1 = win.table_model.index(2, 1)
            win.table_view.setCurrentIndex(idx_2_1)
            qtbot.keyClick(win.table_view, Qt.Key.Key_F2)
            QApplication.processEvents()
            ed = [w for w in win.table_view.viewport().findChildren(QLineEdit) if w.isVisible()][-1]
            ed.setText("=A3*2")
            qtbot.keyClick(ed, Qt.Key.Key_Return)
            QApplication.processEvents()
            qtbot.waitUntil(lambda: len(opened_wizard_args) == 1, timeout=2000)

            assert len(prompts_shown) == 1
            assert opened_wizard_args == [("=A1*2", 1)]
            # Cell edit was discarded (still 5, NOT "=A3*2")
            assert eng.fetch_page(2, 1, [snap.columns[1].col_id])[snap.columns[1].col_id] == [5]

            # 2. Non-triggers: '===' and re-editing an existing '=already_eq' cell NEVER prompt!
            win.table_view.setCurrentIndex(win.table_model.index(1, 2))
            win.formula_bar.input_edit.setText("===")
            win.formula_bar.apply_btn.click()
            assert len(prompts_shown) == 1
            assert eng.fetch_page(1, 1, [snap.columns[2].col_id])[snap.columns[2].col_id] == ["==="]

            win.table_view.setCurrentIndex(win.table_model.index(0, 2))
            win.formula_bar.input_edit.setText("=already_eq_v2")
            win.formula_bar.apply_btn.click()
            assert len(prompts_shown) == 1
            assert eng.fetch_page(0, 1, [snap.columns[2].col_id])[snap.columns[2].col_id] == [
                "=already_eq_v2"
            ]

            # 3. Auto-fill and Paste NEVER trigger the dialog
            win.table_view.paste_tsv("=A1+1\n")
            assert len(prompts_shown) == 1

            # 4. Choosing 'Save as Text' + 'Do not show again' saves literally & persists False
            next_behavior["choice"] = "save_as_text"
            next_behavior["dont_show"] = True
            win.table_view.setCurrentIndex(win.table_model.index(2, 2))
            win.formula_bar.input_edit.setText("=A3+B3")
            win.formula_bar.apply_btn.click()
            assert len(prompts_shown) == 2
            assert eng.fetch_page(2, 1, [snap.columns[2].col_id])[snap.columns[2].col_id] == [
                "=A3+B3"
            ]
            assert win.user_config.prompt_formula_wizard_on_equals is False
            assert load_user_config(cfg_path).prompt_formula_wizard_on_equals is False

            # Subsequent '=...' saves literally without prompting
            win.table_view.setCurrentIndex(win.table_model.index(1, 2))
            win.formula_bar.input_edit.setText("=A2*9")
            win.formula_bar.apply_btn.click()
            assert len(prompts_shown) == 2
            assert eng.fetch_page(1, 1, [snap.columns[2].col_id])[snap.columns[2].col_id] == [
                "=A2*9"
            ]

            # 5. SettingsDialog 'Reset all dismissed hints' restores prompt flag to True
            sdlg = SettingsDialog(win.user_config, config_path=cfg_path)
            qtbot.addWidget(sdlg)
            assert sdlg.get_config().prompt_formula_wizard_on_equals is False
            sdlg.reset_hints_button.click()
            restored_cfg = sdlg.get_config()
            assert restored_cfg.prompt_formula_wizard_on_equals is True
            save_user_config(restored_cfg, path=cfg_path)
            assert load_user_config(cfg_path).prompt_formula_wizard_on_equals is True
            sdlg.close()

            win.close()
            QThreadPool.globalInstance().waitForDone(2000)
    finally:
        set_language(orig_lang)


def test_main_window_expression_status_reports_error_stats(
    qtbot: Any, tmp_path: Path
) -> None:
    """Status bar reports exact error count, first row, and friendly detail after calculation."""
    orig_lang = get_language()
    try:
        set_language("de")
        csv_path = _write_csv(tmp_path / "stats.csv", ["a;b", "10;2", "20;0", "30;0"])
        with CsvEngine(temp_root=tmp_path / "tmp") as eng:
            snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
            win = MainWindow(engine=eng, confirm_unsaved_on_close=False)
            qtbot.addWidget(win)
            win.table_model.set_snapshot(snap)

            win._execute_expression_column_async(  # noqa: SLF001
                target_name="Marge",
                overwrite_id=None,
                expr_text="=A1/B1",
                mode="calc",
                only_vis=False,
                error_policy="null",
            )
            qtbot.waitUntil(
                lambda: "Marge" in win.statusBar().currentMessage(), timeout=5000
            )
            msg = win.statusBar().currentMessage()
            assert "2" in msg
            assert "Zeile 2" in msg
            assert "Division durch 0" in msg

            win.close()
            QThreadPool.globalInstance().waitForDone(2000)
    finally:
        set_language(orig_lang)
