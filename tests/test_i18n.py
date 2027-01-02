"""Phase 28 tests: Internationalization (i18n), locale parity, EN rendering, and restart flow."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings, QTimer
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox

from csv_editor import i18n
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.dates import (
    get_date_format_presets,
    get_import_column_type_options,
    get_source_mode_options,
)
from csv_editor.engine.mojibake import get_charset_preset_labels
from csv_editor.engine.numbers import (
    get_column_target_type_options,
    get_decimal_separator_options,
)
from csv_editor.engine.operations import validate_regex_pattern
from csv_editor.engine.recipe import Recipe, format_recipe_as_prompt
from csv_editor.engine.sniffer import sniff_csv
from csv_editor.engine.types import CancelToken, CsvImportConfig, OperationCancelledError
from csv_editor.engine.user_config import UserConfig
from csv_editor.main import main as cli_main
from csv_editor.ui.dialogs.autofilter import AutoFilterDialog
from csv_editor.ui.dialogs.column_type_dialog import ColumnTypeDialog
from csv_editor.ui.dialogs.date_format_dialog import DateFormatDialog
from csv_editor.ui.dialogs.export_dialog import ExportDialog
from csv_editor.ui.dialogs.find_replace import FindReplaceDialog
from csv_editor.ui.dialogs.import_wizard import ImportWizardDialog
from csv_editor.ui.dialogs.mass_ops import (
    DeduplicateDialog,
    DeleteEveryNthDialog,
    TextTransformDialog,
)
from csv_editor.ui.dialogs.mojibake_repair import MojibakeRepairDialog
from csv_editor.ui.dialogs.python_calc import PythonCalcDialog
from csv_editor.ui.dialogs.recipe_panel import RecipePanelDialog
from csv_editor.ui.dialogs.settings_dialog import SettingsDialog
from csv_editor.ui.dialogs.sort_dialog import SortDialog
from csv_editor.ui.dialogs.text_to_cols import TextToColumnsDialog
from csv_editor.ui.main_window import MainWindow, install_qt_translator
from csv_editor.ui.workers import ProgressDialog

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "csv_editor"


# ---------------------------------------------------------------------------
# 1. Architectural Boundaries & Locale Catalog Integrity
# ---------------------------------------------------------------------------


def test_i18n_and_engine_free_of_pyside6_and_ui_free_of_pyarrow() -> None:
    """Enforce AGENTS.md isolation: i18n/engine have no PySide6; ui has no pyarrow."""
    qt_forbidden = [SRC_ROOT / "i18n.py", *sorted((SRC_ROOT / "engine").glob("*.py"))]
    for path in qt_forbidden:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("PySide6"), f"{path} imports PySide6"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("PySide6"), f"{path} imports PySide6"

    for path in sorted((SRC_ROOT / "ui").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("pyarrow"), f"{path} imports pyarrow"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("pyarrow"), f"{path} imports pyarrow"


def test_locale_files_key_and_placeholder_parity_and_no_orphans() -> None:
    """All locales/*.json files must match 1:1 on keys, placeholders, and code references."""
    locales_dir = i18n.get_locales_dir()
    locale_files = sorted(locales_dir.glob("*.json"))
    codes = [p.stem for p in locale_files]
    assert "de" in codes
    assert "en" in codes

    catalogs: dict[str, dict[str, str]] = {}
    for p in locale_files:
        raw = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(raw.get("_meta"), dict), f"{p.name} missing _meta header"
        assert raw["_meta"].get("code") == p.stem
        assert isinstance(raw["_meta"].get("name"), str) and raw["_meta"]["name"].strip()
        catalogs[p.stem] = i18n.load_locale_catalog(p.stem, locales_dir=locales_dir)

    de_cat = catalogs["de"]
    assert len(de_cat) > 250

    for code, cat in catalogs.items():
        if code == "de":
            continue
        missing = sorted(set(de_cat) - set(cat))
        extra = sorted(set(cat) - set(de_cat))
        assert not missing, f"{code}.json is missing keys: {missing}"
        assert not extra, f"{code}.json has unexpected extra keys: {extra}"

        for key in sorted(de_cat):
            de_ph = i18n.extract_placeholders(de_cat[key])
            other_ph = i18n.extract_placeholders(cat[key])
            assert de_ph == other_ph, (
                f"Placeholder mismatch for '{key}' in {code}.json: "
                f"de={de_ph} vs {code}={other_ph}"
            )

    # Scan all t(...) calls across src/csv_editor to catch missing or orphaned keys
    used_static: set[str] = set()
    dynamic_prefixes: set[str] = set()
    for py_path in sorted(SRC_ROOT.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "t"
                and node.args
            ):
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    used_static.add(arg0.value)
                elif (
                    isinstance(arg0, ast.JoinedStr)
                    and arg0.values
                    and isinstance(arg0.values[0], ast.Constant)
                    and isinstance(arg0.values[0].value, str)
                ):
                    dynamic_prefixes.add(arg0.values[0].value)

    missing_in_de = sorted(used_static - set(de_cat))
    assert not missing_in_de, f"Code references undefined i18n keys: {missing_in_de}"

    orphaned = [
        k
        for k in sorted(de_cat)
        if k not in used_static and not any(k.startswith(pref) for pref in dynamic_prefixes)
    ]
    assert not orphaned, f"Orphaned i18n keys in de.json: {orphaned}"


# ---------------------------------------------------------------------------
# 2. Core i18n Behavior: Discovery, Normalization & Fallback Chain
# ---------------------------------------------------------------------------


def test_available_languages_and_dynamic_discovery(tmp_path: Path) -> None:
    """Dropping a new <lang>.json into locales/ automatically adds it with safe DE fallback."""
    langs = i18n.available_languages()
    assert ("de", "Deutsch") in langs
    assert ("en", "English") in langs
    assert langs[0][0] == "de"
    assert langs[1][0] == "en"

    # Copy de.json & en.json into temp locales dir and add a partial fr.json
    real_dir = i18n.get_locales_dir()
    (tmp_path / "de.json").write_text(
        (real_dir / "de.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "en.json").write_text(
        (real_dir / "en.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "fr.json").write_text(
        json.dumps(
            {
                "_meta": {"code": "fr", "name": "Français"},
                "common": {"save": "Enregistrer"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    # Invalid JSON file must be ignored gracefully without crashing
    (tmp_path / "broken.json").write_text("{not valid json", encoding="utf-8")

    i18n.set_locales_dir(tmp_path)
    discovered = i18n.available_languages()
    assert ("de", "Deutsch") in discovered
    assert ("en", "English") in discovered
    assert ("fr", "Français") in discovered
    assert all(code != "broken" for code, _ in discovered)

    i18n.set_language("fr-FR")
    assert i18n.get_language() == "fr"
    assert i18n.t("common.save") == "Enregistrer"
    # Key missing from fr.json safely falls back to de.json
    assert i18n.t("common.cancel") == "Abbrechen"
    # Completely unknown key safely returns the key itself
    assert i18n.t("non.existent.key") == "non.existent.key"


def test_t_fallback_on_unknown_language_and_bad_kwargs() -> None:
    """Unknown language codes fall back to 'de'; missing format kwargs never raise."""
    i18n.set_language("en-US")
    assert i18n.get_language() == "en"
    assert i18n.t("common.save") == "Save"

    i18n.set_language("xx_nonexistent")
    assert i18n.get_language() == "de"
    assert i18n.t("common.save") == "Speichern"

    # Missing placeholder kwarg must not crash
    raw = i18n.t("status.loaded", name="demo.csv")
    assert isinstance(raw, str) and "demo.csv" not in raw or "{rows" in raw


# ---------------------------------------------------------------------------
# 3. Engine & CLI Translations in English
# ---------------------------------------------------------------------------


def test_engine_and_cli_messages_in_english(tmp_path: Path, capsys, monkeypatch) -> None:
    """Engine options, descriptions, errors, recipes, and headless CLI translate to EN."""
    i18n.set_language("en")

    # CancelToken
    tok = CancelToken()
    tok.cancel()
    with pytest.raises(OperationCancelledError, match="cancelled"):
        tok.raise_if_cancelled()

    # Regex validation
    err = validate_regex_pattern("[unclosed")
    assert err is not None and "Invalid regular expression" in err

    # Dynamic engine option getters
    assert any("Number" in lbl for lbl, _ in get_import_column_type_options())
    assert any("Automatic" in lbl for lbl, _ in get_column_target_type_options())
    assert any("Automatic" in lbl for lbl, _ in get_decimal_separator_options())
    assert any("Automatic" in lbl for lbl, _ in get_source_mode_options())
    assert any("YYYY-MM-DD" in lbl for lbl, _ in get_date_format_presets())
    assert get_charset_preset_labels()["de"].startswith("German")

    # Sniffer mixed EOL + English default column prefix
    mixed_csv = tmp_path / "mixed.csv"
    mixed_csv.write_bytes(b"a;b\r\n1;2\n3;4\r")
    sniffed = sniff_csv(mixed_csv, override=CsvImportConfig(path=mixed_csv, has_header=False))
    assert sniffed.detected_eol_display == "Mixed"
    assert sniffed.preview_headers == ["Column_1", "Column_2"]

    # Engine snapshot descriptions & recipe prompt
    simple_csv = tmp_path / "simple.csv"
    simple_csv.write_text("Name;Price\nApple;10\nBanana;20\n", encoding="utf-8")
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=simple_csv, delimiter=";"))
        assert "File opened" in snap.description
        new_snap = engine.new_document()
        assert new_snap.description == "New CSV"

    prompt_md = format_recipe_as_prompt(Recipe(name="Sales"))
    assert "# CSV Pipeline Specification: Sales" in prompt_md
    assert "## Import Settings" in prompt_md
    assert "## Export Settings" in prompt_md

    # Headless CLI with ARPOGRID_LANG=en
    monkeypatch.setenv("ARPOGRID_LANG", "en")
    rc = cli_main(["run", str(tmp_path / "missing.csvrecipe.json"), "--input", str(simple_csv)])
    assert rc == 1
    captured = capsys.readouterr()
    assert "Error: Recipe file not found" in captured.err


# ---------------------------------------------------------------------------
# 4. UI Rendering in English (MainWindow, TableView Context Menus & All Dialogs)
# ---------------------------------------------------------------------------


def test_mainwindow_and_dialogs_render_in_english(qtbot, tmp_path: Path) -> None:
    """With language 'en', MainWindow, menus, toolbar, context menus, and dialogs are English."""
    i18n.set_language("en")

    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        "Name;Price;Date\nApple;10;01.01.2026\nBanana;20;02.01.2026\n",
        encoding="utf-8",
    )

    # Verify Qt translator helper runs cleanly
    app = QApplication.instance()
    assert app is not None
    install_qt_translator(app, "en")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        win = MainWindow(
            engine=engine,
            confirm_unsaved_on_close=False,
            config_path=tmp_path / "cfg.json",
        )
        qtbot.addWidget(win)

        # Window title, top-level menus, toolbar actions, status bar
        assert win.windowTitle() == "CSV Editor (10M+ Rows)"
        menu_texts = [a.text() for a in win.menuBar().actions()]
        assert menu_texts == ["&File", "&Edit", "&Data", "&Formulas", "&View"]
        assert win.action_new.text() == "New CSV"
        assert win.action_open.text() == "Open..."
        assert win.action_save.text() == "Save"
        assert win.action_export.text() == "Save As"
        assert win.action_undo.text() == "Undo"
        assert win.action_redo.text() == "Redo"
        assert win.action_delete_visible_filtered.iconText() == "Delete Visible Rows"
        assert win.action_keep_only_filtered.iconText() == "Delete Hidden Rows"
        assert win.action_python_calc.text() == "Calculated Columns"
        assert win.row_count_label.text() == "No file loaded"
        assert win.language_menu.title() == "Language"
        assert win.language_actions["en"].isChecked()
        assert not win.language_actions["de"].isChecked()

        # Load data to test table context menus and all dialogs
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        win.table_model.set_snapshot(snap)
        win._update_ui_state()
        assert "Rows: 2 | Columns: 3" in win.row_count_label.text()

        col_menu, _ = win.table_view._build_column_header_menu(0)
        col_texts = [a.text() for a in col_menu.actions() if not a.isSeparator()]
        assert "Filter Column..." in col_texts
        assert "Rename Column..." in col_texts
        assert "Freeze Columns Up to Here" in col_texts

        cell_menu, _ = win.table_view._build_cell_context_menu(0, 0)
        cell_texts = [a.text() for a in cell_menu.actions() if not a.isSeparator()]
        assert any(txt.startswith("Copy") for txt in cell_texts)
        assert "Delete Row" in cell_texts

        row_menu, _ = win.table_view._build_row_header_menu(0)
        row_texts = [a.text() for a in row_menu.actions() if not a.isSeparator()]
        assert "Insert Rows Above..." in row_texts
        assert "Delete Selected Rows" in row_texts

        # Formula bar
        assert win.formula_bar.formula_wizard_btn.text() == "fx Formula Assistant..."
        assert win.formula_bar.calc_dialog_btn.text() == "Calculate Column..."

        # Instantiate every dialog in English and verify titles / key controls
        wiz = ImportWizardDialog(engine, csv_path, config_path=tmp_path / "cfg.json")
        qtbot.addWidget(wiz)
        assert wiz.windowTitle().startswith("CSV Import Wizard")
        assert wiz.trim_whitespace_check.text() == "Trim whitespace"

        exp_dlg = ExportDialog(default_path=tmp_path / "out.csv", config_path=tmp_path / "cfg.json")
        qtbot.addWidget(exp_dlg)
        assert exp_dlg.windowTitle() == "Export as CSV"
        assert exp_dlg.save_default_button.text() == "Save as Default"

        af_dlg = AutoFilterDialog(
            col_id=snap.columns[0].col_id,
            col_name="Name",
            distinct_values=["Apple", "Banana"],
            has_more=False,
        )
        qtbot.addWidget(af_dlg)
        assert af_dlg.windowTitle() == "AutoFilter: Name"
        assert af_dlg._apply_btn.text() == "Apply"

        sort_dlg = SortDialog(columns=snap.columns)
        qtbot.addWidget(sort_dlg)
        assert sort_dlg.windowTitle() == "Multi-Column Sort"

        fr_dlg = FindReplaceDialog()
        qtbot.addWidget(fr_dlg)
        assert fr_dlg.windowTitle() == "Find & Replace"
        assert fr_dlg.selection_only_check.text() == "Selection Only"
        assert fr_dlg.find_next_btn.text() == "Find Next"

        nth_dlg = DeleteEveryNthDialog(total_rows=10, visible_rows=10, has_active_filters=False)
        qtbot.addWidget(nth_dlg)
        assert nth_dlg.windowTitle() == "Delete Every N-th Row"

        dedup_dlg = DeduplicateDialog(columns=snap.columns)
        qtbot.addWidget(dedup_dlg)
        assert dedup_dlg.windowTitle() == "Remove Duplicates"

        tt_dlg = TextTransformDialog(columns=snap.columns)
        qtbot.addWidget(tt_dlg)
        assert tt_dlg.windowTitle() == "Clean / Transform Text"

        split_dlg = TextToColumnsDialog(engine, snap.columns, config_path=tmp_path / "cfg.json")
        qtbot.addWidget(split_dlg)
        assert split_dlg.windowTitle() == "Text to Columns"
        assert split_dlg.trim_whitespace_check.text() == "Trim whitespace"

        calc_dlg = PythonCalcDialog(engine, snap.columns)
        qtbot.addWidget(calc_dlg)
        assert calc_dlg.windowTitle() == "Formula Assistant & Expressions"
        assert calc_dlg.new_col_name_edit.text().startswith("Calculated_")

        moji_dlg = MojibakeRepairDialog(engine, snap.columns, initial_samples=[])
        qtbot.addWidget(moji_dlg)
        assert moji_dlg.windowTitle() == "Repair Character Errors"

        ct_dlg = ColumnTypeDialog(engine, snap.columns)
        qtbot.addWidget(ct_dlg)
        assert ct_dlg.windowTitle() == "Change Column Type (Text / Number)"

        df_dlg = DateFormatDialog(engine, snap.columns, config_path=tmp_path / "cfg.json")
        qtbot.addWidget(df_dlg)
        assert df_dlg.windowTitle() == "Change Date Format (Ctrl+1)"

        rp_dlg = RecipePanelDialog(Recipe(name="Demo"))
        qtbot.addWidget(rp_dlg)
        assert rp_dlg.windowTitle() == "Recipe & Automation (1-Click Templates & Headless CLI)"

        cfg_dlg = SettingsDialog(UserConfig(), config_path=tmp_path / "cfg.json")
        qtbot.addWidget(cfg_dlg)
        assert cfg_dlg.windowTitle() == "Default Configuration"
        assert cfg_dlg.reset_button.text() == "Reset to Factory Defaults"

        prog_dlg = ProgressDialog("Work", "Running...", CancelToken())
        qtbot.addWidget(prog_dlg)
        assert prog_dlg.cancel_button.text() == "Cancel"


# ---------------------------------------------------------------------------
# 5. Language Switch & Forced Restart Workflow (Mocked Relaunch + Dirty Guard)
# ---------------------------------------------------------------------------


def _schedule_messagebox_clicks(button_substrs: list[str]) -> None:
    """Click matching buttons across a sequence of modal QMessageBoxes deterministically."""
    queue = list(button_substrs)
    handled_ids: set[int] = set()

    def _tick() -> None:
        if not queue:
            return
        w = QApplication.activeModalWidget()
        if isinstance(w, QMessageBox) and id(w) not in handled_ids:
            target = queue[0]
            for btn in w.buttons():
                if target in btn.text():
                    handled_ids.add(id(w))
                    queue.pop(0)
                    btn.click()
                    break
        if queue:
            QTimer.singleShot(15, _tick)

    QTimer.singleShot(15, _tick)


def _isolate_qsettings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect `main_window.QSettings` to an isolated INI file under `tmp_path`."""
    import csv_editor.ui.main_window as mw_mod

    ini_path = tmp_path / "i18n_settings.ini"
    real_qsettings = QSettings

    def _factory(*_args: object, **_kwargs: object) -> QSettings:
        return real_qsettings(str(ini_path), real_qsettings.Format.IniFormat)

    monkeypatch.setattr(mw_mod, "QSettings", _factory)
    return ini_path


def _read_ini_lang(ini_path: Path) -> object:
    s = QSettings(str(ini_path), QSettings.Format.IniFormat)
    return s.value(i18n.SETTINGS_LANGUAGE_KEY, None)


def test_language_change_cancel_preserves_old_language(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    """Cancelling the restart prompt keeps old language, QSettings, and open document intact."""
    ini_path = _isolate_qsettings(tmp_path, monkeypatch)
    init_s = QSettings(str(ini_path), QSettings.Format.IniFormat)
    init_s.setValue(i18n.SETTINGS_LANGUAGE_KEY, "de")
    init_s.sync()

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        win = MainWindow(
            engine=engine,
            confirm_unsaved_on_close=False,
            config_path=tmp_path / "cfg.json",
        )
        qtbot.addWidget(win)

        relaunched: list[bool] = []
        monkeypatch.setattr(
            win,
            "_relaunch_application",
            lambda: relaunched.append(True) or True,
        )

        # Selecting the already-active language does nothing
        assert win.request_language_change("de") is False
        assert not relaunched

        # Selecting 'en' and clicking Cancel aborts cleanly
        _schedule_messagebox_clicks(["Abbrechen"])
        assert win.request_language_change("en") is False
        assert not relaunched
        assert i18n.get_language() == "de"
        assert win.language_actions["de"].isChecked()
        assert not win.language_actions["en"].isChecked()
        assert _read_ini_lang(ini_path) == "de"


def test_language_change_restart_with_dirty_guard_and_lock_release(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    """Confirming restart checks dirty state, saves QSettings, releases lock, and relaunches."""
    ini_path = _isolate_qsettings(tmp_path, monkeypatch)
    init_s = QSettings(str(ini_path), QSettings.Format.IniFormat)
    init_s.setValue(i18n.SETTINGS_LANGUAGE_KEY, "de")
    init_s.sync()

    csv_path = tmp_path / "work.csv"
    csv_path.write_text("A;B\n1;2\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        win = MainWindow(
            engine=engine,
            confirm_unsaved_on_close=True,
            config_path=tmp_path / "cfg.json",
        )
        qtbot.addWidget(win)

        # Open with lock acquired and make document dirty
        assert win.lock_manager.acquire(csv_path).acquired
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        win._current_file = csv_path
        win._clean_snapshot = snap
        win.table_model.set_snapshot(snap)
        dirty_snap = engine.set_cells([(0, snap.columns[0].col_id, "999")])
        win.table_model.apply_snapshot(dirty_snap)
        assert win.is_dirty
        assert win.lock_manager.is_holding_lock

        relaunched: list[tuple[str, list[str]]] = []

        def _fake_relaunch() -> bool:
            relaunched.append(win._build_relaunch_command())
            return True

        monkeypatch.setattr(win, "_relaunch_application", _fake_relaunch)

        # 1) Confirm restart, then click Cancel on unsaved-changes dialog -> abort!
        _schedule_messagebox_clicks(["Jetzt neu starten", "Abbrechen"])
        assert win.request_language_change("en") is False
        assert not relaunched
        assert win.lock_manager.is_holding_lock
        assert win.language_actions["de"].isChecked()
        assert _read_ini_lang(ini_path) == "de"

        # 2) Confirm restart, then click Discard on unsaved-changes dialog -> restart!
        _schedule_messagebox_clicks(["Jetzt neu starten", "Verwerfen"])
        assert win.request_language_change("en") is True

        assert len(relaunched) == 1
        program, args = relaunched[0]
        assert program
        assert str(csv_path) in args
        assert not win.lock_manager.is_holding_lock
        assert _read_ini_lang(ini_path) == "en"


def test_run_app_loads_persisted_english_language(qtbot, tmp_path: Path, monkeypatch) -> None:
    """Starting via run_app() reads saved 'ui_language' from QSettings and renders EN."""
    import csv_editor.ui.main_window as mw_mod

    ini_path = _isolate_qsettings(tmp_path, monkeypatch)
    init_s = QSettings(str(ini_path), QSettings.Format.IniFormat)
    init_s.setValue(i18n.SETTINGS_LANGUAGE_KEY, "en")
    init_s.sync()

    created_windows: list[MainWindow] = []
    orig_init = MainWindow.__init__

    def _capture_init(self: MainWindow, *args: object, **kwargs: object) -> None:
        kwargs.setdefault("confirm_unsaved_on_close", False)
        kwargs.setdefault("config_path", tmp_path / "cfg.json")
        orig_init(self, *args, **kwargs)
        created_windows.append(self)

    monkeypatch.setattr(MainWindow, "__init__", _capture_init)
    monkeypatch.setattr(mw_mod, "install_exception_hook", lambda: None)

    rc = mw_mod.run_app()
    assert rc == 0
    assert i18n.get_language() == "en"
    assert len(created_windows) == 1
    win = created_windows[0]
    qtbot.addWidget(win)
    assert win.windowTitle() == "CSV Editor (10M+ Rows)"
    assert win.action_open.text() == "Open..."
    assert win.language_actions["en"].isChecked()
    win.close()


def test_view_menu_contains_dynamic_language_submenu(qtbot, tmp_path: Path) -> None:
    """View menu exposes 'Sprache / Language' populated dynamically from available_languages()."""
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        win = MainWindow(
            engine=engine,
            confirm_unsaved_on_close=False,
            config_path=tmp_path / "cfg.json",
        )
        qtbot.addWidget(win)

        view_menus = [
            a.menu()
            for a in win.menuBar().actions()
            if isinstance(a.menu(), QMenu) and "Ansicht" in a.text()
        ]
        assert len(view_menus) == 1
        sub_titles = [
            a.menu().title() for a in view_menus[0].actions() if isinstance(a.menu(), QMenu)
        ]
        assert "Sprache / Language" in sub_titles
        expected_codes = [code for code, _ in i18n.available_languages()]
        assert list(win.language_actions.keys()) == expected_codes
        assert win.language_actions["de"].isChecked()
