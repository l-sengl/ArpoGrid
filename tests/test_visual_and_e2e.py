"""Visual contrast (Light/Dark WCAG), Main-Thread freeze watchdog, and MainWindow E2E tests."""

from __future__ import annotations

import re
import time
from pathlib import Path

from PySide6.QtCore import Qt, QThreadPool, QTimer
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QMessageBox, QTableWidget, QWidget

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.mojibake import CHARSET_PRESETS, MojibakeRepairConfig
from csv_editor.engine.types import (
    CsvExportConfig,
    CsvImportConfig,
    FilterCondition,
    SortSpec,
)
from csv_editor.engine.user_config import UserConfig
from csv_editor.ui.dialogs.autofilter import AutoFilterDialog
from csv_editor.ui.dialogs.export_dialog import ExportDialog
from csv_editor.ui.dialogs.find_replace import FindReplaceDialog
from csv_editor.ui.dialogs.import_wizard import ImportWizardDialog
from csv_editor.ui.dialogs.mojibake_repair import MojibakeRepairDialog
from csv_editor.ui.dialogs.python_calc import PythonCalcDialog
from csv_editor.ui.dialogs.recipe_panel import RecipePanelDialog
from csv_editor.ui.dialogs.settings_dialog import SettingsDialog
from csv_editor.ui.dialogs.sort_dialog import SortDialog
from csv_editor.ui.dialogs.text_to_cols import TextToColumnsDialog
from csv_editor.ui.main_window import MainWindow


def _build_dark_palette() -> QPalette:
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(45, 45, 48))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(230, 230, 230))
    pal.setColor(QPalette.ColorRole.Base, QColor(30, 30, 32))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(38, 38, 42))
    pal.setColor(QPalette.ColorRole.Text, QColor(230, 230, 230))
    pal.setColor(QPalette.ColorRole.Button, QColor(55, 55, 60))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(230, 230, 230))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(42, 130, 218))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    return pal


def _relative_luminance(c: QColor) -> float:
    def _lin(ch: float) -> float:
        return ch / 12.92 if ch <= 0.03928 else ((ch + 0.055) / 1.055) ** 2.4

    r, g, b = c.redF(), c.greenF(), c.blueF()
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def _contrast_ratio(fg: QColor, bg: QColor) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


_CSS_COLOR_RE = re.compile(r"(?<![a-zA-Z-])(color|background(?:-color)?)\s*:\s*([^;}\n]+)")


def _audit_widget_contrast(root: QWidget, theme_name: str) -> list[str]:
    """Check QTableWidget items and styled QLabels for WCAG >= 4.5:1 contrast issues."""
    issues: list[str] = []
    pal = root.palette()
    default_fg = pal.color(QPalette.ColorRole.Text)
    default_bg = pal.color(QPalette.ColorRole.Base)

    for tbl in root.findChildren(QTableWidget):
        for r in range(tbl.rowCount()):
            for c in range(tbl.columnCount()):
                item = tbl.item(r, c)
                if item is None or not item.text().strip():
                    continue
                fg_brush = item.foreground()
                bg_brush = item.background()
                has_fg = fg_brush.style() != Qt.BrushStyle.NoBrush
                has_bg = bg_brush.style() != Qt.BrushStyle.NoBrush
                if not has_fg and not has_bg:
                    continue
                fg = fg_brush.color() if has_fg else default_fg
                bg = bg_brush.color() if has_bg else default_bg
                ratio = _contrast_ratio(fg, bg)
                if ratio < 4.5:
                    issues.append(
                        f"[{theme_name}] {root.__class__.__name__} table({r},{c}) "
                        f"contrast={ratio:.2f} fg={fg.name()} bg={bg.name()}"
                    )

    for lbl in root.findChildren(QLabel):
        css = lbl.styleSheet()
        if not css:
            continue
        colors = {m.group(1): m.group(2).strip() for m in _CSS_COLOR_RE.finditer(css)}
        fg_str = colors.get("color")
        bg_str = colors.get("background-color") or colors.get("background")
        if not fg_str and not bg_str:
            continue
        fg = QColor(fg_str) if fg_str and QColor(fg_str).isValid() else pal.color(
            QPalette.ColorRole.WindowText
        )
        bg = QColor(bg_str) if bg_str and QColor(bg_str).isValid() else pal.color(
            QPalette.ColorRole.Window
        )
        ratio = _contrast_ratio(fg, bg)
        if ratio < 4.5:
            issues.append(
                f"[{theme_name}] {root.__class__.__name__} QLabel "
                f"contrast={ratio:.2f} fg={fg.name()} bg={bg.name()}"
            )
    return issues


def test_dark_and_light_theme_contrast_and_laptop_fit(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """All dialogs must maintain >= 4.5:1 contrast in Light & Dark themes and fit 1280x720."""
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    orig_palette = app.palette()

    csv_path = tmp_csv_dir / "contrast_demo.csv"
    csv_path.write_text(
        "ï»¿id;name;stadt;betrag\n"
        "1;JÃ¼rgen MÃ¼ller;MÃ¼nchen;129,90 â‚¬\n"
        "2;BÃ¤rbel SchrÃ¶der;KÃ¶ln;45,00 â‚¬\n",
        encoding="utf-8",
    )

    try:
        for theme_name in ("light", "dark"):
            app.setPalette(
                _build_dark_palette() if theme_name == "dark" else app.style().standardPalette()
            )
            with CsvEngine(temp_root=tmp_path / f"temp_{theme_name}") as eng:
                snap = eng.load_csv(
                    CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)
                )
                samples = eng.sample_non_ascii_values_multi([c.col_id for c in snap.columns])

                dialogs: list[QDialog] = [
                    ImportWizardDialog(eng, csv_path),
                    AutoFilterDialog(
                        snap.columns[1].col_id,
                        snap.columns[1].name,
                        ["JÃ¼rgen MÃ¼ller", "BÃ¤rbel SchrÃ¶der"],
                        False,
                    ),
                    SortDialog(snap.columns, [SortSpec("c0", False)]),
                    FindReplaceDialog(),
                    MojibakeRepairDialog(eng, snap.columns, 1, initial_samples=samples),
                    TextToColumnsDialog(eng, snap.columns, 1),
                    PythonCalcDialog(eng, snap.columns, 1),
                    RecipePanelDialog(eng.get_active_recipe()),
                    ExportDialog(tmp_path / "out.csv", has_active_filters=True),
                    SettingsDialog(UserConfig(), config_path=tmp_path / "cfg.json"),
                ]
                for dlg in dialogs:
                    qtbot.addWidget(dlg)
                    dlg.show()
                    QApplication.processEvents()
                    assert dlg.width() <= 1280, f"{dlg.__class__.__name__} wider than 1280px"
                    assert dlg.height() <= 720, f"{dlg.__class__.__name__} taller than 720px"
                    issues = _audit_widget_contrast(dlg, theme_name)
                    assert not issues, f"Contrast issues found: {issues}"
                    dlg.close()

                win = MainWindow()
                qtbot.addWidget(win)
                win.show()
                QApplication.processEvents()
                win_issues = _audit_widget_contrast(win, theme_name)
                assert not win_issues, f"MainWindow contrast issues: {win_issues}"
                win.close()
    finally:
        app.setPalette(orig_palette)
        QThreadPool.globalInstance().waitForDone(2000)


def test_phase57d_mojibake_dialog_expanded_banners_contrast_and_fit(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Expanded MojibakeRepairDialog with U+FFFD & same-encoding banners fits 1280x720 & WCAG."""
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    orig_palette = app.palette()

    csv_path = tmp_csv_dir / "moji_banners.csv"
    csv_path.write_text("ï»¿id;name\n1;MÃ¼ller\n2;bad_\ufffd_char\n", encoding="utf-8")

    try:
        for theme_name in ("light", "dark"):
            app.setPalette(
                _build_dark_palette() if theme_name == "dark" else app.style().standardPalette()
            )
            with CsvEngine(temp_root=tmp_path / f"temp_57d_{theme_name}") as eng:
                snap = eng.load_csv(
                    CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)
                )
                scan = eng.sample_non_ascii_scan_multi([c.col_id for c in snap.columns])
                dlg = MojibakeRepairDialog(eng, snap.columns, 1, initial_scan_result=scan)
                qtbot.addWidget(dlg)
                dlg.advanced_toggle_btn.setChecked(True)
                dlg.scope_selected_radio.setChecked(True)
                qtbot.waitUntil(
                    lambda d=dlg: not d._is_analyzing, timeout=5000  # noqa: SLF001
                )
                utf8_idx = dlg.encode_as_combo.findData("utf-8")
                dlg.encode_as_combo.setCurrentIndex(utf8_idx)
                dlg.decode_as_combo.setCurrentIndex(utf8_idx)
                dlg.show()
                QApplication.processEvents()
                assert not dlg.fffd_banner.isHidden()
                assert not dlg.same_encoding_warning.isHidden()
                assert dlg.width() <= 1280
                assert dlg.height() <= 720
                issues = _audit_widget_contrast(dlg, theme_name)
                assert not issues, f"Contrast issues in expanded MojibakeRepairDialog: {issues}"
                dlg.close()
    finally:
        app.setPalette(orig_palette)
        QThreadPool.globalInstance().waitForDone(2000)


def test_main_thread_stays_responsive_during_async_ops(
    qtbot, monkeypatch, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Heartbeat watchdog: MainWindow async load/filter/export must not freeze Qt main thread."""
    errors: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        staticmethod(lambda _p, _t, msg: errors.append(str(msg))),
    )
    csv_path = tmp_csv_dir / "watchdog_40k.csv"
    lines = ["id;name;cat;val"]
    for i in range(40_000):
        lines.append(f"{i};Kunde_{i % 500};CAT_{i % 5};{i * 1.5:.2f}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    win = MainWindow()
    qtbot.addWidget(win)
    win.show()

    # 30 ms heartbeat timer measuring maximum main-thread stall
    last_tick = [time.perf_counter()]
    max_gap_ms = [0.0]

    def _tick() -> None:
        now = time.perf_counter()
        gap = (now - last_tick[0]) * 1000.0
        if gap > max_gap_ms[0]:
            max_gap_ms[0] = gap
        last_tick[0] = now

    timer = QTimer(win)
    timer.setInterval(30)
    timer.timeout.connect(_tick)
    timer.start()

    try:
        # 1. Async CSV load
        win.load_csv_config(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        qtbot.waitUntil(
            lambda: win._model.snapshot is not None and win._model.data_row_count == 40_000,
            timeout=15_000,
        )

        # 2. Async filter + sort
        win._apply_filters_and_sort_async(
            filters=[FilterCondition(col_id="c2", op="equals", value="CAT_1")],
            sorts=[SortSpec(col_id="c0", descending=True)],
        )
        qtbot.waitUntil(lambda: win._model.data_row_count == 8_000, timeout=15_000)

        # 3. Async filtered export (only_visible=True preserves original _current_file & lock)
        out_path = tmp_path / "watchdog_export.csv"
        win.export_csv_config(CsvExportConfig(path=out_path, delimiter=";"), only_visible=True)
        qtbot.waitUntil(
            lambda: out_path.exists()
            and out_path.stat().st_size > 0
            and not win._active_tasks,
            timeout=15_000,
        )
        assert win._current_file == csv_path

        assert not errors, f"Unexpected error dialogs: {errors}"
        assert max_gap_ms[0] < 500.0, f"Qt main thread stalled for {max_gap_ms[0]:.1f} ms!"
    finally:
        timer.stop()
        win.close()
        QThreadPool.globalInstance().waitForDone(3000)


def test_main_window_end_to_end_load_mojibake_export_title_and_undo(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """End-to-end MainWindow flow: load -> mojibake repair -> export (title switch) -> undo."""
    src_csv = tmp_csv_dir / "quatschtest.csv"
    src_csv.write_text(
        "ï»¿id;name;stadt;betrag\n"
        "1;JÃ¼rgen MÃ¼ller;MÃ¼nchen;129,90 â‚¬\n"
        "2;JosÃ© NÃºÃ±ez;MÃ¡laga;98,50 â‚¬\n"
        "3;Ã‡aÄŸlar Åžahin;Ä°stanbul;142,00 â‚¬\n",
        encoding="utf-8",
    )

    win = MainWindow()
    qtbot.addWidget(win)
    win.show()

    try:
        # 1. Load via MainWindow async slot
        win.load_csv_config(CsvImportConfig(path=src_csv, delimiter=";", all_as_text=True))
        qtbot.waitUntil(
            lambda: win._model.snapshot is not None and win._model.data_row_count == 3,
            timeout=10_000,
        )
        assert win.windowTitle() == "quatschtest.csv — CSV Editor"

        # 2. Repair mojibake via engine & apply to model
        snap = win._model.snapshot
        assert snap is not None
        repaired_snap = win._engine.apply_mojibake_repair(
            MojibakeRepairConfig(
                col_ids=[c.col_id for c in snap.columns],
                encode_as="cp1252",
                decode_as="utf-8",
                passes=1,
                only_suspicious=True,
                target_chars=CHARSET_PRESETS["de"] + CHARSET_PRESETS["tr"],
                in_place=True,
            )
        )
        win._model.apply_snapshot(repaired_snap)
        win._update_ui_state()
        assert repaired_snap.columns[0].name == "id"

        # 3. Export via MainWindow -> must switch active file & window title!
        exported_csv = tmp_path / "sauber_neu.csv"
        win.export_csv_config(
            CsvExportConfig(path=exported_csv, delimiter=";", encoding="utf-8"),
            only_visible=False,
        )
        qtbot.waitUntil(
            lambda: win._current_file == exported_csv
            and win.windowTitle() == "sauber_neu.csv — CSV Editor",
            timeout=10_000,
        )

        # 4. Undo / Redo via MainWindow actions
        win.perform_undo()
        assert win._model.snapshot is not None
        assert win._model.snapshot.columns[0].name == "ï»¿id"
        win.perform_redo()
        assert win._model.snapshot.columns[0].name == "id"

        # 5. Re-import exported CSV and verify bit-exact clean contents
        exported_text = exported_csv.read_text(encoding="utf-8")
        assert "id;name;stadt;betrag" in exported_text
        assert "Jürgen Müller" in exported_text
        assert "José Núñez" in exported_text
        assert "Çağlar Şahin" in exported_text
        assert "İstanbul" in exported_text
        assert "129,90 €" in exported_text
    finally:
        win.close()


def test_open_file_dialog_remembers_last_opened_directory_in_instance(
    qtbot, monkeypatch, tmp_path: Path
) -> None:
    """Open file dialog remembers the last opened file's folder across new/export/working_copy."""
    from PySide6.QtWidgets import QFileDialog

    dir_a = tmp_path / "folder_a"
    dir_b = tmp_path / "folder_b"
    dir_c = tmp_path / "folder_c"
    for d in (dir_a, dir_b, dir_c):
        d.mkdir()

    file_a = dir_a / "first.csv"
    file_a.write_text("a;b\n1;2\n", encoding="utf-8")
    file_c = dir_c / "second.csv"
    file_c.write_text("a;b\n3;4\n", encoding="utf-8")
    exported_b = dir_b / "exported.csv"

    seen_dirs: list[str] = []

    def _fake_get_open_file_name(_parent, _title, directory, _filter):
        seen_dirs.append(directory)
        return "", ""

    monkeypatch.setattr(QFileDialog, "getOpenFileName", _fake_get_open_file_name)

    win = MainWindow()
    qtbot.addWidget(win)
    try:
        # 1. Before opening anything -> Path.home()
        win.open_file_dialog()
        assert seen_dirs[-1] == str(Path.home())

        # 2. Open file in folder_a (even as working_copy where _current_file becomes None)
        win.load_csv_config(
            CsvImportConfig(path=file_a, delimiter=";"),
            open_mode="working_copy",
        )
        qtbot.waitUntil(
            lambda: win._model.snapshot is not None and win._last_open_dir == dir_a.resolve(),
            timeout=10_000,
        )
        win.open_file_dialog()
        assert seen_dirs[-1] == str(dir_a.resolve())

        # 3. Export into folder_b -> Open dialog still starts in last OPENED folder (folder_a)
        win.export_csv_config(
            CsvExportConfig(path=exported_b, delimiter=";", encoding="utf-8"),
            only_visible=False,
        )
        qtbot.waitUntil(lambda: win._current_file == exported_b, timeout=10_000)
        win.open_file_dialog()
        assert seen_dirs[-1] == str(dir_a.resolve())

        # 4. Create new blank CSV -> Open dialog still starts in folder_a
        assert win.new_document(columns=["x"], initial_rows=0) is True
        win.open_file_dialog()
        assert seen_dirs[-1] == str(dir_a.resolve())

        # 5. Open another file in folder_c -> updates remembered open folder to folder_c
        win.load_csv_config(CsvImportConfig(path=file_c, delimiter=";"))
        qtbot.waitUntil(
            lambda: win._last_open_dir == dir_c.resolve() and win._current_file == file_c,
            timeout=10_000,
        )
        win.open_file_dialog()
        assert seen_dirs[-1] == str(dir_c.resolve())

        # 6. Phase 35: Fresh window instance inherits the persisted folder across restarts,
        #    and falls back to Path.home() when that folder no longer exists.
        win2 = MainWindow()
        qtbot.addWidget(win2)
        try:
            win2.open_file_dialog()
            assert seen_dirs[-1] == str(dir_c.resolve())
        finally:
            win2.close()

        win.close()
        file_c.unlink()
        dir_c.rmdir()

        win3 = MainWindow()
        qtbot.addWidget(win3)
        try:
            win3.open_file_dialog()
            assert seen_dirs[-1] == str(Path.home())
        finally:
            win3.close()
    finally:
        win.close()
        QThreadPool.globalInstance().waitForDone(3000)
