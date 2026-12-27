"""Tests for Phase 21: Compact Two-Row Toolbar & Filter-Delete Buttons."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QToolBar, QToolButton

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import CsvImportConfig, FilterCondition
from csv_editor.ui.main_window import MainWindow


def _write_sample_csv(tmp_path: Path) -> Path:
    path = tmp_path / "phase21_sample.csv"
    path.write_text(
        "id;city;status;amount\n"
        "1;Berlin;open;100\n"
        "2;Berlin;closed;200\n"
        "3;Munich;open;300\n"
        "4;Munich;closed;400\n"
        "5;Hamburg;open;500\n"
        "6;Berlin;open;600\n",
        encoding="utf-8",
    )
    return path


def _load_into_window(
    qtbot: Any,
    win: MainWindow,
    csv_path: Path,
    open_mode: str = "normal",
) -> None:
    cfg = CsvImportConfig(path=csv_path, delimiter=";")
    win.load_csv_config(cfg, open_mode=open_mode)  # type: ignore[arg-type]
    qtbot.waitUntil(
        lambda: win.table_model.snapshot is not None and not win._active_tasks,
        timeout=5000,
    )


def test_toolbar_labels_tooltips_arrow_icons_and_two_row_no_overflow(
    qtbot: Any, tmp_path: Path
) -> None:
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.resize(1200, 760)
        win.show()
        QApplication.processEvents()

        # 1. Two non-movable, visible toolbars arranged on two distinct rows
        toolbars = win.findChildren(QToolBar)
        assert win.main_toolbar in toolbars
        assert win.data_toolbar in toolbars
        assert win.main_toolbar.isVisible()
        assert win.data_toolbar.isVisible()
        assert not win.main_toolbar.isMovable()
        assert not win.data_toolbar.isMovable()
        assert win.data_toolbar.geometry().y() > win.main_toolbar.geometry().y()

        # 2. Compact renamed labels & descriptive tooltips
        assert win.action_export.text() == "Speichern unter"
        assert "Speichern unter" in win.action_export.toolTip()
        assert "Strg+Umschalt+S" in win.action_export.toolTip()

        assert win.action_python_calc.text() == "Berechnete Spalten"
        assert "Python" in win.action_python_calc.toolTip()
        assert "Strg+E" in win.action_python_calc.toolTip()

        # 3. Undo & Redo: full names in Edit menu, compact arrow icon buttons in toolbar
        assert win.action_undo.text() == "Rückgängig"
        assert win.action_redo.text() == "Wiederholen"
        assert win.action_undo.iconText() == "↩"
        assert win.action_redo.iconText() == "↪"
        assert not win.action_undo.icon().isNull()
        assert not win.action_redo.icon().isNull()
        assert "Rückgängig" in win.action_undo.toolTip()
        assert "Strg+Z" in win.action_undo.toolTip()
        assert "Wiederholen" in win.action_redo.toolTip()
        assert "Strg+Y" in win.action_redo.toolTip()

        undo_btn = win.main_toolbar.widgetForAction(win.action_undo)
        redo_btn = win.main_toolbar.widgetForAction(win.action_redo)
        assert isinstance(undo_btn, QToolButton)
        assert isinstance(redo_btn, QToolButton)
        assert undo_btn.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
        assert redo_btn.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
        assert undo_btn.width() < 48
        assert redo_btn.width() < 48

        # 4. New filter-delete buttons exist in main toolbar with exact labels & tooltips
        del_vis_btn = win.main_toolbar.widgetForAction(win.action_delete_visible_filtered)
        del_hid_btn = win.main_toolbar.widgetForAction(win.action_keep_only_filtered)
        assert isinstance(del_vis_btn, QToolButton)
        assert isinstance(del_hid_btn, QToolButton)
        assert del_vis_btn.text() == "Angezeigte Reihen löschen"
        assert del_hid_btn.text() == "Versteckte Reihen löschen"
        assert "Strg+Z" in del_vis_btn.toolTip()
        assert "Strg+Z" in del_hid_btn.toolTip()

        # 5. No '>>' overflow button visible on either toolbar at 1200 px or 1280 px
        for width in (1200, 1280):
            win.resize(width, 760)
            QApplication.processEvents()
            for tb in (win.main_toolbar, win.data_toolbar):
                ext_btn = tb.findChild(QToolButton, "qt_toolbar_ext_button")
                assert ext_btn is None or not ext_btn.isVisible()
                for act in tb.actions():
                    if not act.isSeparator() and act.isVisible():
                        w = tb.widgetForAction(act)
                        assert w is not None and w.isVisible()


def test_filter_delete_buttons_enable_disable_states_and_read_only(
    qtbot: Any, tmp_path: Path
) -> None:
    csv_path = _write_sample_csv(tmp_path)
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.show()

        del_vis_btn = win.main_toolbar.widgetForAction(win.action_delete_visible_filtered)
        del_hid_btn = win.main_toolbar.widgetForAction(win.action_keep_only_filtered)
        assert isinstance(del_vis_btn, QToolButton)
        assert isinstance(del_hid_btn, QToolButton)

        # No document loaded -> disabled
        assert not win.action_delete_visible_filtered.isEnabled()
        assert not win.action_keep_only_filtered.isEnabled()
        assert not del_vis_btn.isEnabled()
        assert not del_hid_btn.isEnabled()

        # Document loaded without filters -> disabled
        _load_into_window(qtbot, win, csv_path, open_mode="normal")
        assert not win.action_delete_visible_filtered.isEnabled()
        assert not win.action_keep_only_filtered.isEnabled()

        # Apply single filter -> both enabled
        snap = win.table_model.snapshot
        assert snap is not None
        city_col = snap.columns[1].col_id
        status_col = snap.columns[2].col_id

        win._apply_filters_and_sort_async(
            [FilterCondition(col_id=city_col, op="equals", value="Berlin")],
            [],
        )
        qtbot.waitUntil(
            lambda: win.table_model.snapshot is not None
            and len(win.table_model.snapshot.active_filters) == 1
            and not win._active_tasks,
            timeout=5000,
        )
        assert win.action_delete_visible_filtered.isEnabled()
        assert win.action_keep_only_filtered.isEnabled()
        assert del_vis_btn.isEnabled()
        assert del_hid_btn.isEnabled()

        # Apply combined filter (city == Berlin AND status == open) -> still enabled
        win._apply_filters_and_sort_async(
            [
                FilterCondition(col_id=city_col, op="equals", value="Berlin"),
                FilterCondition(col_id=status_col, op="equals", value="open"),
            ],
            [],
        )
        qtbot.waitUntil(
            lambda: win.table_model.snapshot is not None
            and len(win.table_model.snapshot.active_filters) == 2
            and not win._active_tasks,
            timeout=5000,
        )
        assert win.table_model.snapshot.visible_rows == 2
        assert win.action_delete_visible_filtered.isEnabled()
        assert win.action_keep_only_filtered.isEnabled()

        # Reset filters -> disabled again
        win.reset_all_filters()
        qtbot.waitUntil(
            lambda: win.table_model.snapshot is not None
            and not win.table_model.snapshot.active_filters
            and not win._active_tasks,
            timeout=5000,
        )
        assert not win.action_delete_visible_filtered.isEnabled()
        assert not win.action_keep_only_filtered.isEnabled()

        # Read-only mode WITH active filter -> both must stay disabled and action is a no-op
        _load_into_window(qtbot, win, csv_path, open_mode="read_only")
        assert win.is_read_only
        ro_snap = win.table_model.snapshot
        assert ro_snap is not None
        ro_city_col = ro_snap.columns[1].col_id
        win._apply_filters_and_sort_async(
            [FilterCondition(col_id=ro_city_col, op="equals", value="Berlin")],
            [],
        )
        qtbot.waitUntil(
            lambda: win.table_model.snapshot is not None
            and len(win.table_model.snapshot.active_filters) == 1
            and not win._active_tasks,
            timeout=5000,
        )
        assert not win.action_delete_visible_filtered.isEnabled()
        assert not win.action_keep_only_filtered.isEnabled()
        assert not del_vis_btn.isEnabled()
        assert not del_hid_btn.isEnabled()

        win.delete_filtered_rows_action(keep_instead_of_delete=False)
        win.delete_filtered_rows_action(keep_instead_of_delete=True)
        assert not win._active_tasks
        assert win.table_model.snapshot.total_rows == 6


def test_toolbar_delete_visible_and_hidden_filtered_rows_with_undo_redo(
    qtbot: Any, tmp_path: Path
) -> None:
    csv_path = _write_sample_csv(tmp_path)
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        win = MainWindow(engine=engine, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.show()
        _load_into_window(qtbot, win, csv_path, open_mode="normal")

        snap = win.table_model.snapshot
        assert snap is not None
        id_col = snap.columns[0].col_id
        city_col = snap.columns[1].col_id
        status_col = snap.columns[2].col_id

        # Combined filter: Berlin + open -> matches rows with id 1 and 6 (2 of 6 rows)
        combined_filters = [
            FilterCondition(col_id=city_col, op="equals", value="Berlin"),
            FilterCondition(col_id=status_col, op="equals", value="open"),
        ]
        win._apply_filters_and_sort_async(combined_filters, [])
        qtbot.waitUntil(
            lambda: win.table_model.snapshot is not None
            and win.table_model.snapshot.visible_rows == 2
            and not win._active_tasks,
            timeout=5000,
        )

        # 1) Click "Angezeigte Reihen löschen" -> removes rows 1 & 6, leaves 2, 3, 4, 5
        del_vis_btn = win.main_toolbar.widgetForAction(win.action_delete_visible_filtered)
        assert isinstance(del_vis_btn, QToolButton)
        del_vis_btn.click()
        qtbot.waitUntil(
            lambda: win.table_model.snapshot is not None
            and win.table_model.snapshot.total_rows == 4
            and not win._active_tasks,
            timeout=5000,
        )
        page = engine.fetch_page(0, 10, [id_col])
        assert page[id_col] == [2, 3, 4, 5]
        # Filters are cleared after deletion -> both buttons disabled again
        assert not win.action_delete_visible_filtered.isEnabled()
        assert not win.action_keep_only_filtered.isEnabled()
        # Undo button enabled with step description in tooltip
        assert win.action_undo.isEnabled()
        assert "Rückgängig:" in win.action_undo.toolTip()
        assert "Strg+Z" in win.action_undo.toolTip()

        # Undo via toolbar button restores all 6 rows (still filtered to 2 visible!)
        undo_btn = win.main_toolbar.widgetForAction(win.action_undo)
        assert isinstance(undo_btn, QToolButton)
        undo_btn.click()
        assert win.table_model.snapshot is not None
        assert win.table_model.snapshot.total_rows == 6
        assert win.table_model.snapshot.visible_rows == 2
        assert win.action_redo.isEnabled()
        assert "Wiederholen:" in win.action_redo.toolTip()
        assert "Strg+Y" in win.action_redo.toolTip()
        assert win.action_delete_visible_filtered.isEnabled()
        assert win.action_keep_only_filtered.isEnabled()

        # 2) Click "Versteckte Reihen löschen" -> keeps only rows 1 & 6
        del_hid_btn = win.main_toolbar.widgetForAction(win.action_keep_only_filtered)
        assert isinstance(del_hid_btn, QToolButton)
        del_hid_btn.click()
        qtbot.waitUntil(
            lambda: win.table_model.snapshot is not None
            and win.table_model.snapshot.total_rows == 2
            and not win._active_tasks,
            timeout=5000,
        )
        page_kept = engine.fetch_page(0, 10, [id_col])
        assert page_kept[id_col] == [1, 6]
        assert not win.action_delete_visible_filtered.isEnabled()
        assert not win.action_keep_only_filtered.isEnabled()

        # Undo restores all 6 rows; Redo re-applies keeping only [1, 6]
        undo_btn.click()
        assert win.table_model.snapshot.total_rows == 6
        redo_btn = win.main_toolbar.widgetForAction(win.action_redo)
        assert isinstance(redo_btn, QToolButton)
        redo_btn.click()
        assert win.table_model.snapshot.total_rows == 2
        assert engine.fetch_page(0, 10, [id_col])[id_col] == [1, 6]
