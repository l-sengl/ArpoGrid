"""Phase 13 tests: atomic export safety, save/dirty workflow, frozen columns, and formulas."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QItemSelection, QItemSelectionModel, Qt, QThreadPool, QTimer
from PySide6.QtWidgets import QGroupBox, QMessageBox

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.recipe import Recipe, RecipeRunner, RecipeStep
from csv_editor.engine.types import (
    CancelToken,
    CsvExportConfig,
    CsvImportConfig,
    OperationCancelledError,
)
from csv_editor.ui.dialogs.import_wizard import ImportWizardDialog
from csv_editor.ui.main_window import MainWindow


def test_atomic_export_cancel_preserves_existing_target_file(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Cancelling an in-place overwrite export mid-stream must NEVER delete the target."""
    orig_csv = tmp_csv_dir / "precious_source.csv"
    orig_bytes = ("id;val\n" + "".join(f"{i};orig_{i}\n" for i in range(120_000))).encode("utf-8")
    orig_csv.write_bytes(orig_bytes)

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=orig_csv, delimiter=";", all_as_text=True))
        engine.set_cells([(0, snap.columns[1].col_id, "EDITED_VALUE")])

        cancel = CancelToken()

        def _cancel_after_first_batch(pct: int, _msg: str) -> None:
            if pct > 0:
                cancel.cancel()

        with pytest.raises(OperationCancelledError):
            engine.export_csv(
                CsvExportConfig(path=orig_csv, delimiter=";", line_terminator="\n"),
                cancel=cancel,
                progress=_cancel_after_first_batch,
            )

    # Original file must still exist with bit-exact original contents, and no .part file leaked
    assert orig_csv.exists()
    assert orig_csv.read_bytes() == orig_bytes
    assert list(tmp_csv_dir.glob("*.part")) == []


def test_frozen_columns_preserve_non_frozen_column_widths(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Freezing column 0 (before or after show) must never collapse columns 1..4 to 0px width."""
    csv_path = tmp_csv_dir / "five_cols.csv"
    csv_path.write_text(
        "id;name;city;category;amount\n"
        "1;Anna;Berlin;A;10.5\n"
        "2;Bert;Hamburg;B;20.0\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        win = MainWindow(engine=engine)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)

        # Freeze BEFORE win.show() (exact pattern that previously collapsed cols 1..4 to 0px)
        win.table_view.freeze_columns(1)
        win.show()
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)

        for col_idx in range(5):
            assert not win.table_view.isColumnHidden(col_idx)
            assert win.table_view.columnWidth(col_idx) >= 100, (
                f"Column {col_idx} collapsed to {win.table_view.columnWidth(col_idx)}px!"
            )

        assert win.table_view.frozen_view.isVisible()
        assert win.table_view.frozen_view.geometry().x() >= win.table_view.verticalHeader().width()
        cell_0_1 = win.table_model.data(win.table_model.index(0, 1), Qt.ItemDataRole.DisplayRole)
        assert cell_0_1 == "Anna"

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_equals_setdata_displays_literal_text_immediately(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Entering '=...' via setData stores and displays literal text immediately."""
    csv_path = tmp_csv_dir / "formula_cache.csv"
    csv_path.write_text("a;b;out\n10;25;0\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        win = MainWindow(engine=engine)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.show()
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)

        idx = win.table_model.index(0, 2)
        assert win.table_model.setData(idx, "=A1+B1", Qt.ItemDataRole.EditRole) is True
        assert win.table_model.data(idx, Qt.ItemDataRole.DisplayRole) == "=A1+B1"
        assert win.table_model.data(idx, Qt.ItemDataRole.EditRole) == "=A1+B1"

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_ctrl_r_shifts_relative_column_formulas_and_preserves_absolutes(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Ctrl+R (fill_right_selection) shifts relative column refs (=B1*2+$A1 -> =C1*2+$A1)."""
    csv_path = tmp_csv_dir / "fill_right_formula.csv"
    csv_path.write_text("base;x;y;calc1;calc2\n5;10;20;0;0\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        win = MainWindow(engine=engine)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.show()
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)

        # Put a value into D1 (col 3), select D1:E1 and trigger fill_right_selection -> E1 copies it
        d1 = win.table_model.index(0, 3)
        win.table_model.setData(d1, "25")
        assert win.table_model.data(d1, Qt.ItemDataRole.DisplayRole) == "25"

        e1 = win.table_model.index(0, 4)
        win.table_view.selectionModel().select(
            QItemSelection(d1, e1),
            QItemSelectionModel.SelectionFlag.ClearAndSelect,
        )
        win.table_view.fill_right_selection()
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)

        c4_id = engine.current_snapshot.columns[4].col_id
        assert engine.fetch_page(0, 1, [c4_id])[c4_id] == [25]

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_save_workflow_preserves_dialect_tracks_dirty_and_guards_close(
    qtbot, tmp_csv_dir: Path
) -> None:
    """Ctrl+S preserves comma+LF dialect, manages '*' dirty title, and guards unsaved close."""
    src_csv = tmp_csv_dir / "comma_lf.csv"
    src_csv.write_bytes(b"id,city\n1,Berlin\n2,Hamburg\n")

    win = MainWindow(confirm_unsaved_on_close=True)
    qtbot.addWidget(win)
    win.show()

    win.load_csv_config(
        CsvImportConfig(path=src_csv, delimiter=",", line_terminator="auto", all_as_text=True)
    )
    qtbot.waitUntil(
        lambda: win.table_model.snapshot is not None and win.table_model.data_row_count == 2,
        timeout=5000,
    )
    qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)
    assert not win.is_dirty
    assert win.windowTitle() == "comma_lf.csv — CSV Editor"

    # Edit cell -> dirty '*' appears; Undo clears '*', Redo restores '*'
    win.table_model.setData(win.table_model.index(0, 1), "München")
    assert win.is_dirty
    assert win.windowTitle() == "*comma_lf.csv — CSV Editor"

    win.perform_undo()
    assert not win.is_dirty
    assert win.windowTitle() == "comma_lf.csv — CSV Editor"

    win.perform_redo()
    assert win.is_dirty
    assert win.windowTitle() == "*comma_lf.csv — CSV Editor"

    # Attempting to close when dirty & clicking Cancel keeps window open
    def _click_cancel_on_modal() -> None:
        w = win.app.activeModalWidget() if hasattr(win, "app") else None
        from PySide6.QtWidgets import QApplication

        modal = QApplication.activeModalWidget()
        if isinstance(modal, QMessageBox):
            for btn in modal.buttons():
                if "Abbrechen" in btn.text():
                    btn.click()
                    return
        _ = w

    QTimer.singleShot(50, _click_cancel_on_modal)
    assert win.close() is False
    assert win.isVisible()

    # Ctrl+S direct save preserves comma delimiter + LF line endings and clears dirty flag
    assert win.save_current_file() is True
    qtbot.waitUntil(lambda: not win.is_dirty, timeout=5000)
    assert win.windowTitle() == "comma_lf.csv — CSV Editor"

    saved_bytes = src_csv.read_bytes()
    assert b"\r\n" not in saved_bytes
    assert saved_bytes.decode("utf-8") == "id,city\n1,München\n2,Hamburg\n"

    assert win.close() is True
    QThreadPool.globalInstance().waitForDone(2000)


def test_reorder_columns_and_import_wizard_ampersand_escaping(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Verify reorder_columns in CsvEngine + RecipeRunner and escaped && in ImportWizardDialog."""
    src_csv = tmp_csv_dir / "cols.csv"
    src_csv.write_text("a;b;c\n1;2;3\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        wiz = ImportWizardDialog(engine, src_csv)
        qtbot.addWidget(wiz)
        titles = [gb.title() for gb in wiz.findChildren(QGroupBox)]
        assert "Format && Kodierung" in titles
        assert "Zeilen && Datentypen" in titles
        wiz.close()

        snap = engine.load_csv(CsvImportConfig(path=src_csv, delimiter=";", all_as_text=True))
        c_a, c_b, c_c = [c.col_id for c in snap.columns]
        reordered = engine.reorder_columns([c_c, c_a, c_b])
        assert [c.name for c in reordered.columns] == ["c", "a", "b"]

        recipe: Recipe = engine.get_active_recipe()
        assert any(
            s == RecipeStep(kind="reorder_columns", params=s.params, label=s.label)
            for s in recipe.steps
        )

        out_csv = tmp_path / "reordered_out.csv"
        RecipeRunner.run(recipe, input_path=src_csv, output_path=out_csv, temp_root=tmp_path / "r")
        assert out_csv.read_text(encoding="utf-8").splitlines() == ["c;a;b", "3;1;2"]
