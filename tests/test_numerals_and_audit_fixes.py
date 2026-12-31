"""Phase 17 tests: Numerals (import & post-import column types + numeric sort) & audit fixes."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
from PySide6.QtCore import QItemSelectionModel, QThreadPool, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.file_lock import DocumentLockManager, lock_path_for
from csv_editor.engine.mojibake import repair_value
from csv_editor.engine.recipe import RecipeRunner
from csv_editor.engine.types import (
    BATCH_SIZE,
    MAX_UNDO_STEPS,
    ColumnTypeConversionConfig,
    CsvExportConfig,
    CsvImportConfig,
    DateConversionConfig,
    FilterCondition,
    SortSpec,
)
from csv_editor.ui.dialogs.autofilter import AutoFilterDialog
from csv_editor.ui.dialogs.column_type_dialog import ColumnTypeDialog
from csv_editor.ui.dialogs.import_wizard import ImportWizardDialog
from csv_editor.ui.dialogs.mojibake_repair import MojibakeRepairDialog
from csv_editor.ui.main_window import MainWindow

# ---------------------------------------------------------------------------
# 1. Numerals: Import Column Types, Post-Import Conversion & Numeric Sorting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mem_mode", ["eco", "turbo"])
def test_import_numerals_and_sorting_vs_all_as_text(
    tmp_path: Path, mem_mode: str
) -> None:
    """Number columns sort numerically; 'all_as_text' Text columns sort alphabetically."""
    csv_file = tmp_path / "prices.csv"
    csv_file.write_text(
        "\n".join(
            [
                "code;qty;price",
                "0010;10;100,50",
                "0002;2;12,50",
                "0100;-5;1.234,56",
                "0020;100;2.5",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with CsvEngine(
        temp_root=tmp_path / f"temp_{mem_mode}",
        memory_mode=mem_mode,  # type: ignore[arg-type]
    ) as engine:
        # A) Default all_as_text=True with no column overrides -> alphabetical sort
        snap_txt = engine.load_csv(
            CsvImportConfig(path=csv_file, delimiter=";", all_as_text=True)
        )
        assert [c.dtype for c in snap_txt.columns] == [pl.String, pl.String, pl.String]
        snap_alpha = engine.apply_filters_and_sort(
            [], [SortSpec(col_id=snap_txt.columns[1].col_id, descending=False)]
        )
        qty_alpha = engine.fetch_page(0, 4, [snap_alpha.columns[1].col_id])[
            snap_alpha.columns[1].col_id
        ]
        assert qty_alpha == ["-5", "10", "100", "2"]

        # B) Explicit column_types override all_as_text=True while col 0 stays Text
        snap_num = engine.load_csv(
            CsvImportConfig(
                path=csv_file,
                delimiter=";",
                all_as_text=True,
                column_types={1: "integer", 2: "number"},
            )
        )
        assert snap_num.columns[0].dtype == pl.String
        assert snap_num.columns[1].dtype == pl.Int64
        assert snap_num.columns[2].dtype == pl.Float64

        page0 = engine.fetch_page(0, 4)
        assert page0[snap_num.columns[0].col_id] == ["0010", "0002", "0100", "0020"]
        assert page0[snap_num.columns[1].col_id] == [10, 2, -5, 100]
        assert page0[snap_num.columns[2].col_id] == [100.5, 12.5, 1234.56, 2.5]

        # Numeric sort on qty -> [-5, 2, 10, 100]
        snap_qty_sorted = engine.apply_filters_and_sort(
            [], [SortSpec(col_id=snap_num.columns[1].col_id, descending=False)]
        )
        assert engine.fetch_page(0, 4, [snap_qty_sorted.columns[1].col_id])[
            snap_qty_sorted.columns[1].col_id
        ] == [-5, 2, 10, 100]

        # Numeric sort on price -> [2.5, 12.5, 100.5, 1234.56]
        snap_price_sorted = engine.apply_filters_and_sort(
            [], [SortSpec(col_id=snap_num.columns[2].col_id, descending=False)]
        )
        assert engine.fetch_page(0, 4, [snap_price_sorted.columns[2].col_id])[
            snap_price_sorted.columns[2].col_id
        ] == [2.5, 12.5, 100.5, 1234.56]


def test_post_import_column_type_conversion_undo_redo_and_recipe(tmp_path: Path) -> None:
    """Convert Text -> Number -> Text post-import with Undo/Redo and RecipeRunner replay."""
    csv_file = tmp_path / "post_convert.csv"
    csv_file.write_text(
        "id;amount\n1;100\n2;2\n3;12,50\n4;-3,25\n5;N/A\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_file, delimiter=";", all_as_text=True))
        amt_cid = snap0.columns[1].col_id
        assert snap0.columns[1].dtype == pl.String

        # Preview Text -> Number
        cfg_num = ColumnTypeConversionConfig(
            col_ids=[amt_cid],
            target_type="number",
            decimal_separator="auto",
            on_unparsable="null",
            in_place=True,
        )
        preview = engine.preview_column_type_conversion(cfg_num)
        assert ("12,50", 12.5) in preview
        assert ("N/A", None) in preview

        # Convert in-place to Number -> widens to Float64 because of 12.5 / -3.25
        snap1 = engine.convert_column_type(cfg_num)
        assert snap1.columns[1].dtype == pl.Float64
        engine.apply_filters_and_sort(
            [], [SortSpec(col_id=amt_cid, descending=False, nulls_last=True)]
        )
        assert engine.fetch_page(0, 5, [amt_cid])[amt_cid] == [-3.25, 2.0, 12.5, 100.0, None]

        # Convert back to Text -> alphabetical sort
        snap_txt = engine.convert_column_type(
            ColumnTypeConversionConfig(col_ids=[amt_cid], target_type="text", in_place=True)
        )
        assert snap_txt.columns[1].dtype == pl.String
        engine.apply_filters_and_sort(
            [], [SortSpec(col_id=amt_cid, descending=False, nulls_last=True)]
        )
        assert engine.fetch_page(0, 5, [amt_cid])[amt_cid] == [
            "-3.25",
            "100.0",
            "12.5",
            "2.0",
            None,
        ]

        # Undo twice back to numeric sorted snapshot
        engine.undo()
        snap_back_num = engine.undo()
        assert snap_back_num.columns[1].dtype == pl.Float64
        assert engine.fetch_page(0, 5, [amt_cid])[amt_cid] == [-3.25, 2.0, 12.5, 100.0, None]

        # Replay active recipe on a fresh file via RecipeRunner
        recipe = engine.get_active_recipe("NumSortRecipe")
        out_csv = tmp_path / "replayed.csv"
        RecipeRunner.run(recipe, csv_file, out_csv, temp_root=tmp_path / "temp_runner")
        lines = out_csv.read_text(encoding="utf-8").strip().splitlines()
        assert lines == ["id;amount", "4;-3.25", "2;2.0", "3;12.5", "1;100.0", "5;"]


def test_numeric_sort_preserved_after_overlay_edits_and_int64_precision(tmp_path: Path) -> None:
    """Numeric columns sort numerically after edits, and Int64 filters keep >2^53 precision."""
    big_a = 9_007_199_254_740_992  # 2^53
    big_b = 9_007_199_254_740_993  # 2^53 + 1 (collides in IEEE-754 float64!)
    csv_file = tmp_path / "big_ints.csv"
    csv_file.write_text(
        f"id;val\n1;{big_a}\n2;{big_b}\n3;10\n4;2\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(
            CsvImportConfig(
                path=csv_file,
                delimiter=";",
                all_as_text=True,
                column_types={1: "integer"},
            )
        )
        val_cid = snap.columns[1].col_id
        assert snap.columns[1].dtype == pl.Int64

        # Exact Int64 equals filter distinguishes 2^53 from 2^53 + 1
        snap_eq = engine.apply_filters_and_sort(
            [FilterCondition(col_id=val_cid, op="equals", value=str(big_b))], []
        )
        assert snap_eq.visible_rows == 1
        assert engine.fetch_page(0, 1, [val_cid])[val_cid] == [big_b]

        engine.apply_filters_and_sort([], [])
        # Edit row 2 to a string note "TBD" and row 3 to numeric string "25"
        engine.set_cells([(2, val_cid, "TBD"), (3, val_cid, "25")])
        engine.apply_filters_and_sort(
            [], [SortSpec(col_id=val_cid, descending=False, nulls_last=True)]
        )
        vals = engine.fetch_page(0, 4, [val_cid])[val_cid]
        assert vals == [25, big_a, big_b, "TBD"]


def test_import_wizard_and_column_type_dialog_ui(qtbot, tmp_path: Path) -> None:
    """Verify ImportWizardDialog number badge and ColumnTypeDialog live preview."""
    csv_file = tmp_path / "dialog_nums.csv"
    csv_file.write_text("sku;preis\n001;19,99\n002;5,50\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        wiz = ImportWizardDialog(engine, csv_file)
        qtbot.addWidget(wiz)
        wiz.set_column_type(1, "number")
        header_text = wiz.preview_table.horizontalHeaderItem(1).text()
        assert "[Zahl]" in header_text
        assert wiz.preview_table.item(0, 1).text() == "19.99"
        wiz.close()

        snap = engine.load_csv(CsvImportConfig(path=csv_file, delimiter=";", all_as_text=True))
        dlg = ColumnTypeDialog(
            engine=engine,
            columns=snap.columns,
            initial_col_ids=[snap.columns[1].col_id],
        )
        qtbot.addWidget(dlg)
        cfg = dlg.get_config()
        assert cfg.target_type == "number"
        assert dlg.preview_table.rowCount() == 2
        assert dlg.preview_table.item(0, 1).text() == "19.99"
        dlg.close()


# ---------------------------------------------------------------------------
# 2. File Locking, Cancelled/Failed Open Rollback & Foreign Export Protection
# ---------------------------------------------------------------------------


def test_cancelled_or_failed_second_load_preserves_first_file_and_lock(
    qtbot, monkeypatch, tmp_path: Path
) -> None:
    """Failing a second CSV load must NOT overwrite file2 on Ctrl+S or drop file1's lock."""
    file1 = tmp_path / "first.csv"
    file2 = tmp_path / "second.csv"
    file1.write_text("a;b\n1;orig1\n", encoding="utf-8")
    file2.write_text("x;y\n9;precious2\n", encoding="utf-8")

    win = MainWindow(confirm_unsaved_on_close=False)
    qtbot.addWidget(win)

    try:
        assert win.load_csv_config(CsvImportConfig(path=file1, delimiter=";", all_as_text=True))
        qtbot.waitUntil(
            lambda: win.table_model.snapshot is not None and win._current_file == file1,
            timeout=5000,
        )
        assert lock_path_for(file1).exists()

        # Make an edit in file1
        cid_b = win.table_model.snapshot.columns[1].col_id
        win.engine.set_cells([(0, cid_b, "edited1")])
        win.table_model.apply_snapshot(win.engine.current_snapshot)

        # Simulate a failing load of file2 (suppress error modal)
        monkeypatch.setattr(
            QMessageBox, "critical", lambda *_a, **_kw: QMessageBox.StandardButton.Ok
        )
        real_load = win.engine.load_csv

        def _boom(*_a, **_kw):
            raise RuntimeError("simulated disk read failure")

        monkeypatch.setattr(win.engine, "load_csv", _boom)
        win.load_csv_config(CsvImportConfig(path=file2, delimiter=";", all_as_text=True))
        qtbot.waitUntil(lambda: len(win._active_tasks) == 0, timeout=5000)
        monkeypatch.setattr(win.engine, "load_csv", real_load)

        # Window must STILL point to file1, hold file1's lock, and NOT hold file2's lock!
        assert win._current_file == file1
        assert lock_path_for(file1).exists()
        assert not lock_path_for(file2).exists()

        # Ctrl+S saves file1 and leaves file2 completely untouched
        assert win.save_current_file() is True
        qtbot.waitUntil(lambda: len(win._active_tasks) == 0, timeout=5000)
        assert file1.read_text(encoding="utf-8") == "a;b\n1;edited1\n"
        assert file2.read_text(encoding="utf-8") == "x;y\n9;precious2\n"
    finally:
        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_export_checks_foreign_lock_and_invalid_json_drop_handled(
    qtbot, monkeypatch, tmp_path: Path
) -> None:
    """Foreign-locked export warns & aborts when declined; corrupt JSON recipe warns cleanly."""
    file1 = tmp_path / "open.csv"
    locked_out = tmp_path / "locked_other.csv"
    file1.write_text("id\n1\n", encoding="utf-8")
    locked_out.write_text("keep_me\n42\n", encoding="utf-8")

    foreign_mgr = DocumentLockManager()
    foreign_mgr._hostname = "remote-workstation"  # noqa: SLF001
    foreign_mgr._pid = 999999  # noqa: SLF001
    assert foreign_mgr.acquire(locked_out).acquired

    win = MainWindow(confirm_unsaved_on_close=False)
    qtbot.addWidget(win)
    try:
        win.load_csv_config(CsvImportConfig(path=file1, delimiter=";", all_as_text=True))
        qtbot.waitUntil(lambda: win.table_model.snapshot is not None, timeout=5000)

        def _click_cancel() -> None:
            modal = QApplication.activeModalWidget()
            if isinstance(modal, QMessageBox):
                for btn in modal.buttons():
                    if "Abbrechen" in btn.text():
                        btn.click()
                        return

        QTimer.singleShot(40, _click_cancel)
        win.export_csv_config(CsvExportConfig(path=locked_out, delimiter=";"))
        assert locked_out.read_text(encoding="utf-8") == "keep_me\n42\n"

        # Invalid JSON recipe file shows critical message box instead of raising
        bad_json = tmp_path / "broken.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        critical_calls: list[str] = []
        monkeypatch.setattr(
            QMessageBox,
            "critical",
            lambda _p, title, _msg: critical_calls.append(title) or QMessageBox.StandardButton.Ok,
        )
        win._load_and_open_recipe_file(bad_json)  # noqa: SLF001
        assert critical_calls == ["Ungültige Rezept-Datei"]
    finally:
        foreign_mgr.release()
        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


# ---------------------------------------------------------------------------
# 3. Sorted-Only Delete Guard, Multi-Batch Sidecar Widening & Concurrent Pinning
# ---------------------------------------------------------------------------


def test_delete_filtered_rows_noop_when_only_sorted(tmp_path: Path) -> None:
    """Sorting without filters sets view_row_ids_path, so delete_filtered_rows must be a no-op."""
    csv_file = tmp_path / "sorted_only.csv"
    csv_file.write_text("v\n3\n1\n2\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_file, delimiter=";", all_as_text=True))
        snap_sorted = engine.apply_filters_and_sort(
            [], [SortSpec(col_id=snap0.columns[0].col_id, descending=False)]
        )
        assert snap_sorted.view_row_ids_path is not None
        assert not snap_sorted.active_filters

        snap_after = engine.delete_filtered_rows(keep_instead_of_delete=False)
        assert snap_after is snap_sorted
        assert snap_after.total_rows == 3


def test_sidecar_widening_across_65k_batches_and_shift_past_1024_edits(tmp_path: Path) -> None:
    """Batch 0 int + Batch 1 '#FEHLER' widens sidecar cleanly without crashing."""
    n_rows = BATCH_SIZE + 10
    csv_file = tmp_path / "two_batches.csv"
    lines = ["num;div"] + ["10;2"] * BATCH_SIZE + ["10;0"] * 10
    csv_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(
            CsvImportConfig(
                path=csv_file,
                delimiter=";",
                all_as_text=True,
                column_types={0: "integer", 1: "integer"},
            )
        )
        assert snap.total_rows == n_rows

        snap_expr = engine.apply_expression_column(
            target_col_name="quot",
            overwrite_col_id=None,
            expr_text="int(A) // int(B)",
            mode="python",
        )
        quot_cid = snap_expr.columns[2].col_id
        assert snap_expr.columns[2].dtype == pl.String
        assert engine.fetch_page(0, 2, [quot_cid])[quot_cid] == ["5", "5"]
        assert engine.fetch_page(BATCH_SIZE, 2, [quot_cid])[quot_cid] == ["#FEHLER", "#FEHLER"]

        # delete_cells_shift on Int64 column with >1,024 numeric edits + string edit at #1,050
        num_cid = snap_expr.columns[0].col_id
        bulk_edits = [(r, num_cid, r) for r in range(1, 1050)] + [(1055, num_cid, "STRING_LATE")]
        engine.set_cells(bulk_edits)
        snap_shifted = engine.delete_cells_shift(slice(0, 1), [num_cid], direction="up")
        assert engine.fetch_page(1054, 1, [num_cid])[num_cid] == ["STRING_LATE"]
        assert snap_shifted.columns[0].dtype == pl.String


def test_pin_snapshot_protects_concurrent_reader_from_undo_gc(tmp_path: Path) -> None:
    """Pinned snapshot keeps sidecar IPC files alive even after >MAX_UNDO_STEPS evictions."""
    csv_file = tmp_path / "pin.csv"
    csv_file.write_text("a\nhello\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_file, delimiter=";", all_as_text=True))
        cid = snap0.columns[0].col_id
        snap_sidecar = engine.transform_text([cid], "upper")
        sidecar_path = snap_sidecar.columns[0].ipc_path
        assert sidecar_path is not None

        with engine._pin_snapshot() as (pinned_snap, _ov):  # noqa: SLF001
            assert pinned_snap is snap_sidecar
            for i in range(MAX_UNDO_STEPS + 5):
                engine.replace_all("HELLO" if i == 0 else f"V{i - 1}", f"V{i}", col_ids=[cid])
            reader = engine._temp_store.open_reader(sidecar_path)  # noqa: SLF001
            assert reader.get_batch(0).column(0)[0].as_py() == "HELLO"


# ---------------------------------------------------------------------------
# 4. Calc Formulas, Range Auto-Fill, Inserted Rows & Stale _formulas Cleanup
# ---------------------------------------------------------------------------


def test_formulas_german_decimal_range_autofill_inserted_rows_and_cache_clear(
    tmp_path: Path,
) -> None:
    """Verify '=A1*1,19', FormulaCompiler, SUM(A1:B1) auto-fill, inserted rows & cache clear."""
    csv_file = tmp_path / "calc.csv"
    csv_file.write_text("a;b;out\n10;5;\n12,50;;\n20;3;\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_file, delimiter=";", all_as_text=True))
        out_cid = snap.columns[2].col_id

        # 1. '=A1*1,19' without semicolon evaluates as 10 * 1.19 = 11.9 (not tuple '#WERT!')
        engine.set_cells([(0, out_cid, "=A1*1,19")])
        assert engine.fetch_page(0, 1, [out_cid])[out_cid][0] == pytest.approx(11.9)

        # 2. Vectorized FormulaCompiler handles German decimal '12,50' and blank cell '' -> 0.0
        engine.set_cells([(0, out_cid, "=A1+B1")])
        engine.auto_fill(slice(0, 1), slice(1, 3), [out_cid])
        assert engine.fetch_page(0, 3, [out_cid])[out_cid] == [15, 12.5, 23]
        assert engine.get_cell_formula(1, out_cid) == "=A2+B2"

        # 3. Overwriting with fill_selection or paste_tsv_block clears stale _formulas
        engine.fill_selection(slice(1, 2), [out_cid], "999")
        assert engine.get_cell_formula(1, out_cid) is None
        engine.paste_tsv_block(2, 2, "888\n")
        assert engine.get_cell_formula(2, out_cid) is None

        # 4. fill_selection with a formula evaluates and caches shifted formulas
        engine.fill_selection(slice(0, 3), [out_cid], "=SUM(A1:B1)")
        assert engine.fetch_page(0, 3, [out_cid])[out_cid] == [15, 12.5, 23]

        # 5. Auto-fill of range formula '=SUM(A1:B1)' shifts row bounds per row
        engine.set_cells([(0, out_cid, "=SUM(A1:B1)")])
        engine.auto_fill(slice(0, 1), slice(1, 3), [out_cid])
        assert engine.fetch_page(0, 3, [out_cid])[out_cid] == [15, 12.5, 23]

        # 6. Inserted row + filtered non-compiled Calc column expression
        engine.insert_rows(3, 1)
        engine.set_cells([(3, snap.columns[0].col_id, "7"), (3, snap.columns[1].col_id, "8")])
        engine.apply_filters_and_sort(
            [FilterCondition(col_id=snap.columns[0].col_id, op="not_equals", value="10")], []
        )
        snap_calc_col = engine.apply_expression_column(
            target_col_name="row_sum",
            overwrite_col_id=None,
            expr_text="=SUM(A1:B1)",
            mode="calc",
            only_visible=True,
        )
        sum_cid = snap_calc_col.columns[3].col_id
        assert engine.fetch_page(0, 3, [sum_cid])[sum_cid] == [12.5, 23, 15]


# ---------------------------------------------------------------------------
# 5. Importer Parity, Mojibake, ISO Timezone Dates, Autofilter & TableView
# ---------------------------------------------------------------------------


def test_importer_gang1_gang2_parity_crlf_and_duplicate_empty_headers(tmp_path: Path) -> None:
    """Explicit CRLF with bare LF in cell and empty/duplicate headers match in eco & turbo."""
    csv_file = tmp_path / "quirky.csv"
    csv_file.write_bytes(b"dup;;dup\r\n1;line1\nline2;3\r\n4;ok;6\r\n")

    cfg = CsvImportConfig(
        path=csv_file,
        delimiter=";",
        line_terminator="\r\n",
        has_header=True,
        all_as_text=True,
    )
    with (
        CsvEngine(temp_root=tmp_path / "t_eco", memory_mode="eco") as eng_eco,
        CsvEngine(temp_root=tmp_path / "t_turbo", memory_mode="turbo") as eng_turbo,
    ):
        s_eco = eng_eco.load_csv(cfg)
        s_tur = eng_turbo.load_csv(cfg)
        assert [c.name for c in s_eco.columns] == ["dup", "Spalte_2", "dup"]
        assert [c.name for c in s_tur.columns] == ["dup", "Spalte_2", "dup"]
        assert s_eco.total_rows == s_tur.total_rows == 2
        assert eng_eco.fetch_page(0, 2) == eng_turbo.fetch_page(0, 2)


def test_insert_column_recipe_mojibake_passes_and_iso_tz_dates(qtbot, tmp_path: Path) -> None:
    """Verify insert_column recipe, mojibake passes=2, None button, and ISO timezone dates."""
    one_pass = "für".encode().decode("cp1252")
    assert repair_value(one_pass, "cp1252", "utf-8", passes=2, only_suspicious=False) == "für"

    csv_file = tmp_path / "dates_and_cols.csv"
    csv_file.write_text(
        "id;ts\n1;2026-12-31T14:30:00+01:00\n2;2026-01-05T08:15:00-05:00\n",
        encoding="utf-8",
    )
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_file, delimiter=";", all_as_text=True))

        # MojibakeRepairDialog 'Keine' button must return [] (never ['__all__']) and disable OK
        mdlg = MojibakeRepairDialog(
            engine=engine,
            columns=snap.columns,
            initial_col_idx=1,
            initial_samples=[],
            preselect_only_initial=True,
        )
        qtbot.addWidget(mdlg)
        assert mdlg.selected_col_ids() == [snap.columns[1].col_id]
        mdlg._set_all_columns(False)  # noqa: SLF001
        assert mdlg.selected_col_ids() == []
        assert mdlg._ok_btn is not None and not mdlg._ok_btn.isEnabled()  # noqa: SLF001
        mdlg.close()

        # ISO-8601 timezone offset date conversion
        ts_cid = snap.columns[1].col_id
        engine.convert_date_format(
            DateConversionConfig(
                col_ids=[ts_cid],
                source_mode="auto_ymd",
                target_format="TT.MM.JJJJ",
                in_place=True,
            )
        )
        assert engine.fetch_page(0, 2, [ts_cid])[ts_cid] == ["31.12.2026", "05.01.2026"]

        # insert_column + rename_column recorded and replayed by RecipeRunner
        snap_ins = engine.insert_column(1, "temp_col")
        engine.rename_column(snap_ins.columns[1].col_id, "final_col")
        recipe = engine.get_active_recipe("InsertRenameRecipe")
        out_csv = tmp_path / "out_recipe.csv"
        RecipeRunner.run(recipe, csv_file, out_csv, temp_root=tmp_path / "t_run")
        header = out_csv.read_text(encoding="utf-8").splitlines()[0]
        assert header == "id;final_col;ts"


def test_autofilter_has_more_not_in_set_and_table_view_hidden_frozen_fixes(
    qtbot, monkeypatch, tmp_path: Path
) -> None:
    """Verify AutoFilter has_more->not_in_set, between check, hidden col_id, and frozen view."""
    csv_file = tmp_path / "grid.csv"
    rows = ["a;b;c"] + [f"{i};val_{i};x_{i}" for i in range(60)]
    csv_file.write_text("\n".join(rows) + "\n", encoding="utf-8")

    af = AutoFilterDialog(
        col_id="col_1",
        col_name="b",
        distinct_values=["val_0", "val_1", "val_2"],
        has_more=True,
    )
    qtbot.addWidget(af)
    item1 = af._value_list.item(1)  # noqa: SLF001
    assert item1 is not None
    item1.setCheckState(item1.checkState().__class__.Unchecked)
    conds = af.build_conditions()
    assert len(conds) == 1
    assert conds[0].op == "not_in_set"
    assert conds[0].value == ("val_1",)

    warned: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _p, title, _m: warned.append(title) or QMessageBox.StandardButton.Ok,
    )
    idx_between = af._op_combo.findData("between")  # noqa: SLF001
    af._op_combo.setCurrentIndex(idx_between)  # noqa: SLF001
    af._val1_edit.setText("10")  # noqa: SLF001
    af._val2_edit.setText("")  # noqa: SLF001
    af._on_apply()  # noqa: SLF001
    assert warned == ["Unvollständiger Bereich"]
    af.close()

    win = MainWindow(confirm_unsaved_on_close=False)
    qtbot.addWidget(win)
    win.show()
    try:
        win.load_csv_config(CsvImportConfig(path=csv_file, delimiter=";", all_as_text=True))
        qtbot.waitUntil(lambda: win.table_model.data_row_count == 60, timeout=5000)

        view = win.table_view
        # Hide column 2 ('c'), insert at index 0 -> 'c' moves to index 3 and stays hidden!
        view.hide_column(2)
        assert 2 in view.hidden_columns
        new_snap = win.engine.insert_column(0, "inserted")
        win.table_model.apply_snapshot(new_snap)
        assert view.hidden_columns == frozenset({3})
        assert not view.isColumnHidden(2)
        assert view.isColumnHidden(3)

        # Freeze column 0, select (0, 0) -> frozen fill handle is valid
        view.show_all_columns()
        view.freeze_columns(1)
        idx00 = win.table_model.index(0, 0)
        view.selectionModel().setCurrentIndex(
            idx00, QItemSelectionModel.SelectionFlag.ClearAndSelect
        )
        assert view.frozen_fill_handle_rect().isValid()

        # Freeze ALL columns and scroll vertically to last row -> vertical scrollbar moves!
        view.freeze_columns(win.table_model.columnCount())
        view.scrollTo(win.table_model.index(59, 0))
        assert view.verticalScrollBar().value() > 0
    finally:
        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_architecture_isolation_for_new_phase17_modules() -> None:
    """Verify engine/numbers.py has no PySide6 and column_type_dialog.py has no pyarrow."""
    code_engine = (
        "import sys; import csv_editor.engine.numbers; "
        "assert not any(m.startswith('PySide6') for m in sys.modules)"
    )
    proc_e = subprocess.run(
        [sys.executable, "-c", code_engine], capture_output=True, text=True, check=False
    )
    assert proc_e.returncode == 0, proc_e.stderr

    with open("src/csv_editor/ui/dialogs/column_type_dialog.py", encoding="utf-8") as fh:
        ui_src = fh.read()
    assert "pyarrow" not in ui_src
