"""Phase 6 tests: Calc formulas, 1M-row vectorized Auto-Fill, Polars/Python eval & UI."""

from __future__ import annotations

import time
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pytest
from PySide6.QtCore import QItemSelection, QItemSelectionModel, QThreadPool

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.formulas import FormulaCompiler
from csv_editor.engine.types import (
    BATCH_SIZE,
    ColumnRef,
    CsvExportConfig,
    CsvImportConfig,
    FilterCondition,
    TableSnapshot,
)
from csv_editor.ui.dialogs.python_calc import PythonCalcDialog
from csv_editor.ui.main_window import MainWindow


def _write_calc_csv(path: Path) -> Path:
    rows = [
        "name;netto;tax;out",
        "  alice  ;120;0.19;",
        "bob;40;0.19;",
        "charlie;200;0.19;",
        "dana;10;0.19;",
        "eve;80;0.19;",
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Single-Cell Calc Formulas (English & German) + Range Aggregates
# ---------------------------------------------------------------------------


def test_single_cell_calc_formulas_german_and_english_and_ranges(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = _write_calc_csv(tmp_csv_dir / "calc.csv")
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        _c_name, _c_netto, _c_tax, c_out = (c.col_id for c in snap0.columns)

        # German WENN + RUNDEN + German decimal comma (1,19) + semicolon arg separator
        f1 = "=WENN(B1>100; RUNDEN(B1*1,19; 2); 0)"
        engine.set_cells([(0, c_out, f1)])
        assert engine.fetch_page(0, 1, [c_out])[c_out] == [142.8]
        assert engine.get_cell_formula(0, c_out) == f1

        # German VERKETTEN + GLÄTTEN + GROSS + &
        engine.set_cells([(1, c_out, '=VERKETTEN(GROSS(GLÄTTEN(A1)); "-"; B2)')])
        assert engine.fetch_page(1, 1, [c_out])[c_out] == ["ALICE-40"]

        # String functions: LINKS / RECHTS / TEIL / LÄNGE / ERSETZEN & `&`
        engine.set_cells([(2, c_out, '=LINKS(A3; 4) & "_" & LÄNGE(A3)')])
        assert engine.fetch_page(2, 1, [c_out])[c_out] == ["char_7"]

        # Range aggregates: SUMME(B1:B5), MITTELWERT(B:B), ANZAHL(B:B)
        engine.set_cells([(3, c_out, "=SUMME(B1:B5)")])
        assert engine.fetch_page(3, 1, [c_out])[c_out] == [450]

        engine.set_cells([(4, c_out, "=MITTELWERT(B:B)")])
        assert engine.fetch_page(4, 1, [c_out])[c_out] == [90]

        # Undo restores previous value and clears cached formula
        engine.undo()
        assert engine.get_cell_formula(4, c_out) is None

        # CSV export writes computed result values (never raw `=...` strings)
        exp_path = tmp_csv_dir / "calc_out.csv"
        engine.export_csv(CsvExportConfig(path=exp_path, delimiter=";", line_terminator="\n"))
        lines = exp_path.read_text(encoding="utf-8").splitlines()
        assert lines[1].endswith(";142.8")
        assert lines[2].endswith(";ALICE-40")
        assert lines[4].endswith(";450")


# ---------------------------------------------------------------------------
# 1,000,000-Row Vectorized Formula Auto-Fill (FormulaCompiler -> Polars Expr)
# ---------------------------------------------------------------------------


def test_one_million_rows_vectorized_formula_autofill_and_export(
    tmp_path: Path,
) -> None:
    """Verify 1M-row vectorized Auto-Fill runs fast in bounded memory via FormulaCompiler."""
    import polars as pl

    total_rows = 1_000_000
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        # Build a 1M-row Arrow IPC base file directly in 65k batches (< 0.1s)
        ipc_path = engine._temp_store.next_path("base", ".arrow")
        schema = pa.schema(
            [
                pa.field("id", pa.int64()),
                pa.field("price", pa.int64()),
                pa.field("gross", pa.float64()),
            ]
        )
        out = pa.OSFile(str(ipc_path), "wb")
        try:
            writer = pa_ipc.new_file(out, schema, options=pa_ipc.IpcWriteOptions(compression=None))
            pos = 0
            while pos < total_rows:
                take = min(BATCH_SIZE, total_rows - pos)
                ids = pa.array(range(pos, pos + take), type=pa.int64())
                prices = pa.array([(pos + i) % 100 for i in range(take)], type=pa.int64())
                gross = pa.array([None] * take, type=pa.float64())
                writer.write_batch(pa.RecordBatch.from_arrays([ids, prices, gross], schema=schema))
                pos += take
            writer.close()
        finally:
            out.close()

        cols = (
            ColumnRef("c0", "id", ipc_path, "id", pl.Int64()),
            ColumnRef("c1", "price", ipc_path, "price", pl.Int64()),
            ColumnRef("c2", "gross", ipc_path, "gross", pl.Float64()),
        )
        snap0 = TableSnapshot(
            description="1M synthetic",
            physical_row_count=total_rows,
            columns=cols,
            base_row_ids_path=None,
            total_rows=total_rows,
            view_row_ids_path=None,
            visible_rows=total_rows,
        )
        engine._push_snapshot(snap0)

        # Enter German Calc formula in row 0 of `gross` (col C)
        formula = "=WENN(B1>50; RUNDEN(B1*1.19; 2); 0)"
        engine.set_cells([(0, "c2", formula)])

        # Verify FormulaCompiler compiles this into a native Polars expression
        compiler = FormulaCompiler(
            engine.current_snapshot,
            engine._get_overlay_for(engine.current_snapshot),
            engine._temp_store,
        )
        compiled = compiler.try_compile(formula, source_row=0)
        assert compiled is not None
        assert compiled.referenced_col_ids == ("c1",)

        # Auto-fill down across all 1,000,000 rows!
        t0 = time.perf_counter()
        snap_filled = engine.auto_fill(
            source_rows=slice(0, 1),
            target_rows=slice(0, total_rows),
            col_ids=["c2"],
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 10.0  # typically ~0.3-1.0s

        # Promoted to sidecar IPC, overlay empty
        assert snap_filled.columns[2].ipc_path != ipc_path
        assert engine._get_overlay_for(snap_filled).col_edit_count("c2") == 0

        # Spot-check values: price=50 -> 0, price=51 -> round(51*1.19, 2) = 60.69
        sample = engine.fetch_page(49, 4, ["c1", "c2"])
        assert sample["c1"] == [49, 50, 51, 52]
        assert sample["c2"] == pytest.approx([0.0, 0.0, 60.69, 61.88])

        # Check end of 1M rows (row 999,999 has price=99 -> round(99*1.19, 2) = 117.81)
        tail = engine.fetch_page(999_998, 2, ["c1", "c2"])
        assert tail["c1"] == [98, 99]
        assert tail["c2"] == pytest.approx([116.62, 117.81])


# ---------------------------------------------------------------------------
# Linear Numeric Series & Constant Auto-Fill
# ---------------------------------------------------------------------------


def test_autofill_numeric_series_and_constant(tmp_csv_dir: Path, tmp_path: Path) -> None:
    csv_path = tmp_csv_dir / "series.csv"
    csv_path.write_text("n;tag\n1;X\n3;\n;\n;\n;\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_n, c_tag = (c.col_id for c in snap0.columns)

        # Linear numeric series: [1, 3] -> [1, 3, 5, 7, 9]
        engine.auto_fill(source_rows=slice(0, 2), target_rows=slice(0, 5), col_ids=[c_n])
        assert engine.fetch_page(0, 5, [c_n])[c_n] == [1, 3, 5, 7, 9]

        # Constant fill: ["X"] -> ["X", "X", "X", "X", "X"]
        engine.auto_fill(source_rows=slice(0, 1), target_rows=slice(0, 5), col_ids=[c_tag])
        assert engine.fetch_page(0, 5, [c_tag])[c_tag] == ["X"] * 5


# ---------------------------------------------------------------------------
# Polars & Python Column Expressions (Preview, Apply, Only Visible, Export)
# ---------------------------------------------------------------------------


def test_polars_and_python_column_expressions_preview_apply_and_export(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = _write_calc_csv(tmp_csv_dir / "expr.csv")
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_name, c_netto, _c_tax, _c_out = (c.col_id for c in snap0.columns)

        # 1. Polars expression preview & new column
        prev_pl = engine.preview_expression('(c("netto") * 1.19).round(2)', mode="polars")
        assert len(prev_pl) == 5
        assert prev_pl[0][1] == pytest.approx(142.8)

        snap_pl = engine.apply_expression_column(
            target_col_name="brutto",
            overwrite_col_id=None,
            expr_text='(c("netto") * 1.19).round(2)',
            mode="polars",
        )
        assert snap_pl.columns[-1].name == "brutto"
        brutto_cid = snap_pl.columns[-1].col_id
        assert engine.fetch_page(0, 5, [brutto_cid])[brutto_cid] == pytest.approx(
            [142.8, 47.6, 238.0, 11.9, 95.2]
        )

        # 2. Python expression with safe row error handling
        prev_py = engine.preview_expression(
            'f"{row[\'name\'].strip().upper()}_{B}"',
            mode="python",
            source_col_id=c_name,
        )
        assert prev_py[0][1] == "ALICE_120"
        assert prev_py[1][1] == "BOB_40"

        snap_py = engine.apply_expression_column(
            target_col_name="label",
            overwrite_col_id=None,
            expr_text='f"{row[\'name\'].strip().upper()}_{B}"',
            mode="python",
        )
        label_cid = snap_py.columns[-1].col_id
        assert engine.fetch_page(0, 2, [label_cid])[label_cid] == ["ALICE_120", "BOB_40"]

        # Row error in Python expression -> "#FEHLER" instead of crash
        err_prev = engine.preview_expression("1 / (B - 40)", mode="python")
        assert err_prev[1][1] == "#FEHLER"

        # 3. Overwrite column with only_visible=True while filtered
        engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_netto, op="gt", value="100")],
            [],
        )
        engine.apply_expression_column(
            target_col_name="netto",
            overwrite_col_id=c_netto,
            expr_text='c("netto") * 10',
            mode="polars",
            only_visible=True,
        )
        engine.apply_filters_and_sort([], [])
        # Only rows > 100 (120, 200) were multiplied by 10; 40, 10, 80 stayed untouched!
        assert engine.fetch_page(0, 5, [c_netto])[c_netto] == [1200, 40, 2000, 10, 80]

        # Export CSV and verify computed columns are written as values
        exp = tmp_csv_dir / "expr_export.csv"
        engine.export_csv(CsvExportConfig(path=exp, delimiter=";", line_terminator="\n"))
        exported = exp.read_text(encoding="utf-8").splitlines()
        assert "brutto" in exported[0] and "label" in exported[0]
        assert "142.8;ALICE_120" in exported[1]


# ---------------------------------------------------------------------------
# UI Tests: FormulaBar, PythonCalcDialog & Fill Handle Double-Click
# ---------------------------------------------------------------------------


def test_formula_bar_python_calc_dialog_and_fill_handle_ui(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = _write_calc_csv(tmp_csv_dir / "ui_p6.csv")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        _c_name, _c_netto, _c_tax, c_out = (c.col_id for c in snap.columns)

        # 1. PythonCalcDialog live 20-row preview + error handling
        dlg = PythonCalcDialog(engine, snap.columns, initial_mode="polars")
        qtbot.addWidget(dlg)
        dlg.expr_edit.setText('c("netto") * 2')
        dlg.refresh_preview()
        assert dlg.apply_btn.isEnabled()
        assert dlg.error_label.text() == ""
        assert dlg.preview_table.rowCount() == 5
        assert dlg.preview_table.item(0, 1).text() == "240"

        # Invalid expression disables Apply and displays clear error
        dlg.expr_edit.setText('c("DOES_NOT_EXIST") * 2')
        dlg.refresh_preview()
        assert not dlg.apply_btn.isEnabled()
        assert "Fehler" in dlg.error_label.text()

        # 2. MainWindow FormulaBar + Fill Handle double-click auto-fill
        win = MainWindow(engine=engine)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.show()
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)

        # Select cell (0, 3) = D1 and enter formula via FormulaBar
        win.table_view.setCurrentIndex(win.table_model.index(0, 3))
        assert win.formula_bar.address_label.text() == "D1"
        win.formula_bar.input_edit.setText("=B1*2")
        win.formula_bar.apply_btn.click()

        assert engine.fetch_page(0, 1, [c_out])[c_out] == [240]
        assert engine.get_cell_formula(0, c_out) == "=B1*2"
        assert win.formula_bar.input_edit.text() == "=B1*2"

        # Double-click fill handle on D1 -> auto-fills down to row 4 (adjacent column C is full)
        win.table_view.selectionModel().select(
            QItemSelection(win.table_model.index(0, 3), win.table_model.index(0, 3)),
            QItemSelectionModel.SelectionFlag.ClearAndSelect,
        )
        assert win.table_view.auto_fill_down_from_selection() is True
        assert engine.fetch_page(0, 5, [c_out])[c_out] == [240, 80, 400, 20, 160]

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


# ---------------------------------------------------------------------------
# Phase 30: LibreOffice Calc Parser, Function Semantics & Error Codes
# ---------------------------------------------------------------------------


def test_phase30_parser_german_decimal_strings_unary_and_syntax_errors(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Verify Calc tokenizer/parser: strings, German decimals vs `,`/`;`, unary `-`, syntax errs."""
    from csv_editor.engine.formulas import diagnose_calc_formula, evaluate_calc_formula

    csv_path = tmp_csv_dir / "p30_parse.csv"
    csv_path.write_text(
        "txt;a;b;out\n"
        "  hello   world  ;10;2,5;\n"
        "a-b-a-b-a;1.234,56;;\n"
        "foo;0;3;\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        ov = engine._get_overlay_for(snap)
        ts = engine._temp_store

        def ev(f: str, row_shift: int = 0) -> object:
            return evaluate_calc_formula(f, snap, ov, ts, row_shift=row_shift)

        # String literals with commas, semicolons, cell names, escaped "", and backslashes
        assert ev('="1,2;A1" & " ""ok"" \\path"') == '1,2;A1 "ok" \\path'
        assert ev('=WENN(B1>5; "1,2"; "3;4")') == "1,2"
        assert ev('=IF(B1>5, "1,2", "3;4")') == "1,2"

        # German decimal comma vs English comma argument separator
        assert ev("=RUNDEN(1,5; 2)") == pytest.approx(1.5)
        assert ev("=RUNDEN(2,5; 0)") == 3
        assert ev("=ROUND(C1, 0)") == 3
        assert ev("=B1*1,19") == pytest.approx(11.9)
        assert ev("=(B1+1,5)*2") == pytest.approx(23.0)
        assert ev("=ABS(-1,5)") == pytest.approx(1.5)
        assert ev("=SUM(1,2,3)") == 6
        assert ev("=SUMME(1,2; 3,4)") == pytest.approx(4.6)

        # Unary +/-, precedence, power, percent postfix
        assert ev("=-B1") == -10
        assert ev("=-(B1+C1)") == pytest.approx(-12.5)
        assert ev("=--5") == 5
        assert ev("=10+-5") == 5
        assert ev("=-2^2") == 4
        assert ev("=2^-3") == pytest.approx(0.125)
        assert ev("=200*19%") == 38

        # German thousands & decimal strings from `all_as_text=True` + blank cell -> 0
        assert ev("=B2+C2") == pytest.approx(1234.56)
        assert ev('=C2 & "x"') == "x"
        assert ev("=C2=0") is True
        assert ev('=C2=""') is True
        assert ev("=C2<>0") is False

        # Omitted arguments in IF / WENN
        assert ev("=WENN(FALSCH; 1)") is False
        assert ev("=WENN(WAHR; 42)") == 42
        assert ev("=WENN(FALSCH; 1; )") == 0

        # Syntax errors produce #ERR! + localized diagnostic detail (never crash)
        for bad in ('="unclosed', "=WENN(B1>0; 1", "=1+2 3", "=1+"):
            val, detail = diagnose_calc_formula(bad, snap, ov, ts)
            assert val == "#ERR!"
            assert detail is not None and len(detail) > 0


def test_phase30_calc_function_semantics_replace_substitute_round_errors(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Verify REPLACE vs SUBSTITUTE, commercial ROUND, TRIM, IFERROR, and Calc error codes."""
    from csv_editor.engine.formulas import evaluate_calc_formula

    csv_path = tmp_csv_dir / "p30_funcs.csv"
    csv_path.write_text(
        "s;x;y;out\n"
        "  hello    world  ;2,5;0;\n"
        "a-b-a-b-a;-2,5;abc;\n"
        "abcdef;125;1,005;\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        c_out = snap.columns[3].col_id
        ov = engine._get_overlay_for(snap)
        ts = engine._temp_store

        def ev(f: str) -> object:
            return evaluate_calc_formula(f, snap, ov, ts)

        # REPLACE / ERSETZEN (position-based, 1-indexed, strictly 4 args)
        assert ev('=ERSETZEN(A3; 2; 3; "XY")') == "aXYef"
        assert ev('=REPLACE(A3; 1; 0; "PRE_")') == "PRE_abcdef"
        assert ev('=REPLACE("abc"; 10; 2; "!")') == "abc!"
        assert ev('=REPLACE("abc"; "a"; "X")') == "#VALUE!"
        assert ev('=ERSETZEN("abc"; 0; 1; "X")') == "#VALUE!"
        assert ev('=ERSETZEN("abc"; 1; -1; "X")') == "#VALUE!"

        # SUBSTITUTE / WECHSELN (search-text-based, 3 or 4 args)
        assert ev('=WECHSELN(A2; "a"; "X")') == "X-b-X-b-X"
        assert ev('=WECHSELN(A2; "a"; "X"; 2)') == "a-b-X-b-a"
        assert ev('=SUBSTITUTE(A2; "a"; "X"; 9)') == "a-b-a-b-a"
        assert ev('=SUBSTITUTE("abc"; ""; "X")') == "abc"
        assert ev('=WECHSELN("abc"; "a"; "X"; 0)') == "#VALUE!"

        # Commercial ROUND / RUNDEN (half away from zero + negative digits)
        assert ev("=RUNDEN(B1; 0)") == 3
        assert ev("=RUNDEN(3,5; 0)") == 4
        assert ev("=RUNDEN(B2; 0)") == -3
        assert ev("=RUNDEN(C3; 2)") == pytest.approx(1.01)
        assert ev("=RUNDEN(B3; -1)") == 130
        assert ev("=RUNDEN(-125; -1)") == -130

        # TRIM / GLÄTTEN collapses internal spaces; LEFT/RIGHT/MID validation
        assert ev("=GLÄTTEN(A1)") == "hello world"
        assert ev('=LEFT("abc")') == "a"
        assert ev('=RIGHT("abc")') == "c"
        assert ev('=RIGHT("abc"; 0)') == ""
        assert ev('=LINKS("abc"; -1)') == "#VALUE!"
        assert ev('=TEIL("abcdef"; 2; 3)') == "bcd"
        assert ev('=TEIL("abcdef"; 0; 2)') == "#VALUE!"
        assert ev("=LINKS(A3; LÄNGE(A3)-2)") == "abcd"

        # CONCAT with range
        assert ev("=VERKETTEN(A3:B3)") == "abcdef125"

        # Calc error codes & IFERROR / WENNFEHLER & short-circuit IF
        assert ev("=B1/C1") == "#DIV/0!"
        assert ev("=C2+1") == "#VALUE!"
        assert ev("=FOOBAR(A1)") == "#NAME?"
        assert ev("=UNKNOWN_NAME+1") == "#NAME?"
        assert ev("=A0") == "#REF!"
        assert ev("=ZZ1") == "#REF!"
        assert ev("=SUM(Z1:Z3)") == "#REF!"
        assert ev("=WENNFEHLER(B1/C1; 0)") == 0
        assert ev('=IFERROR(FOOBAR(A1); "ok")') == "ok"
        assert ev("=IF(TRUE; 42; 1/0)") == 42
        assert ev("=IF(FALSE; 1/0; 99)") == 99

        # Empty-range aggregate semantics
        assert ev("=SUMME(D1:D3)") == 0
        assert ev("=ANZAHL(D1:D3)") == 0
        assert ev("=MIN(D1:D3)") == 0
        assert ev("=MAX(D1:D3)") == 0
        assert ev("=MITTELWERT(D1:D3)") == "#DIV/0!"

        # Error propagation across cells + COUNT ignores error cells
        engine.set_cells([(0, c_out, "=10/0")])
        assert engine.fetch_page(0, 1, [c_out])[c_out] == ["#DIV/0!"]
        engine.set_cells([(1, c_out, "=D1+5")])
        assert engine.fetch_page(1, 1, [c_out])[c_out] == ["#DIV/0!"]
        engine.set_cells([(2, c_out, "=SUMME(D1:D2)")])
        assert engine.fetch_page(2, 1, [c_out])[c_out] == ["#DIV/0!"]
        engine.set_cells([(2, c_out, "=WENNFEHLER(D1; 99)")])
        assert engine.fetch_page(2, 1, [c_out])[c_out] == [99]
        engine.set_cells([(2, c_out, "=ANZAHL(D1:D2)")])
        assert engine.fetch_page(2, 1, [c_out])[c_out] == [0]


# ---------------------------------------------------------------------------
# Phase 30: 100% Parity Between evaluate_calc_formula and FormulaCompiler
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("all_as_text", [False, True])
def test_phase30_strict_parity_scalar_vs_vectorized_compiler(
    tmp_csv_dir: Path, tmp_path: Path, all_as_text: bool
) -> None:
    """Every supported Calc formula must yield identical results in scalar & vectorized paths."""
    from csv_editor.engine.formulas import _eval_batch_polars_expr, evaluate_calc_formula

    csv_path = tmp_csv_dir / f"parity_{all_as_text}.csv"
    csv_path.write_text(
        "txt;a;b;flag;out\n"
        "  alice   smith  ;10;2;true;\n"
        "bob-a-bob;2.5;0;false;\n"
        "charlie;-2.5;4;;\n"
        ";;10;;\n"
        "dana;125;5;;\n"
        "eve;1.005;-1;;\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / f"temp_{all_as_text}") as engine:
        snap = engine.load_csv(
            CsvImportConfig(path=csv_path, delimiter=";", all_as_text=all_as_text)
        )
        c_txt, c_a, c_b, _c_flag, c_out = (c.col_id for c in snap.columns)
        # Add an overlay edit with a non-numeric string in B4 and a Calc error in A4
        engine.set_cells([(3, c_txt, "  mix  it  ")])
        if all_as_text:
            engine.set_cells([(1, c_a, "2,5"), (5, c_a, "1,005")])

        snap = engine.current_snapshot
        ov = engine._get_overlay_for(snap)
        ts = engine._temp_store
        col_map = {c.col_id: c for c in snap.columns}
        compiler = FormulaCompiler(snap, ov, ts)
        pids = list(range(snap.visible_rows))

        formulas = [
            "=B1+C1",
            "=B1-C1",
            "=B1*C1",
            "=B1/C1",
            "=WENNFEHLER(B1/C1; -999)",
            "=-B1",
            "=-(B1+C1)",
            "=B1*19%",
            "=RUNDEN(B1; 0)",
            "=RUNDEN(B1; 2)",
            "=RUNDEN(B1; -1)",
            "=ABS(B1)",
            "=B1=C1",
            "=B1<>C1",
            "=B1<C1",
            "=B1<=C1",
            "=B1>C1",
            "=B1>=C1",
            '=A1=""',
            '=A1<>"charlie"',
            "=B1=0",
            "=B1<>0",
            "=WENN(B1>0; RUNDEN(B1*1,19; 2); 0)",
            "=WENN(B1>0; B1*2)",
            '=WENN(UND(B1>0; C1>0); "pos"; "other")',
            '=WENN(ODER(B1<0; C1=0); "edge"; "ok")',
            "=NICHT(B1>0)",
            "=GLÄTTEN(A1)",
            "=GROSS(GLÄTTEN(A1))",
            "=KLEIN(A1)",
            "=LÄNGE(A1)",
            "=LINKS(A1; 3)",
            "=RECHTS(A1; 3)",
            "=RECHTS(A1; 0)",
            "=TEIL(A1; 2; 3)",
            "=LINKS(A1; LÄNGE(A1))",
            '=A1 & ":" & B1',
            '=VERKETTEN(GLÄTTEN(A1); "_"; C1)',
            '=ERSETZEN(A1; 2; 2; "XX")',
            '=WECHSELN(A1; "b"; "Z")',
            '=WECHSELN(A1; "b"; "Z"; 2)',
            "=SUMME(B1:C1)",
            "=MITTELWERT(B1:C1)",
            "=MIN(B1:C1)",
            "=MAX(B1:C1)",
            "=ANZAHL(B1:C1)",
            "=B1 + $B$1",
            "=B1 / SUMME($B$1:$B$6)",
            "=1+2",
            "=FOOBAR(B1)",
        ]

        for f in formulas:
            scalar_vals = [
                evaluate_calc_formula(f, snap, ov, ts, row_shift=r)
                for r in range(snap.visible_rows)
            ]
            # Verify FormulaCompiler direct output when vectorizable
            compiled = compiler.try_compile(f, source_row=0)
            if compiled is not None:
                ref_cols = tuple(col_map[cid] for cid in compiled.referenced_col_ids)
                vec_vals = _eval_batch_polars_expr(
                    compiled.expr,
                    ref_cols,
                    pids,
                    ov,
                    ts,
                    err_expr=compiled.err_expr,
                    normalize_int=compiled.normalize_int,
                )
                assert len(vec_vals) == len(scalar_vals), f"Length mismatch for {f}"
                for idx_r, (sv, vv) in enumerate(zip(scalar_vals, vec_vals, strict=True)):
                    if isinstance(sv, float) and isinstance(vv, (int, float)):
                        assert vv == pytest.approx(sv), f"{f} row {idx_r}: {vv!r} != {sv!r}"
                    else:
                        assert vv == sv, f"{f} row {idx_r}: {vv!r} != {sv!r}"

            # Also verify end-to-end auto_fill parity
            engine.set_cells([(0, c_out, f)])
            engine.auto_fill(slice(0, 1), slice(0, snap.visible_rows), [c_out])
            filled_vals = engine.fetch_page(0, snap.visible_rows, [c_out])[c_out]
            for idx_r, (sv, fv) in enumerate(zip(scalar_vals, filled_vals, strict=True)):
                if isinstance(sv, float) and isinstance(fv, (int, float)):
                    assert fv == pytest.approx(sv), f"auto_fill {f} row {idx_r}: {fv!r} != {sv!r}"
                else:
                    assert fv == sv, f"auto_fill {f} row {idx_r}: {fv!r} != {sv!r}"


# ---------------------------------------------------------------------------
# Phase 30: Shifting, AA+ Columns, Running Totals, Filter/Sort & Undo/Redo
# ---------------------------------------------------------------------------


def test_phase30_shifting_running_totals_filtered_sorted_and_undo_redo(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Test shift_calc_formula (all directions, AA+, #REF!), running totals, filter/sort & undo."""
    from csv_editor.engine.formulas import shift_calc_formula
    from csv_editor.engine.types import SortSpec

    # 1. Lossless shifting in all 4 directions, AA+ columns, ranges, strings, and #REF!
    assert shift_calc_formula("=A1+$A1+A$1+$A$1", row_delta=2, col_delta=1) == "=B3+$A3+B$1+$A$1"
    assert shift_calc_formula("=Z1+AA2", row_delta=0, col_delta=1) == "=AA1+AB2"
    assert shift_calc_formula("=AA1+Z2", row_delta=0, col_delta=-1) == "=Z1+Y2"
    assert shift_calc_formula("=SUM(B2:B100)", row_delta=3, col_delta=0) == "=SUM(B5:B103)"
    assert shift_calc_formula("=SUM(B:B)", row_delta=5, col_delta=2) == "=SUM(D:D)"
    assert shift_calc_formula("=SUM($B:C)", row_delta=0, col_delta=1) == "=SUM($B:D)"
    # Out-of-bounds shift produces #REF! instead of clamping to A1
    assert shift_calc_formula("=A1+B2", row_delta=-1, col_delta=0) == "=#REF!+B1"
    assert shift_calc_formula("=A1+B2", row_delta=0, col_delta=-1) == "=#REF!+A2"
    assert shift_calc_formula("=SUM(A1:B2)", row_delta=-1, col_delta=0) == "=SUM(#REF!)"
    # String literals with "" escapes and backslashes stay byte-for-byte intact!
    assert (
        shift_calc_formula('="a""b;C:\\tmp;A1" & A1', row_delta=1, col_delta=0)
        == '="a""b;C:\\tmp;A1" & A2'
    )

    # 2. Running totals (=C1+A2 filled down), cross-row (=A1+B2), upward auto-fill
    csv_path = tmp_csv_dir / "running.csv"
    csv_path.write_text(
        "a;b;run;cross\n"
        "10;1;10;\n"
        "20;2;;\n"
        "30;3;;\n"
        "40;4;;\n"
        "50;5;;\n",
        encoding="utf-8",
    )
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_a, _c_b, c_run, c_cross = (c.col_id for c in snap.columns)

        # Running total in C2: =C1+A2 -> auto-fill down to C5
        engine.set_cells([(1, c_run, "=C1+A2")])
        engine.auto_fill(slice(1, 2), slice(1, 5), [c_run])
        assert engine.fetch_page(0, 5, [c_run])[c_run] == [10, 30, 60, 100, 150]
        assert engine.get_cell_formula(4, c_run) == "=C4+A5"

        # Upward auto-fill from row 4 (=A5*2) up to row 0
        engine.set_cells([(4, c_cross, "=A5*2")])
        engine.auto_fill(slice(4, 5), slice(0, 5), [c_cross])
        assert engine.fetch_page(0, 5, [c_cross])[c_cross] == [20, 40, 60, 80, 100]
        assert engine.get_cell_formula(0, c_cross) == "=A1*2"

        # Filtered & sorted view + auto-fill + Undo/Redo preserves formulas
        engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_a, op="gte", value="20")],
            [SortSpec(col_id=c_a, descending=True)],
        )
        # Visible rows are a = [50, 40, 30, 20]
        engine.set_cells([(0, c_cross, "=A1+$A$1")])
        assert engine.fetch_page(0, 1, [c_cross])[c_cross] == [100]
        engine.auto_fill(slice(0, 1), slice(0, 4), [c_cross])
        assert engine.fetch_page(0, 4, [c_cross])[c_cross] == [100, 90, 80, 70]
        assert engine.get_cell_formula(2, c_cross) == "=A3+$A$1"

        # Undo & Redo preserve cached formula strings
        engine.undo()
        assert engine.get_cell_formula(2, c_cross) == "=A3*2"
        engine.redo()
        assert engine.get_cell_formula(2, c_cross) == "=A3+$A$1"
        assert engine.fetch_page(0, 4, [c_cross])[c_cross] == [100, 90, 80, 70]


# ---------------------------------------------------------------------------
# Phase 30: UI FormulaBar (Esc / Tab / Inline Sync / Error Status) & Dialog
# ---------------------------------------------------------------------------


def test_phase30_formula_bar_esc_tab_inline_sync_and_error_feedback_ui(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Verify FormulaBar Esc/Tab/inline-edit sync, Calc error status hint & dialog validation."""
    from PySide6.QtCore import Qt

    csv_path = _write_calc_csv(tmp_csv_dir / "ui_p30.csv")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        _c_name, _c_netto, _c_tax, c_out = (c.col_id for c in snap.columns)

        # 1. PythonCalcDialog in `calc` mode catches syntax errors & previews IFERROR
        dlg = PythonCalcDialog(engine, snap.columns, initial_mode="calc")
        qtbot.addWidget(dlg)
        dlg.expr_edit.setText("=WENN(B1>100;")
        dlg.refresh_preview()
        assert not dlg.apply_btn.isEnabled()
        assert dlg.error_label.text() != ""

        dlg.expr_edit.setText("=WENNFEHLER(B1/0; 42)")
        dlg.refresh_preview()
        assert dlg.apply_btn.isEnabled()
        assert dlg.error_label.text() == ""
        assert dlg.preview_table.item(0, 1).text() == "42"

        # 2. MainWindow: inline edit -> FormulaBar sync, Undo/Redo sync, Esc, Tab, error hint
        win = MainWindow(engine=engine)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.show()
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)

        # Select D1 and edit directly via model (simulating inline cell edit)
        d1 = win.table_model.index(0, 3)
        win.table_view.setCurrentIndex(d1)
        win.table_model.setData(d1, "=B1*2", Qt.ItemDataRole.EditRole)
        assert win.formula_bar.input_edit.text() == "=B1*2"

        # Esc inside FormulaBar discards unsaved edits and restores `=B1*2`
        win.formula_bar.input_edit.setFocus()
        win.formula_bar.input_edit.setText("=GARBAGE_UNSAVED")
        qtbot.keyClick(win.formula_bar.input_edit, Qt.Key.Key_Escape)
        assert win.formula_bar.input_edit.text() == "=B1*2"
        assert engine.get_cell_formula(0, c_out) == "=B1*2"

        # Invalid formula shows clear status bar message & error tooltip on FormulaBar
        win.formula_bar.input_edit.setText("=FOOBAR(B1)")
        win.formula_bar.apply_btn.click()
        assert engine.fetch_page(0, 1, [c_out])[c_out] == ["#NAME?"]
        assert "#NAME?" in win.statusBar().currentMessage()
        assert "FOOBAR" in win.formula_bar.input_edit.toolTip()

        # Undo restores `=B1*2` and syncs FormulaBar & clears error hint
        win.perform_undo()
        assert win.formula_bar.input_edit.text() == "=B1*2"
        assert win.formula_bar.input_edit.toolTip() == ""

        # Tab inside FormulaBar commits formula and advances to next column (col 4 = E1)
        win.formula_bar.input_edit.setFocus()
        win.formula_bar.input_edit.setText("=B1+10")
        qtbot.keyClick(win.formula_bar.input_edit, Qt.Key.Key_Tab)
        assert engine.fetch_page(0, 1, [c_out])[c_out] == [130]
        assert win.table_view.currentIndex().column() == 4

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)
