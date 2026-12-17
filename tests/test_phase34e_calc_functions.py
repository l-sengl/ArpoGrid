"""Tests for Phase 34e: Calc date, text, logic, math & scalable COUNTIF/SUMIF/AVERAGEIF."""

from __future__ import annotations

import datetime
import time
from pathlib import Path

import pytest

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.formulas import (
    FormulaCompiler,
    eval_batch_polars_expr,
    evaluate_calc_formula,
)
from csv_editor.engine.types import CsvImportConfig, FilterCondition
from csv_editor.i18n import get_language, set_language
from csv_editor.ui.dialogs.python_calc import PythonCalcDialog


def _assert_scalar_vector_parity(
    engine: CsvEngine,
    formulas: list[str],
) -> dict[str, list[object]]:
    """Verify every formula compiles in FormulaCompiler and matches row-by-row scalar eval."""
    snap = engine.current_snapshot
    overlay = engine._get_overlay_for(snap)
    compiler = FormulaCompiler(snap, overlay, engine._temp_store)
    col_map = {c.col_id: c for c in snap.columns}
    pids = list(range(snap.visible_rows))
    results: dict[str, list[object]] = {}

    for formula in formulas:
        compiled = compiler.try_compile(formula, source_row=0)
        assert compiled is not None, f"Formula did not compile to Polars: {formula}"
        ref_cols = tuple(col_map[cid] for cid in compiled.referenced_col_ids)
        vec_vals = eval_batch_polars_expr(
            compiled.expr,
            ref_cols,
            pids,
            overlay,
            engine._temp_store,
            err_expr=compiled.err_expr,
            normalize_int=compiled.normalize_int,
        )
        scalar_vals = [
            evaluate_calc_formula(formula, snap, overlay, engine._temp_store, row_shift=r)
            for r in range(snap.visible_rows)
        ]
        assert vec_vals == scalar_vals, (
            f"Parity mismatch for {formula!r}:\n  vec={vec_vals}\n  scalar={scalar_vals}"
        )
        results[formula] = vec_vals
    return results


def test_date_functions_de_en_and_vector_parity(tmp_path: Path) -> None:
    """All Phase 34e date functions work in DE & EN with 100% scalar/vector parity."""
    csv_path = tmp_path / "dates.csv"
    csv_path.write_text(
        "d1;d2;y;m;d\n"
        "2024-02-29;2024-01-01;2024;13;1\n"
        "31.12.2023;01.01.2023;2024;3;0\n"
        "2023-01-01 12:30:00;2022-12-25;2025;6;15\n"
        "not_a_date;2024-01-01;-1;1;1\n",
        encoding="utf-8",
    )

    with CsvEngine() as engine:
        engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        res = _assert_scalar_vector_parity(
            engine,
            [
                "=YEAR(A1)",
                "=JAHR(A1)",
                "=MONTH(A1)",
                "=MONAT(A1)",
                "=DAY(A1)",
                "=TAG(A1)",
                "=WEEKDAY(A1)",
                "=WOCHENTAG(A1; 2)",
                "=WEEKDAY(A1; 3)",
                "=WEEKDAY(A1; 17)",
                "=ISOWEEKNUM(A1)",
                "=ISOKALENDERWOCHE(A1)",
                "=KALENDERWOCHE(A1; 21)",
                "=DATE(C1; D1; E1)",
                "=DATUM(C1; D1; E1)",
                "=DAYS(A1; B1)",
                "=TAGE(A1; B1)",
                "=TODAY()",
                "=HEUTE()",
            ],
        )

        assert res["=YEAR(A1)"] == [2024, 2023, 2023, "#VALUE!"]
        assert res["=JAHR(A1)"] == res["=YEAR(A1)"]
        assert res["=MONTH(A1)"] == [2, 12, 1, "#VALUE!"]
        assert res["=MONAT(A1)"] == res["=MONTH(A1)"]
        assert res["=DAY(A1)"] == [29, 31, 1, "#VALUE!"]
        assert res["=TAG(A1)"] == res["=DAY(A1)"]

        # 2024-02-29 = Thu, 2023-12-31 = Sun, 2023-01-01 = Sun
        assert res["=WEEKDAY(A1)"] == [5, 1, 1, "#VALUE!"]
        assert res["=WOCHENTAG(A1; 2)"] == [4, 7, 7, "#VALUE!"]
        assert res["=WEEKDAY(A1; 3)"] == [3, 6, 6, "#VALUE!"]
        assert res["=WEEKDAY(A1; 17)"] == [5, 1, 1, "#VALUE!"]

        assert res["=ISOWEEKNUM(A1)"] == [9, 52, 52, "#VALUE!"]
        assert res["=ISOKALENDERWOCHE(A1)"] == res["=ISOWEEKNUM(A1)"]
        assert res["=KALENDERWOCHE(A1; 21)"] == res["=ISOWEEKNUM(A1)"]

        assert res["=DATE(C1; D1; E1)"] == ["2025-01-01", "2024-02-29", "2025-06-15", "#NUM!"]
        assert res["=DATUM(C1; D1; E1)"] == res["=DATE(C1; D1; E1)"]

        assert res["=DAYS(A1; B1)"] == [59, 364, 7, "#VALUE!"]
        assert res["=TAGE(A1; B1)"] == res["=DAYS(A1; B1)"]

        today_iso = datetime.date.today().isoformat()
        assert res["=TODAY()"] == [today_iso] * 4
        assert res["=HEUTE()"] == [today_iso] * 4

        # NOW / JETZT format sanity check
        snap = engine.current_snapshot
        ov = engine._get_overlay_for(snap)
        now_val = evaluate_calc_formula("=JETZT()", snap, ov, engine._temp_store)
        assert isinstance(now_val, str) and len(now_val) == 19 and now_val.startswith(today_iso)
        assert evaluate_calc_formula("=WEEKDAY(A1; 99)", snap, ov, engine._temp_store) == "#NUM!"


def test_text_logic_check_and_math_functions_de_en_parity(tmp_path: Path) -> None:
    """FIND/SEARCH/TEXTJOIN/ISBLANK/ISNUMBER/ISERROR/IFS/ROUNDUP/ROUNDDOWN/INT/MOD parity."""
    csv_path = tmp_path / "office.csv"
    csv_path.write_text(
        "txt;num;div;opt\n"
        "äöüFooBar;3.141;2;X\n"
        "Hello World;-3.2;3;\n"
        "Item_42_end;1.15;0;Z\n"
        ";abc;-3;W\n",
        encoding="utf-8",
    )

    with CsvEngine() as engine:
        engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        res = _assert_scalar_vector_parity(
            engine,
            [
                '=FIND("Foo"; A1)',
                '=FINDEN("foo"; A1)',
                '=FIND("o"; A1; 6)',
                '=SEARCH("foo*r"; A1)',
                '=SUCHEN("w?rld"; A1)',
                '=TEXTJOIN("-"; TRUE; A1; D1)',
                '=TEXTVERKETTEN("|"; FALSE; A1:D1)',
                "=ISBLANK(A1)",
                "=ISTLEER(D1)",
                "=ISNUMBER(B1)",
                "=ISTZAHL(B1)",
                "=ISERROR(B1/C1)",
                "=ISTFEHLER(B1/C1)",
                '=IFS(A1=""; "empty"; C1=0; "zero"; C1>0; "pos")',
                '=WENNS(A1=""; "empty"; C1=0; "zero"; C1>0; "pos")',
                "=ROUNDUP(B1; 2)",
                "=AUFRUNDEN(B1; 0)",
                "=ROUNDDOWN(B1; 2)",
                "=ABRUNDEN(B1; 0)",
                "=INT(B1)",
                "=GANZZAHL(B1)",
                "=MOD(B1; C1)",
                "=REST(B1; C1)",
            ],
        )

        # FIND is case-sensitive and counts UTF-8 characters (not bytes)
        assert res['=FIND("Foo"; A1)'] == [4, "#VALUE!", "#VALUE!", "#VALUE!"]
        assert res['=FINDEN("foo"; A1)'] == ["#VALUE!", "#VALUE!", "#VALUE!", "#VALUE!"]
        assert res['=FIND("o"; A1; 6)'] == [6, 8, "#VALUE!", "#VALUE!"]

        # SEARCH is case-insensitive with * and ? wildcards
        assert res['=SEARCH("foo*r"; A1)'] == [4, "#VALUE!", "#VALUE!", "#VALUE!"]
        assert res['=SUCHEN("w?rld"; A1)'] == ["#VALUE!", 7, "#VALUE!", "#VALUE!"]

        # TEXTJOIN with ignore_empty TRUE vs FALSE
        assert res['=TEXTJOIN("-"; TRUE; A1; D1)'] == [
            "äöüFooBar-X",
            "Hello World",
            "Item_42_end-Z",
            "W",
        ]
        assert res['=TEXTVERKETTEN("|"; FALSE; A1:D1)'] == [
            "äöüFooBar|3.141|2|X",
            "Hello World|-3.2|3|",
            "Item_42_end|1.15|0|Z",
            "|abc|-3|W",
        ]

        # ISBLANK / ISNUMBER / ISERROR (errors do NOT leak out!)
        assert res["=ISBLANK(A1)"] == [False, False, False, True]
        assert res["=ISTLEER(D1)"] == [False, True, False, False]
        assert res["=ISNUMBER(B1)"] == [True, True, True, False]
        assert res["=ISTZAHL(B1)"] == [True, True, True, False]
        assert res["=ISERROR(B1/C1)"] == [False, False, True, True]
        assert res["=ISTFEHLER(B1/C1)"] == [False, False, True, True]

        # IFS / WENNS returns #N/A if no condition matches
        assert res['=IFS(A1=""; "empty"; C1=0; "zero"; C1>0; "pos")'] == [
            "pos",
            "pos",
            "zero",
            "empty",
        ]
        # Verify #N/A when no branch matches
        snap = engine.current_snapshot
        ov = engine._get_overlay_for(snap)
        assert evaluate_calc_formula('=WENNS(C1=999; "x")', snap, ov, engine._temp_store) == "#N/A"

        # Rounding: ROUNDUP (away from 0), ROUNDDOWN (toward 0), INT (toward -inf)
        assert res["=ROUNDUP(B1; 2)"] == [3.15, -3.2, 1.15, "#VALUE!"]
        assert res["=AUFRUNDEN(B1; 0)"] == [4, -4, 2, "#VALUE!"]
        assert res["=ROUNDDOWN(B1; 2)"] == [3.14, -3.2, 1.15, "#VALUE!"]
        assert res["=ABRUNDEN(B1; 0)"] == [3, -3, 1, "#VALUE!"]
        assert res["=INT(B1)"] == [3, -4, 1, "#VALUE!"]
        assert res["=GANZZAHL(B1)"] == [3, -4, 1, "#VALUE!"]

        # MOD / REST: Euclidean (divisor's sign), divisor 0 -> #DIV/0!
        assert res["=MOD(B1; C1)"][0] == pytest.approx(1.141)
        assert res["=MOD(B1; C1)"][1] == pytest.approx(2.8)
        assert res["=MOD(B1; C1)"][2] == "#DIV/0!"
        assert res["=MOD(B1; C1)"][3] == "#VALUE!"
        assert res["=REST(B1; C1)"] == res["=MOD(B1; C1)"]

        # Existing ANZAHL / ANZAHL2 CSV semantics must remain untouched
        assert evaluate_calc_formula("=ANZAHL(B:B)", snap, ov, engine._temp_store) == 3
        assert evaluate_calc_formula("=ANZAHL2(D:D)", snap, ov, engine._temp_store) == 3


def test_conditional_aggregates_criteria_operators_wildcards_and_filters(tmp_path: Path) -> None:
    """COUNTIF / SUMIF / AVERAGEIF support DE/EN names, operators, wildcards, filters & overlay."""
    csv_path = tmp_path / "sales.csv"
    csv_path.write_text(
        "city;amount;flag\n"
        "Berlin;10;1\n"
        "berlin;20;1\n"
        "Hamburg;30;1\n"
        "Bern;40;1\n"
        ";5;1\n"
        "Munich;50;0\n",
        encoding="utf-8",
    )

    with CsvEngine() as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        ov = engine._get_overlay_for(snap)
        ts = engine._temp_store

        # Case-insensitive exact match
        assert evaluate_calc_formula('=COUNTIF(A:A; "BERLIN")', snap, ov, ts) == 2
        assert evaluate_calc_formula('=ZÄHLENWENN(A:A; "berlin")', snap, ov, ts) == 2
        assert evaluate_calc_formula('=SUMIF(A:A; "berlin"; B:B)', snap, ov, ts) == 30
        assert evaluate_calc_formula('=SUMMEWENN(A:A; "berlin"; B:B)', snap, ov, ts) == 30
        assert evaluate_calc_formula('=AVERAGEIF(A:A; "berlin"; B:B)', snap, ov, ts) == 15
        assert evaluate_calc_formula('=MITTELWERTWENN(A:A; "berlin"; B:B)', snap, ov, ts) == 15

        # Operators & empty/non-empty
        assert evaluate_calc_formula('=COUNTIF(B:B; ">20")', snap, ov, ts) == 3
        assert evaluate_calc_formula('=COUNTIF(B:B; "<=20")', snap, ov, ts) == 3
        assert evaluate_calc_formula('=SUMIF(B:B; ">=30")', snap, ov, ts) == 120
        assert evaluate_calc_formula('=COUNTIF(A:A; "")', snap, ov, ts) == 1
        assert evaluate_calc_formula('=COUNTIF(A:A; "<>")', snap, ov, ts) == 5
        assert evaluate_calc_formula('=COUNTIF(A:A; "<>berlin")', snap, ov, ts) == 4

        # Wildcards * and ?
        assert evaluate_calc_formula('=COUNTIF(A:A; "ber*")', snap, ov, ts) == 3
        assert evaluate_calc_formula('=COUNTIF(A:A; "b?rn")', snap, ov, ts) == 1
        assert evaluate_calc_formula('=SUMMEWENN(A:A; "*burg"; B:B)', snap, ov, ts) == 30

        # AVERAGEIF with 0 matches -> #DIV/0!
        assert (
            evaluate_calc_formula('=MITTELWERTWENN(A:A; "Paris"; B:B)', snap, ov, ts) == "#DIV/0!"
        )

        # Parity for column-wide hash-aggregated formulas (including IF + COUNTIF combo)
        res = _assert_scalar_vector_parity(
            engine,
            [
                "=ZÄHLENWENN($A:$A; A1)",
                "=ZÄHLENWENN(A:A; A1)>1",
                '=WENN(ZÄHLENWENN($A:$A; A1)>1; "Dup"; "OK")',
                "=SUMMEWENN($A:$A; A1; $B:$B)",
                "=MITTELWERTWENN($A:$A; A1; $B:$B)",
            ],
        )
        assert res["=ZÄHLENWENN($A:$A; A1)"] == [2, 2, 1, 1, 1, 1]
        assert res["=ZÄHLENWENN(A:A; A1)>1"] == [True, True, False, False, False, False]
        assert res["=SUMMEWENN($A:$A; A1; $B:$B)"] == [30, 30, 30, 40, 5, 50]
        assert res["=MITTELWERTWENN($A:$A; A1; $B:$B)"] == [15, 15, 30, 40, 5, 50]

        # Filtered view + EditOverlay respected
        snap_f = engine.apply_filters_and_sort(
            filters=[FilterCondition(col_id=snap.columns[2].col_id, op="equals", value=1)],
            sorts=[],
        )
        assert snap_f.visible_rows == 5
        assert (
            evaluate_calc_formula(
                '=COUNTIF(B:B; ">20")', snap_f, engine._get_overlay_for(snap_f), ts
            )
            == 2
        )


def test_column_wide_countif_sumif_100k_rows_linear_performance(tmp_path: Path) -> None:
    """100,000-row column-wide ZÄHLENWENN & SUMMEWENN runs in O(N) (< 2s, no O(N^2) hang)."""
    n_rows = 100_000
    n_groups = 100  # Each group K00..K99 occurs exactly 1,000 times
    csv_path = tmp_path / "scale_100k.csv"
    with open(csv_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("grp;val\n")
        block = "".join(f"K{i % n_groups:02d};{(i % n_groups) + 1}\n" for i in range(1000))
        for _ in range(n_rows // 1000):
            fh.write(block)

    with CsvEngine() as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        assert snap.total_rows == n_rows

        t0 = time.perf_counter()
        snap_cnt = engine.apply_expression_column(
            target_col_name="dup_cnt",
            overwrite_col_id=None,
            expr_text="=ZÄHLENWENN($A:$A; A1)",
            mode="calc",
            only_visible=False,
        )
        elapsed_cnt = time.perf_counter() - t0

        t1 = time.perf_counter()
        snap_sum = engine.apply_expression_column(
            target_col_name="grp_sum",
            overwrite_col_id=None,
            expr_text="=SUMMEWENN($A:$A; A1; $B:$B)",
            mode="calc",
            only_visible=False,
        )
        elapsed_sum = time.perf_counter() - t1

        assert elapsed_cnt < 2.0, f"100k ZÄHLENWENN took too long: {elapsed_cnt:.2f}s"
        assert elapsed_sum < 2.0, f"100k SUMMEWENN took too long: {elapsed_sum:.2f}s"

        cnt_col_id = snap_cnt.columns[-1].col_id
        sum_col_id = snap_sum.columns[-1].col_id
        page0 = engine.fetch_page(0, 10)
        page_end = engine.fetch_page(n_rows - 10, 10)

        # Every key K00..K99 appears exactly 1,000 times
        assert page0[cnt_col_id] == [1000] * 10
        assert page_end[cnt_col_id] == [1000] * 10
        # For row i (group g = i % 100), value is g + 1, so group sum = 1000 * (g + 1)
        assert page0[sum_col_id] == [1000 * (i + 1) for i in range(10)]
        assert page_end[sum_col_id] == [1000 * ((i % 100) + 1) for i in range(n_rows - 10, n_rows)]


def test_python_calc_dialog_shows_calc_function_help(qtbot, tmp_path: Path) -> None:
    """PythonCalcDialog displays updated DE/EN Calc function reference when Calc mode is chosen."""
    csv_path = tmp_path / "ui.csv"
    csv_path.write_text("a;b\n1;2\n", encoding="utf-8")

    orig_lang = get_language()
    try:
        set_language("de")
        with CsvEngine() as engine:
            snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
            dlg = PythonCalcDialog(engine, snap.columns, initial_mode="calc")
            qtbot.addWidget(dlg)
            dlg.show()

            assert dlg.calc_help_label.isVisible()
            help_txt = dlg.calc_help_label.text()
            for token in ("ZÄHLENWENN", "SUMMEWENN", "KALENDERWOCHE", "WENNS", "TEXTVERKETTEN"):
                assert token in help_txt

            # Switching to polars mode hides the Calc-only reference box
            dlg.mode_combo.setCurrentIndex(0)
            assert not dlg.calc_help_label.isVisible()
    finally:
        set_language(orig_lang)
