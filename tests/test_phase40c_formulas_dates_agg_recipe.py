"""Phase 40c regression & performance tests:
- FormulaCompiler CSE/precompute staging, IF/IFERROR/IFS type semantics, COUNTA, AND/OR ranges
- calc_parser LRU caching, vectorized _aggregate_range, only_visible Polars mix, Python AST pushdown
- Adaptive short-circuit date parsing (dates.py & _formula_dates.py)
- numbers.py lazy staging & keep_text / >53-bit preservation, mojibake.py ASCII zero-copy skip
- _formula_agg.py OOC high-cardinality streaming left-join, isolated dynamic wildcard/operator keys,
  non-CellRefNode criteria (`">" & B1`), CancelToken
- RecipeRunner memory_mode/custom_budget_mb, filter/sort fusion, and Undo history cleanup
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from csv_editor.engine.calc_parser import parse_calc_formula, tokenize_calc_formula
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.dates import (
    build_parse_datetime_expr,
    convert_series_date_format,
    parse_datetime_series_adaptive,
)
from csv_editor.engine.formulas import (
    FormulaCompiler,
    _analyze_python_expr_columns,
    _validate_safe_expr_ast,
    eval_batch_polars_expr,
    evaluate_calc_formula,
)
from csv_editor.engine.mojibake import MojibakeRepairConfig, _char_stats
from csv_editor.engine.recipe import Recipe, RecipeRunner, RecipeStep
from csv_editor.engine.types import (
    CancelToken,
    ColumnTypeConversionConfig,
    CsvImportConfig,
    FilterCondition,
    OperationCancelledError,
)


def _write_csv(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Parser LRU cache, FormulaCompiler CSE/Precompute & IF/IFERROR/IFS
# ---------------------------------------------------------------------------


def test_calc_parser_lru_cache_returns_tuple_and_hits() -> None:
    tokenize_calc_formula.cache_clear()
    parse_calc_formula.cache_clear()

    f = '=WENN(A1>0; RUNDEN(A1*1,19; 2); "n/a")'
    t1 = tokenize_calc_formula(f)
    t2 = tokenize_calc_formula(f)
    assert isinstance(t1, tuple)
    assert t1 is t2
    assert tokenize_calc_formula.cache_info().hits >= 1

    a1 = parse_calc_formula(f)
    a2 = parse_calc_formula(f)
    assert a1 is a2
    assert parse_calc_formula.cache_info().hits >= 1


def test_formula_compiler_precompute_and_if_iferror_ifs_semantics(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "if_text.csv",
        "key;val;div\n"
        "x;10;2\n"
        "y;20;0\n"
        "x;;4\n"
        "z;5;2\n",
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        ov = eng._get_overlay_for(snap)
        ts = eng._temp_store
        col_map = {c.col_id: c for c in snap.columns}
        compiler = FormulaCompiler(snap, ov, ts)
        pids = list(range(snap.visible_rows))

        # 1. Precompute stages each referenced string column once for arithmetic/rounding
        comp_arith = compiler.try_compile("=B1+C1+B1", source_row=0)
        assert comp_arith is not None
        assert len(comp_arith.precompute) > 0
        pre_names = [e.meta.output_name() for e in comp_arith.precompute]
        assert len(pre_names) == len(set(pre_names))

        comp_rup = compiler.try_compile("=ROUNDUP(B1/C1; 2)", source_row=0)
        assert comp_rup is not None
        assert len(comp_rup.precompute) > 0

        # 2. "any" + "str" ALWAYS compiles even with allow_string_coercion=False
        f_if_any_str = '=IF(A1="x"; B1; "y")'
        comp_if = compiler.try_compile(f_if_any_str, source_row=0)
        assert comp_if is not None
        ref_cols = tuple(col_map[cid] for cid in comp_if.referenced_col_ids)
        vec_if = eval_batch_polars_expr(
            comp_if.expr,
            ref_cols,
            pids,
            ov,
            ts,
            err_expr=comp_if.err_expr,
            normalize_int=comp_if.normalize_int,
            precompute=comp_if.precompute,
        )
        scalar_if = [evaluate_calc_formula(f_if_any_str, snap, ov, ts, row_shift=r) for r in pids]
        assert vec_if == scalar_if
        assert vec_if == ["10", "y", "", "y"]

        # 3. "num" + "str" (e.g. IFERROR(B1/C1; "")) stays None for small overlay fills
        #    (allow_string_coercion=False) and compiles != None for bulk sidecar ops (=True)
        f_iferr = '=IFERROR(B1/C1; "")'
        assert compiler.try_compile(f_iferr, source_row=0, allow_string_coercion=False) is None
        comp_iferr = compiler.try_compile(f_iferr, source_row=0, allow_string_coercion=True)
        assert comp_iferr is not None
        ref_cols_ie = tuple(col_map[cid] for cid in comp_iferr.referenced_col_ids)
        vec_ie = eval_batch_polars_expr(
            comp_iferr.expr,
            ref_cols_ie,
            pids,
            ov,
            ts,
            err_expr=comp_iferr.err_expr,
            normalize_int=comp_iferr.normalize_int,
            precompute=comp_iferr.precompute,
        )
        assert vec_ie == ["5", "", "0", "2.5"]

        # 4. IFS with "any" + "str" and mixed "num" + "str"
        f_ifs_any = '=IFS(A1="x"; B1; TRUE; "fallback")'
        comp_ifs = compiler.try_compile(f_ifs_any, source_row=0)
        assert comp_ifs is not None
        vec_ifs = eval_batch_polars_expr(
            comp_ifs.expr,
            tuple(col_map[cid] for cid in comp_ifs.referenced_col_ids),
            pids,
            ov,
            ts,
            err_expr=comp_ifs.err_expr,
            normalize_int=comp_ifs.normalize_int,
            precompute=comp_ifs.precompute,
        )
        assert vec_ifs == ["10", "fallback", "", "fallback"]

        # 5. Small overlay auto_fill preserves exact mixed Python types (int/float + "")
        eng.insert_column(3, "small_out")
        c_small = eng.current_snapshot.columns[3].col_id
        eng.set_cells([(0, c_small, f_iferr)])
        eng.auto_fill(slice(0, 1), slice(1, 4), [c_small])
        page = eng.fetch_page(0, 4)[c_small]
        assert page[0] == 5 and isinstance(page[0], int)
        assert page[1] == ""
        assert page[2] == 0 and isinstance(page[2], int)
        assert page[3] == 2.5 and isinstance(page[3], float)

        # 6. Bulk apply_expression_column compiles & produces exact string values
        snap2 = eng.apply_expression_column("bulk_out", None, f_iferr, mode="calc")
        c_bulk = snap2.columns[-1].col_id
        assert eng.fetch_page(0, 4)[c_bulk] == ["5", "", "0", "2.5"]


def test_formula_compiler_counta_and_or_ranges_and_memoized_range_agg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = _write_csv(
        tmp_path / "ranges.csv",
        "a;b;c\n"
        "1;1;1\n"
        "1;0;\n"
        "txt;;\n"
        "2;3;4\n",
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        ov = eng._get_overlay_for(snap)
        ts = eng._temp_store
        col_map = {c.col_id: c for c in snap.columns}
        compiler = FormulaCompiler(snap, ov, ts)
        pids = list(range(snap.visible_rows))

        for formula in (
            "=COUNTA(A1:C1)",
            "=COUNTA($A$1:$C$4)",
            "=AND(A1:C1)",
            "=OR(A1:C1)",
            "=AND(A1:B1; C1<>\"\")",
        ):
            comp = compiler.try_compile(formula, source_row=0)
            assert comp is not None, f"Expected compiled formula for {formula}"
            vec = eval_batch_polars_expr(
                comp.expr,
                tuple(col_map[cid] for cid in comp.referenced_col_ids),
                pids,
                ov,
                ts,
                err_expr=comp.err_expr,
                normalize_int=comp.normalize_int,
                precompute=comp.precompute,
            )
            scalar = [evaluate_calc_formula(formula, snap, ov, ts, row_shift=r) for r in pids]
            assert vec == scalar, f"Parity mismatch for {formula}: {vec} != {scalar}"

        # Memoization of identical absolute range aggregates in try_compile
        import csv_editor.engine.formulas as fmod

        call_count = 0
        orig_agg = fmod._aggregate_range

        def _counting_agg(*args: Any, **kwargs: Any) -> Any:
            nonlocal call_count
            call_count += 1
            return orig_agg(*args, **kwargs)

        monkeypatch.setattr(fmod, "_aggregate_range", _counting_agg)
        comp_dup = compiler.try_compile("=SUM($A$1:$A$4) + SUM($A$1:$A$4)", source_row=0)
        assert comp_dup is not None
        assert call_count == 1


def test_only_visible_polars_mix_fallback_cancel_and_python_projection(tmp_path: Path) -> None:
    rows = ["k;a;b;c;d"] + [
        f"{'keep' if i % 2 == 0 else 'hide'};{i};{i * 10};x;y" for i in range(20)
    ]
    csv_path = _write_csv(tmp_path / "vis.csv", "\n".join(rows) + "\n")

    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        c_k, c_a, c_b, _c_c, _c_d = (c.col_id for c in snap.columns)

        # AST projection pushdown check for mode="python" (A=k, B=a, C=b)
        tree1 = _validate_safe_expr_ast('row["a"] * 2 + C')
        needed1, letters1, needs_row1, escapes1 = _analyze_python_expr_columns(
            tree1, snap.columns, c_a
        )
        assert {c.col_id for c in needed1} == {c_a, c_b}
        assert needs_row1 is True and escapes1 is False
        assert ("C", c_b) in letters1

        tree2 = _validate_safe_expr_ast("C + 1")
        needed2, _letters2, needs_row2, escapes2 = _analyze_python_expr_columns(
            tree2, snap.columns, c_a
        )
        assert {c.col_id for c in needed2} == {c_b}
        assert needs_row2 is False and escapes2 is False

        tree3 = _validate_safe_expr_ast("len(row)")
        needed3, _letters3, needs_row3, escapes3 = _analyze_python_expr_columns(
            tree3, snap.columns, c_a
        )
        assert len(needed3) == len(snap.columns)
        assert needs_row3 is True and escapes3 is True

        # Execute mode="python" with projection pushdown (a + b = i + 10*i)
        snap_py = eng.apply_expression_column("py_out", None, 'row["a"] + C', mode="python")
        c_py = snap_py.columns[-1].col_id
        assert eng.fetch_page(0, 5)[c_py] == [0, 11, 22, 33, 44]

        # only_visible=True overwrite preserves hidden rows via Polars mixing
        eng.apply_filters_and_sort([FilterCondition(col_id=c_k, op="equals", value="keep")], [])
        eng.apply_expression_column("a", c_a, "=B1 * 2", mode="calc", only_visible=True)
        eng.apply_filters_and_sort([], [])
        vals_a = eng.fetch_page(0, 6)[c_a]
        # Even rows ("keep") were overwritten with a*2; odd rows ("hide") stayed unchanged
        assert vals_a == [0, 1, 4, 3, 8, 5]

        # Row-by-row fallback (4-arg SUBSTITUTE & multi-row range SUM(B1:B2)) + CancelToken
        snap_fb = eng.apply_expression_column(
            "sub_fb", None, '=SUBSTITUTE(A1; "e"; "E"; 2)', mode="calc"
        )
        c_fb = snap_fb.columns[-1].col_id
        assert eng.fetch_page(0, 4)[c_fb] == ["keEp", "hide", "keEp", "hide"]

        snap_fb2 = eng.apply_expression_column("sum_2r", None, "=SUM(B1:B2)", mode="calc")
        c_fb2 = snap_fb2.columns[-1].col_id
        # vals_a = [0, 1, 4, 3, 8, 5] -> rolling 2-row sum: [1, 5, 7, 11]
        assert eng.fetch_page(0, 4)[c_fb2] == [1, 5, 7, 11]

        tok = CancelToken()
        tok.cancel()
        with pytest.raises(OperationCancelledError):
            eng.apply_expression_column(
                "cancelled", None, '=SUBSTITUTE(A1; "e"; "E"; 2)', mode="calc", cancel=tok
            )


# ---------------------------------------------------------------------------
# 2. Adaptive Short-Circuit Date Parsing (dates.py & _formula_dates.py)
# ---------------------------------------------------------------------------


def test_dates_adaptive_short_circuit_speed_and_parity(tmp_path: Path) -> None:
    # 65,536-row batch speed check (was ~1,197 ms; target < 30 ms, CI-safe bound < 200 ms)
    s_65k = pl.Series(
        "d",
        ["15.01.2024", "28.02.2025", "01.12.2023", "31.07.2022"] * 16_384,
        dtype=pl.String,
    )
    # Warm up Polars thread pool once
    convert_series_date_format(s_65k[:8], source_mode="auto_dmy", target_format="JJJJ-MM-TT")

    hint: list[str] = []
    t0 = time.perf_counter()
    out, changed = convert_series_date_format(
        s_65k, source_mode="auto_dmy", target_format="JJJJ-MM-TT", format_hint=hint
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert changed == 65_536
    assert out[:4].to_list() == ["2024-01-15", "2025-02-28", "2023-12-01", "2022-07-31"]
    assert hint == ["%d.%m.%Y"]
    assert elapsed_ms < 200.0, f"Adaptive date parsing too slow: {elapsed_ms:.1f} ms"

    # Strict parity with build_parse_datetime_expr across mixed formats + TZ + invalid
    mixed = pl.Series(
        "m",
        [
            "2024-03-15",
            "15.03.2024",
            "01/02/2024",  # ambiguous: must stay DMY (Feb 1) in auto_dmy!
            "12/31/2024",  # unambiguous MDY (Dec 31)
            "20240520",
            "2024-06-01T14:30:00+02:00",
            "2024-06-01T14:30:00.123456Z",
            "",
            None,
            "not-a-date",
        ],
        dtype=pl.String,
    )
    expected = (
        pl.DataFrame({"m": mixed})
        .select(build_parse_datetime_expr("m", "auto_dmy", normalize_tz=True).alias("dt"))["dt"]
        .to_list()
    )
    # Also test with an MDY hint from a previous batch — must NEVER flip "01/02/2024"!
    actual = parse_datetime_series_adaptive(
        mixed, "auto_dmy", normalize_tz=True, format_hint=["%m/%d/%Y"]
    ).to_list()
    assert actual == expected

    # Calc date formulas use date_precompute + adaptive short-circuit parser with full parity
    csv_path = _write_csv(
        tmp_path / "calc_dates.csv",
        "d1;d2\n"
        "15.01.2024;20.01.2024\n"
        "2024-03-01;2024-03-10\n"
        "45306;45311\n"
        "bad;2024-01-01\n",
    )
    with CsvEngine(temp_root=tmp_path / "tmp_d") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        ov = eng._get_overlay_for(snap)
        ts = eng._temp_store
        compiler = FormulaCompiler(snap, ov, ts)
        for f in ("=YEAR(A1)", "=DAYS(B1; A1)"):
            comp = compiler.try_compile(f, source_row=0)
            assert comp is not None
            assert len(comp.date_precompute) >= 1
            snap_out = eng.apply_expression_column("res", None, f, mode="calc")
            got = eng.fetch_page(0, 4)[snap_out.columns[-1].col_id]
            exp = [
                evaluate_calc_formula(f, snap, ov, ts, row_shift=r)
                for r in range(snap.visible_rows)
            ]
            assert [str(x) for x in got] == [str(x) for x in exp]


# ---------------------------------------------------------------------------
# 3. numbers.py lazy staging / keep_text / >53-bit & mojibake.py ASCII skip
# ---------------------------------------------------------------------------


def test_numbers_keep_text_and_over53bit_precision(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "nums.csv",
        "v;id_mix\n"
        "10;9007199254740993\n"
        "12,5;9007199254740995\n"
        "abc;1,5\n"
        "42;\n",
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        c_v, c_id = snap.columns[0].col_id, snap.columns[1].col_id

        eng.convert_column_type(
            ColumnTypeConversionConfig(
                col_ids=[c_v],
                target_type="number",
                decimal_separator="comma",
                on_unparsable="keep_text",
                in_place=True,
            )
        )
        assert eng.fetch_page(0, 4)[c_v] == ["10", "12.5", "abc", "42"]

        # >53-bit integer + float must widen to String without Float64 precision loss!
        snap3 = eng.convert_column_type(
            ColumnTypeConversionConfig(
                col_ids=[c_id],
                target_type="number",
                decimal_separator="comma",
                on_unparsable="null",
                in_place=True,
            )
        )
        assert snap3.columns[1].dtype == pl.String
        assert eng.fetch_page(0, 4)[c_id] == [
            "9007199254740993",
            "9007199254740995",
            "1.5",
            None,
        ]


def test_mojibake_ascii_zero_copy_skip_and_sparse_repair(tmp_path: Path) -> None:
    # Verify _char_stats regex pre-filter matches exact counts
    exp, unexp, ctrl = _char_stats("Hello\tWorld\x01äÃ\ufffd", frozenset("äöüß"))
    assert (exp, unexp, ctrl) == (1, 2, 2)

    csv_path = _write_csv(
        tmp_path / "moji.csv",
        "pure_ascii;mixed\n"
        "Berlin;MÃ¼nchen\n"
        "Hamburg;KÃ¶ln\n"
        "Bremen;Berlin\n"
        "Bonn;MÃ¼nchen\n",
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        c_ascii, c_mixed = snap.columns[0].col_id, snap.columns[1].col_id

        # Pure ASCII column -> 0 changes via zero-copy pass-through
        eng.apply_mojibake_repair(
            MojibakeRepairConfig(
                col_ids=[c_ascii], encode_as="cp1252", decode_as="utf-8", in_place=True
            )
        )
        assert eng.fetch_page(0, 4)[c_ascii] == ["Berlin", "Hamburg", "Bremen", "Bonn"]

        # Sparse non-ASCII column -> repairs only hits with memoization
        eng.apply_mojibake_repair(
            MojibakeRepairConfig(
                col_ids=[c_mixed], encode_as="cp1252", decode_as="utf-8", in_place=True
            )
        )
        assert eng.fetch_page(0, 4)[c_mixed] == ["München", "Köln", "Berlin", "München"]


# ---------------------------------------------------------------------------
# 4. COUNTIF / SUMIF / AVERAGEIF: OOC high-cardinality & isolated dynamic keys
# ---------------------------------------------------------------------------


def test_cond_agg_high_cardinality_ooc_and_cleanup(tmp_path: Path) -> None:
    n = 1_500
    lines = ["k;v"] + [f"uuid_{i % 750:05d};{(i % 10) + 1}" for i in range(n)]
    csv_path = _write_csv(tmp_path / "hc.csv", "\n".join(lines) + "\n")

    with CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        ov = eng._get_overlay_for(snap)
        ts = eng._temp_store
        col_map = {c.col_id: c for c in snap.columns}
        compiler = FormulaCompiler(snap, ov, ts)

        for formula, expected_row0 in (
            ("=COUNTIF($A:$A; A1)", 2),
            ("=SUMIF($A:$A; A1; $B:$B)", 2),
            ("=AVERAGEIF($A:$A; A1; $B:$B)", 1),
        ):
            # Force OOC spill via tiny max_cond_agg_ram_bytes
            comp = compiler.try_compile(formula, source_row=0, max_cond_agg_ram_bytes=256)
            assert comp is not None
            assert len(comp.cond_agg_lookups) == 1
            lk = comp.cond_agg_lookups[0]
            assert lk.is_ooc is True
            scratch_path = lk.agg_ipc_path
            assert scratch_path is not None and scratch_path.exists()

            try:
                vals = eval_batch_polars_expr(
                    comp.expr,
                    tuple(col_map[cid] for cid in comp.referenced_col_ids),
                    range(n),
                    ov,
                    ts,
                    err_expr=comp.err_expr,
                    normalize_int=comp.normalize_int,
                    precompute=comp.precompute,
                    cond_agg_lookups=comp.cond_agg_lookups,
                )
                assert len(vals) == n
                assert vals[0] == expected_row0
                assert vals[750] == expected_row0
            finally:
                comp.close()
            assert not scratch_path.exists()


def test_cond_agg_isolated_dynamic_wildcards_and_expr_criteria(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "dyn_crit.csv",
        "item;num;crit\n"
        "Berlin;10;Berlin\n"
        "Bern;20;*ber*\n"
        "Munich;30;>15\n"
        "Berlin;40;10\n"
        "Hamburg;50;<>Berlin\n",
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        ov = eng._get_overlay_for(snap)
        ts = eng._temp_store
        compiler = FormulaCompiler(snap, ov, ts)

        # 1. Sparse wildcard/operator cells in C must NOT abort compilation to O(N^2)!
        f_dyn_col = "=COUNTIF($A:$A; C1)"
        comp1 = compiler.try_compile(f_dyn_col, source_row=0)
        assert comp1 is not None
        try:
            snap1 = eng.apply_expression_column("cnt_dyn", None, f_dyn_col, mode="calc")
            got1 = eng.fetch_page(0, 5)[snap1.columns[-1].col_id]
        finally:
            comp1.close()
        exp1 = [evaluate_calc_formula(f_dyn_col, snap, ov, ts, row_shift=r) for r in range(5)]
        assert got1 == exp1
        assert got1 == [2, 3, 0, 0, 3]

        # 2. Non-CellRefNode dynamic expression criteria `=COUNTIF($B:$B; ">" & B1)`
        #    must compile and return exact counts (never silently 0!)
        f_expr_crit = '=COUNTIF($B:$B; ">" & B1)'
        comp2 = compiler.try_compile(f_expr_crit, source_row=0)
        assert comp2 is not None
        try:
            snap2 = eng.apply_expression_column("cnt_gt", None, f_expr_crit, mode="calc")
            got2 = eng.fetch_page(0, 5)[snap2.columns[-1].col_id]
        finally:
            comp2.close()
        exp2 = [evaluate_calc_formula(f_expr_crit, snap, ov, ts, row_shift=r) for r in range(5)]
        assert got2 == exp2
        assert got2 == [4, 3, 2, 1, 0]

        # 3. Constant expression criteria `=COUNTIF($B:$B; ">" & 20)` -> Case 1 single pass
        f_const_expr = '=COUNTIF($B:$B; ">" & 20)'
        comp3 = compiler.try_compile(f_const_expr, source_row=0)
        assert comp3 is not None
        assert len(comp3.cond_agg_lookups) == 0
        snap3 = eng.apply_expression_column("cnt_const", None, f_const_expr, mode="calc")
        assert eng.fetch_page(0, 5)[snap3.columns[-1].col_id] == [3, 3, 3, 3, 3]


# ---------------------------------------------------------------------------
# 5. RecipeRunner: memory_mode, filter+sort fusion, and history cleanup
# ---------------------------------------------------------------------------


def test_recipe_runner_fusion_memory_mode_and_history_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_csv = _write_csv(
        tmp_path / "in.csv",
        "city;val\n"
        "  Berlin ;30\n"
        "Munich;10\n"
        "  Berlin ;5\n"
        "Hamburg;20\n",
    )
    out_csv = tmp_path / "out.csv"

    steps = (
        RecipeStep(kind="trim", params={"cols": ["city"], "mode": "trim"}, label="Trim"),
        RecipeStep(
            kind="filter",
            params={"filters": [{"col": "city", "op": "equals", "value": "Berlin"}]},
            label="Filter Berlin",
        ),
        RecipeStep(
            kind="sort",
            params={"sorts": [{"col": "val", "descending": False}]},
            label="Sort val",
        ),
        RecipeStep(
            kind="find_replace",
            params={"query": "Berlin", "replacement": "BER", "cols": ["city"]},
            label="Replace",
        ),
    )
    # Unit-check consecutive filter+sort grouping
    groups = RecipeRunner._fuse_active_steps(list(steps))
    assert len(groups) == 3
    assert [s.kind for s in groups[1]] == ["filter", "sort"]

    # Track calls to CsvEngine.apply_filters_and_sort & Undo stack size during run
    apply_fs_calls = 0
    max_undo_len = 0
    orig_apply_fs = CsvEngine.apply_filters_and_sort
    orig_push = CsvEngine._push_snapshot

    def _spy_apply_fs(self: CsvEngine, *args: Any, **kwargs: Any) -> Any:
        nonlocal apply_fs_calls
        apply_fs_calls += 1
        return orig_apply_fs(self, *args, **kwargs)

    def _spy_push(self: CsvEngine, *args: Any, **kwargs: Any) -> Any:
        nonlocal max_undo_len
        res = orig_push(self, *args, **kwargs)
        max_undo_len = max(max_undo_len, len(self._undo_stack))
        return res

    monkeypatch.setattr(CsvEngine, "apply_filters_and_sort", _spy_apply_fs)
    monkeypatch.setattr(CsvEngine, "_push_snapshot", _spy_push)

    recipe = Recipe(
        name="Phase40c Fusion",
        import_config={"delimiter": ";", "encoding": "utf-8", "all_as_text": False},
        steps=steps,
        export_config={
            "delimiter": ";",
            "encoding": "utf-8",
            "line_terminator": "\n",
            "only_visible": True,
        },
    )
    res_path = RecipeRunner.run(
        recipe=recipe,
        input_path=in_csv,
        output_path=out_csv,
        temp_root=tmp_path / "rec_tmp",
        memory_mode="auto",
        custom_budget_mb=64,
    )
    assert res_path == out_csv
    assert apply_fs_calls == 1, f"Expected fused single filter+sort pass, got {apply_fs_calls}"
    assert max_undo_len == 0, f"Expected empty Undo stack in RecipeRunner, got {max_undo_len}"
    assert out_csv.read_text(encoding="utf-8").splitlines() == [
        "city;val",
        "BER;5",
        "BER;30",
    ]
