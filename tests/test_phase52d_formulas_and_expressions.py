"""Phase 52d regression tests: formulas, compiler, Python/Polars eval, DoS guards & recalc."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pyarrow as pa
import pytest

from csv_editor.engine import _expression_ops, _formula_agg, _formula_recalc, calc_parser, formulas
from csv_editor.engine._calc_compiler import FormulaCompiler
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.exporter import read_columns_for_physical_ids
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import ColumnRef, CsvImportConfig, TableSnapshot


def _make_typed_snapshot(
    store: TempStore,
    columns_data: list[tuple[str, str, pa.DataType, list[object]]],
) -> TableSnapshot:
    ipc_path = store.next_path("base")
    schema = pa.schema([pa.field(cid, dt) for cid, _name, dt, _vals in columns_data])
    arrays = [pa.array(vals, type=dt) for _cid, _name, dt, vals in columns_data]
    n_rows = len(columns_data[0][3]) if columns_data else 0
    with store.create_writer(ipc_path, schema) as w:
        w.write_batch(pa.RecordBatch.from_arrays(arrays, schema=schema))

    def _pl_dt(dt: pa.DataType) -> pl.DataType:
        if pa.types.is_int64(dt):
            return pl.Int64()
        if pa.types.is_float64(dt):
            return pl.Float64()
        if pa.types.is_boolean(dt):
            return pl.Boolean()
        return pl.String()

    col_refs = tuple(
        ColumnRef(cid, name, ipc_path, cid, _pl_dt(dt))
        for cid, name, dt, _vals in columns_data
    )
    return TableSnapshot(
        description="test",
        physical_row_count=n_rows,
        columns=col_refs,
        base_row_ids_path=None,
        total_rows=n_rows,
        view_row_ids_path=None,
        visible_rows=n_rows,
    )


# ---------------------------------------------------------------------------
# 1. Nested COUNTIF / SUMIF / AVERAGEIF (normal + legacy auto-resolve)
# ---------------------------------------------------------------------------


def test_nested_countif_and_sumif_normal_and_legacy_auto_resolve(tmp_path: Path) -> None:
    with TempStore(temp_root=tmp_path / "tmp") as store:
        # A: ["x", "x", "y", "z"] -> COUNTIF($A:$A; A1) = [2, 2, 1, 1]
        # B: [2, 1, 2, 2]         -> COUNTIF($B:$B; COUNTIF($A:$A; A1)) = [3, 3, 1, 1]
        # C: [10, 20, 30, 40]     -> SUMIF($B:$B; COUNTIF($A:$A; A1); $C:$C) = [80, 80, 20, 20]
        snap = _make_typed_snapshot(
            store,
            [
                ("c0", "key", pa.string(), ["x", "x", "y", "z"]),
                ("c1", "bucket", pa.int64(), [2, 1, 2, 2]),
                ("c2", "amt", pa.int64(), [10, 20, 30, 40]),
            ],
        )
        ov = EditOverlay()
        col_map = {c.col_id: c for c in snap.columns}

        for formula, expected in (
            ("=COUNTIF($B:$B; COUNTIF($A:$A; A1))", [3, 3, 1, 1]),
            ("=SUMIF($B:$B; COUNTIF($A:$A; A1); $C:$C)", [80, 80, 20, 20]),
        ):
            # 1. Preview (uses compiled + preview_pids)
            prev = _expression_ops.preview_expression_op(
                snap, formula, "calc", None, 4, ov, store
            )
            assert [after for _, after in prev] == expected

            # 2. Apply column op
            new_cols, new_ov = _expression_ops.apply_expression_column_op(
                snap, "res", None, formula, "calc", False, ov, store
            )
            out = read_columns_for_physical_ids(
                (new_cols[-1],), range(4), store, overlay=new_ov
            )[new_cols[-1].col_id]
            assert out == expected

            # 3. Legacy auto-resolve path (no precompute/cond_agg_lookups forwarded)
            compiler = FormulaCompiler(snap, ov, store)
            compiled = compiler.try_compile(formula, source_row=0)
            assert compiled is not None
            try:
                ref_cols = tuple(col_map[cid] for cid in compiled.referenced_col_ids)
                legacy_vals = _expression_ops.eval_batch_polars_expr(
                    compiled.expr,
                    ref_cols,
                    range(4),
                    ov,
                    store,
                    err_expr=compiled.err_expr,
                    normalize_int=compiled.normalize_int,
                )
                assert legacy_vals == expected
            finally:
                compiled.close()


# ---------------------------------------------------------------------------
# 2. Date functions & DATE() with "inf", "nan", "999999999999", 1e20
# ---------------------------------------------------------------------------


def test_date_functions_and_date_ctor_handle_inf_nan_and_huge_numbers(tmp_path: Path) -> None:
    with TempStore(temp_root=tmp_path / "tmp") as store:
        snap = _make_typed_snapshot(
            store,
            [
                ("c0", "s_date", pa.string(), ["inf", "nan", "999999999999", "2024-03-15"]),
                (
                    "c1",
                    "f_date",
                    pa.float64(),
                    [float("inf"), float("nan"), 1e20, 45366.0],
                ),
                ("c2", "yr", pa.float64(), [float("inf"), float("nan"), 1e20, 2024.0]),
                ("c3", "mo", pa.float64(), [1.0, 1.0, 999999999999.0, 3.0]),
                ("c4", "dy", pa.float64(), [1.0, 1.0, 1.0, 15.0]),
            ],
        )
        ov = EditOverlay()

        # String column with "inf", "nan", "999999999999" -> #VALUE!, valid row -> 2024 / 3 / 15
        for f, valid_val in (
            ("=YEAR(A1)", 2024),
            ("=MONTH(A1)", 3),
            ("=DAY(A1)", 15),
            ("=YEAR(B1)", 2024),
            ("=MONTH(B1)", 3),
            ("=DAY(B1)", 15),
        ):
            prev = _expression_ops.preview_expression_op(snap, f, "calc", None, 4, ov, store)
            assert [after for _, after in prev] == ["#VALUE!", "#VALUE!", "#VALUE!", valid_val]

        # DATE(C1; D1; E1) with inf, nan, 1e20 -> #NUM! (never InvalidOperationError)
        prev_date = _expression_ops.preview_expression_op(
            snap, "=DATE(C1; D1; E1)", "calc", None, 4, ov, store
        )
        assert [after for _, after in prev_date] == ["#NUM!", "#NUM!", "#NUM!", "2024-03-15"]


# ---------------------------------------------------------------------------
# 3. Overflow -> #NUM! in range aggregates, horizontal SUM/AVG, and SUMIF
# ---------------------------------------------------------------------------


def test_overflow_returns_num_error_in_range_horizontal_and_sumif(tmp_path: Path) -> None:
    with TempStore(temp_root=tmp_path / "tmp") as store:
        snap = _make_typed_snapshot(
            store,
            [
                ("c0", "tag", pa.string(), ["x", "x"]),
                ("c1", "v1", pa.float64(), [1e308, 1e308]),
                ("c2", "v2", pa.float64(), [1e308, 1e308]),
            ],
        )
        ov = EditOverlay()

        for f in (
            "=SUM($B$1:$B$2)",
            "=AVG($B$1:$B$2)",
            "=SUM(B1; C1)",
            "=AVG(B1; C1)",
            '=SUMIF($A$1:$A$2; "x"; $B$1:$B$2)',
            "=SUMIF($A:$A; A1; $B:$B)",
        ):
            # Scalar path
            sc = formulas.evaluate_calc_formula(f, snap, ov, store, row_shift=0)
            assert sc == "#NUM!", f"Scalar {f} returned {sc!r}"
            # Vectorized compiler path
            prev = _expression_ops.preview_expression_op(snap, f, "calc", None, 2, ov, store)
            assert [after for _, after in prev] == ["#NUM!", "#NUM!"], f"Vec {f} returned {prev!r}"


# ---------------------------------------------------------------------------
# 4. Boolean-Null comparisons & COUNTIF/SUMIF/AVERAGEIF for TRUE/WAHR/FALSE/FALSCH
# ---------------------------------------------------------------------------


def test_boolean_null_comparisons_and_cond_agg_bool_parity(tmp_path: Path) -> None:
    with TempStore(temp_root=tmp_path / "tmp") as store:
        snap = _make_typed_snapshot(
            store,
            [
                ("c0", "flag_b", pa.bool_(), [True, False, None]),
                ("c1", "flag_s", pa.string(), ["TRUE", "WAHR", "FALSCH"]),
                ("c2", "val", pa.int64(), [10, 20, 30]),
                ("c3", "crit", pa.string(), ["WAHR", "FALSE", "TRUE"]),
            ],
        )
        ov = EditOverlay()

        # Boolean-Null comparison parity: scalar vs compiled
        for f, expected in (
            ("=A1<>TRUE", [False, True, True]),
            ("=A1=TRUE", [True, False, False]),
            ("=A1=FALSE", [False, True, False]),
            ("=A1<>FALSE", [True, False, True]),
        ):
            sc = [formulas.evaluate_calc_formula(f, snap, ov, store, row_shift=r) for r in range(3)]
            prev = [
                after
                for _, after in _expression_ops.preview_expression_op(
                    snap, f, "calc", None, 3, ov, store
                )
            ]
            assert sc == expected, f"Scalar mismatch for {f}: {sc!r}"
            assert prev == expected, f"Compiled mismatch for {f}: {prev!r}"

        # Constant COUNTIF/SUMIF/AVERAGEIF with "TRUE"/"WAHR"/"FALSE"/"FALSCH"
        for f, expected_val in (
            ('=COUNTIF($A$1:$A$3; "TRUE")', 1),
            ('=COUNTIF($A$1:$A$3; "WAHR")', 1),
            ('=COUNTIF($A$1:$A$3; "FALSCH")', 1),
            ('=COUNTIF($A$1:$A$3; "<>TRUE")', 2),
            ('=COUNTIF($B$1:$B$3; "TRUE")', 2),
            ('=COUNTIF($B$1:$B$3; "WAHR")', 2),
            ('=COUNTIF($B$1:$B$3; "FALSE")', 1),
            ('=SUMIF($B$1:$B$3; "WAHR"; $C$1:$C$3)', 30),
            ('=AVERAGEIF($B$1:$B$3; "TRUE"; $C$1:$C$3)', 15),
        ):
            sc = formulas.evaluate_calc_formula(f, snap, ov, store, row_shift=0)
            prev = _expression_ops.preview_expression_op(snap, f, "calc", None, 1, ov, store)
            assert sc == expected_val, f"Scalar {f}: {sc!r} != {expected_val!r}"
            assert prev[0][1] == expected_val, f"Compiled {f}: {prev[0][1]!r} != {expected_val!r}"

        # Hash-lookup path matches constant path for "WAHR"/"FALSE"/"TRUE"
        prev_lk = [
            after
            for _, after in _expression_ops.preview_expression_op(
                snap, "=COUNTIF($B:$B; D1)", "calc", None, 3, ov, store
            )
        ]
        assert prev_lk == [2, 1, 2]


# ---------------------------------------------------------------------------
# 5. Python-3.11 comprehensions & `val`-binding on new column (overwrite_col_id=None)
# ---------------------------------------------------------------------------


def test_python_comprehensions_and_new_column_val_binding(tmp_path: Path) -> None:
    with TempStore(temp_root=tmp_path / "tmp") as store:
        snap = _make_typed_snapshot(
            store,
            [
                ("c0", "first", pa.string(), ["alpha", "beta"]),
                ("c1", "num", pa.int64(), [10, 20]),
            ],
        )
        ov = EditOverlay()

        # 1. Python comprehension referencing outer `B`, `val`, and `row`
        expr_comp = "sum([x + B for x in (1, 2)])"
        prev_c = _expression_ops.preview_expression_op(
            snap, expr_comp, "python", None, 2, ov, store
        )
        assert [after for _, after in prev_c] == [23, 43]
        new_cols_c, new_ov_c = _expression_ops.apply_expression_column_op(
            snap, "comp_out", None, expr_comp, "python", False, ov, store
        )
        assert read_columns_for_physical_ids(
            (new_cols_c[-1],), range(2), store, overlay=new_ov_c
        )[new_cols_c[-1].col_id] == [23, 43]

        # 2. `val` on new column (overwrite_col_id=None) must bind to columns[0] even when B appears
        expr_val = 'f"{B}:{val}"'
        prev_v = _expression_ops.preview_expression_op(
            snap, expr_val, "python", None, 2, ov, store
        )
        assert [after for _, after in prev_v] == ["10:alpha", "20:beta"]
        new_cols_v, new_ov_v = _expression_ops.apply_expression_column_op(
            snap, "val_out", None, expr_val, "python", False, ov, store
        )
        assert read_columns_for_physical_ids(
            (new_cols_v[-1],), range(2), store, overlay=new_ov_v
        )[new_cols_v[-1].col_id] == ["10:alpha", "20:beta"]


# ---------------------------------------------------------------------------
# 6. DoS limits (re, **, factorial, f-string, repeat_by, pad_start) & cum_sum/shift
# ---------------------------------------------------------------------------


def test_python_and_polars_dos_guards_and_stateful_block(tmp_path: Path) -> None:
    with TempStore(temp_root=tmp_path / "tmp") as store:
        snap = _make_typed_snapshot(
            store,
            [
                ("c0", "txt", pa.string(), ["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa!"]),
                ("c1", "n", pa.int64(), [10]),
            ],
        )
        ov = EditOverlay()

        # ReDoS nested quantifier blocked; safe regex allowed
        p_redos = _expression_ops.preview_expression_op(
            snap, 'bool(re.match("(a+)+$", A))', "python", None, 1, ov, store
        )
        assert p_redos[0][1] == "#FEHLER"
        p_ok_re = _expression_ops.preview_expression_op(
            snap, 'bool(re.match(r"^a+!$", A))', "python", None, 1, ov, store
        )
        assert p_ok_re[0][1] is True

        # Power & factorial DoS blocked; small values allowed
        p_pow = _expression_ops.preview_expression_op(
            snap, "2 ** 1000000", "python", None, 1, ov, store
        )
        assert p_pow[0][1] == "#FEHLER"
        p_pow_fn = _expression_ops.preview_expression_op(
            snap, "pow(2, 1000000)", "python", None, 1, ov, store
        )
        assert p_pow_fn[0][1] == "#FEHLER"
        p_pow_ok = _expression_ops.preview_expression_op(
            snap, "2 ** B", "python", None, 1, ov, store
        )
        assert p_pow_ok[0][1] == 1024

        p_fac = _expression_ops.preview_expression_op(
            snap, "math.factorial(100000)", "python", None, 1, ov, store
        )
        assert p_fac[0][1] == "#FEHLER"
        p_fac_ok = _expression_ops.preview_expression_op(
            snap, "math.factorial(5)", "python", None, 1, ov, store
        )
        assert p_fac_ok[0][1] == 120

        # f-string huge/dynamic padding rejected at AST validation; normal padding allowed
        with pytest.raises(ValueError):
            _expression_ops.validate_safe_expr_ast('f"{A:>1000000}"')
        with pytest.raises(ValueError):
            _expression_ops.validate_safe_expr_ast('f"{A:>{B}}"')
        p_f_ok = _expression_ops.preview_expression_op(
            snap, 'f"{B:>5}"', "python", None, 1, ov, store
        )
        assert p_f_ok[0][1] == "   10"

        # Polars DoS & batch-resetting stateful ops rejected; safe pad_start allowed
        for bad_pl in (
            'c("txt").repeat_by(1000000)',
            'c("txt").str.pad_start(1000000)',
            'c("txt").str.pad_start(c("n"))',
            'pl.cum_sum("n")',
            'c("n").cum_sum()',
            'c("n").shift(1)',
        ):
            with pytest.raises(ValueError):
                _expression_ops.build_polars_expr_from_text(bad_pl, snap.columns)

        ok_expr, _ = _expression_ops.build_polars_expr_from_text(
            'c("txt").str.pad_start(40)', snap.columns
        )
        assert isinstance(ok_expr, pl.Expr)


# ---------------------------------------------------------------------------
# 7. Low-priority fixes: ROUND(1e30;0), ROUND(1.004999999999999;2), recalc limit, shift ws
# ---------------------------------------------------------------------------


def test_round_large_and_bias_recalc_over_limit_shift_whitespace_and_dead_code(
    tmp_path: Path,
) -> None:
    with TempStore(temp_root=tmp_path / "tmp") as store:
        snap = _make_typed_snapshot(
            store,
            [
                (
                    "c0",
                    "x",
                    pa.float64(),
                    [1e30, 1.004999999999999, -1.004999999999999, 1.005],
                ),
            ],
        )
        ov = EditOverlay()

        # ROUND(1e30; 0) -> 1e30 (not #NUM!)
        assert formulas.evaluate_calc_formula("=ROUND(A1; 0)", snap, ov, store) == 1e30
        prev0 = _expression_ops.preview_expression_op(
            snap, "=ROUND(A1; 0)", "calc", None, 1, ov, store
        )
        assert prev0[0][1] == 1e30

        # ROUND(1.004999999999999; 2) -> 1.0 (not 1.01) in both scalar and compiled paths
        expected_r2 = [1e30, 1.0, -1.0, 1.01]
        sc_r2 = [
            formulas.evaluate_calc_formula("=ROUND(A1; 2)", snap, ov, store, row_shift=r)
            for r in range(4)
        ]
        vec_r2 = [
            after
            for _, after in _expression_ops.preview_expression_op(
                snap, "=ROUND(A1; 2)", "calc", None, 4, ov, store
            )
        ]
        assert sc_r2 == pytest.approx(expected_r2)
        assert vec_r2 == pytest.approx(expected_r2)

    # Leading whitespace in shift_calc_formula()
    assert calc_parser.shift_calc_formula("  =A1+B1", 2, 1) == "  =B3+C3"

    # Dead unbatched helper removed
    assert not hasattr(_formula_agg, "build_hash_lookup_conditional_agg")

    # changed_cells > auto_limit evaluates ALL direct changed formulas (including 2001..N)
    csv_path = tmp_path / "recalc_limit.csv"
    csv_path.write_text(
        "a;b\n" + "".join(f"{i};0\n" for i in range(1, 16)),
        encoding="utf-8",
    )
    with CsvEngine(temp_root=tmp_path / "recalc_tmp") as eng:
        eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        snap_r = eng.current_snapshot
        ov_r = eng._get_overlay_for(snap_r)
        cur_formulas = {"c1": {r: f"=A{r + 1}*2" for r in range(15)}}
        changed = [(1, r) for r in range(15)]
        res = _formula_recalc.recalculate_dependent_formulas(
            snap_r,
            ov_r,
            cur_formulas,
            eng._temp_store,
            changed_cells=changed,
            include_changed_formulas=True,
            auto_limit=5,
        )
        assert res.limit_exceeded is True
        assert res.recalculated_count == 15
        for r in range(15):
            assert res.overlay.get_cell("c1", r) == (r + 1) * 2
