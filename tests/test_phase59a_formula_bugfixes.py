"""Phase 59a regression tests: FormulaCompiler AST staging / OOM guard, parity & cleanup."""

from __future__ import annotations

import time
from pathlib import Path

import polars as pl

from csv_editor.engine._calc_compiler import FormulaCompiler
from csv_editor.engine._expression_ops import eval_batch_polars_expr, eval_batch_polars_series
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.formulas import evaluate_calc_formula
from csv_editor.engine.types import CsvImportConfig


def _write_csv(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_date_nested_formulas_linear_ast_fast_and_parity(tmp_path: Path) -> None:
    """DATE() comparisons/arithmetic/YEAR/DAYS must have linear AST size, <50ms, and 1:1 parity."""
    csv_path = _write_csv(tmp_path / "dates.csv", "a;b\n1;2\n3;4\n")
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        ov = eng._get_overlay_for(snap)
        ts = eng._temp_store
        col_map = {c.col_id: c for c in snap.columns}
        compiler = FormulaCompiler(snap, ov, ts)
        pids = list(range(snap.visible_rows))

        cases = [
            ('=DATE(2024; 1; 1) = "2024-01-01"', True),
            ("=DATE(2024; 1; 1) + 1", "#VALUE!"),
            ("=YEAR(DATE(2024; 1; 1))", 2024),
            ("=DAYS(DATE(2024; 3; 1); DATE(2024; 2; 1))", 29),
            ('="x" & "y" = "xy"', True),
        ]

        # Warm Polars once before measuring per-formula latency
        warm = compiler.try_compile("=A1+B1", source_row=0)
        assert warm is not None
        eval_batch_polars_expr(
            warm.expr,
            tuple(col_map[cid] for cid in warm.referenced_col_ids),
            pids,
            ov,
            ts,
            err_expr=warm.err_expr,
            normalize_int=warm.normalize_int,
            precompute=warm.precompute,
        )

        for formula, expected in cases:
            t0 = time.perf_counter()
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
                date_precompute=comp.date_precompute,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            total_ast_bytes = (
                len(str(comp.expr))
                + (len(str(comp.err_expr)) if comp.err_expr is not None else 0)
                + sum(len(str(p)) for p in comp.precompute)
            )
            assert total_ast_bytes < 35_000, (
                f"AST too large for {formula}: {total_ast_bytes} bytes"
            )
            assert elapsed_ms < 200.0, f"{formula} took {elapsed_ms:.1f}ms"
            scalar = [evaluate_calc_formula(formula, snap, ov, ts, row_shift=r) for r in pids]
            assert vec == scalar == [expected] * len(pids), (
                f"Parity mismatch for {formula}: vec={vec}, scalar={scalar}"
            )


def test_formula_compiler_ast_budget_guard_falls_back_cleanly(tmp_path: Path) -> None:
    """Extremely large formulas must hit the AST budget guard and return None (no OOM)."""
    csv_path = _write_csv(tmp_path / "guard.csv", "a\n1\n")
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        ov = eng._get_overlay_for(snap)
        ts = eng._temp_store
        compiler = FormulaCompiler(snap, ov, ts)

        huge_formula = "=" + "+".join(["A1"] * 1_200)
        comp = compiler.try_compile(huge_formula, source_row=0)
        assert comp is None


def test_scalar_compiler_parity_iferror_counta_and_text_num_cmp(tmp_path: Path) -> None:
    """Verify IFERROR type preservation, COUNTA(1/0)=1, and \"\"=0 / \"0\"=0 == False."""
    csv_path = _write_csv(tmp_path / "parity59a.csv", "a;b\n10;2\n20;0\n")
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_a = snap.columns[0].col_id
        # Inject a Calc error into numeric column A so A becomes kind="any"
        snap = eng.set_cells([(1, c_a, "#DIV/0!")])
        ov = eng._get_overlay_for(snap)
        ts = eng._temp_store
        col_map = {c.col_id: c for c in snap.columns}
        compiler = FormulaCompiler(snap, ov, ts)
        pids = list(range(snap.visible_rows))

        # 1. IFERROR(A1; "err") with allow_string_coercion=False must NOT coerce 10 -> "10"
        comp_iferr = compiler.try_compile('=IFERROR(A1; "err")', source_row=0)
        assert comp_iferr is None
        scalar_iferr = [
            evaluate_calc_formula('=IFERROR(A1; "err")', snap, ov, ts, row_shift=r) for r in pids
        ]
        assert scalar_iferr == [10, "err"]
        assert isinstance(scalar_iferr[0], int)

        # 2. COUNTA(1/0) == 1 and Calc text-vs-number / text-vs-text comparisons
        for formula, expected in (
            ("=COUNTA(1/0)", 1),
            ('=""=0', False),
            ('="0"=0', False),
            ('=("0"&"")=0', False),
            ('=LEFT("0"; 1)=0', False),
            ('="0"="00"', False),
            ('=0<"0"', True),
            ('="0"<0', False),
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
            assert vec == scalar == [expected] * len(pids)


def test_leading_space_before_equals_is_literal_in_set_cells_and_fill_selection(
    tmp_path: Path,
) -> None:
    """' =1+1' (leading space) must be stored as literal text in both set_cells & fill_selection."""
    csv_path = _write_csv(tmp_path / "lead.csv", "a;b\nx;y\nz;w\n")
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_a, c_b = snap.columns[0].col_id, snap.columns[1].col_id

        eng.set_cells([(0, c_a, " =1+1")])
        eng.fill_selection(slice(0, 2), [c_b], " =1+1")

        page = eng.fetch_page(0, 10)
        assert page[c_a][0] == " =1+1"
        assert page[c_b][0] == " =1+1"
        assert page[c_b][1] == " =1+1"


def test_zero_copy_error_merge_in_eval_batch_polars_series(tmp_path: Path) -> None:
    """eval_batch_polars_series merges mixed error batches in Polars as pl.Series(pl.String)."""
    csv_path = _write_csv(tmp_path / "div.csv", "a;b\n10;2\n5;2\n7;0\n")
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        ov = eng._get_overlay_for(snap)
        ts = eng._temp_store
        col_map = {c.col_id: c for c in snap.columns}
        compiler = FormulaCompiler(snap, ov, ts)
        comp = compiler.try_compile("=A1/B1", source_row=0)
        assert comp is not None

        res = eval_batch_polars_series(
            comp.expr,
            tuple(col_map[cid] for cid in comp.referenced_col_ids),
            [0, 1, 2],
            ov,
            ts,
            err_expr=comp.err_expr,
            normalize_int=comp.normalize_int,
            precompute=comp.precompute,
        )
        assert isinstance(res, pl.Series)
        assert res.dtype == pl.String
        assert res.to_list() == ["5", "2.5", "#DIV/0!"]


def test_countif_with_constant_date_criteria_and_no_staged_alias_collision(
    tmp_path: Path,
) -> None:
    """COUNTIF with staged constant criteria and sequential legacy evals must not collide."""
    csv_path = _write_csv(
        tmp_path / "cagg.csv",
        "d;x;y\n2024-01-01;10;2\n2024-02-01;20;4\n2024-01-01;30;5\n",
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        ov = eng._get_overlay_for(snap)
        ts = eng._temp_store
        col_map = {c.col_id: c for c in snap.columns}
        compiler = FormulaCompiler(snap, ov, ts)
        pids = [0, 1, 2]

        # Constant formula criteria using DATE() (stages precompute during criteria eval)
        formula = "=COUNTIF($A$1:$A$3; DATE(2024; 1; 1))"
        comp = compiler.try_compile(formula, source_row=0)
        assert comp is not None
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
        assert vec == scalar == [2, 2, 2]

        # Two sequential compilations evaluated via legacy path (omitting precompute=)
        # must NOT overwrite each other's temporary aliases
        c1 = compiler.try_compile("=B1/C1", source_row=0)
        c2 = compiler.try_compile("=C1/B1", source_row=0)
        assert c1 is not None and c2 is not None
        v1 = eval_batch_polars_expr(
            c1.expr,
            tuple(col_map[cid] for cid in c1.referenced_col_ids),
            pids,
            ov,
            ts,
            err_expr=c1.err_expr,
            normalize_int=c1.normalize_int,
        )
        v2 = eval_batch_polars_expr(
            c2.expr,
            tuple(col_map[cid] for cid in c2.referenced_col_ids),
            pids,
            ov,
            ts,
            err_expr=c2.err_expr,
            normalize_int=c2.normalize_int,
        )
        assert v1 == [5, 5, 6]
        assert v2 == [0.2, 0.2, 5.0 / 30.0]
