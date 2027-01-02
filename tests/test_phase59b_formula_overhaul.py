"""Phase 59b regression tests: cell-formula removal, strict per-row semantics,
unfiltered whole-column parity, true O(N) OOC join, error_policy & schema stability,
and backwards-compatible Recipe migration.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pyarrow as pa
import pytest

from csv_editor.engine import _expression_ops, _formula_agg, formulas
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.recipe import (
    Recipe,
    RecipeRunner,
    RecipeStep,
)
from csv_editor.engine.types import (
    BATCH_SIZE,
    CancelToken,
    ColumnRef,
    CsvExportConfig,
    CsvImportConfig,
    ExpressionRunStats,
    FilterCondition,
    ImportDiagnostics,
    OperationCancelledError,
    TableSnapshot,
)
from csv_editor.engine.user_config import UserConfig, load_user_config


def _write_csv(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _make_multibatch_engine(
    tmp_path: Path,
    columns_spec: list[tuple[str, str, pa.DataType, list[object]]],
    *,
    memory_mode: str = "eco",
) -> CsvEngine:
    engine = CsvEngine(temp_root=tmp_path / "tmp", memory_mode=memory_mode)
    n_rows = len(columns_spec[0][3])
    ipc_path = engine._temp_store.next_path("base")
    schema = pa.schema([pa.field(cid, dt) for cid, _name, dt, _vals in columns_spec])
    with engine._temp_store.create_writer(ipc_path, schema) as writer:
        pos = 0
        while pos < n_rows:
            take = min(BATCH_SIZE, n_rows - pos)
            arrays = [
                pa.array(vals[pos : pos + take], type=dt)
                for _cid, _name, dt, vals in columns_spec
            ]
            writer.write_batch(pa.RecordBatch.from_arrays(arrays, schema=schema))
            pos += take

    def _pl_dt(dt: pa.DataType) -> pl.DataType:
        if pa.types.is_int64(dt):
            return pl.Int64()
        if pa.types.is_float64(dt):
            return pl.Float64()
        if pa.types.is_boolean(dt):
            return pl.Boolean()
        return pl.String()

    cols = tuple(
        ColumnRef(cid, name, ipc_path, cid, _pl_dt(dt))
        for cid, name, dt, _vals in columns_spec
    )
    snap = TableSnapshot(
        description="synthetic",
        physical_row_count=n_rows,
        columns=cols,
        base_row_ids_path=None,
        total_rows=n_rows,
        view_row_ids_path=None,
        visible_rows=n_rows,
    )
    engine._push_snapshot(snap)
    return engine


# ---------------------------------------------------------------------------
# 1. Complete Removal of Stored Cell Formulas & F9 Recalc Subsystem
# ---------------------------------------------------------------------------


def test_cell_formulas_and_recalc_fully_removed_and_legacy_config_tolerant(
    tmp_path: Path,
) -> None:
    """Stored cell formulas & F9 recalc are gone; '=...' is literal text; old config loads."""
    # _formula_recalc module is gone
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("csv_editor.engine._formula_recalc")

    # ExportConfig.sanitize_formulas & ImportDiagnostics.formula_error_cell_count preserved
    assert hasattr(CsvExportConfig(path=tmp_path / "x.csv"), "sanitize_formulas")
    assert hasattr(ImportDiagnostics(), "formula_error_cell_count")

    # Legacy config.json with formula_manual_recalc_notice_shown loads cleanly
    cfg_path = tmp_path / "old_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "export_delimiter": ",",
                "formula_manual_recalc_notice_shown": True,
                "enable_python_code_expressions": False,
            }
        ),
        encoding="utf-8",
    )
    loaded = load_user_config(cfg_path)
    assert loaded.export_delimiter == ","
    assert not hasattr(loaded, "formula_manual_recalc_notice_shown")
    assert not hasattr(UserConfig(), "formula_manual_recalc_notice_shown")

    # Engine has no obsolete cell-formula / recalc facade methods
    csv_path = _write_csv(tmp_path / "plain.csv", "a;b;c\n10;;\n20;;\n30;;\n")
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        for removed in (
            "fetch_page_formulas",
            "fetch_page_with_formulas",
            "has_cell_formulas",
            "active_formula_count",
            "get_last_recalc_summary",
            "get_recalc_updates_for_snapshot",
            "recalculate_formulas",
            "get_cell_formula",
            "get_cell_formula_error",
        ):
            assert not hasattr(eng, removed), f"Obsolete method still present: {removed}"

        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        _ca, cb, cc = (c.col_id for c in snap.columns)

        # set_cells, fill_selection, auto_fill, fill_right_columns treat "=..." as literal text
        eng.set_cells([(0, cb, "=A1*2")])
        assert eng.fetch_page(0, 1, [cb])[cb] == ["=A1*2"]

        eng.auto_fill(slice(0, 1), slice(0, 3), [cb], copy_only=True)
        assert eng.fetch_page(0, 3, [cb])[cb] == ["=A1*2", "=A1*2", "=A1*2"]

        eng.fill_selection(slice(0, 3), [cc], "=SUM(A1:B1)")
        assert eng.fetch_page(0, 3, [cc])[cc] == ["=SUM(A1:B1)"] * 3

        eng._fill_right_columns(cb, [cc], slice(0, 2))
        assert eng.fetch_page(0, 2, [cc])[cc] == ["=A1*2", "=A1*2"]

        # fetch_page_bundle returns a 2-tuple (data, row_numbers)
        bundle = eng.fetch_page_bundle(0, 3)
        assert isinstance(bundle, tuple) and len(bundle) == 2


# ---------------------------------------------------------------------------
# 2. Strict Per-Row Semantics & Scalar-Fallback Guard (Before try_compile)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_formula",
    [
        "=A2 - A1",
        "=A2 + SUMME(B1:D1)",
        "=SUMME(A1:A5)",
        "=SUMME(A$1:A1)",
        "=ZÄHLENWENN(A1:A100; A1)",
        "=SUM(A2:B3)",
    ],
)
def test_cross_row_refs_and_ranges_rejected_before_compiler(
    tmp_path: Path, bad_formula: str
) -> None:
    """Cross-row relative cell refs and multi-row relative ranges raise localized ValueError."""
    csv_path = _write_csv(
        tmp_path / "rows.csv",
        "a;b;c;d\n1;2;3;4\n10;20;30;40\n100;200;300;400\n",
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))

        with pytest.raises(ValueError) as exc_prev:
            eng.preview_expression(bad_formula, mode="calc")
        assert str(exc_prev.value)

        with pytest.raises(ValueError) as exc_apply:
            eng.apply_expression_column("out", None, bad_formula, mode="calc")
        assert str(exc_apply.value)


def test_consistent_single_row_ref_and_scalar_fallback_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """=A5*1,19 aligns consistently without offset; >MAX_SCALAR_FALLBACK_ROWS rejects scalar."""
    csv_path = _write_csv(
        tmp_path / "single_row.csv",
        "a;b;txt\n"
        "10;2;a-a-a\n"
        "20;3;a-b-a\n"
        "30;4;a-c-a\n"
        "40;5;a-d-a\n"
        "50;6;a-e-a\n"
        "60;7;a-f-a\n",
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))

        # Compiled path: =A5 * 1,19 binds every row to its own A value (no +4 offset!)
        prev_c = eng.preview_expression("=A5 * 1,19", mode="calc")
        assert [after for _, after in prev_c] == pytest.approx(
            [11.9, 23.8, 35.7, 47.6, 59.5, 71.4]
        )
        snap_c = eng.apply_expression_column("tax", None, "=A5 * 1,19", mode="calc")
        assert eng.fetch_page(0, 6)[snap_c.columns[-1].col_id] == pytest.approx(
            [11.9, 23.8, 35.7, 47.6, 59.5, 71.4]
        )

        # Single-row horizontal range with row 5: =SUMME(A5:B5)
        snap_hr = eng.apply_expression_column("hsum", None, "=SUMME(A5:B5)", mode="calc")
        assert eng.fetch_page(0, 6)[snap_hr.columns[-1].col_id] == [12, 23, 34, 45, 56, 67]

        # Scalar fallback path (4-arg SUBSTITUTE): =SUBSTITUTE(C5; "a"; "X"; 2) binds row-by-row
        snap_sc = eng.apply_expression_column(
            "sub2", None, '=SUBSTITUTE(C5; "a"; "X"; 2)', mode="calc"
        )
        assert eng.fetch_page(0, 6)[snap_sc.columns[-1].col_id] == [
            "a-X-a",
            "a-b-X",
            "a-c-X",
            "a-d-X",
            "a-e-X",
            "a-f-X",
        ]

        # Scalar-fallback guard rejects non-vectorizable formula on large tables
        monkeypatch.setattr(_expression_ops, "MAX_SCALAR_FALLBACK_ROWS", 3)
        with pytest.raises(ValueError):
            eng.apply_expression_column(
                "too_big", None, '=SUBSTITUTE(C1; "a"; "X"; 2)', mode="calc"
            )
        # Vectorizable formula still succeeds even above MAX_SCALAR_FALLBACK_ROWS!
        snap_vec = eng.apply_expression_column("vec_ok", None, "=A1 + B1", mode="calc")
        assert eng.fetch_page(0, 2)[snap_vec.columns[-1].col_id] == [12, 23]


# ---------------------------------------------------------------------------
# 3. Unfiltered Base Parity Under Active Filter ($A:$A, $A$1)
# ---------------------------------------------------------------------------


def test_whole_column_and_absolute_refs_use_unfiltered_base_under_filter(
    tmp_path: Path,
) -> None:
    """Preview, apply(only_visible=False), and apply(only_visible=True) all use unfiltered base."""
    csv_path = _write_csv(
        tmp_path / "filt_base.csv",
        "id;grp;val\n"
        "ID1;show;10\n"
        "ID1;hide;20\n"
        "ID2;show;30\n"
        "ID1;hide;40\n"
        "ID2;show;50\n"
        "ID3;hide;60\n",
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap0 = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        _c_id, c_grp, _c_val = (c.col_id for c in snap0.columns)

        # Filter to grp == "show" (visible rows: row 0 [ID1, 10], row 2 [ID2, 30], row 4 [ID2, 50])
        eng.apply_filters_and_sort([FilterCondition(col_id=c_grp, op="equals", value="show")], [])

        # Unfiltered expectations for visible rows [ID1, ID2, ID2]:
        # - ZÄHLENWENN($A:$A; A1): ID1 appears 3x total (not 1x!), ID2 appears 2x total
        # - SUMME($C:$C): 10+20+30+40+50+60 = 210 (not 90!)
        # - SUMMEWENN($A:$A; A1; $C:$C): ID1 -> 10+20+40=70, ID2 -> 30+50=80
        # - $C$1: row 0 of unfiltered table = 10 (even if we filter out row 0!)
        cases = [
            ("=ZÄHLENWENN($A:$A; A1)", [3, 2, 2], [3, 3, 2, 3, 2, 1]),
            ("=SUMME($C:$C)", [210, 210, 210], [210] * 6),
            ("=SUMMEWENN($A:$A; A1; $C:$C)", [70, 80, 80], [70, 70, 80, 70, 80, 60]),
            ("=$C$1 + C1", [20, 40, 60], [20, 30, 40, 50, 60, 70]),
        ]
        for formula, expected_vis, expected_all in cases:
            # 1. Preview shows the 3 visible rows with unfiltered aggregate values
            prev = eng.preview_expression(formula, mode="calc")
            assert [after for _, after in prev] == expected_vis, f"preview {formula}: {prev}"

            # 2. apply(only_visible=True) writes ONLY visible rows, still using unfiltered base
            s_vis = eng.apply_expression_column(
                "vis_col", None, formula, mode="calc", only_visible=True
            )
            cid_vis = s_vis.columns[-1].col_id
            assert eng.fetch_page(0, 10, [cid_vis])[cid_vis] == expected_vis
            # Clear filter temporarily to confirm hidden rows got None
            eng.apply_filters_and_sort([], [])
            full_vis_col = eng.fetch_page(0, 10, [cid_vis])[cid_vis]
            assert full_vis_col == [
                expected_vis[0],
                None,
                expected_vis[1],
                None,
                expected_vis[2],
                None,
            ]
            eng.undo()  # back to filtered state

            # 3. apply(only_visible=False) writes ALL rows using unfiltered base
            s_all = eng.apply_expression_column(
                "all_col", None, formula, mode="calc", only_visible=False
            )
            cid_all = s_all.columns[-1].col_id
            assert eng.fetch_page(0, 10, [cid_all])[cid_all] == expected_vis
            eng.apply_filters_and_sort([], [])
            assert eng.fetch_page(0, 10, [cid_all])[cid_all] == expected_all
            eng.undo()  # back to filtered state

        # Also test $C$1 when unfiltered row 0 is HIDDEN by filter (grp == "hide")
        eng.apply_filters_and_sort([FilterCondition(col_id=c_grp, op="equals", value="hide")], [])
        # Visible rows are rows 1 (val=20), 3 (val=40), 5 (val=60); unfiltered $C$1 is STILL 10!
        prev_hide = eng.preview_expression("=$C$1 + C1", mode="calc")
        assert [after for _, after in prev_hide] == [30, 50, 70]


# ---------------------------------------------------------------------------
# 4. True O(N) Out-of-Core Join for Goal-5 Lookups (_formula_agg.py)
# ---------------------------------------------------------------------------


def test_ooc_conditional_agg_join_is_true_on_and_cancellable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """High-cardinality OOC COUNTIF across 3 batches reads each partition once, O(N) & cancel."""
    # 3 batches: 2 * 65,536 + 5,000 = 136,072 rows
    n_rows = BATCH_SIZE * 2 + 5_000
    # 2,000 distinct IDs in col A; 1,000 even IDs in col B
    col_a = [f"ID_{i % 2000:04d}" for i in range(n_rows)]
    col_b = [f"ID_{(i % 1000) * 2:04d}" for i in range(n_rows)]

    # Force OOC spill immediately via max_ram_bytes=1 and capture OOC lookups via prepare_ooc
    from csv_editor.engine import _calc_compiler

    orig_build = _formula_agg.build_conditional_agg_lookup

    def _force_ooc_build(*args: object, **kwargs: object) -> _formula_agg.ConditionalAggLookup:
        kwargs["max_ram_bytes"] = 1
        return orig_build(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(_formula_agg, "build_conditional_agg_lookup", _force_ooc_build)
    monkeypatch.setattr(_calc_compiler, "build_conditional_agg_lookup", _force_ooc_build)
    monkeypatch.setattr(formulas, "build_conditional_agg_lookup", _force_ooc_build)

    ooc_lookups: list[tuple[_formula_agg.ConditionalAggLookup, bool, int]] = []
    orig_prepare = _formula_agg.ConditionalAggLookup.prepare_ooc_aligned_values

    def _spy_prepare(
        self: _formula_agg.ConditionalAggLookup, *args: object, **kwargs: object
    ) -> None:
        non_empty = sum(1 for p in self.agg_part_paths if p is not None)
        ooc_lookups.append((self, self.is_ooc, non_empty))
        orig_prepare(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        _formula_agg.ConditionalAggLookup, "prepare_ooc_aligned_values", _spy_prepare
    )

    with _make_multibatch_engine(
        tmp_path,
        [
            ("c0", "id_a", pa.string(), col_a),
            ("c1", "id_b", pa.string(), col_b),
        ],
        memory_mode="eco",
    ) as eng:
        # 1. ID frequency: =ZÄHLENWENN($A:$A; A1)
        snap_freq = eng.apply_expression_column("freq", None, "=ZÄHLENWENN($A:$A; A1)", mode="calc")
        c_freq = snap_freq.columns[-1].col_id
        assert len(ooc_lookups) == 1
        lk_freq, was_ooc, non_empty_parts = ooc_lookups[0]
        assert was_ooc is True
        assert non_empty_parts >= 1
        # Each non-empty partition read AT MOST ONCE (NOT 3x per batch!)
        assert lk_freq.ooc_partition_read_count == non_empty_parts
        # Scratch prejoined & partition files cleaned up after apply finishes
        assert lk_freq.prejoined_val_path is None
        assert all(p is None for p in lk_freq.agg_part_paths)

        # Verify exact counts across batch 0, batch 1, and batch 2!
        # n_rows = 136,072 = 68 * 2000 + 72 -> ID_0000..ID_0071 appear 69x; ID_0072..ID_1999 68x
        assert eng.fetch_page(0, 3, [c_freq])[c_freq] == [69, 69, 69]
        assert eng.fetch_page(71, 3, [c_freq])[c_freq] == [69, 68, 68]
        assert eng.fetch_page(BATCH_SIZE, 2, [c_freq])[c_freq] == [
            69 if (BATCH_SIZE % 2000) < 72 else 68,
            69 if ((BATCH_SIZE + 1) % 2000) < 72 else 68,
        ]
        assert eng.fetch_page(n_rows - 1, 1, [c_freq])[c_freq] == [69]

        # 2. Existence check against column B: =WENN(ZÄHLENWENN($B:$B; A1) > 0; "Ja"; "Nein")
        ooc_lookups.clear()
        snap_ex = eng.apply_expression_column(
            "exists_in_b",
            None,
            '=WENN(ZÄHLENWENN($B:$B; A1) > 0; "Ja"; "Nein")',
            mode="calc",
        )
        c_ex = snap_ex.columns[-1].col_id
        assert len(ooc_lookups) == 1
        lk_ex, was_ooc_ex, non_empty_ex = ooc_lookups[0]
        assert was_ooc_ex is True
        assert non_empty_ex >= 1
        assert lk_ex.ooc_partition_read_count == non_empty_ex
        # Even indices exist in col B -> "Ja"; odd indices do not -> "Nein"
        assert eng.fetch_page(0, 6, [c_ex])[c_ex] == ["Ja", "Nein", "Ja", "Nein", "Ja", "Nein"]
        assert eng.fetch_page(n_rows - 2, 2, [c_ex])[c_ex] == ["Ja", "Nein"]

        # 3. CancelToken aborts cleanly during OOC join and leaves zero leaked scratch files
        files_before = set(eng._temp_store.session_dir.glob("*.arrow"))
        tok = CancelToken()
        tok.cancel()
        with pytest.raises(OperationCancelledError):
            eng.apply_expression_column(
                "cancelled", None, "=ZÄHLENWENN($A:$A; A1)", mode="calc", cancel=tok
            )
        files_after = set(eng._temp_store.session_dir.glob("*.arrow"))
        assert files_after == files_before


# ---------------------------------------------------------------------------
# 5. error_policy ("null" vs "error_code"), ExpressionRunStats & Schema Stability
# ---------------------------------------------------------------------------


def test_error_policy_null_vs_error_code_iferror_precedence_and_stats(
    tmp_path: Path,
) -> None:
    """IFERROR/ISERROR run before null masking; last_expression_stats tracks exact errors."""
    csv_path = _write_csv(
        tmp_path / "err_pol.csv",
        "a;b\n10;2\n20;0\n30;5\n40;0\n",
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))

        # 1. Default error_policy="null": preserves numeric dtype, masks errors to None
        snap_null = eng.apply_expression_column("ratio_null", None, "=A1/B1", mode="calc")
        c_null = snap_null.columns[-1]
        assert c_null.dtype in (pl.Int64(), pl.Float64())
        assert eng.fetch_page(0, 4, [c_null.col_id])[c_null.col_id] == [5, None, 6, None]
        # Fractional division preserves Float64 under error_policy="null"
        snap_flt = eng.apply_expression_column("ratio_flt", None, "=(A1+1)/B1", mode="calc")
        assert snap_flt.columns[-1].dtype == pl.Float64()
        assert eng.fetch_page(0, 4, [snap_flt.columns[-1].col_id])[
            snap_flt.columns[-1].col_id
        ] == pytest.approx([5.5, None, 6.2, None])
        eng.undo()
        st = eng.last_expression_stats
        assert isinstance(st, ExpressionRunStats)
        assert st.row_count == 4
        assert st.error_count == 2
        assert st.first_error_row == 1
        assert st.first_error_code == "#DIV/0!"
        assert st.first_error_detail is not None and len(st.first_error_detail) > 0
        assert st.vectorized is True

        # 2. error_policy="error_code": writes "#DIV/0!" as pl.String via Polars merge
        snap_code = eng.apply_expression_column(
            "ratio_code", None, "=A1/B1", mode="calc", error_policy="error_code"
        )
        c_code = snap_code.columns[-1]
        assert c_code.dtype == pl.String()
        assert eng.fetch_page(0, 4, [c_code.col_id])[c_code.col_id] == [
            "5",
            "#DIV/0!",
            "6",
            "#DIV/0!",
        ]
        st_code = eng.last_expression_stats
        assert st_code.error_count == 2
        assert st_code.first_error_row == 1
        assert st_code.first_error_code == "#DIV/0!"

        # 3. WENNFEHLER / IFERROR executes BEFORE error_policy="null" masking -> 0 errors!
        snap_ie = eng.apply_expression_column(
            "safe_div", None, "=WENNFEHLER(A1/B1; -1)", mode="calc", error_policy="null"
        )
        assert eng.fetch_page(0, 4)[snap_ie.columns[-1].col_id] == [5, -1, 6, -1]
        assert eng.last_expression_stats.error_count == 0
        assert eng.last_expression_stats.first_error_row is None

        # 4. ISTFEHLER / ISERROR executes BEFORE error_policy="null" masking -> 0 errors!
        snap_is = eng.apply_expression_column(
            "is_err", None, "=ISTFEHLER(A1/B1)", mode="calc", error_policy="null"
        )
        assert eng.fetch_page(0, 4)[snap_is.columns[-1].col_id] == [False, True, False, True]
        assert eng.last_expression_stats.error_count == 0

        # 5. Range formula with row error computes first_error_detail locally (NO full-table rescan)
        with patch.object(
            formulas, "diagnose_calc_formula", wraps=formulas.diagnose_calc_formula
        ) as spy_diag:
            eng.apply_expression_column("rng_err", None, "=SUMME($A:$A) / B1", mode="calc")
            assert spy_diag.call_count == 0
        st_rng = eng.last_expression_stats
        assert st_rng.error_count == 2
        assert st_rng.first_error_row == 1
        assert st_rng.first_error_code == "#DIV/0!"
        assert st_rng.first_error_detail is not None and len(st_rng.first_error_detail) > 0


def test_schema_stability_no_late_sidecar_widening_on_null_batch0_or_int_float_mix(
    tmp_path: Path,
) -> None:
    """Zero late widen_single_col_sidecar rewrites on all-null Batch 0 or Int/Float batch flip."""
    n_rows = BATCH_SIZE + 100
    # Batch 0: b == 0 (100% div-by-zero -> all null under error_policy="null"); Batch 1: b == 2
    col_a = list(range(n_rows))
    col_b = [0] * BATCH_SIZE + [2] * 100
    # Batch 0: flag == 0 (visible only in Batch 1!)
    col_flag = [0] * BATCH_SIZE + [1] * 100

    with _make_multibatch_engine(
        tmp_path,
        [
            ("c0", "a", pa.int64(), col_a),
            ("c1", "b", pa.int64(), col_b),
            ("c2", "flag", pa.int64(), col_flag),
        ],
        memory_mode="eco",
    ) as eng:
        with patch.object(
            eng._temp_store,
            "create_writer",
            wraps=eng._temp_store.create_writer,
        ) as spy_writer:
            # Case A: 100% errors in Batch 0, valid floats in Batch 1 -> exactly 1 sidecar writer!
            snap_a = eng.apply_expression_column(
                "div_null_b0", None, "=A1 / B1", mode="calc", error_policy="null"
            )
            assert spy_writer.call_count == 1
            c_a_out = snap_a.columns[-1]
            assert c_a_out.dtype == pl.Float64()
            assert eng.fetch_page(0, 2, [c_a_out.col_id])[c_a_out.col_id] == [None, None]
            assert eng.fetch_page(BATCH_SIZE, 2, [c_a_out.col_id])[c_a_out.col_id] == [
                BATCH_SIZE / 2.0,
                (BATCH_SIZE + 1) / 2.0,
            ]
            assert eng.last_expression_stats.error_count == BATCH_SIZE

            # Case B: Batch 0 yields whole integers (1), Batch 1 yields fractional floats (1.5)
            spy_writer.reset_mock()
            snap_b = eng.apply_expression_column(
                "int_then_float",
                None,
                f"=WENN(A1 < {BATCH_SIZE}; 1; 1,5)",
                mode="calc",
            )
            assert spy_writer.call_count == 1
            c_b_out = snap_b.columns[-1]
            assert c_b_out.dtype == pl.Float64()
            assert eng.fetch_page(0, 2, [c_b_out.col_id])[c_b_out.col_id] == [1.0, 1.0]
            assert eng.fetch_page(BATCH_SIZE, 2, [c_b_out.col_id])[c_b_out.col_id] == [1.5, 1.5]

            # Case C: only_visible=True hides ALL of Batch 0 -> Batch 0 is 100% null!
            eng.apply_filters_and_sort([FilterCondition("c2", "equals", "1")], [])
            spy_writer.reset_mock()
            snap_c = eng.apply_expression_column(
                "vis_b1_only",
                None,
                '=VERKETTEN("row_", A1)',
                mode="calc",
                only_visible=True,
            )
            assert spy_writer.call_count == 1
            c_c_out = snap_c.columns[-1]
            assert c_c_out.dtype == pl.String()
            assert eng.fetch_page(0, 2, [c_c_out.col_id])[c_c_out.col_id] == [
                f"row_{BATCH_SIZE}",
                f"row_{BATCH_SIZE + 1}",
            ]


# ---------------------------------------------------------------------------
# 6. Backwards-Compatible Recipe Handling (error_policy & legacy auto_fill)
# ---------------------------------------------------------------------------


def test_recipe_error_policy_roundtrip_and_legacy_autofill_formula_migration(
    tmp_path: Path,
) -> None:
    """formula_column round-trips error_policy; legacy auto_fill.source_formulas migrates/errors."""
    csv_path = _write_csv(tmp_path / "rec.csv", "a;b;out\n10;2;\n20;0;\n30;5;\n40;4;\n")

    # 1. Record & replay formula_column with both error_policy="null" and "error_code"
    rec_path = tmp_path / "policy.csvrecipe.json"
    out_orig = tmp_path / "orig.csv"
    with CsvEngine(temp_root=tmp_path / "tmp_rec") as eng:
        eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        eng.apply_expression_column("r_null", None, "=A1/B1", mode="calc", error_policy="null")
        eng.apply_expression_column(
            "r_code", None, "=A1/B1", mode="calc", error_policy="error_code"
        )
        eng.export_csv(CsvExportConfig(path=out_orig, delimiter=";", line_terminator="\n"))
        recipe = eng.get_active_recipe()
        recipe.save(rec_path)

    loaded = Recipe.load(rec_path)
    assert loaded.steps[0].params["error_policy"] == "null"
    assert loaded.steps[1].params["error_policy"] == "error_code"
    out_replay = tmp_path / "replay.csv"
    RecipeRunner.run(loaded, csv_path, out_replay, temp_root=tmp_path / "tmp_rep")
    lines = out_replay.read_text(encoding="utf-8").splitlines()
    assert lines == [
        "a;b;out;r_null;r_code",
        "10;2;;5;5",
        "20;0;;;#DIV/0!",
        "30;5;;6;6",
        "40;4;;10;10",
    ]

    # 2. Legacy auto_fill with full-column source_formulas from row 0 migrates cleanly
    legacy_full = Recipe(
        name="legacy_full",
        import_config={"delimiter": ";"},
        export_config={"delimiter": ";", "line_terminator": "\n"},
        steps=(
            RecipeStep(
                kind="auto_fill",
                label="Legacy formula autofill",
                params={
                    "source_start": 0,
                    "source_stop": 1,
                    "source_step": 1,
                    "target_start": 0,
                    "target_stop": 4,
                    "target_step": 1,
                    "fill_to_end": True,
                    "cols": ["out"],
                    "copy_only": False,
                    "source_formulas": {"out": ["=A1 * 10"]},
                },
            ),
        ),
    )
    out_leg = tmp_path / "legacy_ok.csv"
    RecipeRunner.run(legacy_full, csv_path, out_leg, temp_root=tmp_path / "tmp_leg_ok")
    assert out_leg.read_text(encoding="utf-8").splitlines() == [
        "a;b;out",
        "10;2;100",
        "20;0;200",
        "30;5;300",
        "40;4;400",
    ]

    # 3. Legacy auto_fill with partial source_formulas (not full-column from row 0) raises error!
    legacy_partial = Recipe(
        name="legacy_partial",
        import_config={"delimiter": ";"},
        export_config={"delimiter": ";", "line_terminator": "\n"},
        steps=(
            RecipeStep(
                kind="auto_fill",
                label="Legacy partial formula autofill",
                params={
                    "source_start": 1,
                    "source_stop": 2,
                    "source_step": 1,
                    "target_start": 1,
                    "target_stop": 3,
                    "target_step": 1,
                    "fill_to_end": False,
                    "cols": ["out"],
                    "copy_only": False,
                    "source_formulas": {"out": ["=A2 * 10"]},
                },
            ),
        ),
    )
    with pytest.raises(ValueError) as exc_info:
        RecipeRunner.run(
            legacy_partial, csv_path, tmp_path / "never.csv", temp_root=tmp_path / "tmp_leg_err"
        )
    assert "out" in str(exc_info.value) or "auto_fill" in str(exc_info.value)
