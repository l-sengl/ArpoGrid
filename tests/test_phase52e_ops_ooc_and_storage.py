"""Phase 52e regression tests: Autofill, Cell-Shift, Filter/Replace/Stats, OOC, Storage & Locks."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pytest

from csv_editor.engine import _autofill, _cell_shift, _lifecycle, _ops_stats_mass
from csv_editor.engine._arrow_utils import try_parse_float
from csv_editor.engine._ops_find_replace import (
    _expand_polars_replacement,
    _normalize_selection_blocks,
)
from csv_editor.engine._out_of_core import _KeyIpcSpillWriter, sort_key_batches_hybrid
from csv_editor.engine._polars_bootstrap import _match_mount_fstype
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.file_lock import (
    DocumentLockManager,
    _open_nofollow_flags,
    _read_lock_info,
)
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import TempStore, cleanup_stale_sessions
from csv_editor.engine.types import (
    ColumnRef,
    CsvExportConfig,
    CsvImportConfig,
    FilterCondition,
    SortSpec,
    TableSnapshot,
)


def _write_csv(path: Path, header: str, rows: list[str]) -> Path:
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


def _make_arrow_table_engine(
    tmp_path: Path,
    cols: list[tuple[str, str, pa.DataType, list[Any]]],
    *,
    memory_mode: str = "eco",
    custom_budget_mb: int | None = None,
) -> CsvEngine:
    engine = CsvEngine(
        temp_root=tmp_path,
        memory_mode=memory_mode,  # type: ignore[arg-type]
        custom_budget_mb=custom_budget_mb,
    )
    store = engine._temp_store
    ipc_path = store.next_path("base", ".arrow")
    schema = pa.schema([pa.field(cid, dt) for cid, _name, dt, _vals in cols])
    arrays = [pa.array(vals, type=dt) for _cid, _name, dt, vals in cols]
    n_rows = len(cols[0][3]) if cols else 0
    with store.create_writer(ipc_path, schema) as w:
        w.write_batch(pa.RecordBatch.from_arrays(arrays, schema=schema))

    col_refs = tuple(
        ColumnRef(
            col_id=cid,
            name=name,
            ipc_path=ipc_path,
            physical_name=cid,
            dtype=(
                pl.Int64()
                if pa.types.is_int64(dt)
                else pl.Float64()
                if pa.types.is_float64(dt)
                else pl.Boolean()
                if pa.types.is_boolean(dt)
                else pl.String()
            ),
        )
        for cid, name, dt, _vals in cols
    )
    snap = TableSnapshot(
        columns=col_refs,
        total_rows=n_rows,
        visible_rows=n_rows,
        physical_row_count=n_rows,
        base_row_ids_path=None,
        view_row_ids_path=None,
        description="test",
    )
    with engine._lock:
        engine._reset_document_state_locked(snap, EditOverlay(), "test", {})
    engine._gc_temp_store()
    return engine


# ---------------------------------------------------------------------------
# 1. Autofill & Fill-Right
# ---------------------------------------------------------------------------


def test_multi_column_autofill_refreshes_compiler_and_sidecar_between_columns(
    tmp_path: Path,
) -> None:
    """Multi-column formula fill refreshes col_map/FormulaCompiler after every column write."""
    n = 10_050  # triggers streaming compiled sidecar (> 10_000)
    with _make_arrow_table_engine(
        tmp_path,
        [
            ("c0", "A", pa.int64(), list(range(1, n + 1))),
            ("c1", "B", pa.int64(), [0] * n),
            ("c2", "C", pa.int64(), [0] * n),
        ],
    ) as engine:
        # Filling B and C with `=A1+1`: B gets `=A1+1`, C shifts to `=B1+1` and MUST read
        # B's newly written sidecar values (not the old zeros!).
        engine.fill_selection(slice(0, n), ["c1", "c2"], "=A1+1")
        page = engine.fetch_page(0, 5)
        assert page["c1"] == [2, 3, 4, 5, 6]
        assert page["c2"] == [3, 4, 5, 6, 7]
        tail = engine.fetch_page(n - 2, 2)
        assert tail["c1"] == [n, n + 1]
        assert tail["c2"] == [n + 1, n + 2]


def test_fill_selection_drops_stale_formulas_above_10k_fallback(tmp_path: Path) -> None:
    """Non-compiled formula fill over >10k rows drops stale formulas instead of leaving them."""
    n = 10_005
    with _make_arrow_table_engine(
        tmp_path,
        [
            ("c0", "A", pa.int64(), list(range(1, n + 1))),
            ("c1", "B", pa.int64(), [0] * n),
        ],
    ) as engine:
        engine.set_cells([(0, "c1", "=A1*10")])
        assert engine.get_cell_formula(0, "c1") == "=A1*10"
        # Force non-compiled via monkeypatch on try_compile to exercise the >10k fallback branch.
        orig_try_compile = _autofill.FormulaCompiler.try_compile
        _autofill.FormulaCompiler.try_compile = lambda *a, **kw: None  # type: ignore[assignment]
        try:
            engine.fill_selection(slice(0, n), ["c1"], "=A1+5")
        finally:
            _autofill.FormulaCompiler.try_compile = orig_try_compile  # type: ignore[method-assign]
        assert engine.get_cell_formula(0, "c1") is None
        assert engine.fetch_page(0, 3)["c1"] == [6, 7, 8]


def test_stream_fill_column_to_sidecar_guards_int64_over_53bit(tmp_path: Path) -> None:
    """stream_fill_column_to_sidecar promotes Int64->LargeString when |v|>2^53 + float fill."""
    big = (1 << 53) + 1  # 9007199254740993
    with _make_arrow_table_engine(
        tmp_path,
        [("c0", "id", pa.int64(), [big, 10, 20, 30])],
    ) as engine:
        snap = engine.current_snapshot
        new_ref, _new_ov = _autofill.stream_fill_column_to_sidecar(
            col_ref=snap.columns[0],
            physical_row_count=4,
            overlay=EditOverlay(),
            fill_value=1.5,
            contiguous_range=(2, 4),
            phys_mask=None,
            temp_store=engine._temp_store,
        )
        assert new_ref.dtype == pl.String()
        assert new_ref.ipc_path is not None
        reader = engine._temp_store.open_reader(new_ref.ipc_path)
        assert pa.types.is_large_string(reader.schema.field(0).type)
        vals = reader.get_batch(0).column(0).to_pylist()
        assert vals[0] == str(big)
        assert vals[2] == "1.5"


def test_fill_right_columns_src_in_dst_and_recalc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fill_right_columns refreshes src_col_ref when src in dst and triggers formula recalc."""
    with _make_arrow_table_engine(
        tmp_path,
        [
            ("c0", "A", pa.int64(), [10, 20, 30, 40]),
            ("c1", "B", pa.int64(), [1, 2, 3, 4]),
            ("c2", "C", pa.int64(), [0, 0, 0, 0]),
        ],
    ) as engine:
        # Put a physical overlay edit on c0 and a dependent formula in c2 referencing c1 (=B1*2)
        engine.set_cells([(0, "c0", 99), (0, "c2", "=B1*2"), (1, "c2", "=B2*2")])
        assert engine.fetch_page(0, 2)["c2"] == [2, 4]

        # Force streaming path in fill_right_columns_op AND pass src_col_id inside dst_col_ids
        monkeypatch.setattr(_autofill, "OVERLAY_PROMOTION_THRESHOLD", 1)
        engine._fill_right_columns("c0", ["c0", "c1"], slice(0, 2))
        page = engine.fetch_page(0, 4)
        # c1 MUST see c0's edited value 99 (not stale pre-edit 10!)
        assert page["c0"][:2] == [99, 20]
        assert page["c1"][:2] == [99, 20]
        # Dependent formulas in c2 MUST be recalculated automatically!
        assert page["c2"][:2] == [198, 40]


# ---------------------------------------------------------------------------
# 2. Cell-Shift Formula Preservation & Slice Step Guard
# ---------------------------------------------------------------------------


def test_delete_cells_shift_preserves_untouched_formulas_and_rejects_step(
    tmp_path: Path,
) -> None:
    """Streaming & filtered shift paths drop only shifted-cell formulas and reject step != 1."""
    with _make_arrow_table_engine(
        tmp_path,
        [
            ("c0", "A", pa.int64(), [10, 20, 30, 40, 50, 60]),
            ("c1", "B", pa.int64(), [1, 2, 3, 4, 5, 6]),
            ("c2", "C", pa.int64(), [7, 8, 9, 10, 11, 12]),
        ],
    ) as engine:
        # Non-contiguous step != 1 MUST raise ValueError
        with pytest.raises(ValueError, match="step"):
            engine.delete_cells_shift(slice(0, 6, 2), ["c0"], "up")
        with pytest.raises(ValueError, match="step"):
            engine.delete_cells_shift(slice(4, 1, -1), ["c0"], "left")

        # Set formulas on row 0 (untouched by shift-up at row 3..5) and row 4 (shifted)
        engine.set_cells([(0, "c1", "=A1+1"), (4, "c1", "=A5+1"), (5, "c0", "=B6+1")])
        snap = engine.current_snapshot
        ov = engine._get_overlay_for(snap)
        cur_f = engine._get_formulas_for(snap)

        # 1. Force vertical identity streaming path (threshold=1)
        res_v = _cell_shift.delete_cells_shift_op(
            snap, ov, cur_f, slice(3, 5), ["c1"], "up",
            engine._temp_store, overlay_promotion_threshold=1,
        )
        assert res_v is not None
        assert res_v[2].get("c1", {}).get(0) == "=A1+1"
        assert 4 not in res_v[2].get("c1", {})

        # 2. Force horizontal streaming path (threshold=1): shift left at rows 3..5
        res_h = _cell_shift.delete_cells_shift_op(
            snap, ov, cur_f, slice(3, 5), ["c0"], "left",
            engine._temp_store, overlay_promotion_threshold=1,
        )
        assert res_h is not None
        # Row 0 in c1 and row 5 in c0 are OUTSIDE slice(3, 5) -> MUST keep their formulas!
        assert res_h[2].get("c1", {}).get(0) == "=A1+1"
        assert res_h[2].get("c0", {}).get(5) == "=B6+1"
        assert 4 not in res_h[2].get("c1", {})

        # 3. Filtered streaming vertical path
        engine.apply_filters_and_sort([FilterCondition("c0", "gte", "20")], [])
        f_snap = engine.current_snapshot
        f_ov = engine._get_overlay_for(f_snap)
        f_cur_f = engine._get_formulas_for(f_snap)
        res_fv = _cell_shift.delete_cells_shift_op(
            f_snap, f_ov, f_cur_f, slice(2, 4), ["c1"], "up",
            engine._temp_store, overlay_promotion_threshold=1,
        )
        assert res_fv is not None
        # Row 0 (filtered out!) MUST keep its formula!
        assert res_fv[2].get("c1", {}).get(0) == "=A1+1"


# ---------------------------------------------------------------------------
# 3. Boolean Casing Parity across Filter / Find / Replace / Transform / Split
# ---------------------------------------------------------------------------


def test_boolean_casing_parity_filter_find_replace_transform_split(tmp_path: Path) -> None:
    """Boolean values format consistently as 'True'/'False' across all engine operations."""
    with _make_arrow_table_engine(
        tmp_path,
        [("c0", "flag", pa.bool_(), [True, False, None, True])],
    ) as engine:
        # Distinct sample
        vals, has_more = engine.distinct_column_sample("c0")
        assert not has_more
        assert "True" in vals and "False" in vals

        # Case-sensitive filters
        snap_in = engine.apply_filters_and_sort(
            [FilterCondition("c0", "in_set", ["True"], case_sensitive=True)], []
        )
        assert snap_in.visible_rows == 2
        snap_eq = engine.apply_filters_and_sort(
            [FilterCondition("c0", "equals", "False", case_sensitive=True)], []
        )
        assert snap_eq.visible_rows == 1
        snap_contains = engine.apply_filters_and_sort(
            [FilterCondition("c0", "contains", "True", case_sensitive=True)], []
        )
        assert snap_contains.visible_rows == 2
        engine.apply_filters_and_sort([], [])

        # Find next (case-sensitive)
        assert engine.find_next("True", 0, 0, case_sensitive=True) == (0, "c0")
        assert engine.find_next("False", 0, 0, case_sensitive=True) == (1, "c0")

        # Split text to columns on Boolean column
        engine.split_text_to_columns("c0", delimiter="u", max_splits=1)
        split_cols = engine.current_snapshot.columns
        assert len(split_cols) == 3
        p_split = engine.fetch_page(0, 3)
        assert p_split[split_cols[1].col_id] == ["Tr", "False", None]
        assert p_split[split_cols[2].col_id] == ["e", None, None]
        engine.undo()

        # Transform text (trim preserves "True"/"False")
        engine.transform_text(["c0"], "trim")
        assert engine.fetch_page(0, 3)["c0"] == ["True", "False", None]
        # Verify sidecar uses pa.large_string()
        ipc_t = engine.current_snapshot.columns[0].ipc_path
        assert ipc_t is not None
        assert pa.types.is_large_string(engine._temp_store.open_reader(ipc_t).schema.field(0).type)
        engine.undo()

        # Replace all (case-sensitive "True" -> "YES")
        _snap_r, cnt = engine.replace_all("True", "YES", col_ids=["c0"], case_sensitive=True)
        assert cnt == 2
        assert engine.fetch_page(0, 4)["c0"] == ["YES", "False", None, "YES"]
        ipc_r = engine.current_snapshot.columns[0].ipc_path
        assert ipc_r is not None
        assert pa.types.is_large_string(engine._temp_store.open_reader(ipc_r).schema.field(0).type)
        engine.undo()

        # Replace in selection (case-sensitive "False" -> "NO")
        _snap_rs, cnt_s = engine.replace_all(
            "False",
            "NO",
            case_sensitive=True,
            selection_blocks=[(slice(0, 4), ["c0"])],
        )
        assert cnt_s == 1
        assert engine.fetch_page(0, 4)["c0"] == [True, "NO", None, True]


# ---------------------------------------------------------------------------
# 4. > 2^53 Precision in Filters & Widened Int64 Sort
# ---------------------------------------------------------------------------


def test_int64_filter_gt_lt_between_preserves_over_53bit_precision(tmp_path: Path) -> None:
    """Numeric filters on Int64 columns compare exact 64-bit ints (> 2^53)."""
    base = 1 << 53  # 9007199254740992
    with _make_arrow_table_engine(
        tmp_path,
        [("c0", "id", pa.int64(), [base, base + 1, base + 2, 10, None])],
    ) as engine:
        engine.apply_filters_and_sort([FilterCondition("c0", "gt", str(base))], [])
        assert engine.fetch_page(0, 10)["c0"] == [base + 1, base + 2]

        engine.apply_filters_and_sort([FilterCondition("c0", "lt", str(base + 1))], [])
        assert engine.fetch_page(0, 10)["c0"] == [base, 10]

        engine.apply_filters_and_sort(
            [FilterCondition("c0", "between", str(base + 1), str(base + 1))], []
        )
        assert engine.fetch_page(0, 10)["c0"] == [base + 1]

        # Fractional bound works without losing precision
        engine.apply_filters_and_sort([FilterCondition("c0", "gt", "10.5")], [])
        assert engine.fetch_page(0, 10)["c0"] == [base, base + 1, base + 2]


def test_widened_int64_sort_preserves_over_53bit_order(tmp_path: Path) -> None:
    """Int64 column widened by a text overlay edit preserves exact >2^53 order in all sort modes."""
    base = 1 << 53
    values = [base + 3, base + 1, base + 2, base, 10, 5]
    with _make_arrow_table_engine(
        tmp_path, [("c0", "id", pa.int64(), values)]
    ) as engine:
        # Add a non-numeric edit so the key column widens to pl.String during sort
        engine.set_cells([(5, "c0", "note")])
        engine.apply_filters_and_sort([], [SortSpec("c0", descending=False, nulls_last=True)])
        assert engine.fetch_page(0, 10)["c0"] == [10, base, base + 1, base + 2, base + 3, "note"]

        # Verify run_merge & polars_ooc produce identical >2^53 order
        snap = engine.current_snapshot
        ov = engine._get_overlay_for(snap)
        col_map = {"c0": snap.columns[0]}
        for strat in ("run_merge", "polars_ooc"):
            batches = [
                pl.DataFrame(
                    {
                        "__row_id__": pl.Series("__row_id__", [0, 1, 2], dtype=pl.UInt32),
                        "c0": pl.Series("c0", [str(base + 3), str(base + 1), str(base + 2)]),
                    }
                ),
                pl.DataFrame(
                    {
                        "__row_id__": pl.Series("__row_id__", [3, 4, 5], dtype=pl.UInt32),
                        "c0": pl.Series("c0", [str(base), "10", "note"]),
                    }
                ),
            ]
            written: list[list[int]] = []

            def _capture(chunks: Any, _out: list[list[int]] = written) -> tuple[Path, int]:
                ids: list[int] = []
                for c in chunks:
                    ids.extend(int(x) for x in c.tolist())
                _out.append(ids)
                return tmp_path / "dummy.arrow", len(ids)

            sort_key_batches_hybrid(
                batches,
                [SortSpec("c0", descending=False, nulls_last=True)],
                ["c0"],
                col_map,
                ov,
                engine._temp_store,
                _capture,
                ooc_threshold_bytes=1,
                ooc_strategy=strat,  # type: ignore[arg-type]
            )
            assert written[-1] == [4, 3, 1, 2, 0, 5], f"Failed for {strat}: {written[-1]}"


# ---------------------------------------------------------------------------
# 5. OOC Sort: Run-Merge Date Detection after Empty Start Batches & Null Batch
# ---------------------------------------------------------------------------


def test_run_merge_detects_dates_after_empty_start_batches(tmp_path: Path) -> None:
    """run_merge detects date columns even when earlier spilled runs were completely empty."""
    with TempStore(temp_root=tmp_path, memory_mode="eco") as store:
        col_ref = ColumnRef(
            col_id="c0", name="dt", ipc_path=None, physical_name="c0", dtype=pl.String()
        )
        # Lexicographical order of dates would be 02.01.2025 < 15.03.2023 < 29.11.2024;
        # chronological order MUST be 15.03.2023 (row 4) < 29.11.2024 (row 5) < 02.01.2025 (row 3).
        batches = [
            pl.DataFrame(
                {
                    "__row_id__": pl.Series("__row_id__", [0, 1], dtype=pl.UInt32),
                    "c0": pl.Series("c0", ["", None], dtype=pl.String),
                }
            ),
            pl.DataFrame(
                {
                    "__row_id__": pl.Series("__row_id__", [2], dtype=pl.UInt32),
                    "c0": pl.Series("c0", [""], dtype=pl.String),
                }
            ),
            pl.DataFrame(
                {
                    "__row_id__": pl.Series("__row_id__", [3, 4, 5], dtype=pl.UInt32),
                    "c0": pl.Series(
                        "c0", ["02.01.2025", "15.03.2023", "29.11.2024"], dtype=pl.String
                    ),
                }
            ),
        ]
        captured: list[int] = []

        def _capture(chunks: Any) -> tuple[Path, int]:
            for c in chunks:
                captured.extend(int(x) for x in c.tolist())
            return tmp_path / "dummy.arrow", len(captured)

        sort_key_batches_hybrid(
            batches,
            [SortSpec("c0", descending=False, nulls_last=True)],
            ["c0"],
            {"c0": col_ref},
            EditOverlay(),
            store,
            _capture,
            ooc_threshold_bytes=1,
            ooc_strategy="run_merge",
        )
        assert captured == [4, 5, 3, 0, 1, 2]


def test_key_ipc_spill_writer_does_not_widen_null_batch_to_string(tmp_path: Path) -> None:
    """All-null (`pl.Null`) batches do not widen an Int64 spill schema to String."""
    with TempStore(temp_root=tmp_path, memory_mode="eco") as store:
        w = _KeyIpcSpillWriter(
            temp_store=store,
            prefix="keys",
            initial_schema={"__row_id__": pl.UInt32(), "c0": pl.Int64()},
        )
        w.write_frame(
            pl.DataFrame(
                {
                    "__row_id__": pl.Series("__row_id__", [0, 1], dtype=pl.UInt32),
                    "c0": pl.Series("c0", [10, 20], dtype=pl.Int64),
                }
            )
        )
        w.write_frame(
            pl.DataFrame(
                {
                    "__row_id__": pl.Series("__row_id__", [2, 3], dtype=pl.UInt32),
                    "c0": pl.Series("c0", [None, None], dtype=pl.Null),
                }
            )
        )
        out_path = w.close()
        assert w.schema["c0"] == pl.Int64()
        store.remove_file(out_path)


# ---------------------------------------------------------------------------
# 6. Stats, Find/Replace, Split Edge Cases
# ---------------------------------------------------------------------------


def test_polars_accumulate_series_matches_try_parse_float_us_and_de() -> None:
    """_polars_accumulate_series supports US thousands and rejects malformed DE strings."""
    samples = [
        "1,234.56",
        "1,234,567",
        "1.234,56",
        "12,50",
        "12.34,56",
        "1.2.3,4",
        "1_000",
        "42",
        "abc",
        "",
        None,
    ]
    parsed = [try_parse_float(x) for x in samples]
    expected_nums = [v for v in parsed if v is not None]
    s = pl.Series("v", samples, dtype=pl.String)
    total, non_empty, num_cnt, total_sum, min_v, max_v = _ops_stats_mass._polars_accumulate_series(
        s
    )
    assert total == len(samples)
    assert non_empty == 9
    assert num_cnt == len(expected_nums) == 5
    assert total_sum == pytest.approx(sum(expected_nums))
    assert min_v == pytest.approx(min(expected_nums))
    assert max_v == pytest.approx(max(expected_nums))


def test_compute_selection_stats_deduplicates_overlapping_and_stepped_slices(
    tmp_path: Path,
) -> None:
    """Overlapping contiguous and stepped row slices count each cell at most once."""
    with _make_arrow_table_engine(
        tmp_path, [("c0", "v", pa.int64(), [10, 20, 30, 40, 50, 60])]
    ) as engine:
        stats = engine.compute_selection_stats(
            [slice(0, 4), slice(0, 6, 2), slice(2, 6, 2)], ["c0", "c0"]
        )
        # Unique rows are {0, 1, 2, 3, 4} -> sum = 10+20+30+40+50 = 150
        assert stats.cell_count == 5
        assert stats.numeric_count == 5
        assert stats.sum_val == pytest.approx(150.0)


def test_normalize_selection_blocks_and_unicode_regex_replacement(tmp_path: Path) -> None:
    """_normalize_selection_blocks handles negative/stepped slices; _expand guards unicode."""
    import re

    with _make_arrow_table_engine(
        tmp_path, [("c0", "a", pa.string(), ["r0", "r1", "r2", "r3", "r4", "r5"])]
    ) as engine:
        snap = engine.current_snapshot
        segs_neg = _normalize_selection_blocks(snap, [(slice(-2, None), ["c0"])])
        assert [(s, e) for s, e, _ in segs_neg] == [(4, 6)]

        segs_step = _normalize_selection_blocks(snap, [(slice(0, 6, 2), ["c0"])])
        assert [(s, e) for s, e, _ in segs_step] == [(0, 1), (2, 3), (4, 5)]

        segs_rev = _normalize_selection_blocks(snap, [(slice(4, 1, -1), ["c0"])])
        assert [(s, e) for s, e, _ in segs_rev] == [(2, 5)]

    m = re.search(r"(abc)", "abc")
    assert m is not None
    # Unicode superscript/Arabic digits must not crash with ValueError in int(tok)
    assert _expand_polars_replacement(m, "$²-${٣}-$1") == "--abc"


def test_replace_all_skips_noop_and_coerces_inserted_rows(tmp_path: Path) -> None:
    """replace_all skips no-op replacements and coerces inserted-row values to numeric dtype."""
    with _make_arrow_table_engine(
        tmp_path, [("c0", "n", pa.int64(), [10, 20, 30])]
    ) as engine:
        snap_before = engine.current_snapshot
        snap_noop, cnt_noop = engine.replace_all("10", "10", col_ids=["c0"])
        assert cnt_noop == 0
        assert snap_noop is snap_before

        snap_noop_re, cnt_noop_re = engine.replace_all(r"(10)", "$1", col_ids=["c0"], regex=True)
        assert cnt_noop_re == 0
        assert snap_noop_re is snap_before

        # Insert a row with value 777; replace "777" -> "888" (only inserted row matches!)
        engine.insert_rows(3, 1)
        engine.set_cells([(3, "c0", 777)])
        _snap_ins, cnt_ins = engine.replace_all("777", "888", col_ids=["c0"])
        assert cnt_ins == 1
        assert engine.fetch_page(3, 1)["c0"] == [888]
        assert isinstance(engine.fetch_page(3, 1)["c0"][0], int)


def test_split_text_to_columns_validation_and_name_collision(tmp_path: Path) -> None:
    """split_text_to_columns rejects max_splits < 0, avoids name collisions, uses large_string."""
    with _make_arrow_table_engine(
        tmp_path,
        [
            ("c0", "a", pa.string(), ["x-y", "p-q"]),
            ("c1", "a_1", pa.string(), ["keep1", "keep2"]),
        ],
    ) as engine:
        with pytest.raises(ValueError, match="max_splits"):
            engine.split_text_to_columns("c0", "-", max_splits=-1)

        snap = engine.split_text_to_columns("c0", "-", max_splits=1)
        names = [c.name for c in snap.columns]
        assert len(names) == len(set(names))
        assert "a_1" in names
        assert "a_1_2" in names
        assert "a_2" in names
        sc_path = snap.columns[1].ipc_path
        assert sc_path is not None
        assert pa.types.is_large_string(
            engine._temp_store.open_reader(sc_path).schema.field(0).type
        )


# ---------------------------------------------------------------------------
# 7. Lifecycle, Locks, Storage & Polars Bootstrap
# ---------------------------------------------------------------------------


def test_formula_errors_isolated_across_doc_reset_and_undo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Document reset during diagnose and filtered recalc never pollute unrelated/Undo caches."""
    with _make_arrow_table_engine(
        tmp_path,
        [
            ("c0", "A", pa.int64(), [0, 1]),
            ("c1", "B", pa.int64(), [0, 0]),
        ],
    ) as engine:
        engine.set_cells([(0, "c1", "=1/A1")])
        snap1 = engine.current_snapshot
        ver1 = snap1.overlay_version
        # Capture formula error on snap1
        err1 = engine.get_cell_formula_error(0, "c1")
        assert err1 is not None

        # Simulate a document reset happening mid-diagnose -> new doc's error cache stays clean
        from csv_editor.engine import formulas as formulas_mod

        orig_diag = formulas_mod.diagnose_calc_formula
        called = False

        def _resetting_diag(*args: Any, **kwargs: Any) -> tuple[Any, str | None]:
            nonlocal called
            res = orig_diag(*args, **kwargs)
            if not called:
                called = True
                engine.new_document(["X"], initial_rows=1)
            return res

        # Clear cache on ver1 to force diagnose call
        with engine._lock:
            engine._formula_errors[ver1] = {}
        monkeypatch.setattr(formulas_mod, "diagnose_calc_formula", _resetting_diag)
        _lifecycle.resolve_cell_formula_error(
            snap1,
            engine._get_overlay_for(snap1),
            engine._get_formulas_for(snap1),
            engine._temp_store,
            engine._lock,
            engine._formulas,
            engine._formula_errors,
            0,
            "c1",
            get_doc_generation_locked=lambda: engine._doc_generation,
            is_version_shared_locked=engine._is_version_shared_locked,
        )
        # New doc has overlay_version 0 in _formulas; it must NOT contain stale error for c1!
        assert engine._formula_errors.get(0, {}).get("c1") is None

    # Undo snapshot isolation when filtered recalc produces errors with final_cols is None
    with _make_arrow_table_engine(
        tmp_path / "undo_iso",
        [
            ("c0", "A", pa.int64(), [0, 2]),
            ("c1", "B", pa.int64(), [0, 0]),
        ],
    ) as engine2:
        engine2.set_cells([(0, "c1", "=1/A1")])
        ver_before = engine2.current_snapshot.overlay_version
        with engine2._lock:
            engine2._formula_errors[ver_before] = {"c1": {0: "ORIGINAL_ERR"}}
        # Apply filter -> pushes new snapshot sharing/not mutating Undo snapshot's error dict
        engine2.apply_filters_and_sort([FilterCondition("c0", "equals", "0")], [])
        # Run F9 recalculate_formulas (values unchanged -> final_cols is None)
        engine2.recalculate_formulas()
        # Undo back to pre-filter snapshot -> ORIGINAL_ERR must still be intact!
        engine2.undo()
        assert engine2._formula_errors[ver_before]["c1"][0] == "ORIGINAL_ERR"


def test_gc_temp_store_does_not_hold_engine_lock_during_release_unreferenced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CsvEngine._lock is NEVER held while TempStore.release_unreferenced executes."""
    csv1 = _write_csv(tmp_path / "a.csv", "x", ["1", "2"])
    csv2 = _write_csv(tmp_path / "b.csv", "x", ["3", "4"])
    with CsvEngine(temp_root=tmp_path, memory_mode="eco") as engine:
        lock_blocked: list[bool] = []
        orig_release = engine._temp_store.release_unreferenced

        def _checking_release(*args: Any, **kwargs: Any) -> list[Path]:
            acquired_from_other: list[bool] = []

            def _probe() -> None:
                got = engine._lock.acquire(blocking=False)
                acquired_from_other.append(got)
                if got:
                    engine._lock.release()

            t = threading.Thread(target=_probe)
            t.start()
            t.join(timeout=2.0)
            lock_blocked.append(not acquired_from_other[0])
            return orig_release(*args, **kwargs)

        monkeypatch.setattr(engine._temp_store, "release_unreferenced", _checking_release)
        engine.load_csv(CsvImportConfig(path=csv1, delimiter=","))
        engine.load_csv(CsvImportConfig(path=csv2, delimiter=","))
        engine.set_cells([(0, engine.current_snapshot.columns[0].col_id, 99)])
        engine.clear_history()
        engine.new_document(["A"], initial_rows=1)

        assert lock_blocked, "release_unreferenced should have been invoked"
        assert not any(lock_blocked), "CsvEngine._lock was held during release_unreferenced!"


def test_nested_staging_op_context_transfers_without_rolling_back(tmp_path: Path) -> None:
    """Inner staging_op_context transfers created files to parent scope without deleting them."""
    with CsvEngine(temp_root=tmp_path, memory_mode="eco") as engine:
        engine.new_document(["A"], initial_rows=1)
        with engine._staging_op():
            with engine._staging_op():
                p = engine._temp_store.next_path("nested", ".arrow")
                schema = pa.schema([pa.field("a", pa.int64())])
                with engine._temp_store.create_writer(p, schema) as w:
                    w.write_batch(pa.RecordBatch.from_arrays([pa.array([1])], schema=schema))
            # After inner staging_op exits cleanly, file MUST still exist (transferred to outer)!
            assert p.exists()
        # After outer exits uncommitted, outer rolls back the transferred file!
        assert not p.exists()


def test_export_csv_generation_guard_blocks_stale_recipe_export_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If a document reset occurs during export_csv, _recipe_export_config is not clobbered."""
    csv1 = _write_csv(tmp_path / "src.csv", "a", ["1", "2"])
    out_csv = tmp_path / "out.csv"
    with CsvEngine(temp_root=tmp_path, memory_mode="eco") as engine:
        engine.load_csv(CsvImportConfig(path=csv1, delimiter=","))
        orig_exec = _lifecycle.execute_export_csv

        def _resetting_export(*args: Any, **kwargs: Any) -> None:
            orig_exec(*args, **kwargs)
            engine.new_document(["Fresh"], initial_rows=1)

        monkeypatch.setattr(_lifecycle, "execute_export_csv", _resetting_export)
        engine.export_csv(CsvExportConfig(path=out_csv, delimiter=";"))
        assert engine._recipe_export_config == {}


def test_temp_store_close_all_spill_timeout_cleans_session_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When close_all() times out on a slow spill, session_dir is cleaned once spill ends."""
    store = TempStore(
        temp_root=tmp_path,
        memory_mode="auto",
        custom_budget_mb=64,
        reader_close_timeout=0.05,
    )
    session_dir = store.session_dir
    spill_started = threading.Event()
    allow_finish = threading.Event()
    orig_write = TempStore._write_batches_to_disk_lz4

    @staticmethod  # type: ignore[misc]
    def _slow_write(resolved: Path, schema: pa.Schema, batches: Any) -> int:
        spill_started.set()
        allow_finish.wait(timeout=5.0)
        return orig_write(resolved, schema, batches)

    monkeypatch.setattr(TempStore, "_write_batches_to_disk_lz4", _slow_write)

    p = store.next_path("slow", ".arrow")
    schema = pa.schema([pa.field("a", pa.int64())])
    with store.create_writer(p, schema) as w:
        w.write_batch(pa.RecordBatch.from_arrays([pa.array([1, 2, 3])], schema=schema))

    t = threading.Thread(target=store._spill_in_memory_file, args=(p,))
    t.start()
    assert spill_started.wait(timeout=2.0)

    # close_all times out while spill is still active
    store.close_all()
    allow_finish.set()
    t.join(timeout=5.0)
    assert not session_dir.exists()


def test_cleanup_stale_sessions_and_polars_ooc_release(tmp_path: Path) -> None:
    """cleanup_stale_sessions removes bootstrap dirs; release_unreferenced cleans _polars_ooc."""
    dead_pid = 999_999_999
    stale_sess = tmp_path / f"csv_editor_{dead_pid}_deadbeef0001"
    stale_boot = tmp_path / f"arpogrid_polars_ooc_{dead_pid}_cafebabe"
    stale_sess.mkdir()
    stale_boot.mkdir()
    (stale_boot / "spill.ipc").write_bytes(b"abc")

    removed = cleanup_stale_sessions(temp_root=tmp_path, min_age_seconds=0.0)
    assert stale_sess.resolve() in removed
    assert stale_boot.resolve() in removed
    assert not stale_sess.exists()
    assert not stale_boot.exists()

    # release_unreferenced cleans unused spill files inside _polars_ooc/ on document switch
    with CsvEngine(temp_root=tmp_path, memory_mode="eco") as engine:
        engine.new_document(["A"], initial_rows=1)
        ooc_dir = engine._temp_store.polars_temp_dir
        dummy_file = ooc_dir / "polars_spill_001.bin"
        dummy_sub = ooc_dir / "sub_spill"
        dummy_sub.mkdir()
        (dummy_sub / "part.bin").write_bytes(b"123")
        dummy_file.write_bytes(b"xyz")

        engine.new_document(["B"], initial_rows=1)
        assert ooc_dir.exists()
        assert not dummy_file.exists()
        assert not dummy_sub.exists()


def test_match_mount_fstype_eco_budget_and_temp_store_containment(tmp_path: Path) -> None:
    """Overlaid tmpfs wins in _match_mount_fstype; eco OOC budget scales; containment enforced."""
    mounts = [("/", "ext4"), ("/tmp", "ext4"), ("/tmp", "tmpfs")]
    assert _match_mount_fstype("/tmp/sub", mounts) == "tmpfs"

    with TempStore(temp_root=tmp_path, memory_mode="eco", custom_budget_mb=64) as store:
        assert int(os.environ["POLARS_OOC_MEMORY_BUDGET_MB"]) == 32

        with pytest.raises(ValueError, match="escapes"):
            store.next_path(prefix="../escape")

        outside = tmp_path / "keep_me.txt"
        outside.write_text("safe", encoding="utf-8")
        store.remove_file(outside)
        assert outside.exists()


def test_file_lock_binary_flag_null_token_and_exclusive_atomicity(tmp_path: Path) -> None:
    """file_lock uses O_BINARY on Windows, guards JSON null token, and commits _token atomically."""
    if sys.platform == "win32":
        assert _open_nofollow_flags() & int(getattr(os, "O_BINARY", 0)) != 0

    lock_file = tmp_path / "sample.csv.csv_editor.lock"
    lock_file.write_text(
        json.dumps(
            {
                "owner_user": None,
                "hostname": None,
                "pid": 1234,
                "acquired_at": None,
                "heartbeat_at": time.time(),
                "token": None,
            }
        ),
        encoding="utf-8",
    )
    info = _read_lock_info(lock_file)
    assert info is not None
    assert info.token == ""
    assert info.owner_user == "unknown"
    assert info.hostname == "unknown"
    assert info.acquired_at == ""

    mgr = DocumentLockManager()
    mgr._token = "existing_token"
    mgr._acquired_at = "2025-01-01T00:00:00"
    with pytest.raises(FileExistsError):
        mgr._try_create_exclusive(lock_file)
    assert mgr._token == "existing_token"
    assert mgr._acquired_at == "2025-01-01T00:00:00"
