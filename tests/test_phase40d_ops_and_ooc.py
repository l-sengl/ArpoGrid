"""Phase 40d regression, cancel-cleanup & scaling tests:
- _editing.py: O(N) sidecar streaming for delete_cells_shift_op (vertical & horizontal),
  O(1) step_slices clamp in delete_visual_rows_op
- _autofill.py: O(1) mutable scratch for refs_self formulas, streaming cyclic patterns & filtered
  series, O(1) CoW-share & filtered streaming for fill_right_columns_op, cached/vectorized
  build_selection_mask, zero-copy pass-through in stream_fill_column_to_sidecar
- jagged_repair.py: O(N) sidecar streaming for collapse_cells_and_shift_left_op, overhang_non_empty
  reuse, zero-copy clean batch pass-through, CancelToken in _solve_delimiter_excess, 32 MB byte-cap
  in RawCsvPreviewCache
- operations.py & _columns.py: batch-outer IPC-grouped replace_all/replace_in_selection/
  transform_text/compute_selection_stats with lazy sidecars & cancel cleanup, sorted physical-order
  scans, find_next_op eco/early-break/slice, sample_non_ascii_values_multi_op single mask
- _out_of_core.py: bounded-RAM eco hash-partitioned deduplication (keep=first/last + exact __seq__
  order + skew + cancel cleanup), run_merge search_sorted/binary-search cutoff, byte-bounded run
  chunks, and eco run_merge with < 200 non-empty string samples
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import psutil
import pytest

from csv_editor.engine import _autofill, _columns, _editing, _out_of_core, jagged_repair, operations
from csv_editor.engine._arrow_utils import write_row_id_chunks
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.exporter import read_row_ids_slice
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    CancelToken,
    ColumnRef,
    CsvImportConfig,
    FilterCondition,
    OperationCancelledError,
    SortSpec,
)


def _write_csv(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _make_wide_csv(path: Path, n_rows: int, n_cols: int, *, prefix: str = "v") -> Path:
    headers = ";".join(f"c{c}" for c in range(n_cols))
    lines = [headers]
    for r in range(n_rows):
        lines.append(";".join(f"{prefix}_{r}_{c}" for c in range(n_cols)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. _editing.py: delete_visual_rows_op step_slices & delete_cells_shift_op O(N)
# ---------------------------------------------------------------------------


def test_delete_visual_rows_step_slices_positive_and_negative(tmp_path: Path) -> None:
    n = 1_500
    csv_path = _write_csv(
        tmp_path / "step_del.csv",
        "id\n" + "\n".join(str(i) for i in range(n)) + "\n",
    )
    engine = CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco")
    try:
        engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        # Combine positive step, negative step, and contiguous slice
        s1 = slice(10, 1200, 7)
        s2 = slice(1495, 50, -13)
        s3 = slice(500, 520)
        expected_del = (
            set(range(*s1.indices(n))) | set(range(*s2.indices(n))) | set(range(500, 520))
        )
        expected_keep = [i for i in range(n) if i not in expected_del]

        snap = engine.delete_visual_rows([s1, s2, s3])
        assert snap is not None
        assert snap.visible_rows == len(expected_keep)
        page = engine.fetch_page(0, snap.visible_rows)
        assert page[snap.columns[0].col_id] == expected_keep
    finally:
        engine.close()


def test_delete_cells_shift_vertical_non_identity_streams_once_no_periodic_promote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Lower promotion threshold so 2,000 rows triggers the single-pass O(N) sidecar stream
    monkeypatch.setattr(_editing, "OVERLAY_PROMOTION_THRESHOLD", 500)
    monkeypatch.setattr(
        _editing, "promote_oversized_columns", lambda *a, **kw: pytest.fail("must not promote!")
    )

    n = 1_200
    csv_path = _write_csv(
        tmp_path / "shift_v.csv",
        "k;v\n" + "\n".join(f"{i % 2};{i}" for i in range(n)) + "\n",
    )
    engine = CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco")
    try:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        # Apply sort so view_row_ids_path is non-identity
        snap1 = engine.apply_filters_and_sort(
            [], [SortSpec(col_id=snap0.columns[0].col_id, descending=True)]
        )
        assert snap1.view_row_ids_path is not None
        before = engine.fetch_page(0, n)[snap1.columns[1].col_id]

        # Shift up rows 10..20 (affects n - 10 = 1190 > 500 rows)
        snap2 = engine.delete_cells_shift(slice(10, 20), [snap1.columns[1].col_id], "up")
        assert snap2 is not None
        after = engine.fetch_page(0, n)[snap2.columns[1].col_id]
        expected_up = before[:10] + before[20:] + [None] * 10
        assert after == expected_up

        # Shift down rows 1000..1010 (affects 1010 > 500 rows)
        snap3 = engine.delete_cells_shift(slice(1000, 1010), [snap2.columns[1].col_id], "down")
        assert snap3 is not None
        after_down = engine.fetch_page(0, n)[snap3.columns[1].col_id]
        expected_down = [None] * 10 + expected_up[:1000] + expected_up[1010:]
        assert after_down == expected_down
    finally:
        engine.close()


def test_delete_cells_shift_horizontal_streams_once_and_cleans_up_on_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_editing, "OVERLAY_PROMOTION_THRESHOLD", 400)
    monkeypatch.setattr(
        _editing, "promote_oversized_columns", lambda *a, **kw: pytest.fail("must not promote!")
    )

    n = 1_000
    csv_path = _write_csv(
        tmp_path / "shift_h.csv",
        "a;b;c\n" + "\n".join(f"A{i};B{i};C{i}" for i in range(n)) + "\n",
    )
    engine = CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco")
    try:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        snap1 = engine.delete_cells_shift(slice(100, 800), [snap0.columns[0].col_id], "left")
        assert snap1 is not None
        page = engine.fetch_page(0, n)
        c0, c1, c2 = (c.col_id for c in snap1.columns)
        assert page[c0][99] == "A99"
        assert page[c0][100] == "B100"
        assert page[c1][100] == "C100"
        assert page[c2][100] is None
        assert page[c0][800] == "A800"

        # Verify cancel cleans up sidecars
        pre_files = set(engine._temp_store.session_dir.glob("*.arrow"))
        tok = CancelToken()
        tok.cancel()
        with pytest.raises(OperationCancelledError):
            engine.delete_cells_shift(slice(0, 900), [c0], "right", cancel=tok)
        post_files = set(engine._temp_store.session_dir.glob("*.arrow"))
        assert post_files == pre_files
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# 2. _autofill.py: refs_self O(1) scratch, cyclic/filtered streaming & fill_right CoW
# ---------------------------------------------------------------------------


def test_autofill_refs_self_no_quadratic_with_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    n = 2_000
    csv_path = _write_csv(
        tmp_path / "refs_self.csv",
        "val\n" + "\n".join(["1"] + ["0"] * (n - 1)) + "\n",
    )
    engine = CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco")
    try:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        cid = snap0.columns[0].col_id
        # Put a self-referencing cumulative formula in row 1: =A1+1 (row 1 references row 0)
        engine.set_cells([(1, cid, "=A1+1")])

        call_count = 0
        orig_with_edits = EditOverlay.with_edits

        def _counting_with_edits(self: EditOverlay, edits_by_col: Any) -> EditOverlay:
            nonlocal call_count
            call_count += 1
            return orig_with_edits(self, edits_by_col)

        monkeypatch.setattr(EditOverlay, "with_edits", _counting_with_edits)
        engine.auto_fill(slice(1, 2), slice(2, n), [cid])

        # Must NOT call with_edits once per row (O(N^2)); should be O(1) calls!
        assert call_count <= 5
        page = engine.fetch_page(0, n)[cid]
        assert page[0] == 1
        assert page[1] == 2
        assert page[100] == 101
        assert page[n - 1] == n
    finally:
        engine.close()


def test_autofill_cyclic_and_filtered_series_stream_to_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_autofill, "OVERLAY_PROMOTION_THRESHOLD", 200)
    n = 1_000
    csv_path = _write_csv(
        tmp_path / "cyclic_series.csv",
        "grp;pat;num\n"
        + "\n".join(f"{'keep' if i % 2 == 0 else 'hide'};x;{i}" for i in range(n))
        + "\n",
    )
    engine = CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco")
    try:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_grp, c_pat, c_num = (c.col_id for c in snap0.columns)
        engine.set_cells([(0, c_pat, "Red"), (1, c_pat, "Green"), (2, c_pat, "Blue")])

        # 1. Identity cyclic pattern fill > threshold -> streams to sidecar directly
        snap1 = engine.auto_fill(slice(0, 3), slice(3, n), [c_pat])
        assert snap1 is not None
        assert engine._get_overlay_for(snap1).col_edit_count(c_pat) == 0
        vals_pat = engine.fetch_page(0, 12)[c_pat]
        assert vals_pat == ["Red", "Green", "Blue"] * 4

        # 2. Filtered number series > threshold -> streams via phys_to_vrow without OOM
        snap2 = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_grp, op="equals", value="keep")], []
        )
        assert snap2.visible_rows == 500
        engine.set_cells([(0, c_num, "10"), (1, c_num, "20")])
        snap3 = engine.auto_fill(slice(0, 2), slice(2, 500), [c_num])
        assert snap3 is not None
        assert engine._get_overlay_for(snap3).col_edit_count(c_num) == 0
        vis_nums = engine.fetch_page(0, 5)[c_num]
        assert vis_nums[:5] == [10, 20, 30, 40, 50]
        # Clear filter and verify hidden rows stayed untouched!
        engine.apply_filters_and_sort([], [])
        all_nums = engine.fetch_page(0, 6)[c_num]
        assert all_nums[1] == 1  # hidden row untouched
        assert all_nums[3] == 3  # hidden row untouched
        assert all_nums[4] == 30  # visible row 2 filled
    finally:
        engine.close()


def test_fill_right_full_column_cow_share_and_filtered_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_autofill, "OVERLAY_PROMOTION_THRESHOLD", 200)
    n = 600
    csv_path = _write_csv(
        tmp_path / "fill_right.csv",
        "grp;src;dst1;dst2\n"
        + "\n".join(f"{'A' if i % 2 == 0 else 'B'};S{i};D1_{i};D2_{i}" for i in range(n))
        + "\n",
    )
    engine = CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco")
    try:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_grp, c_src, c_dst1, c_dst2 = (c.col_id for c in snap0.columns)

        # 1. Full-column fill_right -> O(1) CoW share (0 new sidecars!)
        pre_files = set(engine._temp_store.session_dir.glob("*.arrow"))
        snap1 = engine._fill_right_columns(c_src, [c_dst1], slice(0, n))
        assert snap1 is not None
        post_files = set(engine._temp_store.session_dir.glob("*.arrow"))
        assert post_files == pre_files
        assert snap1.columns[2].ipc_path == snap1.columns[1].ipc_path
        assert snap1.columns[2].physical_name == snap1.columns[1].physical_name
        page1 = engine.fetch_page(0, 5)
        assert page1[c_dst1] == page1[c_src]

        # 2. Filtered large fill_right -> streams to sidecar and leaves hidden rows untouched
        snap2 = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_grp, op="equals", value="A")], []
        )
        assert snap2.visible_rows == 300
        snap3 = engine._fill_right_columns(c_src, [c_dst2], slice(0, 300))
        assert snap3 is not None
        assert engine._get_overlay_for(snap3).col_edit_count(c_dst2) == 0
        engine.apply_filters_and_sort([], [])
        page_all = engine.fetch_page(0, 6)
        assert page_all[c_dst2][0] == "S0"
        assert page_all[c_dst2][1] == "D2_1"  # hidden row preserved
        assert page_all[c_dst2][2] == "S2"
        assert page_all[c_dst2][3] == "D2_3"  # hidden row preserved
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# 3. jagged_repair.py: O(N) collapse streaming, overhang reuse, cancel & 32 MB cap
# ---------------------------------------------------------------------------


def test_jagged_collapse_streams_without_periodic_promote_and_reuses_overhang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jagged_repair, "OVERLAY_PROMOTION_THRESHOLD", 200)
    monkeypatch.setattr(
        jagged_repair, "promote_oversized_columns", lambda *a, **kw: pytest.fail("no promote loop")
    )
    monkeypatch.setattr(
        jagged_repair, "_column_is_all_empty", lambda *a, **kw: pytest.fail("must reuse overhang")
    )

    n = 600
    rows = ["id;desc;price;extra"]
    for i in range(n):
        if i % 10 == 0:
            rows.append(f"{i};a;b;19.99")
        else:
            rows.append(f"{i};ok;9.99;")
    csv_path = _write_csv(tmp_path / "jagged.csv", "\n".join(rows) + "\n")

    engine = CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco")
    try:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        assert len(snap0.columns) == 4
        snap1, modified, dropped = engine.collapse_cells_and_shift_left(
            mode="to_target_width",
            start_col_idx=1,
            target_col_count=3,
            scope="all",
            joiner=";",
            drop_empty_overhang_cols=True,
        )
        assert snap1 is not None
        assert modified == 60
        assert dropped == 1
        assert len(snap1.columns) == 3
        p = engine.fetch_page(0, 12)
        assert p[snap1.columns[1].col_id][0] == "a;b"
        assert p[snap1.columns[2].col_id][0] == "19.99"
        assert p[snap1.columns[1].col_id][1] == "ok"
    finally:
        engine.close()


def test_jagged_solve_delimiter_excess_cancel_and_preview_byte_cap(tmp_path: Path) -> None:
    # 1. CancelToken in _solve_delimiter_excess
    rules = [
        jagged_repair._CompiledRule(0, "c0", "none", None, False, True),
        jagged_repair._CompiledRule(1, "c1", "none", None, False, True),
        jagged_repair._CompiledRule(2, "c2", "none", None, False, True),
    ]
    tok = CancelToken()
    tok.cancel()
    with pytest.raises(OperationCancelledError):
        jagged_repair._solve_delimiter_excess(
            ["a", "b", "c", "d", "e"],
            frozenset(),
            rules,
            (0, 1),
            joiner=";",
            trim=False,
            cancel=tok,
        )

    # 2. Byte-cap in load_raw_csv_preview_cache
    payload = "X" * 2048
    csv_path = _write_csv(
        tmp_path / "wide_preview.csv",
        "a;b\n" + "\n".join(f"{i};{payload}" for i in range(100)) + "\n",
    )
    cache = jagged_repair.load_raw_csv_preview_cache(
        CsvImportConfig(path=csv_path, delimiter=";"),
        max_cache_rows=100,
        max_cache_bytes=16 * 1024,
        start_at_first_jagged=False,
    )
    assert 1 <= len(cache.rows) < 20
    assert cache.eof_reached is False


# ---------------------------------------------------------------------------
# 4. operations.py & _columns.py: batch-outer, lazy sidecars, cancel, sorted scans, find_next
# ---------------------------------------------------------------------------


def test_replace_all_lazy_sidecars_batch_outer_and_cancel_cleanup(tmp_path: Path) -> None:
    n_rows = BATCH_SIZE + 500  # 2 batches
    n_cols = 8
    csv_path = _make_wide_csv(tmp_path / "replace_wide.csv", n_rows, n_cols)
    engine = CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco")
    try:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        # Only c3 has a matching value (in batch 1, so batch 0 must be backfilled lazily!)
        c3_id = snap0.columns[3].col_id
        engine.set_cells([(BATCH_SIZE + 10, c3_id, "TARGET_NEEDLE")])

        # Measure disk reads & created sidecars
        pre_reads = engine._temp_store.disk_read_count
        snap1, count = engine.replace_all("TARGET_NEEDLE", "REPLACED", col_ids=None)
        assert count == 1
        assert snap1 is not None
        # Only c3 got a new sidecar; the other 7 columns keep the original base ipc_path!
        changed_cols = [
            i for i in range(n_cols) if snap1.columns[i].ipc_path != snap0.columns[i].ipc_path
        ]
        assert changed_cols == [3]
        # Verify backfill preserved batch 0 & replacement applied to batch 1
        assert engine.fetch_page(0, 1)[c3_id][0] == "v_0_3"
        assert engine.fetch_page(BATCH_SIZE + 10, 1)[c3_id][0] == "REPLACED"

        # For 0-match replace across all 8 cols in eco: exactly 2 batch reads (NOT 8 * 2 = 16)!
        pre_reads = engine._temp_store.disk_read_count
        snap2, count2 = engine.replace_all(
            "DOES_NOT_EXIST_ANYWHERE",
            "X",
            col_ids=[c.col_id for c in snap0.columns if c.col_id != c3_id],
        )
        reads_delta = engine._temp_store.disk_read_count - pre_reads
        assert count2 == 0
        assert snap2 == snap1
        assert reads_delta == 2

        # replace_in_selection_op (streaming path > threshold): cached mask + lazy sidecar
        sel_cids = [c.col_id for c in snap0.columns if c.col_id != c3_id]
        pre_files_sel = set(engine._temp_store.session_dir.glob("*.arrow"))
        new_cols_sel, new_ov_sel, sel_cnt, _cleared = operations.replace_in_selection_op(
            snapshot=snap1,
            query="v_0_1",
            replacement="SEL_REPL",
            selection_blocks=[(slice(0, n_rows), sel_cids)],
            regex=False,
            case_sensitive=True,
            overlay=engine._get_overlay_for(snap1),
            temp_store=engine._temp_store,
            promotion_threshold=10_000,
        )
        assert sel_cnt == 1
        # Only c1 should have received a new sidecar among the 7 selected columns
        sel_changed = [
            i for i in range(n_cols) if new_cols_sel[i].ipc_path != snap1.columns[i].ipc_path
        ]
        assert sel_changed == [1]
        post_files_sel = set(engine._temp_store.session_dir.glob("*.arrow"))
        assert len(post_files_sel - pre_files_sel) == 1
        # Clean up the ad-hoc sidecar created by direct op call before cancel check
        for p in post_files_sel - pre_files_sel:
            engine._temp_store.remove_file(p)

        # Cancel mid-operation leaves 0 orphaned sidecars
        pre_files = set(engine._temp_store.session_dir.glob("*.arrow"))
        tok = CancelToken()

        def _cancel_on_progress(pct: int, _msg: str) -> None:
            if pct >= 10:
                tok.cancel()

        with pytest.raises(OperationCancelledError):
            engine.replace_all("v_", "Z_", cancel=tok, progress=_cancel_on_progress)
        post_files = set(engine._temp_store.session_dir.glob("*.arrow"))
        assert post_files == pre_files
    finally:
        engine.close()


def test_transform_text_batch_outer_single_read_and_cancel_cleanup(tmp_path: Path) -> None:
    n_rows = BATCH_SIZE + 200  # 2 batches
    n_cols = 6
    csv_path = _make_wide_csv(tmp_path / "text_wide.csv", n_rows, n_cols)
    engine = CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco")
    try:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        all_cids = [c.col_id for c in snap0.columns]

        pre_reads = engine._temp_store.disk_read_count
        engine.transform_text(all_cids, "upper")
        reads_delta = engine._temp_store.disk_read_count - pre_reads
        # 2 batches in 1 base IPC file -> exactly 2 disk reads (not 6 * 2 = 12)
        assert reads_delta == 2
        p = engine.fetch_page(0, 2)
        assert p[all_cids[0]][0] == "V_0_0"
        assert p[all_cids[5]][1] == "V_1_5"

        # Cancel mid-transform cleans up all partially written sidecars
        pre_files = set(engine._temp_store.session_dir.glob("*.arrow"))
        tok = CancelToken()

        def _cancel_cb(pct: int, _msg: str) -> None:
            if pct >= 10:
                tok.cancel()

        with pytest.raises(OperationCancelledError):
            engine.transform_text(all_cids, "lower", cancel=tok, progress=_cancel_cb)
        assert set(engine._temp_store.session_dir.glob("*.arrow")) == pre_files
    finally:
        engine.close()


def test_sorted_stats_and_distinct_physical_scan_and_find_next_tie_break(tmp_path: Path) -> None:
    n_rows = BATCH_SIZE + 1_000
    lines = ["k;num;grp"]
    for i in range(n_rows):
        lines.append(f"{(i * 7919) % n_rows};{i % 100};G{i % 5}")
    csv_path = _write_csv(tmp_path / "sorted_stats.csv", "\n".join(lines) + "\n")

    engine = CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco")
    try:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        c_k, c_num, c_grp = (c.col_id for c in snap0.columns)

        # Sort by scrambled key `k` -> random physical row order
        snap_sorted = engine.apply_filters_and_sort(
            [], [SortSpec(col_id=c_k, descending=False)]
        )
        assert snap_sorted.view_row_ids_path is not None

        # Compute stats across all rows + stepped slice on sorted view
        stats_all = engine.compute_selection_stats([slice(0, n_rows)], [c_num])
        expected_sum = sum(i % 100 for i in range(n_rows))
        assert stats_all.cell_count == n_rows
        assert stats_all.numeric_count == n_rows
        assert stats_all.sum_val == pytest.approx(expected_sum)
        assert stats_all.min_val == 0.0
        assert stats_all.max_val == 99.0

        # Stepped slice stats
        stats_step = engine.compute_selection_stats([slice(0, 200, 10)], [c_num])
        assert stats_step.cell_count == 20

        # Cascading distinct on sorted multi-batch view
        snap_filt = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_num, op="lt", value=50)],
            [SortSpec(col_id=c_k, descending=False)],
        )
        assert snap_filt.visible_rows > 0
        vals, has_more = engine.distinct_column_sample(c_grp, limit=10)
        assert vals == ["G0", "G1", "G2", "G3", "G4"]
        assert has_more is False
        vals_cap, has_more_cap = engine.distinct_column_sample(c_grp, limit=3)
        assert len(vals_cap) == 3
        assert has_more_cap is True

        # find_next_op reading-order tie-breaking + early break on best_r == 0 + slice
        csv_find = _write_csv(
            tmp_path / "find_order.csv",
            "a;b;c\nfoo;bar;foo\nx;foo;y\nfoo;foo;foo\n",
        )
        snap_f = engine.load_csv(CsvImportConfig(path=csv_find, delimiter=";"))
        fa, fb, fc = (c.col_id for c in snap_f.columns)
        assert engine.find_next("foo", 0, 0) == (0, fa)
        assert engine.find_next("foo", 0, 1) == (0, fc)
        assert engine.find_next("foo", 1, 0) == (1, fb)
        assert engine.find_next("foo", 2, 1) == (2, fb)
    finally:
        engine.close()


def test_sample_non_ascii_multi_builds_live_mask_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = _write_csv(
        tmp_path / "mojibake_multi.csv",
        "id;a;b;c;d\n1;MÃ¼nchen;ok;KÃ¶ln;ok\n2;Berlin;Ã„rger;ok;StraÃŸe\n3;x;y;z;w\n",
    )
    engine = CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco")
    try:
        engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        # Delete 1 row so base_row_ids_path is non-None
        snap1 = engine.delete_visual_rows([slice(2, 3)])
        assert snap1 is not None and snap1.base_row_ids_path is not None

        mask_calls = 0
        orig_build = _columns.build_pid_membership

        def _counting_mask(*args: Any, **kwargs: Any) -> Any:
            nonlocal mask_calls
            mask_calls += 1
            return orig_build(*args, **kwargs)

        monkeypatch.setattr(_columns, "build_pid_membership", _counting_mask)
        cids = [c.col_id for c in snap1.columns]
        samples = engine.sample_non_ascii_values_multi(cids, max_samples=50)
        assert mask_calls == 1
        assert {"MÃ¼nchen", "KÃ¶ln", "Ã„rger", "StraÃŸe"}.issubset(set(samples))
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# 5. _out_of_core.py: Eco Hash-Partition Dedup & Run-Merge fixes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("keep", ["first", "last"])
def test_eco_hash_partition_dedup_exact_order_parity_and_cleanup(
    tmp_path: Path, keep: str
) -> None:
    rng = np.random.default_rng(42)
    n_rows = 40_000
    # Mix of high-cardinality keys, repeated keys, nulls, and multi-column keys
    k1 = [None if i % 97 == 0 else f"key_{rng.integers(0, 12_000):05d}" for i in range(n_rows)]
    k2 = [None if i % 53 == 0 else int(rng.integers(0, 5)) for i in range(n_rows)]
    rids = np.arange(n_rows, dtype=np.uint32)
    # Shuffle row IDs to ensure __seq__ order (NOT __row_id__ order) is preserved!
    rng.shuffle(rids)

    full_df = pl.DataFrame({"__row_id__": pl.Series(rids, dtype=pl.UInt32), "c0": k1, "c1": k2})
    expected_rids = full_df.unique(
        subset=["c0", "c1"], keep=keep, maintain_order=True  # type: ignore[arg-type]
    )["__row_id__"].to_list()

    col_map = {
        "c0": ColumnRef("c0", "c0", None, "c0", pl.String()),
        "c1": ColumnRef("c1", "c1", None, "c1", pl.Int64()),
    }
    store = TempStore(temp_root=tmp_path / "tmp", memory_mode="eco")
    try:
        batches = [full_df.slice(off, 4_000) for off in range(0, n_rows, 4_000)]

        def _write_rids(chunks: Any) -> tuple[Path, int]:
            return write_row_id_chunks(chunks, store, prefix="dedup_out")

        out_path, surviving, used_ooc = _out_of_core.deduplicate_key_batches_hybrid(
            key_batches=batches,
            target_ids=["c0", "c1"],
            keep=keep,  # type: ignore[arg-type]
            total_base=n_rows,
            col_map=col_map,
            overlay=EditOverlay(),
            temp_store=store,
            write_row_ids_fn=_write_rids,
            ooc_threshold_bytes=100 * 1024,  # Force eco hash-partition OOC
            ooc_strategy="hash_partition",
        )
        assert used_ooc is True
        assert out_path is not None
        assert surviving == len(expected_rids)
        actual_rids = read_row_ids_slice(out_path, 0, surviving, store)
        assert actual_rids == expected_rids

        # Only `dedup_out*.arrow` should remain; all scratch keys/parts/rids must be cleaned up!
        remaining = [p.name for p in store.session_dir.glob("*.arrow")]
        assert len(remaining) == 1 and remaining[0].startswith("dedup_out")
    finally:
        store.close_all()


def test_eco_hash_partition_dedup_heavy_hitter_skew_and_cancel_cleanup(tmp_path: Path) -> None:
    # 50,000 identical keys -> tests heavy-hitter incremental fallback without infinite recursion
    n_rows = 50_000
    rids = np.arange(n_rows, dtype=np.uint32)
    df = pl.DataFrame(
        {
            "__row_id__": pl.Series(rids, dtype=pl.UInt32),
            "c0": ["SAME_KEY_" + ("X" * 40)] * n_rows,
        }
    )
    col_map = {"c0": ColumnRef("c0", "c0", None, "c0", pl.String())}
    store = TempStore(temp_root=tmp_path / "tmp", memory_mode="eco")
    try:
        batches = [df.slice(off, 5_000) for off in range(0, n_rows, 5_000)]

        def _write_rids(chunks: Any) -> tuple[Path, int]:
            return write_row_id_chunks(chunks, store, prefix="dedup_skew")

        out_path, surviving, used_ooc = _out_of_core.deduplicate_key_batches_hybrid(
            key_batches=batches,
            target_ids=["c0"],
            keep="last",
            total_base=n_rows,
            col_map=col_map,
            overlay=EditOverlay(),
            temp_store=store,
            write_row_ids_fn=_write_rids,
            ooc_threshold_bytes=64 * 1024,
            ooc_strategy="hash_partition",
        )
        assert used_ooc is True
        assert out_path is not None
        assert surviving == 1
        assert read_row_ids_slice(out_path, 0, 1, store) == [n_rows - 1]
        store.remove_file(out_path)

        # Cancel mid-dedup leaves 0 files
        tok = CancelToken()

        def _cancel_progress(pct: int, _msg: str) -> None:
            if pct >= 81:
                tok.cancel()

        with pytest.raises(OperationCancelledError):
            _out_of_core.deduplicate_key_batches_hybrid(
                key_batches=batches,
                target_ids=["c0"],
                keep="first",
                total_base=n_rows,
                col_map=col_map,
                overlay=EditOverlay(),
                temp_store=store,
                write_row_ids_fn=_write_rids,
                cancel=tok,
                progress=_cancel_progress,
                ooc_threshold_bytes=64 * 1024,
                ooc_strategy="hash_partition",
            )
        assert list(store.session_dir.glob("*.arrow")) == []
    finally:
        store.close_all()


def test_eco_hash_partition_dedup_high_cardinality_rss_bounded(tmp_path: Path) -> None:
    # 300k high-cardinality keys (~25 MB raw) forced through eco hash-partitioning
    n_rows = 300_000
    chunk = 50_000
    col_map = {"c0": ColumnRef("c0", "c0", None, "c0", pl.String())}
    store = TempStore(temp_root=tmp_path / "tmp", memory_mode="eco")
    proc = psutil.Process(os.getpid())
    try:
        def _gen_batches() -> Any:
            for start in range(0, n_rows, chunk):
                ids = np.arange(start, start + chunk, dtype=np.uint32)
                # Every 5th row duplicates an earlier key; 240k unique high-cardinality keys
                keys = [
                    f"user_{i % 240_000:07d}_payload_abcdefghij"
                    for i in range(start, start + chunk)
                ]
                yield pl.DataFrame({"__row_id__": pl.Series(ids, dtype=pl.UInt32), "c0": keys})

        def _write_rids(chunks: Any) -> tuple[Path, int]:
            return write_row_id_chunks(chunks, store, prefix="dedup_hc")

        out_path, surviving, used_ooc = _out_of_core.deduplicate_key_batches_hybrid(
            key_batches=_gen_batches(),
            target_ids=["c0"],
            keep="first",
            total_base=n_rows,
            col_map=col_map,
            overlay=EditOverlay(),
            temp_store=store,
            write_row_ids_fn=_write_rids,
            ooc_threshold_bytes=4 * 1024 * 1024,
        )
        rss_mb = proc.memory_info().rss / (1024 * 1024)
        assert used_ooc is True
        assert out_path is not None
        assert surviving == 240_000
        assert rss_mb < 750.0
    finally:
        store.close_all()


def test_run_merge_binary_search_byte_bounded_chunks_and_sparse_leading_nulls(
    tmp_path: Path,
) -> None:
    # 1. Verify _compute_run_chunk_rows shrinks chunks for wide strings (~1.5 MB target)
    wide_df = pl.DataFrame(
        {
            "__row_id__": pl.arange(0, 5_000, dtype=pl.UInt32, eager=True),
            "k": ["X" * 1000] * 5_000,
        }
    )
    chunk_rows = _out_of_core._compute_run_chunk_rows(wide_df)
    assert 256 <= chunk_rows < 3_000

    # 2. Verify run_merge in eco stays enabled even when leading batches are null (< 200 samples)
    #    AND matches Polars RAM sort across asc/desc, nulls_last=True/False, NaN, and multi-keys!
    n_rows = 12_000
    k_str = [None] * 6_000 + [
        f"val_{(i * 37) % 100:03d}" if i % 7 != 0 else None for i in range(6_000)
    ]
    k_flt = [
        float("nan") if i % 11 == 0 else (None if i % 13 == 0 else float((i * 19) % 50) - 25.0)
        for i in range(n_rows)
    ]
    rids = np.arange(n_rows, dtype=np.uint32)
    full_df = pl.DataFrame(
        {"__row_id__": pl.Series(rids, dtype=pl.UInt32), "s": k_str, "f": k_flt}
    )
    col_map = {
        "s": ColumnRef("s", "s", None, "s", pl.String()),
        "f": ColumnRef("f", "f", None, "f", pl.Float64()),
    }
    sorts = [
        SortSpec(col_id="s", descending=False, nulls_last=True),
        SortSpec(col_id="f", descending=True, nulls_last=False),
    ]
    expected_rids = full_df.sort(
        by=[
            pl.when(pl.col("s") == "").then(None).otherwise(pl.col("s")),
            pl.col("f"),
        ],
        descending=[False, True],
        nulls_last=[True, False],
        maintain_order=True,
    )["__row_id__"].to_list()

    store = TempStore(temp_root=tmp_path / "tmp", memory_mode="eco")
    try:
        batches = [full_df.slice(off, 1_500) for off in range(0, n_rows, 1_500)]

        def _write_rids(chunks: Any) -> tuple[Path, int]:
            return write_row_id_chunks(chunks, store, prefix="sort_out")

        out_path, visible_count, used_ooc = _out_of_core.sort_key_batches_hybrid(
            key_batches=batches,
            sorts=sorts,
            sort_col_ids=["s", "f"],
            col_map=col_map,
            overlay=EditOverlay(),
            temp_store=store,
            write_row_ids_fn=_write_rids,
            ooc_threshold_bytes=40 * 1024,  # Triggers while first 6,000 rows are all null!
            ooc_strategy="auto",
        )
        assert used_ooc is True
        assert visible_count == n_rows
        assert read_row_ids_slice(out_path, 0, n_rows, store) == expected_rids
    finally:
        store.close_all()
