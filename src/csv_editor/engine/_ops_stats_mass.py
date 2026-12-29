"""Out-of-core selection statistics and mass/bulk table operations.

Internal domain module re-exported by `csv_editor.engine.operations`.
No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

import uuid
from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc

from csv_editor.engine._arrow_utils import (
    arrow_to_string_series_with_batch_edits,
    build_pid_membership,
    is_filtered_unsorted,
    iter_row_id_chunks,
    iter_view_row_id_and_base_idx_chunks,
    polars_series_to_display_str,
    resolve_visual_rows,
    write_row_id_chunks,
    write_view_row_id_chunks_with_base_idx,
)
from csv_editor.engine._out_of_core import (
    deduplicate_key_batches_hybrid,
)
from csv_editor.engine.exporter import (
    read_columns_as_polars_frame,
    read_row_ids_slice_numpy,
)
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import ManagedIpcWriter, TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    INSERTED_ROW_BIT,
    CancelToken,
    ColumnRef,
    ProgressCallback,
    SelectionStats,
    TableSnapshot,
    TextTransformMode,
    noop_progress,
)
from csv_editor.i18n import t


def _polars_accumulate_series(
    s: pl.Series,
) -> tuple[int, int, int, float, float | None, float | None]:
    """Vectorized GIL-free Polars stats over a single 65k Series.

    Returns `(cell_count, non_empty_count, numeric_count, sum_val, min_val, max_val)`.
    Matches `try_parse_float` semantics (including German decimal commas and thousands dots).
    """
    n = s.len()
    if n == 0:
        return (0, 0, 0, 0.0, None, None)

    if s.dtype == pl.Null:
        return (n, 0, 0, 0.0, None, None)

    if s.dtype == pl.Boolean:
        return (n, n - s.null_count(), 0, 0.0, None, None)

    if s.dtype.is_numeric():
        non_empty = n - s.null_count()
        f = s.cast(pl.Float64, strict=False)
        finite = f.filter(f.is_finite())
        cnt = finite.len()
        if cnt == 0:
            return (n, non_empty, 0, 0.0, None, None)
        return (
            n,
            non_empty,
            cnt,
            float(finite.sum()),
            float(finite.min()),  # type: ignore[arg-type]
            float(finite.max()),  # type: ignore[arg-type]
        )

    str_s = s if s.dtype == pl.String else s.cast(pl.String)
    stripped = str_s.str.strip_chars()
    ne_mask = stripped.is_not_null() & (stripped != "")
    non_empty = int(ne_mask.sum())
    if non_empty == 0:
        return (n, 0, 0, 0.0, None, None)

    ne = stripped.filter(ne_mask)
    no_underscore = ~ne.str.contains("_", literal=True)
    f_direct = (
        pl.DataFrame({"c": ne, "ok": no_underscore})
        .select(
            pl.when(pl.col("ok"))
            .then(pl.col("c").cast(pl.Float64, strict=False))
            .otherwise(None)
            .alias("v")
        )
        .get_column("v")
    )

    # Fast check: only run DE/US thousands & decimal-comma normalization on values that
    # failed direct float cast, contain a comma, and have no underscores (matches try_parse_float).
    comma_mask = f_direct.is_null() & no_underscore & ne.str.contains(",", literal=True)
    if comma_mask.any():
        cand = ne.filter(comma_mask)
        has_dot = cand.str.contains(".", literal=True)
        de_single = (~has_dot) & (cand.str.count_matches(",", literal=True) == 1)
        de_thousands = has_dot & cand.str.contains(
            r"^[+-]?\d{1,3}(?:\.\d{3})+,\d+$", literal=False
        )
        us_thousands = cand.str.contains(
            r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$", literal=False
        )
        de_df = pl.DataFrame(
            {"c": cand, "s": de_single, "dt": de_thousands, "ut": us_thousands}
        )
        de_nums = (
            de_df.select(
                pl.when(pl.col("dt"))
                .then(
                    pl.col("c")
                    .str.replace_all(".", "", literal=True)
                    .str.replace(",", ".", literal=True)
                )
                .when(pl.col("s"))
                .then(pl.col("c").str.replace(",", ".", literal=True))
                .when(pl.col("ut"))
                .then(pl.col("c").str.replace_all(",", "", literal=True))
                .otherwise(None)
                .cast(pl.Float64, strict=False)
                .alias("v")
            )
            .get_column("v")
        )
        direct_finite = f_direct.filter(f_direct.is_finite())
        de_finite = de_nums.filter(de_nums.is_finite())
        cnt = direct_finite.len() + de_finite.len()
        if cnt == 0:
            return (n, non_empty, 0, 0.0, None, None)
        sum_val = 0.0
        min_val: float | None = None
        max_val: float | None = None
        if direct_finite.len() > 0:
            sum_val += float(direct_finite.sum())
            min_val = float(direct_finite.min())  # type: ignore[arg-type]
            max_val = float(direct_finite.max())  # type: ignore[arg-type]
        if de_finite.len() > 0:
            sum_val += float(de_finite.sum())
            d_min = float(de_finite.min())  # type: ignore[arg-type]
            d_max = float(de_finite.max())  # type: ignore[arg-type]
            min_val = d_min if min_val is None else min(min_val, d_min)
            max_val = d_max if max_val is None else max(max_val, d_max)
        return (n, non_empty, cnt, sum_val, min_val, max_val)

    finite = f_direct.filter(f_direct.is_finite())
    cnt = finite.len()
    if cnt == 0:
        return (n, non_empty, 0, 0.0, None, None)
    return (
        n,
        non_empty,
        cnt,
        float(finite.sum()),
        float(finite.min()),  # type: ignore[arg-type]
        float(finite.max()),  # type: ignore[arg-type]
    )


def _polars_accumulate_arrow_array(
    arr: pa.Array,
) -> tuple[int, int, int, float, float | None, float | None]:
    """Zero-copy Arrow -> Polars stats aggregation for a single 65k batch."""
    n = len(arr)
    if n == 0:
        return (0, 0, 0, 0.0, None, None)
    s = pl.from_arrow(arr)
    if not isinstance(s, pl.Series):
        return (n, 0, 0, 0.0, None, None)
    return _polars_accumulate_series(s)


def compute_selection_stats_op(
    snapshot: TableSnapshot,
    row_ranges: list[slice],
    col_ids: list[str],
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> SelectionStats:
    """Compute Count, Non-Empty, Numeric Count, Sum, Avg, Min, Max across selected ranges.

    Uses zero-copy GIL-free Polars aggregation per 65k Arrow batch on contiguous ranges.
    """
    if not row_ranges or not col_ids or snapshot.visible_rows <= 0:
        return SelectionStats(cell_count=0, non_empty_count=0, numeric_count=0)

    col_map = {c.col_id: c for c in snapshot.columns}
    seen_cids: set[str] = set()
    unique_target_cols: list[ColumnRef] = []
    for cid in col_ids:
        if cid in col_map and cid not in seen_cids:
            seen_cids.add(cid)
            unique_target_cols.append(col_map[cid])
    target_cols = tuple(unique_target_cols)
    if not target_cols:
        return SelectionStats(cell_count=0, non_empty_count=0, numeric_count=0)

    # Normalize, merge & deduplicate slices (including overlapping stepped slices)
    intervals: list[tuple[int, int]] = []
    extra_indices: list[int] = []
    for sl in row_ranges:
        start, stop, step = sl.indices(snapshot.visible_rows)
        if step == 1:
            if start < stop:
                intervals.append((start, stop))
        else:
            extra_indices.extend(range(start, stop, step))

    merged_intervals: list[tuple[int, int]] = []
    if intervals:
        intervals.sort()
        cur_s, cur_e = intervals[0]
        for s, e in intervals[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                merged_intervals.append((cur_s, cur_e))
                cur_s, cur_e = s, e
        merged_intervals.append((cur_s, cur_e))

    if extra_indices:
        interval_starts = [s for s, _ in merged_intervals]
        dedup_extra: list[int] = []
        seen_extra: set[int] = set()
        for r in extra_indices:
            if r in seen_extra:
                continue
            if merged_intervals:
                pos_i = bisect_right(interval_starts, r) - 1
                if pos_i >= 0 and r < merged_intervals[pos_i][1]:
                    continue
            seen_extra.add(r)
            dedup_extra.append(r)
        extra_indices = dedup_extra

    row_ids_path = (
        snapshot.view_row_ids_path
        if snapshot.view_row_ids_path is not None
        else snapshot.base_row_ids_path
    )

    total_rows_work = sum(e - s for s, e in merged_intervals) + len(extra_indices)
    total_cell_work = max(1, total_rows_work * len(target_cols))
    done_cells = 0

    cell_count = 0
    non_empty_count = 0
    numeric_count = 0
    sum_val = 0.0
    min_val: float | None = None
    max_val: float | None = None

    def _merge_partial(
        c_cnt: int, ne_cnt: int, n_cnt: int, s_val: float, mn: float | None, mx: float | None
    ) -> None:
        nonlocal cell_count, non_empty_count, numeric_count, sum_val, min_val, max_val
        cell_count += c_cnt
        non_empty_count += ne_cnt
        if n_cnt > 0:
            numeric_count += n_cnt
            sum_val += s_val
            if mn is not None:
                min_val = mn if min_val is None else min(min_val, mn)
            if mx is not None:
                max_val = mx if max_val is None else max(max_val, mx)

    def _accumulate_frame(cols: Sequence[ColumnRef], phys_ids: Sequence[int] | np.ndarray) -> None:
        df = read_columns_as_polars_frame(
            cols,
            phys_ids,
            temp_store,
            overlay=overlay,
            use_cache=(temp_store.memory_mode != "eco"),
        )
        for col in cols:
            s = df.get_column(col.col_id)
            if len(s) == 0:
                continue
            _merge_partial(*_polars_accumulate_series(s))

    # Pre-index overlay physical row IDs per column for O(1) batch-dirty checks
    dirty_batches_by_col: dict[str, set[int]] = {}
    for col in target_cols:
        col_ov = overlay.get(col.col_id)
        if col_ov:
            dirty_batches_by_col[col.col_id] = {pid // BATCH_SIZE for pid in col_ov}

    # Fast vectorized Polars path when rows are identity-mapped (no active filter/sort/deletes)
    if row_ids_path is None:
        use_batch_cache = temp_store.memory_mode != "eco"
        null_cols: list[ColumnRef] = []
        by_ipc_path: dict[Path, list[ColumnRef]] = {}
        for col in target_cols:
            if col.ipc_path is None:
                null_cols.append(col)
            else:
                by_ipc_path.setdefault(col.ipc_path, []).append(col)

        if null_cols:
            for start, stop in merged_intervals:
                span = stop - start
                for col in null_cols:
                    if dirty_batches_by_col.get(col.col_id):
                        pos = start
                        while pos < stop:
                            if cancel is not None:
                                cancel.raise_if_cancelled()
                            take = min(BATCH_SIZE, stop - pos)
                            _accumulate_frame([col], range(pos, pos + take))
                            pos += take
                            done_cells += take
                            pct = min(99, int((done_cells * 100) // total_cell_work))
                            progress(pct, t("engine.operations.stats_progress", pct=pct))
                    else:
                        cell_count += span
                        done_cells += span
                        pct = min(99, int((done_cells * 100) // total_cell_work))
                        progress(pct, t("engine.operations.stats_progress", pct=pct))

        for ipc_path, file_cols in by_ipc_path.items():
            reader = temp_store.open_reader(ipc_path)
            num_batches = reader.num_record_batches
            schema = reader.schema
            col_meta = [
                (
                    col,
                    schema.get_field_index(col.physical_name),
                    dirty_batches_by_col.get(col.col_id),
                )
                for col in file_cols
            ]

            for start, stop in merged_intervals:
                pos = start
                while pos < stop:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    b_idx = pos // BATCH_SIZE
                    b_off = pos % BATCH_SIZE
                    take = min(BATCH_SIZE - b_off, stop - pos)

                    clean_cols: list[ColumnRef] = []
                    fallback_cols: list[ColumnRef] = []
                    for col, arrow_idx, dirty_batches in col_meta:
                        if (
                            arrow_idx >= 0
                            and b_idx < num_batches
                            and (dirty_batches is None or b_idx not in dirty_batches)
                        ):
                            clean_cols.append(col)
                        else:
                            fallback_cols.append(col)

                    if clean_cols:
                        batch_arrays = temp_store.get_columns_batch(
                            ipc_path,
                            b_idx,
                            [c.physical_name for c in clean_cols],
                            use_cache=use_batch_cache,
                        )
                        for arr in batch_arrays:
                            if b_off > 0 or take < len(arr):
                                arr = arr.slice(b_off, min(take, max(0, len(arr) - b_off)))
                            _merge_partial(*_polars_accumulate_arrow_array(arr))
                            if len(arr) < take:
                                cell_count += take - len(arr)

                    if fallback_cols:
                        _accumulate_frame(fallback_cols, range(pos, pos + take))

                    pos += take
                    done_cells += take * len(file_cols)
                    pct = min(99, int((done_cells * 100) // total_cell_work))
                    progress(pct, t("engine.operations.stats_progress", pct=pct))
    else:
        use_batch_cache = temp_store.memory_mode != "eco"
        phys_count = snapshot.physical_row_count
        # Sorted or multi-batch non-identity views: scan in physical batch order via bool mask
        if phys_count > 0 and (bool(snapshot.active_sorts) or total_rows_work > BATCH_SIZE):
            sel_phys_mask = np.zeros(phys_count, dtype=np.bool_)
            sel_ins_pids: list[int] = []
            ins_bit = np.uint32(INSERTED_ROW_BIT)
            phys_lim = np.uint32(phys_count)

            for start, stop in merged_intervals:
                pos = start
                while pos < stop:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    take = min(BATCH_SIZE, stop - pos)
                    pids_arr = read_row_ids_slice_numpy(
                        row_ids_path, pos, take, temp_store, use_cache=use_batch_cache
                    )
                    ins_sel = pids_arr >= ins_bit
                    if np.any(ins_sel):
                        sel_ins_pids.extend(int(x) for x in pids_arr[ins_sel].tolist())
                        p_arr = pids_arr[~ins_sel]
                    else:
                        p_arr = pids_arr
                    if p_arr.size > 0:
                        valid = p_arr[p_arr < phys_lim]
                        if valid.size > 0:
                            sel_phys_mask[valid] = True
                    pos += take

            if extra_indices:
                for off in range(0, len(extra_indices), BATCH_SIZE):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    chunk_vrows = extra_indices[off : off + BATCH_SIZE]
                    pids_arr = np.asarray(
                        resolve_visual_rows(snapshot, chunk_vrows, temp_store), dtype=np.uint32
                    )
                    ins_sel = pids_arr >= ins_bit
                    if np.any(ins_sel):
                        sel_ins_pids.extend(int(x) for x in pids_arr[ins_sel].tolist())
                        p_arr = pids_arr[~ins_sel]
                    else:
                        p_arr = pids_arr
                    if p_arr.size > 0:
                        valid = p_arr[p_arr < phys_lim]
                        if valid.size > 0:
                            sel_phys_mask[valid] = True
                extra_indices = []  # already absorbed into sel_phys_mask / sel_ins_pids

            null_cols = [c for c in target_cols if c.ipc_path is None]
            by_ipc_path_s: dict[Path, list[ColumnRef]] = {}
            for col in target_cols:
                if col.ipc_path is not None:
                    by_ipc_path_s.setdefault(col.ipc_path, []).append(col)

            num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE
            if null_cols:
                total_phys_hits = int(np.count_nonzero(sel_phys_mask))
                for col in null_cols:
                    if dirty_batches_by_col.get(col.col_id):
                        for b_idx in range(num_batches):
                            if cancel is not None:
                                cancel.raise_if_cancelled()
                            b_start = b_idx * BATCH_SIZE
                            b_len = min(BATCH_SIZE, phys_count - b_start)
                            sub_m = sel_phys_mask[b_start : b_start + b_len]
                            hit_offs = np.flatnonzero(sub_m)
                            if hit_offs.size == 0:
                                continue
                            _accumulate_frame([col], b_start + hit_offs)
                            done_cells += int(hit_offs.size)
                            pct = min(99, int((done_cells * 100) // total_cell_work))
                            progress(pct, t("engine.operations.stats_progress", pct=pct))
                    else:
                        cell_count += total_phys_hits
                        done_cells += total_phys_hits
                        pct = min(99, int((done_cells * 100) // total_cell_work))
                        progress(pct, t("engine.operations.stats_progress", pct=pct))

            for ipc_path, file_cols in by_ipc_path_s.items():
                reader = temp_store.open_reader(ipc_path)
                file_batches = reader.num_record_batches
                schema = reader.schema
                col_meta = [
                    (
                        col,
                        schema.get_field_index(col.physical_name),
                        dirty_batches_by_col.get(col.col_id),
                    )
                    for col in file_cols
                ]
                for b_idx in range(num_batches):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    b_start = b_idx * BATCH_SIZE
                    b_len = min(BATCH_SIZE, phys_count - b_start)
                    sub_m = sel_phys_mask[b_start : b_start + b_len]
                    hits = int(np.count_nonzero(sub_m))
                    if hits == 0:
                        continue
                    full_b = hits == b_len
                    clean_cols_s: list[ColumnRef] = []
                    fallback_cols_s: list[ColumnRef] = []
                    for col, arrow_idx, dirty_batches in col_meta:
                        if (
                            arrow_idx >= 0
                            and b_idx < file_batches
                            and (dirty_batches is None or b_idx not in dirty_batches)
                        ):
                            clean_cols_s.append(col)
                        else:
                            fallback_cols_s.append(col)

                    if clean_cols_s:
                        batch_arrays = temp_store.get_columns_batch(
                            ipc_path,
                            b_idx,
                            [c.physical_name for c in clean_cols_s],
                            use_cache=use_batch_cache,
                        )
                        pa_mask = None if full_b else pa.array(sub_m)
                        for col_c, arr in zip(clean_cols_s, batch_arrays, strict=True):
                            if len(arr) > b_len:
                                arr = arr.slice(0, b_len)
                            if len(arr) == b_len:
                                target_arr = arr if full_b else pc.filter(arr, pa_mask)
                                _merge_partial(*_polars_accumulate_arrow_array(target_arr))
                            else:
                                hit_pids = b_start + np.flatnonzero(sub_m)
                                _accumulate_frame([col_c], hit_pids)
                    if fallback_cols_s:
                        fb_pids: Sequence[int] | np.ndarray = (
                            range(b_start, b_start + b_len)
                            if full_b
                            else (b_start + np.flatnonzero(sub_m))
                        )
                        _accumulate_frame(fallback_cols_s, fb_pids)

                    done_cells += hits * len(file_cols)
                    pct = min(99, int((done_cells * 100) // total_cell_work))
                    progress(pct, t("engine.operations.stats_progress", pct=pct))

            if sel_ins_pids:
                for off in range(0, len(sel_ins_pids), BATCH_SIZE):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    chunk_ins = sel_ins_pids[off : off + BATCH_SIZE]
                    _accumulate_frame(target_cols, chunk_ins)
                    done_cells += len(chunk_ins) * len(target_cols)
                    pct = min(99, int((done_cells * 100) // total_cell_work))
                    progress(pct, t("engine.operations.stats_progress", pct=pct))
        else:
            for start, stop in merged_intervals:
                pos = start
                while pos < stop:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    take = min(BATCH_SIZE, stop - pos)
                    pids_arr = read_row_ids_slice_numpy(
                        row_ids_path, pos, take, temp_store, use_cache=use_batch_cache
                    )
                    _accumulate_frame(target_cols, pids_arr)
                    pos += take
                    done_cells += take * len(target_cols)
                    pct = min(99, int((done_cells * 100) // total_cell_work))
                    progress(pct, t("engine.operations.stats_progress", pct=pct))

    if extra_indices:
        for off in range(0, len(extra_indices), BATCH_SIZE):
            if cancel is not None:
                cancel.raise_if_cancelled()
            chunk_vrows = extra_indices[off : off + BATCH_SIZE]
            if row_ids_path is not None:
                pids: Sequence[int] = resolve_visual_rows(snapshot, chunk_vrows, temp_store)
            else:
                pids = chunk_vrows
            _accumulate_frame(target_cols, pids)
            done_cells += len(chunk_vrows) * len(target_cols)
            pct = min(99, int((done_cells * 100) // total_cell_work))
            progress(pct, t("engine.operations.stats_progress", pct=pct))

    if numeric_count == 0:
        return SelectionStats(
            cell_count=cell_count,
            non_empty_count=non_empty_count,
            numeric_count=0,
        )

    return SelectionStats(
        cell_count=cell_count,
        non_empty_count=non_empty_count,
        numeric_count=numeric_count,
        sum_val=sum_val,
        avg_val=sum_val / numeric_count,
        min_val=min_val,
        max_val=max_val,
    )


# ---------------------------------------------------------------------------
# Phase 5: Mass Operations (Delete Filtered, Every N-th, Dedup, Text, Split)
# ---------------------------------------------------------------------------


def _filter_chunk_by_membership(
    chunk: np.ndarray,
    phys_mask: np.ndarray,
    inserted_set: set[int],
    keep_matches: bool,
) -> np.ndarray:
    """Keep or exclude entries in `chunk` based on `(phys_mask, inserted_set)`."""
    n = int(chunk.size)
    if n == 0:
        return chunk
    in_set = np.zeros(n, dtype=np.bool_)
    base_mask = chunk < INSERTED_ROW_BIT
    if np.any(base_mask) and phys_mask.size > 0:
        base_positions = np.flatnonzero(base_mask)
        base_ids = chunk[base_positions]
        valid = base_ids < phys_mask.size
        if np.any(valid):
            in_set[base_positions[valid]] = phys_mask[base_ids[valid]]
    if inserted_set and not np.all(base_mask):
        ins_positions = np.flatnonzero(~base_mask)
        for pos in ins_positions:
            if int(chunk[pos]) in inserted_set:
                in_set[pos] = True
    keep = in_set if keep_matches else ~in_set
    if np.all(keep):
        return chunk
    return chunk[keep]


def delete_filtered_rows_op(
    snapshot: TableSnapshot,
    keep_instead_of_delete: bool,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> TableSnapshot:
    """Delete visible filtered rows (or keep only visible rows) via pure UInt32 row masks."""
    if not snapshot.active_filters or snapshot.view_row_ids_path is None:
        return snapshot

    progress(0, t("engine.operations.row_index_start"))
    view_mask, view_inserted = build_pid_membership(
        snapshot.view_row_ids_path,
        snapshot.visible_rows,
        snapshot.physical_row_count,
        temp_store,
        cancel=cancel,
    )

    total_base = snapshot.total_rows

    def _surviving_chunks() -> Iterator[np.ndarray]:
        processed = 0
        for chunk in iter_row_id_chunks(snapshot.base_row_ids_path, total_base, temp_store):
            if cancel is not None:
                cancel.raise_if_cancelled()
            filtered = _filter_chunk_by_membership(
                chunk,
                view_mask,
                view_inserted,
                keep_matches=keep_instead_of_delete,
            )
            if filtered.size > 0:
                yield filtered
            processed += int(chunk.size)
            pct = min(99, int((processed * 100) // max(total_base, 1)))
            progress(pct, t("engine.operations.row_index_progress", pct=pct))

    new_base_path, surviving_count = write_row_id_chunks(
        _surviving_chunks(),
        temp_store=temp_store,
        prefix="rows",
        cancel=cancel,
    )
    removed = total_base - surviving_count
    desc = (
        t("engine.operations.keep_filtered_desc", removed=removed)
        if keep_instead_of_delete
        else t("engine.operations.delete_filtered_desc", removed=removed)
    )
    progress(100, t("engine.operations.rows_removed_done", count=removed))
    return replace(
        snapshot,
        description=desc,
        base_row_ids_path=new_base_path,
        total_rows=surviving_count,
        view_row_ids_path=None,
        visible_rows=surviving_count,
        active_filters=(),
        active_sorts=(),
    )


def delete_every_nth_row_op(
    snapshot: TableSnapshot,
    n: int,
    offset: int,
    on_visible_only: bool,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> TableSnapshot:
    """Delete every n-th row (`n >= 2`) starting at 0-based `offset` via UInt32 masking."""
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    if offset < 0:
        raise ValueError(f"offset must be >= 0, got {offset}")

    progress(0, t("engine.operations.delete_nth_start", n=n))

    def _keep_mask_for_range(start_idx: int, length: int) -> np.ndarray:
        indices = np.arange(start_idx, start_idx + length, dtype=np.int64)
        delete_mask = (indices >= offset) & (((indices - offset) % n) == 0)
        return ~delete_mask

    if on_visible_only and snapshot.view_row_ids_path is not None:
        del_phys_mask = np.zeros(max(snapshot.physical_row_count, 0), dtype=np.bool_)
        del_inserted: set[int] = set()
        n_vis = snapshot.visible_rows
        track_base_idx = is_filtered_unsorted(snapshot)

        if track_base_idx:
            view_src_path = snapshot.view_row_ids_path

            def _new_view_chunks_with_base() -> Iterator[tuple[np.ndarray, np.ndarray]]:
                pos = 0
                deleted_so_far = 0
                for chunk, base_chunk in iter_view_row_id_and_base_idx_chunks(
                    view_src_path, temp_store
                ):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    sz = int(chunk.size)
                    keep = _keep_mask_for_range(pos, sz)
                    del_m = ~keep
                    d_here = int(np.count_nonzero(del_m))
                    if d_here > 0:
                        removed_ids = chunk[del_m]
                        base_m = removed_ids < INSERTED_ROW_BIT
                        if np.any(base_m) and del_phys_mask.size > 0:
                            b_ids = removed_ids[base_m]
                            del_phys_mask[b_ids[b_ids < del_phys_mask.size]] = True
                        if not np.all(base_m):
                            del_inserted.update(int(x) for x in removed_ids[~base_m].tolist())
                    if np.any(keep):
                        del_prefix = np.cumsum(del_m, dtype=np.uint32) + np.uint32(deleted_so_far)
                        kept_b = base_chunk[keep]
                        shift = del_prefix[keep]
                        adj_b = np.where(kept_b >= shift, kept_b - shift, np.uint32(0)).astype(
                            np.uint32, copy=False
                        )
                        yield chunk[keep], adj_b
                    deleted_so_far += d_here
                    pos += sz
                    pct = min(50, int((pos * 50) // max(n_vis, 1)))
                    progress(pct, t("engine.operations.update_view_progress", pct=pct))

            new_view_path, new_visible = write_view_row_id_chunks_with_base_idx(
                _new_view_chunks_with_base(),
                temp_store=temp_store,
                prefix="view_row_ids",
                cancel=cancel,
            )
        else:
            def _new_view_chunks() -> Iterator[np.ndarray]:
                pos = 0
                for chunk in iter_row_id_chunks(snapshot.view_row_ids_path, n_vis, temp_store):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    sz = int(chunk.size)
                    keep = _keep_mask_for_range(pos, sz)
                    if not np.all(keep):
                        removed_ids = chunk[~keep]
                        base_m = removed_ids < INSERTED_ROW_BIT
                        if np.any(base_m) and del_phys_mask.size > 0:
                            b_ids = removed_ids[base_m]
                            del_phys_mask[b_ids[b_ids < del_phys_mask.size]] = True
                        if not np.all(base_m):
                            del_inserted.update(int(x) for x in removed_ids[~base_m].tolist())
                    if np.any(keep):
                        yield chunk[keep]
                    pos += sz
                    pct = min(50, int((pos * 50) // max(n_vis, 1)))
                    progress(pct, t("engine.operations.update_view_progress", pct=pct))

            new_view_path, new_visible = write_row_id_chunks(
                _new_view_chunks(),
                temp_store=temp_store,
                prefix="view_row_ids",
                cancel=cancel,
            )
        if new_visible == n_vis:
            temp_store.remove_file(new_view_path)
            return snapshot

        total_base = snapshot.total_rows

        def _filtered_base_chunks() -> Iterator[np.ndarray]:
            pos = 0
            for chunk in iter_row_id_chunks(snapshot.base_row_ids_path, total_base, temp_store):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                kept = _filter_chunk_by_membership(
                    chunk, del_phys_mask, del_inserted, keep_matches=False
                )
                if kept.size > 0:
                    yield kept
                pos += int(chunk.size)
                pct = 50 + min(49, int((pos * 49) // max(total_base, 1)))
                progress(pct, t("engine.operations.update_row_index_progress", pct=pct))

        try:
            new_base_path, new_total = write_row_id_chunks(
                _filtered_base_chunks(),
                temp_store=temp_store,
                prefix="rows",
                cancel=cancel,
            )
        except BaseException:
            temp_store.remove_file(new_view_path)
            raise

        removed_cnt = total_base - new_total
        progress(100, t("engine.operations.rows_deleted_done", count=removed_cnt))
        return replace(
            snapshot,
            description=t("engine.operations.delete_nth_desc", n=n, removed=removed_cnt),
            base_row_ids_path=new_base_path,
            total_rows=new_total,
            view_row_ids_path=new_view_path,
            visible_rows=new_visible,
        )

    # Apply directly to base_row_ids
    total_base = snapshot.total_rows
    del_phys_mask = np.zeros(max(snapshot.physical_row_count, 0), dtype=np.bool_)
    del_inserted = set()
    has_view = snapshot.view_row_ids_path is not None

    def _new_base_chunks() -> Iterator[np.ndarray]:
        pos = 0
        for chunk in iter_row_id_chunks(snapshot.base_row_ids_path, total_base, temp_store):
            if cancel is not None:
                cancel.raise_if_cancelled()
            sz = int(chunk.size)
            keep = _keep_mask_for_range(pos, sz)
            if has_view and not np.all(keep):
                removed_ids = chunk[~keep]
                base_m = removed_ids < INSERTED_ROW_BIT
                if np.any(base_m) and del_phys_mask.size > 0:
                    b_ids = removed_ids[base_m]
                    del_phys_mask[b_ids[b_ids < del_phys_mask.size]] = True
                if not np.all(base_m):
                    del_inserted.update(int(x) for x in removed_ids[~base_m].tolist())
            if np.any(keep):
                yield chunk[keep]
            pos += sz
            scale = 80 if has_view else 100
            cap = 80 if has_view else 99
            pct = min(cap, int((pos * scale) // max(total_base, 1)))
            progress(pct, t("engine.operations.delete_nth_progress", n=n, pct=pct))

    new_base_path, new_total = write_row_id_chunks(
        _new_base_chunks(),
        temp_store=temp_store,
        prefix="rows",
        cancel=cancel,
    )
    if new_total == total_base:
        temp_store.remove_file(new_base_path)
        return snapshot

    synced_view_path: Path | None = None
    new_visible = new_total
    if has_view and snapshot.view_row_ids_path is not None:
        if is_filtered_unsorted(snapshot):
            view_src_path_all = snapshot.view_row_ids_path

            def _sync_view_chunks_with_base() -> Iterator[tuple[np.ndarray, np.ndarray]]:
                for chunk, base_chunk in iter_view_row_id_and_base_idx_chunks(
                    view_src_path_all, temp_store
                ):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    # Membership check for deleted rows
                    keep_m = np.ones(chunk.size, dtype=np.bool_)
                    base_ids_m = chunk < INSERTED_ROW_BIT
                    if np.any(base_ids_m) and del_phys_mask.size > 0:
                        b_vals = chunk[base_ids_m]
                        in_b = b_vals < del_phys_mask.size
                        del_hits = np.zeros(b_vals.size, dtype=np.bool_)
                        if np.any(in_b):
                            del_hits[in_b] = del_phys_mask[b_vals[in_b]]
                        keep_m[base_ids_m] = ~del_hits
                    if del_inserted and not np.all(base_ids_m):
                        ins_vals = chunk[~base_ids_m]
                        ins_arr = np.fromiter(
                            del_inserted, dtype=np.uint32, count=len(del_inserted)
                        )
                        keep_m[~base_ids_m] = ~np.isin(ins_vals, ins_arr)
                    if np.any(keep_m):
                        kept_ids = chunk[keep_m]
                        kept_b = base_chunk[keep_m].astype(np.int64, copy=False)
                        deleted_before = np.where(
                            kept_b >= offset, ((kept_b - offset) // n) + 1, 0
                        )
                        new_b = np.maximum(0, kept_b - deleted_before).astype(np.uint32)
                        yield kept_ids, new_b

            try:
                synced_view_path, new_visible = write_view_row_id_chunks_with_base_idx(
                    _sync_view_chunks_with_base(),
                    temp_store=temp_store,
                    prefix="view_row_ids",
                    cancel=cancel,
                )
            except BaseException:
                temp_store.remove_file(new_base_path)
                raise
        else:
            def _sync_view_chunks() -> Iterator[np.ndarray]:
                for chunk in iter_row_id_chunks(
                    snapshot.view_row_ids_path, snapshot.visible_rows, temp_store
                ):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    kept = _filter_chunk_by_membership(
                        chunk, del_phys_mask, del_inserted, keep_matches=False
                    )
                    if kept.size > 0:
                        yield kept

            try:
                synced_view_path, new_visible = write_row_id_chunks(
                    _sync_view_chunks(),
                    temp_store=temp_store,
                    prefix="view_row_ids",
                    cancel=cancel,
                )
            except BaseException:
                temp_store.remove_file(new_base_path)
                raise

    removed_cnt = total_base - new_total
    progress(100, t("engine.operations.rows_deleted_done", count=removed_cnt))
    return replace(
        snapshot,
        description=t("engine.operations.delete_nth_desc", n=n, removed=removed_cnt),
        base_row_ids_path=new_base_path,
        total_rows=new_total,
        view_row_ids_path=synced_view_path,
        visible_rows=new_visible,
    )


def deduplicate_op(
    snapshot: TableSnapshot,
    subset_col_ids: list[str],
    keep: Literal["first", "last"],
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    *,
    ooc_threshold_bytes: int | None = None,
) -> tuple[TableSnapshot, int]:
    """Remove duplicate rows by `subset_col_ids` via hybrid RAM-First / Polars 2.2 OOC."""
    col_map = {c.col_id: c for c in snapshot.columns}
    target_ids = subset_col_ids if subset_col_ids else [c.col_id for c in snapshot.columns]
    for cid in target_ids:
        if cid not in col_map:
            raise KeyError(f"Unknown column id: {cid!r}")
    if not target_ids or snapshot.total_rows <= 1:
        return snapshot, 0

    dedup_cols = tuple(col_map[cid] for cid in target_ids)
    total_base = snapshot.total_rows
    use_batch_cache = temp_store.memory_mode != "eco"
    progress(0, t("engine.operations.dedup_start"))

    def _stream_dedup_key_batches() -> Iterator[pl.DataFrame]:
        processed = 0
        for chunk in iter_row_id_chunks(snapshot.base_row_ids_path, total_base, temp_store):
            if cancel is not None:
                cancel.raise_if_cancelled()
            yield read_columns_as_polars_frame(
                dedup_cols,
                chunk,
                temp_store,
                overlay=overlay,
                use_cache=use_batch_cache,
                row_id_col="__row_id__",
            )
            processed += int(chunk.size)
            pct = min(70, int((processed * 70) // max(total_base, 1)))
            progress(
                pct,
                t("engine.operations.dedup_read_keys", processed=processed, total=total_base),
            )

    new_base_path, written_base, _used_ooc = deduplicate_key_batches_hybrid(
        key_batches=_stream_dedup_key_batches(),
        target_ids=target_ids,
        keep=keep,
        total_base=total_base,
        col_map=col_map,
        overlay=overlay,
        temp_store=temp_store,
        write_row_ids_fn=lambda chunks: write_row_id_chunks(
            chunks,
            temp_store=temp_store,
            prefix="rows",
            cancel=cancel,
        ),
        cancel=cancel,
        progress=progress,
        ooc_threshold_bytes=ooc_threshold_bytes,
    )

    removed_count = total_base - written_base
    if new_base_path is None or removed_count == 0:
        progress(100, t("engine.operations.dedup_none"))
        return snapshot, 0

    new_view_path: Path | None = None
    new_visible = written_base
    if snapshot.view_row_ids_path is not None:
        if is_filtered_unsorted(snapshot):
            view_mask, view_inserted = build_pid_membership(
                snapshot.view_row_ids_path,
                snapshot.visible_rows,
                snapshot.physical_row_count,
                temp_store,
                cancel=cancel,
            )

            def _sync_view_with_base() -> Iterator[tuple[np.ndarray, np.ndarray]]:
                base_pos = 0
                for chunk in iter_row_id_chunks(new_base_path, written_base, temp_store):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    sz = int(chunk.size)
                    keep_m = np.zeros(sz, dtype=np.bool_)
                    base_ids_m = chunk < INSERTED_ROW_BIT
                    if np.any(base_ids_m) and view_mask.size > 0:
                        b_vals = chunk[base_ids_m]
                        in_b = b_vals < view_mask.size
                        hits = np.zeros(b_vals.size, dtype=np.bool_)
                        if np.any(in_b):
                            hits[in_b] = view_mask[b_vals[in_b]]
                        keep_m[base_ids_m] = hits
                    if view_inserted and not np.all(base_ids_m):
                        ins_vals = chunk[~base_ids_m]
                        ins_arr = np.fromiter(
                            view_inserted, dtype=np.uint32, count=len(view_inserted)
                        )
                        keep_m[~base_ids_m] = np.isin(ins_vals, ins_arr)
                    if np.any(keep_m):
                        b_indices = np.arange(base_pos, base_pos + sz, dtype=np.uint32)[keep_m]
                        yield chunk[keep_m], b_indices
                    base_pos += sz

            try:
                new_view_path, new_visible = write_view_row_id_chunks_with_base_idx(
                    _sync_view_with_base(),
                    temp_store=temp_store,
                    prefix="view_row_ids",
                    cancel=cancel,
                )
            except BaseException:
                temp_store.remove_file(new_base_path)
                raise
        else:
            surv_mask, surv_inserted = build_pid_membership(
                new_base_path, written_base, snapshot.physical_row_count, temp_store, cancel=cancel
            )

            def _sync_view() -> Iterator[np.ndarray]:
                for chunk in iter_row_id_chunks(
                    snapshot.view_row_ids_path, snapshot.visible_rows, temp_store
                ):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    kept = _filter_chunk_by_membership(
                        chunk, surv_mask, surv_inserted, keep_matches=True
                    )
                    if kept.size > 0:
                        yield kept

            try:
                new_view_path, new_visible = write_row_id_chunks(
                    _sync_view(),
                    temp_store=temp_store,
                    prefix="view_row_ids",
                    cancel=cancel,
                )
            except BaseException:
                temp_store.remove_file(new_base_path)
                raise

    progress(100, t("engine.operations.dedup_done", count=removed_count))
    new_snap = replace(
        snapshot,
        description=t("engine.operations.dedup_desc", removed=removed_count),
        base_row_ids_path=new_base_path,
        total_rows=written_base,
        view_row_ids_path=new_view_path,
        visible_rows=new_visible,
    )
    return new_snap, removed_count


def _apply_polars_text_transform(series: pl.Series, mode: TextTransformMode) -> pl.Series:
    if mode == "trim":
        return series.str.strip_chars()
    if mode == "upper":
        return series.str.to_uppercase()
    if mode == "lower":
        return series.str.to_lowercase()
    if mode == "title":
        return series.str.to_titlecase()
    raise ValueError(f"Unsupported text transform mode: {mode!r}")


def _apply_python_text_transform(text: str, mode: TextTransformMode) -> str:
    if mode == "trim":
        return text.strip()
    if mode == "upper":
        return text.upper()
    if mode == "lower":
        return text.lower()
    if mode == "title":
        return text.title()
    raise ValueError(f"Unsupported text transform mode: {mode!r}")


def transform_text_op(
    snapshot: TableSnapshot,
    col_ids: list[str],
    mode: TextTransformMode,
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> tuple[tuple[ColumnRef, ...], EditOverlay]:
    """Stream target columns through Polars string transforms (batch-outer grouped by IPC file)."""
    if mode not in ("trim", "upper", "lower", "title"):
        raise ValueError(f"Unsupported text transform mode: {mode!r}")
    col_map = {c.col_id: c for c in snapshot.columns}
    for cid in col_ids:
        if cid not in col_map:
            raise KeyError(f"Unknown column id: {cid!r}")
    target_set = set(col_ids)
    if not target_set:
        return snapshot.columns, overlay

    phys_count = snapshot.physical_row_count
    num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE if phys_count > 0 else 0
    use_batch_cache = temp_store.memory_mode != "eco"

    updated_cols = list(snapshot.columns)
    cur_overlay = overlay
    target_entries: list[tuple[int, ColumnRef]] = [
        (idx, c) for idx, c in enumerate(snapshot.columns) if c.col_id in target_set
    ]
    total_col_batches = max(len(target_entries) * max(num_batches, 1), 1)
    done_col_batches = 0

    progress(0, t("engine.operations.text_transform_start", mode=mode))

    edits_by_col_batch: dict[str, dict[int, list[tuple[int, Any]]]] = {}
    inserted_updates_by_col: dict[str, dict[int, Any]] = {}
    for _idx, col in target_entries:
        col_edits = cur_overlay.get(col.col_id) or {}
        eb: dict[int, list[tuple[int, Any]]] = {}
        ins_upd: dict[int, Any] = {}
        for pid, val in col_edits.items():
            if 0 <= pid < phys_count:
                eb.setdefault(pid // BATCH_SIZE, []).append((pid % BATCH_SIZE, val))
            elif pid >= INSERTED_ROW_BIT and val is not None:
                text = val if isinstance(val, str) else str(val)
                ins_upd[pid] = _apply_python_text_transform(text, mode)
        edits_by_col_batch[col.col_id] = eb
        if ins_upd:
            inserted_updates_by_col[col.col_id] = ins_upd

    created_sidecars: list[Path] = []
    open_writers: list[ManagedIpcWriter] = []
    try:
        if phys_count > 0:
            groups: dict[Path | None, list[tuple[int, ColumnRef]]] = {}
            for entry in target_entries:
                groups.setdefault(entry[1].ipc_path, []).append(entry)

            for g_path, g_entries in groups.items():
                src_reader = temp_store.open_reader(g_path) if g_path is not None else None
                src_num_batches = src_reader.num_record_batches if src_reader is not None else 0
                field_ok = [
                    (
                        src_reader is not None
                        and src_reader.schema.get_field_index(col.physical_name) >= 0
                    )
                    for _idx, col in g_entries
                ]
                n_g = len(g_entries)
                phys_names = [col.physical_name or col.col_id for _idx, col in g_entries]
                schemas = [pa.schema([pa.field(pn, pa.large_string())]) for pn in phys_names]
                sidecar_paths = [
                    temp_store.next_path(prefix="sidecar", suffix=".arrow") for _ in range(n_g)
                ]
                writers: list[ManagedIpcWriter] = []
                for sc_p, sc_schema in zip(sidecar_paths, schemas, strict=True):
                    w = temp_store.create_writer(sc_p, sc_schema)
                    writers.append(w)
                    open_writers.append(w)
                    created_sidecars.append(sc_p)

                for b_idx in range(num_batches):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    expected_rows = min(BATCH_SIZE, phys_count - b_idx * BATCH_SIZE)

                    batch_arrs: list[pa.Array | None] = [None] * n_g
                    if g_path is not None and b_idx < src_num_batches:
                        req_names: list[str] = []
                        req_pos: list[int] = []
                        for g_i, (_col_idx, col) in enumerate(g_entries):
                            if field_ok[g_i]:
                                req_names.append(col.physical_name)
                                req_pos.append(g_i)
                        if req_names:
                            fetched = temp_store.get_columns_batch(
                                g_path, b_idx, req_names, use_cache=use_batch_cache
                            )
                            for g_i, arr in zip(req_pos, fetched, strict=True):
                                batch_arrs[g_i] = arr

                    for g_i, (_col_idx, col) in enumerate(g_entries):
                        pn = phys_names[g_i]
                        b_edits = edits_by_col_batch[col.col_id].get(b_idx)
                        if batch_arrs[g_i] is None and not b_edits:
                            out_arr: pa.Array = pa.nulls(expected_rows, type=pa.large_string())
                        else:
                            str_series = arrow_to_string_series_with_batch_edits(
                                batch_arrs[g_i], expected_rows, pn, b_edits
                            )
                            transformed = _apply_polars_text_transform(str_series, mode)
                            out_arr = transformed.to_arrow().cast(pa.large_string())
                        writers[g_i].write_batch(
                            pa.RecordBatch.from_arrays([out_arr], schema=schemas[g_i])
                        )
                        done_col_batches += 1

                    overall_pct = min(99, int((done_col_batches * 100) // total_col_batches))
                    progress(
                        overall_pct,
                        t(
                            "engine.operations.text_transform_col",
                            col=g_entries[-1][1].name,
                            pct=overall_pct,
                        ),
                    )

                for g_i, (col_idx, col) in enumerate(g_entries):
                    w = writers[g_i]
                    w.close()
                    open_writers.remove(w)
                    updated_cols[col_idx] = replace(
                        col,
                        ipc_path=sidecar_paths[g_i],
                        physical_name=phys_names[g_i],
                        dtype=pl.String(),
                    )
                    cur_overlay = cur_overlay.without_physical_edits(col.col_id, phys_count)

        if inserted_updates_by_col:
            cur_overlay = cur_overlay.with_edits(inserted_updates_by_col)
    except BaseException:
        for w in open_writers:
            try:
                w.abort()
            except Exception:
                pass
        for p in created_sidecars:
            temp_store.remove_file(p)
        raise

    progress(100, t("engine.operations.text_transform_done"))
    return tuple(updated_cols), cur_overlay


_VALID_SPLIT_QUOTE_CHARS: frozenset[str] = frozenset(("", '"', "'"))


def _validate_split_quote_char(quote_char: str) -> str:
    if quote_char not in _VALID_SPLIT_QUOTE_CHARS:
        raise ValueError(
            f"Unsupported quote_char {quote_char!r}; expected '', '\"', or \"'\"."
        )
    return quote_char


def _try_unquote_single_field(
    raw: str, quote_char: str, trim_whitespace: bool
) -> str | None:
    """If `raw` is a single quoted field (closed at end, or unclosed at EOF), unquote it."""
    cand = raw.strip() if trim_whitespace else raw
    if not cand or cand[0] != quote_char:
        return None
    n = len(cand)
    out: list[str] = []
    i = 1
    in_q = True
    while i < n:
        if cand[i] == quote_char:
            if i + 1 < n and cand[i + 1] == quote_char:
                out.append(quote_char)
                i += 2
            else:
                in_q = False
                i += 1
                break
        else:
            out.append(cand[i])
            i += 1
    if in_q or i == n:
        return "".join(out)
    return None


def _split_cell_text_max_parts(
    text: str,
    delimiter: str,
    *,
    max_parts: int | None,
    quote_char: str = "",
    trim_whitespace: bool = False,
) -> list[str]:
    """Split a single cell string without ever treating embedded newlines as row breaks."""
    if not delimiter:
        raise ValueError("Delimiter must not be empty.")
    _validate_split_quote_char(quote_char)
    if max_parts is not None and max_parts < 1:
        raise ValueError(f"max_parts must be >= 1, got {max_parts}")

    if not quote_char:
        parts = (
            text.split(delimiter)
            if max_parts is None
            else text.split(delimiter, max_parts - 1)
        )
        return [p.strip() for p in parts] if trim_whitespace else parts

    n = len(text)
    dlen = len(delimiter)
    parts = []
    i = 0

    while True:
        if max_parts is not None and len(parts) + 1 >= max_parts:
            rem = text[i:]
            unq = _try_unquote_single_field(rem, quote_char, trim_whitespace)
            if unq is not None:
                val = unq.strip() if trim_whitespace else unq
            else:
                val = rem.strip() if trim_whitespace else rem
            parts.append(val)
            break

        quoted = False
        if i < n and text[i] == quote_char:
            quoted = True
            i += 1
        elif trim_whitespace:
            k = i
            while k < n and text[k].isspace() and not text.startswith(delimiter, k):
                k += 1
            if k < n and text[k] == quote_char:
                quoted = True
                i = k + 1

        buf: list[str] = []
        if quoted:
            in_q = True
            while i < n:
                if in_q:
                    if text[i] == quote_char:
                        if i + 1 < n and text[i + 1] == quote_char:
                            buf.append(quote_char)
                            i += 2
                        else:
                            in_q = False
                            i += 1
                    else:
                        buf.append(text[i])
                        i += 1
                else:
                    if text.startswith(delimiter, i):
                        break
                    buf.append(text[i])
                    i += 1
        else:
            while i < n and not text.startswith(delimiter, i):
                buf.append(text[i])
                i += 1

        field_val = "".join(buf)
        parts.append(field_val.strip() if trim_whitespace else field_val)

        if i < n and text.startswith(delimiter, i):
            i += dlen
        else:
            break

    return parts


def split_cell_text(
    text: str,
    delimiter: str,
    *,
    max_splits: int = 0,
    quote_char: str = "",
    trim_whitespace: bool = False,
) -> list[str]:
    """Cell-local Text-to-Columns splitter shared by engine and live preview."""
    if max_splits < 0:
        raise ValueError(f"max_splits must be >= 0, got {max_splits}")
    max_parts = (max_splits + 1) if max_splits > 0 else None
    return _split_cell_text_max_parts(
        text,
        delimiter,
        max_parts=max_parts,
        quote_char=quote_char,
        trim_whitespace=trim_whitespace,
    )


def split_text_to_columns_op(
    snapshot: TableSnapshot,
    col_id: str,
    delimiter: str,
    max_splits: int,
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    trim_whitespace: bool = False,
    quote_char: str = "",
) -> tuple[tuple[ColumnRef, ...], EditOverlay]:
    """Split `col_id` by `delimiter` into sidecar columns inserted right of `col_id`."""
    if not delimiter:
        raise ValueError("Delimiter must not be empty.")
    if max_splits < 0:
        raise ValueError(f"max_splits must be >= 0, got {max_splits}")
    _validate_split_quote_char(quote_char)
    col_idx = next((i for i, c in enumerate(snapshot.columns) if c.col_id == col_id), -1)
    if col_idx < 0:
        raise KeyError(f"Unknown column id: {col_id!r}")

    src_col_ref = snapshot.columns[col_idx]
    phys_count = snapshot.physical_row_count
    num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE if phys_count > 0 else 0

    col_edits = overlay.get(col_id) or {}
    edits_by_batch: dict[int, list[tuple[int, Any]]] = {}
    inserted_vals: dict[int, str] = {}
    for pid, val in col_edits.items():
        if 0 <= pid < phys_count:
            b_idx = pid // BATCH_SIZE
            b_off = pid % BATCH_SIZE
            bucket = edits_by_batch.get(b_idx)
            if bucket is None:
                edits_by_batch[b_idx] = [(b_off, val)]
            else:
                bucket.append((b_off, val))
        elif pid >= INSERTED_ROW_BIT and val is not None:
            inserted_vals[pid] = val if isinstance(val, str) else str(val)

    src_reader = (
        temp_store.open_reader(src_col_ref.ipc_path)
        if src_col_ref.ipc_path is not None
        else None
    )
    src_arrow_idx = (
        src_reader.schema.get_field_index(src_col_ref.physical_name)
        if src_reader is not None
        else -1
    )

    def _read_str_batch(b_idx: int) -> pl.Series:
        expected_rows = min(BATCH_SIZE, phys_count - b_idx * BATCH_SIZE)
        batch_edits = edits_by_batch.get(b_idx)
        use_batch_cache = temp_store.memory_mode != "eco"
        if (
            src_reader is not None
            and src_col_ref.ipc_path is not None
            and src_arrow_idx >= 0
            and b_idx < src_reader.num_record_batches
            and not batch_edits
        ):
            src_col = temp_store.get_column_batch(
                src_col_ref.ipc_path,
                b_idx,
                src_col_ref.physical_name,
                use_cache=use_batch_cache,
            )
            if len(src_col) > expected_rows:
                src_col = src_col.slice(0, expected_rows)
            if len(src_col) == expected_rows:
                s = pl.from_arrow(src_col)
                if not isinstance(s, pl.Series):
                    s = pl.Series("src", src_col.to_pylist())
                return polars_series_to_display_str(s)
        return polars_series_to_display_str(
            read_columns_as_polars_frame(
                (src_col_ref,),
                range(b_idx * BATCH_SIZE, b_idx * BATCH_SIZE + expected_rows),
                temp_store,
                overlay=overlay,
                use_cache=use_batch_cache,
            )[src_col_ref.col_id]
        )

    progress(0, t("engine.operations.split_analyze", col=src_col_ref.name))

    # Determine number of output columns
    if max_splits > 0:
        num_parts = max_splits + 1
    else:
        max_delims = 0
        for b_idx in range(num_batches):
            if cancel is not None:
                cancel.raise_if_cancelled()
            s = _read_str_batch(b_idx)
            if not quote_char:
                batch_max = s.str.count_matches(delimiter, literal=True).max()
                if isinstance(batch_max, (int, float)) and int(batch_max) > max_delims:
                    max_delims = int(batch_max)
            else:
                q_mask = s.str.contains(quote_char, literal=True).fill_null(False)
                unquoted = s.filter(~q_mask)
                if len(unquoted) > 0:
                    u_max = unquoted.str.count_matches(delimiter, literal=True).max()
                    if isinstance(u_max, (int, float)) and int(u_max) > max_delims:
                        max_delims = int(u_max)
                quoted_s = s.filter(q_mask)
                if len(quoted_s) > 0:
                    for txt in quoted_s.to_list():
                        if isinstance(txt, str):
                            cnt = (
                                len(
                                    _split_cell_text_max_parts(
                                        txt,
                                        delimiter,
                                        max_parts=None,
                                        quote_char=quote_char,
                                        trim_whitespace=trim_whitespace,
                                    )
                                )
                                - 1
                            )
                            if cnt > max_delims:
                                max_delims = cnt
            pct = min(30, int(((b_idx + 1) * 30) // max(num_batches, 1)))
            progress(pct, t("engine.operations.split_count_cols", pct=pct))
        for txt in inserted_vals.values():
            if not quote_char:
                cnt = txt.count(delimiter)
            else:
                cnt = (
                    len(
                        _split_cell_text_max_parts(
                            txt,
                            delimiter,
                            max_parts=None,
                            quote_char=quote_char,
                            trim_whitespace=trim_whitespace,
                        )
                    )
                    - 1
                )
            if cnt > max_delims:
                max_delims = cnt
        num_parts = max(1, min(max_delims + 1, 256))

    new_col_ids = [f"col_{uuid.uuid4().hex[:12]}" for _ in range(num_parts)]
    field_names = [f"split_{i}" for i in range(num_parts)]
    sidecar_path: Path | None = None

    if phys_count > 0:
        schema = pa.schema([pa.field(fname, pa.large_string()) for fname in field_names])
        sidecar_path = temp_store.next_path(prefix="sidecar", suffix=".arrow")
        with temp_store.create_writer(sidecar_path, schema) as writer:
            for b_idx in range(num_batches):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                s = _read_str_batch(b_idx)
                batch_q_mask: pl.Series | None = None
                q_indices: list[int] = []
                if quote_char:
                    batch_q_mask = s.str.contains(quote_char, literal=True).fill_null(False)
                    if bool(batch_q_mask.any()):
                        q_indices = batch_q_mask.arg_true().to_list()

                if not q_indices:
                    split_struct = s.str.splitn(delimiter, num_parts)
                    struct_df = split_struct.struct.unnest()
                    arrays: list[pa.Array] = []
                    for part_i in range(num_parts):
                        field_col = f"field_{part_i}"
                        if field_col in struct_df.columns:
                            part_s = struct_df[field_col].cast(pl.String)
                            if trim_whitespace:
                                part_s = part_s.str.strip_chars()
                            arr = part_s.to_arrow().cast(pa.large_string())
                        else:
                            arr = pa.array([None] * len(s), type=pa.large_string())
                        arrays.append(arr)
                else:
                    assert batch_q_mask is not None
                    # Hybrid path: Polars Rust for non-quoted rows, cell-local splitter only for
                    # rows containing `quote_char`.
                    s_unquoted = pl.DataFrame({"s": s, "q": batch_q_mask}).select(
                        pl.when(pl.col("q")).then(None).otherwise(pl.col("s")).alias("s")
                    )["s"]
                    struct_df = s_unquoted.str.splitn(delimiter, num_parts).struct.unnest()
                    q_cols: list[list[str | None]] = [
                        [None] * len(q_indices) for _ in range(num_parts)
                    ]
                    for pos_i, raw_txt in enumerate(s.gather(q_indices).to_list()):
                        if raw_txt is None:
                            continue
                        parts = _split_cell_text_max_parts(
                            raw_txt,
                            delimiter,
                            max_parts=num_parts,
                            quote_char=quote_char,
                            trim_whitespace=trim_whitespace,
                        )
                        for part_i, part_val in enumerate(parts):
                            if part_i < num_parts:
                                q_cols[part_i][pos_i] = part_val

                    base_cols: dict[str, pl.Series] = {
                        "_ri": pl.int_range(0, len(s), dtype=pl.UInt32, eager=True),
                        "_q": batch_q_mask,
                    }
                    q_df_cols: dict[str, pl.Series] = {
                        "_ri": pl.Series("_ri", q_indices, dtype=pl.UInt32)
                    }
                    for part_i in range(num_parts):
                        field_col = f"field_{part_i}"
                        if field_col in struct_df.columns:
                            b_s = struct_df[field_col].cast(pl.String)
                            if trim_whitespace:
                                b_s = b_s.str.strip_chars()
                        else:
                            b_s = pl.repeat(None, len(s), dtype=pl.String, eager=True)
                        base_cols[f"_b_{part_i}"] = b_s
                        q_df_cols[f"_q_{part_i}"] = pl.Series(
                            f"_q_{part_i}", q_cols[part_i], dtype=pl.String
                        )

                    merged_df = pl.DataFrame(base_cols).join(
                        pl.DataFrame(q_df_cols), on="_ri", how="left"
                    )
                    arrays = [
                        merged_df.select(
                            pl.when(pl.col("_q"))
                            .then(pl.col(f"_q_{part_i}"))
                            .otherwise(pl.col(f"_b_{part_i}"))
                            .alias(f"out_{part_i}")
                        )[f"out_{part_i}"]
                        .to_arrow()
                        .cast(pa.large_string())
                        for part_i in range(num_parts)
                    ]

                writer.write_batch(pa.RecordBatch.from_arrays(arrays, schema=schema))
                pct = 30 + min(69, int(((b_idx + 1) * 69) // max(num_batches, 1)))
                progress(
                    pct, t("engine.operations.split_col_progress", col=src_col_ref.name, pct=pct)
                )

    # Also split any synthetic inserted rows into the new columns' overlay
    cur_overlay = overlay
    if inserted_vals:
        new_ov_edits: dict[str, dict[int, Any]] = {cid: {} for cid in new_col_ids}
        for pid, txt in inserted_vals.items():
            parts = _split_cell_text_max_parts(
                txt,
                delimiter,
                max_parts=num_parts,
                quote_char=quote_char,
                trim_whitespace=trim_whitespace,
            )
            for i, part in enumerate(parts):
                if i < num_parts:
                    new_ov_edits[new_col_ids[i]][pid] = part
        cur_overlay = cur_overlay.with_edits(new_ov_edits)

    used_names = {c.name for c in snapshot.columns}
    new_col_refs: list[ColumnRef] = []
    for i in range(num_parts):
        base_name = f"{src_col_ref.name}_{i + 1}"
        cand_name = base_name
        suffix_num = 2
        while cand_name in used_names:
            cand_name = f"{base_name}_{suffix_num}"
            suffix_num += 1
        used_names.add(cand_name)
        new_col_refs.append(
            ColumnRef(
                col_id=new_col_ids[i],
                name=cand_name,
                ipc_path=sidecar_path,
                physical_name=field_names[i],
                dtype=pl.String(),
            )
        )

    cols = list(snapshot.columns)
    cols[col_idx + 1 : col_idx + 1] = new_col_refs
    progress(100, t("engine.operations.split_done", count=num_parts))
    return tuple(cols), cur_overlay
