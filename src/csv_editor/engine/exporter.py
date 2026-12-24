"""Streaming Arrow IPC + RowIndex + EditOverlay -> CSV exporter.

Streams rows in fixed `BATCH_SIZE` (65,536) blocks with bounded memory, supporting
`base_row_ids_path`, `view_row_ids_path` (`only_visible=True`), sparse `EditOverlay`
overrides, configurable CSV dialect/encoding/EOL, progress reporting, and cancellation.
"""

from __future__ import annotations

import csv
import errno
import os
import stat
import sys
import time
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc

from csv_editor.engine.file_lock import (
    ExternalModificationError,
    FileFingerprint,
    has_external_modification,
)
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    INSERTED_ROW_BIT,
    CancelToken,
    ColumnRef,
    CsvExportConfig,
    ProgressCallback,
    TableSnapshot,
    noop_progress,
)
from csv_editor.i18n import t

# Windows-safe CSV field size limit (C long is 32-bit on 64-bit Windows).
csv.field_size_limit(min(sys.maxsize, 2_147_483_647))

OverlayMapping = Mapping[str, Mapping[int, Any]]


def read_row_ids_slice(
    row_ids_path: Path,
    start: int,
    count: int,
    temp_store: TempStore,
    *,
    use_cache: bool = True,
) -> list[int]:
    """Read a slice `[start, start + count)` of UInt32 physical row IDs from an Arrow IPC file."""
    if count <= 0:
        return []

    reader = temp_store.open_reader(row_ids_path)
    num_batches = reader.num_record_batches
    if num_batches == 0:
        return []
    col_name = reader.schema.field(0).name

    out: list[int] = []
    remaining = count
    pos = start

    # Fast O(1) batch indexing when file uses standard BATCH_SIZE chunks
    batch_idx = pos // BATCH_SIZE
    offset = pos % BATCH_SIZE

    if batch_idx < num_batches:
        prefetched_b0: pa.Array | None = None
        if batch_idx == 0:
            prefetched_b0 = temp_store.get_column_batch(
                row_ids_path, 0, col_name, use_cache=use_cache
            )
            batch0_rows = len(prefetched_b0)
        else:
            batch0_rows = reader.batch0_rows
        if num_batches == 1 or batch0_rows == BATCH_SIZE:
            cur_idx = batch_idx
            cur_off = offset
            while remaining > 0 and cur_idx < num_batches:
                col = (
                    prefetched_b0
                    if (cur_idx == 0 and prefetched_b0 is not None)
                    else temp_store.get_column_batch(
                        row_ids_path, cur_idx, col_name, use_cache=use_cache
                    )
                )
                avail = len(col) - cur_off
                if avail <= 0:
                    break
                take = min(remaining, avail)
                out.extend(col.slice(cur_off, take).to_pylist())
                remaining -= take
                cur_idx += 1
                cur_off = 0
            return out
    # General fallback for arbitrary non-uniform batch sizes
    skipped = 0
    for idx in range(num_batches):
        col = temp_store.get_column_batch(row_ids_path, idx, col_name, use_cache=use_cache)
        n = len(col)
        if skipped + n <= start:
            skipped += n
            continue
        cur_off = max(0, start - skipped)
        take = min(remaining, n - cur_off)
        out.extend(col.slice(cur_off, take).to_pylist())
        remaining -= take
        skipped += n
        if remaining <= 0:
            break

    return out


def read_row_ids_slice_numpy(
    row_ids_path: Path,
    start: int,
    count: int,
    temp_store: TempStore,
    *,
    use_cache: bool = True,
) -> np.ndarray:
    """Read a slice `[start, start + count)` of UInt32 physical row IDs as a NumPy array."""
    if count <= 0:
        return np.empty(0, dtype=np.uint32)

    reader = temp_store.open_reader(row_ids_path)
    num_batches = reader.num_record_batches
    if num_batches == 0:
        return np.empty(0, dtype=np.uint32)
    col_name = reader.schema.field(0).name

    chunks: list[np.ndarray] = []
    remaining = count
    pos = start

    batch_idx = pos // BATCH_SIZE
    offset = pos % BATCH_SIZE

    if batch_idx < num_batches:
        prefetched_b0: pa.Array | None = None
        if batch_idx == 0:
            prefetched_b0 = temp_store.get_column_batch(
                row_ids_path, 0, col_name, use_cache=use_cache
            )
            batch0_rows = len(prefetched_b0)
        else:
            batch0_rows = reader.batch0_rows
        if num_batches == 1 or batch0_rows == BATCH_SIZE:
            cur_idx = batch_idx
            cur_off = offset
            while remaining > 0 and cur_idx < num_batches:
                col = (
                    prefetched_b0
                    if (cur_idx == 0 and prefetched_b0 is not None)
                    else temp_store.get_column_batch(
                        row_ids_path, cur_idx, col_name, use_cache=use_cache
                    )
                )
                avail = len(col) - cur_off
                if avail <= 0:
                    break
                take = min(remaining, avail)
                arr = col.slice(cur_off, take).to_numpy(zero_copy_only=False)
                if arr.dtype != np.uint32:
                    arr = arr.astype(np.uint32, copy=False)
                chunks.append(arr)
                remaining -= take
                cur_idx += 1
                cur_off = 0
            if not chunks:
                return np.empty(0, dtype=np.uint32)
            return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)

    skipped = 0
    for idx in range(num_batches):
        col = temp_store.get_column_batch(row_ids_path, idx, col_name, use_cache=use_cache)
        n = len(col)
        if skipped + n <= start:
            skipped += n
            continue
        cur_off = max(0, start - skipped)
        take = min(remaining, n - cur_off)
        arr = col.slice(cur_off, take).to_numpy(zero_copy_only=False)
        if arr.dtype != np.uint32:
            arr = arr.astype(np.uint32, copy=False)
        chunks.append(arr)
        remaining -= take
        skipped += n
        if remaining <= 0:
            break

    if not chunks:
        return np.empty(0, dtype=np.uint32)
    return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)


def _null_polars_series(name: str, n_rows: int, dtype: pl.DataType) -> pl.Series:
    if n_rows <= 0:
        return pl.Series(name=name, values=[], dtype=dtype)
    return pl.repeat(None, n_rows, dtype=dtype, eager=True).alias(name)


def _arrow_col_to_polars_series(
    name: str,
    arrow_obj: pa.Array | pa.ChunkedArray,
    fallback_dtype: pl.DataType,
) -> pl.Series:
    s = pl.from_arrow(arrow_obj)
    if not isinstance(s, pl.Series):
        return _null_polars_series(name, len(arrow_obj), fallback_dtype)
    if s.dtype == pl.Null and fallback_dtype != pl.Null:
        s = s.cast(fallback_dtype, strict=False)
    return s.alias(name)


def _apply_sparse_overlay_to_series(
    series: pl.Series,
    col_edits: Mapping[int, Any],
    *,
    is_contiguous: bool,
    start_id: int,
    n_rows: int,
    pids_np: np.ndarray | None,
    physical_row_ids: Sequence[int] | np.ndarray,
) -> pl.Series:
    """Apply sparse `EditOverlay` overrides to a Polars Series without full-column Python copy."""
    if not col_edits or n_rows <= 0:
        return series

    hit_positions: list[int] = []
    hit_values: list[Any] = []

    if is_contiguous:
        end_id = start_id + n_rows
        if len(col_edits) <= n_rows:
            for pid, val in col_edits.items():
                if start_id <= pid < end_id:
                    hit_positions.append(pid - start_id)
                    hit_values.append(val)
        else:
            for off in range(n_rows):
                pid = start_id + off
                if pid in col_edits:
                    hit_positions.append(off)
                    hit_values.append(col_edits[pid])
    else:
        if n_rows <= 1024:
            iter_pids = pids_np.tolist() if pids_np is not None else physical_row_ids
            for off, pid in enumerate(iter_pids):
                if pid in col_edits:
                    hit_positions.append(off)
                    hit_values.append(col_edits[pid])
        elif len(col_edits) <= 4096 and pids_np is not None:
            valid_keys = [k for k in col_edits if 0 <= k <= 0xFFFFFFFF]
            if valid_keys:
                edit_keys = np.asarray(valid_keys, dtype=np.uint32)
                hit_mask = np.isin(pids_np, edit_keys)
                if np.any(hit_mask):
                    hit_positions = np.flatnonzero(hit_mask).tolist()
                    hit_values = [col_edits[int(pids_np[pos])] for pos in hit_positions]
        else:
            iter_pids = pids_np.tolist() if pids_np is not None else physical_row_ids
            for off, pid in enumerate(iter_pids):
                if pid in col_edits:
                    hit_positions.append(off)
                    hit_values.append(col_edits[pid])

    if not hit_positions:
        return series

    try:
        if series.dtype.is_numeric() and any(isinstance(v, bool) for v in hit_values):
            raise TypeError("Boolean edit in numeric column requires String fallback")
        patch = pl.Series(series.name, hit_values, dtype=series.dtype, strict=True)
        return series.clone().scatter(hit_positions, patch)
    except (pl.exceptions.PolarsError, TypeError, ValueError, OverflowError):
        if series.dtype == pl.Boolean:
            str_base = (
                pl.DataFrame({series.name: series})
                .select(
                    pl.when(pl.col(series.name))
                    .then(pl.lit("True"))
                    .when(~pl.col(series.name))
                    .then(pl.lit("False"))
                    .otherwise(None)
                    .alias(series.name)
                )
                .to_series()
            )
        else:
            str_base = series.cast(pl.String, strict=False)
        str_vals = [
            None if v is None else (v if isinstance(v, str) else str(v))
            for v in hit_values
        ]
        patch_str = pl.Series(series.name, str_vals, dtype=pl.String)
        return str_base.clone().scatter(hit_positions, patch_str)


def read_columns_as_polars_frame(
    columns: Sequence[ColumnRef],
    physical_row_ids: Sequence[int] | np.ndarray,
    temp_store: TempStore,
    overlay: OverlayMapping | None = None,
    *,
    use_cache: bool = True,
    row_id_col: str | None = None,
) -> pl.DataFrame:
    """Zero-copy Arrow -> Polars batch reader for engine-internal bulk operations.

    Never converts cell data to Python lists in the standard path:
    - Contiguous physical ID ranges without overlay hits slice `pa.RecordBatch` arrays
      directly from `TempStore` into `pl.from_arrow(...)` (0 Python cell objects).
    - Scattered/sorted/filtered IDs use vectorized NumPy batch grouping + Arrow
      `pa.compute.take(...)` + `pl.from_arrow(...)`.
    - Sparse `EditOverlay` overrides and synthetic `INSERTED_ROW_BIT` rows are applied
      only to affected positions via `Series.scatter(...)` with safe `pl.String` fallback
      on mixed-type edits.

    NOTE: Engine-internal only! The UI boundary (`CsvEngine.fetch_page`) must continue to
    use `read_columns_for_physical_ids` returning strictly plain Python lists.
    """
    n_rows = len(physical_row_ids)

    # Preserve column order while deduplicating col_ids (pl.DataFrame requires unique names)
    unique_cols: list[ColumnRef] = []
    seen_cids: set[str] = set()
    for col in columns:
        if col.col_id not in seen_cids:
            seen_cids.add(col.col_id)
            unique_cols.append(col)

    def _build_row_id_series(pids_arr: np.ndarray | None) -> pl.Series:
        assert row_id_col is not None
        if n_rows == 0:
            return pl.Series(row_id_col, [], dtype=pl.UInt32)
        if pids_arr is not None:
            return pl.Series(row_id_col, pids_arr, dtype=pl.UInt32)
        if isinstance(physical_row_ids, range):
            arr = np.arange(
                physical_row_ids.start,
                physical_row_ids.stop,
                physical_row_ids.step,
                dtype=np.uint32,
            )
            return pl.Series(row_id_col, arr, dtype=pl.UInt32)
        arr = np.asarray(physical_row_ids, dtype=np.uint32)
        return pl.Series(row_id_col, arr, dtype=pl.UInt32)

    if n_rows == 0:
        out_empty: list[pl.Series] = []
        if row_id_col is not None:
            out_empty.append(pl.Series(row_id_col, [], dtype=pl.UInt32))
        for col in unique_cols:
            out_empty.append(pl.Series(col.col_id, [], dtype=col.dtype))
        return pl.DataFrame(out_empty)

    if not unique_cols:
        if row_id_col is not None:
            return pl.DataFrame([_build_row_id_series(None)])
        return pl.DataFrame()

    # Detect contiguous physical ID range without synthetic INSERTED_ROW_BIT rows
    pids_np: np.ndarray | None = None
    if isinstance(physical_row_ids, range):
        start_id = physical_row_ids.start
        is_contiguous = (
            physical_row_ids.step == 1
            and start_id >= 0
            and physical_row_ids[-1] < INSERTED_ROW_BIT
        )
    elif isinstance(physical_row_ids, np.ndarray):
        pids_np = (
            physical_row_ids
            if physical_row_ids.dtype == np.uint32
            else physical_row_ids.astype(np.uint32, copy=False)
        )
        start_id = int(pids_np[0])
        last_id = int(pids_np[-1])
        is_contiguous = (
            start_id < INSERTED_ROW_BIT
            and last_id == start_id + n_rows - 1
            and last_id < INSERTED_ROW_BIT
        )
        if is_contiguous and n_rows > 2:
            is_contiguous = bool(np.all(pids_np[1:] == pids_np[:-1] + np.uint32(1)))
    else:
        start_id = int(physical_row_ids[0])
        last_id = int(physical_row_ids[-1])
        is_contiguous = (
            0 <= start_id < INSERTED_ROW_BIT
            and last_id == start_id + n_rows - 1
            and last_id < INSERTED_ROW_BIT
        )
        if is_contiguous and n_rows > 2:
            pids_np = np.asarray(physical_row_ids, dtype=np.uint32)
            is_contiguous = bool(np.all(pids_np[1:] == pids_np[:-1] + np.uint32(1)))

    series_by_id: dict[str, pl.Series] = {}
    by_path: dict[Path, list[ColumnRef]] = defaultdict(list)
    for col in unique_cols:
        if col.ipc_path is None:
            series_by_id[col.col_id] = _null_polars_series(col.col_id, n_rows, col.dtype)
        else:
            by_path[col.ipc_path].append(col)

    if by_path:
        if is_contiguous:
            for ipc_path, file_cols in by_path.items():
                reader = temp_store.open_reader(ipc_path)
                num_batches = reader.num_record_batches
                schema = reader.schema
                col_indices = [schema.get_field_index(c.physical_name) for c in file_cols]
                valid_pairs = [
                    (local_i, col)
                    for local_i, (col, idx) in enumerate(zip(file_cols, col_indices, strict=True))
                    if idx >= 0
                ]
                if not valid_pairs or num_batches == 0:
                    for col in file_cols:
                        series_by_id[col.col_id] = _null_polars_series(
                            col.col_id, n_rows, col.dtype
                        )
                    continue

                valid_names = [col.physical_name for _, col in valid_pairs]
                col_chunks: list[list[pa.Array]] = [[] for _ in file_cols]
                remaining = n_rows
                cur_batch_idx = start_id // BATCH_SIZE
                cur_offset = start_id % BATCH_SIZE

                while remaining > 0 and cur_batch_idx < num_batches:
                    batch_arrays = temp_store.get_columns_batch(
                        ipc_path, cur_batch_idx, valid_names, use_cache=use_cache
                    )
                    avail = len(batch_arrays[0]) - cur_offset
                    if avail <= 0:
                        break
                    take = min(remaining, avail)
                    for (local_i, _col), col_arr in zip(valid_pairs, batch_arrays, strict=True):
                        sliced = (
                            col_arr
                            if (cur_offset == 0 and take == len(col_arr))
                            else col_arr.slice(cur_offset, take)
                        )
                        col_chunks[local_i].append(sliced)
                    remaining -= take
                    cur_batch_idx += 1
                    cur_offset = 0

                for local_i, (col, arrow_col_idx) in enumerate(
                    zip(file_cols, col_indices, strict=True)
                ):
                    chunks = col_chunks[local_i]
                    if arrow_col_idx < 0 or not chunks:
                        series_by_id[col.col_id] = _null_polars_series(
                            col.col_id, n_rows, col.dtype
                        )
                        continue
                    if remaining > 0:
                        chunks.append(pa.nulls(remaining, type=chunks[0].type))
                    arrow_obj: pa.Array | pa.ChunkedArray = (
                        chunks[0] if len(chunks) == 1 else pa.chunked_array(chunks)
                    )
                    series_by_id[col.col_id] = _arrow_col_to_polars_series(
                        col.col_id, arrow_obj, col.dtype
                    )
        else:
            if pids_np is None:
                pids_np = np.asarray(physical_row_ids, dtype=np.uint32)
            base_mask = pids_np < np.uint32(INSERTED_ROW_BIT)
            has_any_base = bool(np.any(base_mask))
            all_base = bool(np.all(base_mask))

            if not has_any_base:
                for col in unique_cols:
                    if col.col_id not in series_by_id:
                        series_by_id[col.col_id] = _null_polars_series(
                            col.col_id, n_rows, col.dtype
                        )
            else:
                if all_base:
                    base_positions = np.arange(n_rows, dtype=np.int32)
                    base_pids = pids_np
                else:
                    base_positions = np.flatnonzero(base_mask).astype(np.int32)
                    base_pids = pids_np[base_positions]

                batch_ids = base_pids // np.uint32(BATCH_SIZE)
                local_offs = (base_pids % np.uint32(BATCH_SIZE)).astype(np.int32)
                first_b = int(batch_ids[0])
                single_batch_all_base = all_base and bool(np.all(batch_ids == np.uint32(first_b)))

                if single_batch_all_base:
                    for ipc_path, file_cols in by_path.items():
                        reader = temp_store.open_reader(ipc_path)
                        num_batches = reader.num_record_batches
                        schema = reader.schema
                        if first_b >= num_batches:
                            for col in file_cols:
                                series_by_id[col.col_id] = _null_polars_series(
                                    col.col_id, n_rows, col.dtype
                                )
                            continue
                        col_indices = [schema.get_field_index(c.physical_name) for c in file_cols]
                        valid_cols = [
                            col
                            for col, arrow_idx in zip(file_cols, col_indices, strict=True)
                            if arrow_idx >= 0
                        ]
                        if not valid_cols:
                            for col in file_cols:
                                series_by_id[col.col_id] = _null_polars_series(
                                    col.col_id, n_rows, col.dtype
                                )
                            continue
                        valid_names = [col.physical_name for col in valid_cols]
                        batch_arrays = temp_store.get_columns_batch(
                            ipc_path, first_b, valid_names, use_cache=use_cache
                        )
                        batch_len = len(batch_arrays[0])
                        oob_mask = local_offs >= batch_len
                        if np.any(oob_mask):
                            idx_arr = pa.array(local_offs, mask=oob_mask, type=pa.int32())
                        else:
                            idx_arr = pa.array(local_offs, type=pa.int32())
                        valid_arr_iter = iter(batch_arrays)
                        for col, arrow_idx in zip(file_cols, col_indices, strict=True):
                            if arrow_idx < 0:
                                series_by_id[col.col_id] = _null_polars_series(
                                    col.col_id, n_rows, col.dtype
                                )
                            else:
                                col_arr = next(valid_arr_iter)
                                taken = pc.take(col_arr, idx_arr)
                                series_by_id[col.col_id] = _arrow_col_to_polars_series(
                                    col.col_id, taken, col.dtype
                                )
                else:
                    # Group base rows by batch_idx in NumPy (zero Python per-row dict inserts)
                    is_monotonic = (
                        batch_ids.size <= 1 or bool(np.all(batch_ids[1:] >= batch_ids[:-1]))
                    )
                    if is_monotonic:
                        sorted_b = batch_ids
                        sorted_pos = base_positions
                        sorted_offs = local_offs
                    else:
                        order = np.argsort(batch_ids, kind="stable")
                        sorted_b = batch_ids[order]
                        sorted_pos = base_positions[order]
                        sorted_offs = local_offs[order]

                    split_pts = np.flatnonzero(sorted_b[1:] != sorted_b[:-1]) + 1
                    starts = np.empty(split_pts.size + 1, dtype=np.intp)
                    starts[0] = 0
                    starts[1:] = split_pts
                    ends = np.empty(split_pts.size + 1, dtype=np.intp)
                    ends[:-1] = split_pts
                    ends[-1] = sorted_b.size

                    groups: list[tuple[int, np.ndarray, np.ndarray]] = [
                        (
                            int(sorted_b[s]),
                            sorted_pos[s:e],
                            sorted_offs[s:e],
                        )
                        for s, e in zip(starts, ends, strict=True)
                    ]

                    for ipc_path, file_cols in by_path.items():
                        reader = temp_store.open_reader(ipc_path)
                        num_batches = reader.num_record_batches
                        schema = reader.schema
                        col_indices = [schema.get_field_index(c.physical_name) for c in file_cols]
                        valid_pairs = [
                            (local_i, col)
                            for local_i, (col, arrow_idx) in enumerate(
                                zip(file_cols, col_indices, strict=True)
                            )
                            if arrow_idx >= 0
                        ]
                        if not valid_pairs or num_batches == 0:
                            for col in file_cols:
                                series_by_id[col.col_id] = _null_polars_series(
                                    col.col_id, n_rows, col.dtype
                                )
                            continue

                        valid_names = [col.physical_name for _local_i, col in valid_pairs]
                        col_taken: list[list[pa.Array]] = [[] for _ in valid_pairs]
                        valid_group_positions: list[np.ndarray] = []
                        all_groups_in_file = True

                        for b_idx, g_pos, g_offs in groups:
                            if b_idx >= num_batches:
                                all_groups_in_file = False
                                continue
                            batch_arrays = temp_store.get_columns_batch(
                                ipc_path,
                                b_idx,
                                valid_names,
                                use_cache=use_cache,
                            )
                            batch_len = len(batch_arrays[0])
                            oob_mask = g_offs >= batch_len
                            if np.any(oob_mask):
                                idx_arr = pa.array(g_offs, mask=oob_mask, type=pa.int32())
                            else:
                                idx_arr = pa.array(g_offs, type=pa.int32())
                            for vp_idx, col_arr in enumerate(batch_arrays):
                                col_taken[vp_idx].append(pc.take(col_arr, idx_arr))
                            valid_group_positions.append(g_pos)

                        for col, arrow_idx in zip(file_cols, col_indices, strict=True):
                            if arrow_idx < 0:
                                series_by_id[col.col_id] = _null_polars_series(
                                    col.col_id, n_rows, col.dtype
                                )

                        if not valid_group_positions:
                            for _local_i, col in valid_pairs:
                                series_by_id[col.col_id] = _null_polars_series(
                                    col.col_id, n_rows, col.dtype
                                )
                            continue

                        if all_base and is_monotonic and all_groups_in_file:
                            for vp_idx, (_local_i, col) in enumerate(valid_pairs):
                                chunks = col_taken[vp_idx]
                                arrow_obj = (
                                    chunks[0] if len(chunks) == 1 else pa.chunked_array(chunks)
                                )
                                series_by_id[col.col_id] = _arrow_col_to_polars_series(
                                    col.col_id, arrow_obj, col.dtype
                                )
                        else:
                            gather_idx = np.zeros(n_rows, dtype=np.int32)
                            null_mask = np.ones(n_rows, dtype=np.bool_)
                            cur_off = 0
                            for g_pos in valid_group_positions:
                                m = int(g_pos.size)
                                gather_idx[g_pos] = np.arange(
                                    cur_off, cur_off + m, dtype=np.int32
                                )
                                null_mask[g_pos] = False
                                cur_off += m
                            gather_pa = pa.array(gather_idx, mask=null_mask, type=pa.int32())
                            for vp_idx, (_local_i, col) in enumerate(valid_pairs):
                                chunks = col_taken[vp_idx]
                                merged = (
                                    chunks[0] if len(chunks) == 1 else pa.concat_arrays(chunks)
                                )
                                reordered = pc.take(merged, gather_pa)
                                series_by_id[col.col_id] = _arrow_col_to_polars_series(
                                    col.col_id, reordered, col.dtype
                                )

    # Apply sparse EditOverlay overrides only to affected columns/positions
    if overlay:
        for col in unique_cols:
            col_edits = overlay.get(col.col_id)
            if not col_edits:
                continue
            series_by_id[col.col_id] = _apply_sparse_overlay_to_series(
                series_by_id[col.col_id],
                col_edits,
                is_contiguous=is_contiguous,
                start_id=start_id,
                n_rows=n_rows,
                pids_np=pids_np,
                physical_row_ids=physical_row_ids,
            )

    out_series: list[pl.Series] = []
    if row_id_col is not None:
        out_series.append(_build_row_id_series(pids_np))
    for col in unique_cols:
        out_series.append(series_by_id[col.col_id])
    return pl.DataFrame(out_series)


def read_columns_for_physical_ids(
    columns: Sequence[ColumnRef],
    physical_row_ids: Sequence[int],
    temp_store: TempStore,
    overlay: OverlayMapping | None = None,
    *,
    use_cache: bool = True,
) -> dict[str, list[Any]]:
    """Read pure Python lists for `columns` at the given `physical_row_ids`.

    Never returns live PyArrow buffers or arrays. Supports:
    - Contiguous ranges (O(1) batch seek + slice)
    - Arbitrary scattered/sorted/filtered UInt32 physical row IDs
    - Synthetic inserted rows (`phys_id >= INSERTED_ROW_BIT`)
    - Columns with `ipc_path is None` (empty newly inserted columns)
    - Sparse `overlay` overrides (`overlay[col_id][phys_id]`)
    """
    n_rows = len(physical_row_ids)
    result: dict[str, list[Any]] = {}
    if not columns:
        return result
    if n_rows == 0:
        return {col.col_id: [] for col in columns}

    # Detect contiguous fast path (strictly consecutive physical IDs, none inserted)
    first_id = physical_row_ids[0]
    is_contiguous = (
        first_id < INSERTED_ROW_BIT
        and physical_row_ids[-1] == first_id + n_rows - 1
        and physical_row_ids[-1] < INSERTED_ROW_BIT
    )
    if is_contiguous and n_rows > 2:
        # Verify contiguity in O(n) only if non-range object; range is always contiguous
        if not isinstance(physical_row_ids, range):
            expected = first_id
            for pid in physical_row_ids:
                if pid != expected:
                    is_contiguous = False
                    break
                expected += 1

    # Group columns by their backing Arrow IPC file so each batch is read at most once per file
    by_path: dict[Path, list[ColumnRef]] = defaultdict(list)
    for col in columns:
        if col.ipc_path is None:
            result[col.col_id] = [None] * n_rows
        else:
            by_path[col.ipc_path].append(col)

    if is_contiguous:
        start_id = first_id
        for ipc_path, file_cols in by_path.items():
            reader = temp_store.open_reader(ipc_path)
            num_batches = reader.num_record_batches
            schema = reader.schema
            col_indices = [schema.get_field_index(c.physical_name) for c in file_cols]

            valid_pairs = [
                (local_i, col)
                for local_i, (col, idx) in enumerate(zip(file_cols, col_indices, strict=True))
                if idx >= 0
            ]
            valid_names = [col.physical_name for _, col in valid_pairs]
            missing_indices = [
                local_i for local_i, idx in enumerate(col_indices) if idx < 0
            ]

            col_lists: list[list[Any]] = [[] for _ in file_cols]
            remaining = n_rows
            cur_batch_idx = start_id // BATCH_SIZE
            cur_offset = start_id % BATCH_SIZE

            while remaining > 0 and cur_batch_idx < num_batches:
                if not valid_pairs:
                    for local_i in range(len(file_cols)):
                        col_lists[local_i].extend([None] * remaining)
                    remaining = 0
                    break
                batch_arrays = temp_store.get_columns_batch(
                    ipc_path, cur_batch_idx, valid_names, use_cache=use_cache
                )
                avail = len(batch_arrays[0]) - cur_offset
                if avail <= 0:
                    break
                take = min(remaining, avail)
                for local_i in missing_indices:
                    col_lists[local_i].extend([None] * take)
                for (local_i, _col), col_arr in zip(valid_pairs, batch_arrays, strict=True):
                    col_lists[local_i].extend(
                        col_arr.slice(cur_offset, take).to_pylist()
                    )
                remaining -= take
                cur_batch_idx += 1
                cur_offset = 0

            # Pad with None if physical_row_ids extended past file end
            if remaining > 0:
                for local_i in range(len(file_cols)):
                    col_lists[local_i].extend([None] * remaining)

            for col, values in zip(file_cols, col_lists, strict=True):
                result[col.col_id] = values
    else:
        # General path: group output positions by batch_idx
        batch_groups: dict[int, tuple[list[int], list[int]]] = {}
        for out_pos, pid in enumerate(physical_row_ids):
            if pid >= INSERTED_ROW_BIT:
                continue
            b_idx = pid // BATCH_SIZE
            b_off = pid % BATCH_SIZE
            group = batch_groups.get(b_idx)
            if group is None:
                batch_groups[b_idx] = ([out_pos], [b_off])
            else:
                group[0].append(out_pos)
                group[1].append(b_off)

        for ipc_path, file_cols in by_path.items():
            reader = temp_store.open_reader(ipc_path)
            num_batches = reader.num_record_batches
            schema = reader.schema
            col_indices = [schema.get_field_index(c.physical_name) for c in file_cols]

            col_buffers: list[list[Any]] = [[None] * n_rows for _ in file_cols]

            for b_idx, (out_positions, local_offsets) in batch_groups.items():
                if b_idx >= num_batches:
                    continue
                valid_pairs = [
                    (local_i, col)
                    for local_i, (col, arrow_col_idx) in enumerate(
                        zip(file_cols, col_indices, strict=True)
                    )
                    if arrow_col_idx >= 0
                ]
                if not valid_pairs:
                    continue
                valid_names = [col.physical_name for _local_i, col in valid_pairs]
                batch_arrays = temp_store.get_columns_batch(
                    ipc_path, b_idx, valid_names, use_cache=use_cache
                )
                cached_arrays = [
                    (local_i, col_arr)
                    for (local_i, _col), col_arr in zip(valid_pairs, batch_arrays, strict=True)
                ]
                batch_len = len(cached_arrays[0][1])
                # Clamp/filter valid offsets within this batch
                if all(0 <= off < batch_len for off in local_offsets):
                    idx_arr = pa.array(local_offsets, type=pa.int32())
                    for local_i, col_arr in cached_arrays:
                        vals = pc.take(col_arr, idx_arr).to_pylist()
                        buf = col_buffers[local_i]
                        for pos, val in zip(out_positions, vals, strict=True):
                            buf[pos] = val
                else:
                    valid_pos: list[int] = []
                    valid_off: list[int] = []
                    for pos, off in zip(out_positions, local_offsets, strict=True):
                        if 0 <= off < batch_len:
                            valid_pos.append(pos)
                            valid_off.append(off)
                    if valid_off:
                        idx_arr = pa.array(valid_off, type=pa.int32())
                        for local_i, col_arr in cached_arrays:
                            vals = pc.take(col_arr, idx_arr).to_pylist()
                            buf = col_buffers[local_i]
                            for pos, val in zip(valid_pos, vals, strict=True):
                                buf[pos] = val

            for col, values in zip(file_cols, col_buffers, strict=True):
                result[col.col_id] = values

    # Apply sparse EditOverlay overrides keyed by physical_row_id
    if overlay:
        for col in columns:
            col_edits = overlay.get(col.col_id)
            if not col_edits:
                continue
            buf = result[col.col_id]
            for out_pos, pid in enumerate(physical_row_ids):
                if pid in col_edits:
                    buf[out_pos] = col_edits[pid]

    return result


_FORMULA_TRIGGER_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_FSYNC_IGNORABLE_ERRNOS = frozenset(
    e
    for e in (
        getattr(errno, "EINVAL", None),
        getattr(errno, "ENOTSUP", None),
        getattr(errno, "EOPNOTSUPP", None),
        getattr(errno, "EROFS", None),
        getattr(errno, "EBADF", None),
    )
    if e is not None
)


def _format_csv_cell(value: Any, *, sanitize_formulas: bool = False) -> str:
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    if sanitize_formulas and text and text[0] in _FORMULA_TRIGGER_PREFIXES:
        return f"'{text}"
    return text


def _fsync_directory_posix(dir_path: Path) -> None:
    """Best-effort directory fsync on POSIX after atomic `os.replace()`."""
    if os.name == "nt":
        return
    flags = os.O_RDONLY | int(getattr(os, "O_DIRECTORY", 0))
    try:
        dir_fd = os.open(str(dir_path), flags)
    except OSError:
        return
    try:
        try:
            os.fsync(dir_fd)
        except OSError as exc:
            if exc.errno not in _FSYNC_IGNORABLE_ERRNOS and exc.errno != getattr(
                errno, "EACCES", None
            ):
                raise
    finally:
        try:
            os.close(dir_fd)
        except OSError:
            pass


def _atomic_replace_with_retry(
    src: Path,
    dst: Path,
    *,
    retries: int = 5,
    base_delay_s: float = 0.05,
) -> None:
    """Replace `dst` with `src` atomically, retrying transient Windows `PermissionError`s."""
    last_exc: PermissionError | None = None
    for attempt in range(max(1, retries)):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(base_delay_s * (attempt + 1))

    raise PermissionError(
        t("engine.exporter.overwrite_locked", name=dst.name, error=last_exc)
    ) from last_exc


class ExportEncodingError(UnicodeEncodeError):
    """Raised when strict CSV export encounters characters unrepresentable in target encoding."""

    def __init__(self, orig: UnicodeEncodeError, message: str) -> None:
        super().__init__(
            orig.encoding,
            orig.object,
            orig.start,
            orig.end,
            orig.reason,
        )
        self.localized_message = message

    def __str__(self) -> str:
        return self.localized_message


def _format_encoding_error(exc: UnicodeEncodeError, target_encoding: str) -> ExportEncodingError:
    bad_slice = exc.object[exc.start : exc.end]
    first_char = bad_slice[:1] if bad_slice else "?"
    codepoint = f"U+{ord(first_char):04X}"
    char_repr = repr(first_char)
    msg = t(
        "engine.exporter.encoding_error",
        char=char_repr,
        codepoint=codepoint,
        encoding=target_encoding,
    )
    return ExportEncodingError(exc, msg)


def export_snapshot_to_csv(
    snapshot: TableSnapshot,
    cfg: CsvExportConfig,
    temp_store: TempStore,
    only_visible: bool = False,
    overlay: OverlayMapping | None = None,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    batch_size: int = BATCH_SIZE,
    *,
    expected_fingerprint: FileFingerprint | None = None,
) -> None:
    """Stream `snapshot` to a CSV file in `batch_size`-row blocks with bounded memory."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    raw_out_path = Path(cfg.path)
    # Resolve symlinks so `.part` is created on the target filesystem and symlinks are preserved
    out_path = Path(os.path.realpath(raw_out_path)) if raw_out_path.is_symlink() else raw_out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    orig_mode: int | None = None
    if os.name != "nt":
        try:
            orig_mode = stat.S_IMODE(out_path.stat().st_mode)
        except OSError:
            orig_mode = None
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.{uuid.uuid4().hex[:10]}.part"

    use_view_order = only_visible or (
        bool(snapshot.active_sorts)
        and not snapshot.active_filters
        and snapshot.view_row_ids_path is not None
        and snapshot.visible_rows == snapshot.total_rows
    )
    if use_view_order:
        row_ids_path = (
            snapshot.view_row_ids_path
            if snapshot.view_row_ids_path is not None
            else snapshot.base_row_ids_path
        )
        total_rows = snapshot.visible_rows
    else:
        row_ids_path = snapshot.base_row_ids_path
        total_rows = snapshot.total_rows

    columns = snapshot.columns
    col_ids = [c.col_id for c in columns]

    progress(0, t("engine.exporter.start", name=out_path.name))

    error_policy = "strict" if cfg.strict_encoding else "replace"
    written_rows = 0

    try:
        try:
            with open(
                tmp_path,
                mode="w",
                encoding=cfg.encoding,
                errors=error_policy,
                newline="",
            ) as fh:
                if cfg.quote_char:
                    writer = csv.writer(
                        fh,
                        delimiter=cfg.delimiter,
                        quotechar=cfg.quote_char,
                        quoting=csv.QUOTE_MINIMAL,
                        lineterminator=cfg.line_terminator,
                    )
                else:
                    # Parity with importer QUOTE_NONE (no backslash escaping that corrupts paths)
                    writer = csv.writer(
                        fh,
                        delimiter=cfg.delimiter,
                        quoting=csv.QUOTE_NONE,
                        escapechar=None,
                        lineterminator=cfg.line_terminator,
                    )

                sanitize = bool(cfg.sanitize_formulas)
                if cfg.include_header:
                    writer.writerow(
                        [_format_csv_cell(col.name, sanitize_formulas=sanitize) for col in columns]
                    )

                while written_rows < total_rows:
                    if cancel is not None:
                        cancel.raise_if_cancelled()

                    chunk_len = min(batch_size, total_rows - written_rows)
                    if row_ids_path is not None:
                        phys_ids: Sequence[int] = read_row_ids_slice(
                            row_ids_path,
                            written_rows,
                            chunk_len,
                            temp_store,
                        )
                    else:
                        phys_ids = range(written_rows, written_rows + chunk_len)

                    actual_chunk = len(phys_ids)
                    if actual_chunk != chunk_len:
                        raise RuntimeError(
                            t(
                                "engine.exporter.row_count_mismatch",
                                expected=chunk_len,
                                actual=actual_chunk,
                                offset=written_rows,
                            )
                        )

                    col_data = read_columns_for_physical_ids(
                        columns,
                        phys_ids,
                        temp_store,
                        overlay=overlay,
                        use_cache=False,
                    )
                    ordered_cols = [col_data[cid] for cid in col_ids]

                    if ordered_cols:
                        if sanitize:
                            rows_iter = (
                                [
                                    _format_csv_cell(col_vals[i], sanitize_formulas=True)
                                    for col_vals in ordered_cols
                                ]
                                for i in range(actual_chunk)
                            )
                        else:
                            rows_iter = (
                                [_format_csv_cell(col_vals[i]) for col_vals in ordered_cols]
                                for i in range(actual_chunk)
                            )
                        writer.writerows(rows_iter)
                    else:
                        writer.writerows([] for _ in range(actual_chunk))

                    written_rows += actual_chunk
                    pct = (
                        min(99, int((written_rows * 100) // total_rows))
                        if total_rows > 0
                        else 99
                    )
                    progress(
                        pct,
                        t("engine.exporter.progress", written=written_rows, total=total_rows),
                    )

                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError as exc:
                    if exc.errno not in _FSYNC_IGNORABLE_ERRNOS:
                        raise
        except UnicodeEncodeError as exc:
            raise _format_encoding_error(exc, cfg.encoding) from exc

        if written_rows != total_rows:
            raise RuntimeError(
                t(
                    "engine.exporter.total_row_mismatch",
                    expected=total_rows,
                    actual=written_rows,
                )
            )

        if orig_mode is not None:
            try:
                os.chmod(tmp_path, orig_mode)
            except OSError:
                pass

        if cancel is not None:
            cancel.raise_if_cancelled()
        if expected_fingerprint is not None and has_external_modification(
            out_path, expected_fingerprint
        ):
            raise ExternalModificationError(
                t("dialogs.lock.external_mod_msg", name=out_path.name)
            )
        _atomic_replace_with_retry(tmp_path, out_path)
        _fsync_directory_posix(out_path.parent)
        progress(100, t("engine.exporter.done", rows=total_rows))
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
