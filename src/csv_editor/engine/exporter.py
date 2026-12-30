"""Streaming Arrow IPC + RowIndex + EditOverlay -> CSV exporter.

Streams rows in fixed `BATCH_SIZE` (65,536) blocks with bounded memory, supporting
`base_row_ids_path`, `view_row_ids_path` (`only_visible=True`), sparse `EditOverlay`
overrides, configurable CSV dialect/encoding/EOL, progress reporting, and cancellation.
"""

from __future__ import annotations

import codecs
import csv
import errno
import io
import logging
import os
import stat
import sys
import time
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc

from csv_editor.engine.file_lock import (
    ExternalModificationError,
    FileFingerprint,
    has_external_modification,
)
from csv_editor.engine.temp_store import ManagedIpcWriter, TempStore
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

_logger = logging.getLogger(__name__)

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


def read_row_ids_and_base_indices_slice(
    row_ids_path: Path,
    start: int,
    count: int,
    temp_store: TempStore,
    *,
    use_cache: bool = True,
) -> tuple[list[int], list[int] | None]:
    """Read `(row_ids, base_row_indices_or_None)` for `[start, start + count)` in one batch read.

    When `row_ids_path` contains the optional `base_row_idx` UInt32 column (written for filtered,
    unsorted views when `base_row_ids_path` is set), both columns are fetched together via
    `TempStore.get_columns_batch` (0 extra disk reads). Otherwise returns `(row_ids, None)`.
    """
    if count <= 0:
        return [], None

    reader = temp_store.open_reader(row_ids_path)
    num_batches = reader.num_record_batches
    if num_batches == 0:
        has_base = reader.schema.get_field_index("base_row_idx") >= 0
        return [], ([] if has_base else None)

    has_base_idx = reader.schema.get_field_index("base_row_idx") >= 0
    if not has_base_idx:
        return read_row_ids_slice(row_ids_path, start, count, temp_store, use_cache=use_cache), None

    col0_name = reader.schema.field(0).name
    col_names = (col0_name, "base_row_idx")

    out_ids: list[int] = []
    out_base: list[int] = []
    remaining = count
    pos = start

    batch_idx = pos // BATCH_SIZE
    offset = pos % BATCH_SIZE

    if batch_idx < num_batches:
        prefetched_b0: list[pa.Array] | None = None
        if batch_idx == 0:
            prefetched_b0 = temp_store.get_columns_batch(
                row_ids_path, 0, col_names, use_cache=use_cache
            )
            batch0_rows = len(prefetched_b0[0])
        else:
            batch0_rows = reader.batch0_rows
        if num_batches == 1 or batch0_rows == BATCH_SIZE:
            cur_idx = batch_idx
            cur_off = offset
            while remaining > 0 and cur_idx < num_batches:
                cols = (
                    prefetched_b0
                    if (cur_idx == 0 and prefetched_b0 is not None)
                    else temp_store.get_columns_batch(
                        row_ids_path, cur_idx, col_names, use_cache=use_cache
                    )
                )
                col_id, col_base = cols[0], cols[1]
                avail = len(col_id) - cur_off
                if avail <= 0:
                    break
                take = min(remaining, avail)
                out_ids.extend(col_id.slice(cur_off, take).to_pylist())
                out_base.extend(col_base.slice(cur_off, take).to_pylist())
                remaining -= take
                cur_idx += 1
                cur_off = 0
            return out_ids, out_base

    skipped = 0
    for idx in range(num_batches):
        cols = temp_store.get_columns_batch(row_ids_path, idx, col_names, use_cache=use_cache)
        col_id, col_base = cols[0], cols[1]
        n = len(col_id)
        if skipped + n <= start:
            skipped += n
            continue
        cur_off = max(0, start - skipped)
        take = min(remaining, n - cur_off)
        out_ids.extend(col_id.slice(cur_off, take).to_pylist())
        out_base.extend(col_base.slice(cur_off, take).to_pylist())
        remaining -= take
        skipped += n
        if remaining <= 0:
            break

    return out_ids, out_base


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


def _arrow_columns_to_polars_series(
    cols: Sequence[ColumnRef],
    arrow_objs: Sequence[pa.Array | pa.ChunkedArray],
) -> dict[str, pl.Series]:
    """Convert multiple Arrow columns to Polars Series in one parallel FFI call."""
    if not cols:
        return {}
    if len(cols) == 1:
        col = cols[0]
        return {col.col_id: _arrow_col_to_polars_series(col.col_id, arrow_objs[0], col.dtype)}
    names = [c.col_id for c in cols]
    all_arrays = all(isinstance(obj, pa.Array) for obj in arrow_objs)
    if all_arrays:
        container: pa.RecordBatch | pa.Table = pa.RecordBatch.from_arrays(
            list(arrow_objs), names=names
        )
    else:
        container = pa.table(list(arrow_objs), names=names)
    df = pl.from_arrow(container)
    assert isinstance(df, pl.DataFrame)
    out: dict[str, pl.Series] = {}
    for col in cols:
        s = df[col.col_id]
        if s.dtype == pl.Null and col.dtype != pl.Null:
            s = s.cast(col.dtype, strict=False)
        out[col.col_id] = s
    return out


_MAX_SAFE_FLOAT_INT: int = 1 << 53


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
        if series.dtype.is_float() and any(
            isinstance(v, int) and not isinstance(v, bool) and abs(v) > _MAX_SAFE_FLOAT_INT
            for v in hit_values
        ):
            raise OverflowError("Integer edit > 2^53 in Float64 column requires String fallback")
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

                ready_cols: list[ColumnRef] = []
                ready_objs: list[pa.Array | pa.ChunkedArray] = []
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
                    ready_cols.append(col)
                    ready_objs.append(arrow_obj)
                if ready_cols:
                    series_by_id.update(_arrow_columns_to_polars_series(ready_cols, ready_objs))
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
                        taken_cols: list[ColumnRef] = []
                        taken_arrs: list[pa.Array] = []
                        for col, arrow_idx in zip(file_cols, col_indices, strict=True):
                            if arrow_idx < 0:
                                series_by_id[col.col_id] = _null_polars_series(
                                    col.col_id, n_rows, col.dtype
                                )
                            else:
                                col_arr = next(valid_arr_iter)
                                taken_cols.append(col)
                                taken_arrs.append(pc.take(col_arr, idx_arr))
                        if taken_cols:
                            series_by_id.update(
                                _arrow_columns_to_polars_series(taken_cols, taken_arrs)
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
                            mono_cols: list[ColumnRef] = []
                            mono_objs: list[pa.Array | pa.ChunkedArray] = []
                            for vp_idx, (_local_i, col) in enumerate(valid_pairs):
                                chunks = col_taken[vp_idx]
                                arrow_obj = (
                                    chunks[0] if len(chunks) == 1 else pa.chunked_array(chunks)
                                )
                                mono_cols.append(col)
                                mono_objs.append(arrow_obj)
                            if mono_cols:
                                series_by_id.update(
                                    _arrow_columns_to_polars_series(mono_cols, mono_objs)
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
                            reord_cols: list[ColumnRef] = []
                            reord_arrs: list[pa.Array] = []
                            for vp_idx, (_local_i, col) in enumerate(valid_pairs):
                                chunks = col_taken[vp_idx]
                                merged = (
                                    chunks[0] if len(chunks) == 1 else pa.concat_arrays(chunks)
                                )
                                reord_cols.append(col)
                                reord_arrs.append(pc.take(merged, gather_pa))
                            if reord_cols:
                                series_by_id.update(
                                    _arrow_columns_to_polars_series(reord_cols, reord_arrs)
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


def _arrow_array_to_pylist_bounded(
    arr: pa.Array,
    max_str_chars: int | None,
) -> tuple[list[Any], list[int]]:
    """Convert Arrow array to a Python list, slicing giant strings in C++ before materialization.

    Returns ``(values, truncated_local_indices)``. On normal columns where the maximum byte
    length in the slice is ``<= max_str_chars``, takes the zero-overhead C++ ``to_pylist()`` path.
    """
    if (
        max_str_chars is None
        or max_str_chars <= 0
        or len(arr) == 0
        or not (pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type))
    ):
        return arr.to_pylist(), []

    max_b = pc.max(pc.binary_length(arr)).as_py()
    if not isinstance(max_b, int) or max_b <= max_str_chars:
        return arr.to_pylist(), []

    char_lens = pc.utf8_length(arr)
    over_mask = pc.greater(char_lens, max_str_chars)
    mask_list = over_mask.to_pylist()
    over_indices = [i for i, flag in enumerate(mask_list) if flag is True]
    if not over_indices:
        return arr.to_pylist(), []

    sliced = pc.if_else(
        over_mask,
        pc.utf8_slice_codeunits(arr, 0, max_str_chars),
        arr,
    )
    vals = sliced.to_pylist()
    for i in over_indices:
        v = vals[i]
        if isinstance(v, str):
            vals[i] = f"{v}…"
    return vals, over_indices


def read_columns_for_physical_ids(
    columns: Sequence[ColumnRef],
    physical_row_ids: Sequence[int],
    temp_store: TempStore,
    overlay: OverlayMapping | None = None,
    *,
    use_cache: bool = True,
    max_str_chars: int | None = None,
    truncated_out: set[tuple[int, str]] | None = None,
    visual_row_offset: int = 0,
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
        0 <= first_id < INSERTED_ROW_BIT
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
                base_pos = n_rows - remaining
                for (local_i, col_ref), col_arr in zip(valid_pairs, batch_arrays, strict=True):
                    vals, trunc_idx = _arrow_array_to_pylist_bounded(
                        col_arr.slice(cur_offset, take), max_str_chars
                    )
                    col_lists[local_i].extend(vals)
                    if truncated_out is not None and trunc_idx:
                        cid = col_ref.col_id
                        for ti in trunc_idx:
                            truncated_out.add((visual_row_offset + base_pos + ti, cid))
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
            if pid < 0 or pid >= INSERTED_ROW_BIT:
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
                        vals, trunc_idx = _arrow_array_to_pylist_bounded(
                            pc.take(col_arr, idx_arr), max_str_chars
                        )
                        buf = col_buffers[local_i]
                        for pos, val in zip(out_positions, vals, strict=True):
                            buf[pos] = val
                        if truncated_out is not None and trunc_idx:
                            cid = file_cols[local_i].col_id
                            for ti in trunc_idx:
                                truncated_out.add((visual_row_offset + out_positions[ti], cid))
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
                            vals, trunc_idx = _arrow_array_to_pylist_bounded(
                                pc.take(col_arr, idx_arr), max_str_chars
                            )
                            buf = col_buffers[local_i]
                            for pos, val in zip(valid_pos, vals, strict=True):
                                buf[pos] = val
                            if truncated_out is not None and trunc_idx:
                                cid = file_cols[local_i].col_id
                                for ti in trunc_idx:
                                    truncated_out.add((visual_row_offset + valid_pos[ti], cid))

            for col, values in zip(file_cols, col_buffers, strict=True):
                result[col.col_id] = values

    # Apply sparse EditOverlay overrides keyed by physical_row_id
    if overlay:
        for col in columns:
            col_edits = overlay.get(col.col_id)
            if not col_edits:
                continue
            buf = result[col.col_id]
            cid = col.col_id
            for out_pos, pid in enumerate(physical_row_ids):
                if pid in col_edits:
                    ov_val = col_edits[pid]
                    if (
                        max_str_chars is not None
                        and max_str_chars > 0
                        and isinstance(ov_val, str)
                        and len(ov_val) > max_str_chars
                    ):
                        buf[out_pos] = f"{ov_val[:max_str_chars]}…"
                        if truncated_out is not None:
                            truncated_out.add((visual_row_offset + out_pos, cid))
                    else:
                        buf[out_pos] = ov_val
                        if truncated_out is not None:
                            truncated_out.discard((visual_row_offset + out_pos, cid))

    return result


_FORMULA_TRIGGER_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")
_FORMULA_TRIGGER_LIST = list(_FORMULA_TRIGGER_PREFIXES)
_CSV_WRITE_BUFFER_BYTES = 4 * 1024 * 1024
_SPILL_EXPORT_MAX_BUCKETS_PER_PASS = 32
_UTF8_DIRECT_ENCODINGS = frozenset({"utf-8", "utf8"})
_UTF8_SIG_ENCODINGS = frozenset({"utf-8-sig", "utf8-sig"})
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
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    text = value if isinstance(value, str) else str(value)
    if sanitize_formulas and text:
        if text[0] in _FORMULA_TRIGGER_PREFIXES:
            return f"'{text}"
        stripped = text.lstrip()
        if stripped and stripped[0] in _FORMULA_TRIGGER_PREFIXES:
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


def _validate_csv_export_dialect(cfg: CsvExportConfig) -> None:
    """Strictly validate CSV export delimiter and quote_char before writing any bytes."""
    if (
        not isinstance(cfg.delimiter, str)
        or len(cfg.delimiter) != 1
        or cfg.delimiter in ("\r", "\n")
    ):
        raise ValueError(
            f"Export delimiter must be a single character (not CR/LF), got {cfg.delimiter!r}"
        )
    if cfg.quote_char is not None and (
        not isinstance(cfg.quote_char, str)
        or len(cfg.quote_char) > 1
        or cfg.quote_char in ("\r", "\n")
    ):
        raise ValueError(
            "Export quote_char must be None or at most 1 character (not CR/LF), "
            f"got {cfg.quote_char!r}"
        )
    if cfg.quote_char and cfg.quote_char == cfg.delimiter:
        raise ValueError(
            f"Export quote_char {cfg.quote_char!r} must differ from delimiter {cfg.delimiter!r}"
        )


def _make_csv_writer(fh: Any, cfg: CsvExportConfig) -> Any:
    """Create a `csv.writer` safely handling quoted and unquoted (`quote_char=''|None`) modes."""
    if cfg.quote_char:
        return csv.writer(
            fh,
            delimiter=cfg.delimiter,
            quotechar=cfg.quote_char,
            quoting=csv.QUOTE_MINIMAL,
            lineterminator=cfg.line_terminator,
        )
    # Parity with importer QUOTE_NONE (no backslash escaping on paths;
    # quotechar=None so literal '"' in text like '24" Monitor' exports cleanly)
    return csv.writer(
        fh,
        delimiter=cfg.delimiter,
        quotechar=None,
        quoting=csv.QUOTE_NONE,
        escapechar=None,
        lineterminator=cfg.line_terminator,
    )


def _can_use_polars_csv_fast_path(cfg: CsvExportConfig, num_cols: int) -> bool:
    """Return True when Polars Rust `write_csv()` can serialize batches with exact parity."""
    return (
        num_cols > 0
        and cfg.quote_char is not None
        and len(cfg.quote_char) == 1
        and cfg.quote_char.isascii()
        and cfg.quote_char not in ("\r", "\n")
        and len(cfg.delimiter) == 1
        and cfg.delimiter.isascii()
        and cfg.delimiter not in ("\r", "\n")
        and cfg.delimiter != cfg.quote_char
        and cfg.line_terminator in ("\r\n", "\n", "\r")
    )


def _sanitize_formula_str_expr(expr: pl.Expr) -> pl.Expr:
    """Prefix text cells that start with (or have leading whitespace before) a formula trigger."""
    needs_escape = expr.str.slice(0, 1).is_in(_FORMULA_TRIGGER_LIST) | (
        expr.str.strip_chars_start().str.slice(0, 1).is_in(_FORMULA_TRIGGER_LIST)
    )
    return pl.when(needs_escape).then(pl.concat_str([pl.lit("'"), expr])).otherwise(expr)


def _prepare_polars_frame_for_csv(
    df: pl.DataFrame,
    *,
    sanitize_formulas: bool,
    single_col: bool,
) -> pl.DataFrame:
    """Normalize a Polars batch so `write_csv()` matches Python `csv.writer` byte-for-byte."""
    # Single parallel SIMD probe for empty strings across all String columns (avoids copying
    # clean String columns that contain no empty "" values).
    str_cols_multi = (
        [name for name, dt in df.schema.items() if dt == pl.String]
        if (not single_col and df.height > 0)
        else []
    )
    empty_str_cols: set[str] = set()
    if str_cols_multi:
        min_lens = df.select(
            [pl.col(name).str.len_bytes().min().alias(name) for name in str_cols_multi]
        )
        for name in str_cols_multi:
            if min_lens[name][0] == 0:
                empty_str_cols.add(name)

    exprs: list[pl.Expr] = []
    for name, dtype in df.schema.items():
        c = pl.col(name)
        if dtype == pl.Boolean:
            str_c = (
                pl.when(c)
                .then(pl.lit("True"))
                .when(~c)
                .then(pl.lit("False"))
                .otherwise(None)
            )
            if single_col:
                str_c = str_c.fill_null("")
            exprs.append(str_c.alias(name))
        elif dtype == pl.Null:
            exprs.append(pl.lit("" if single_col else None, dtype=pl.String).alias(name))
        elif dtype == pl.String:
            cur = c
            changed = False
            if sanitize_formulas:
                cur = _sanitize_formula_str_expr(cur)
                changed = True
            if single_col:
                if changed or df[name].null_count() > 0:
                    cur = cur.fill_null("")
                    changed = True
            elif name in empty_str_cols:
                cur = pl.when(cur.str.len_bytes() == 0).then(None).otherwise(cur)
                changed = True
            if changed:
                exprs.append(cur.alias(name))
        elif dtype.is_float():
            s = df[name]
            has_nan = bool(s.is_nan().any())
            need_single_null = single_col and s.null_count() > 0
            if has_nan or need_single_null:
                str_c = (
                    pl.when(c.is_nan()).then(pl.lit("nan")).otherwise(c.cast(pl.String))
                    if has_nan
                    else c.cast(pl.String)
                )
                if single_col:
                    str_c = str_c.fill_null("")
                exprs.append(str_c.alias(name))
        elif dtype.is_numeric():
            s = df[name]
            need_single_null = single_col and s.null_count() > 0
            if need_single_null:
                str_c = c.cast(pl.String).fill_null("")
                exprs.append(str_c.alias(name))
        else:
            str_c = c.cast(pl.String, strict=False)
            if sanitize_formulas:
                str_c = _sanitize_formula_str_expr(str_c)
            if single_col:
                str_c = str_c.fill_null("")
            else:
                str_c = pl.when(str_c.str.len_bytes() == 0).then(None).otherwise(str_c)
            exprs.append(str_c.alias(name))

    if not exprs:
        return df
    return df.lazy().with_columns(exprs).collect()


def _write_polars_chunk_to_binary(
    df: pl.DataFrame,
    fh_bin: BinaryIO,
    cfg: CsvExportConfig,
    *,
    is_utf8_direct: bool,
    inc_encoder: codecs.IncrementalEncoder | None,
    sanitize_formulas: bool,
    single_col: bool,
) -> None:
    """Serialize one Polars batch via Rust `write_csv()` to a binary stream."""
    prepared = _prepare_polars_frame_for_csv(
        df, sanitize_formulas=sanitize_formulas, single_col=single_col
    )
    assert cfg.quote_char is not None
    if is_utf8_direct:
        prepared.write_csv(
            fh_bin,
            include_header=False,
            separator=cfg.delimiter,
            quote_char=cfg.quote_char,
            line_terminator=cfg.line_terminator,
            null_value="",
            quote_style="necessary",
        )
        return
    csv_text = prepared.write_csv(
        None,
        include_header=False,
        separator=cfg.delimiter,
        quote_char=cfg.quote_char,
        line_terminator=cfg.line_terminator,
        null_value="",
        quote_style="necessary",
    )
    assert inc_encoder is not None
    encoded = inc_encoder.encode(csv_text, final=False)
    if encoded:
        fh_bin.write(encoded)


def _should_use_bucketed_spill_export(
    columns: Sequence[ColumnRef],
    first_phys_ids: np.ndarray,
    total_rows: int,
    batch_size: int,
    temp_store: TempStore,
) -> bool:
    """Return True if a sorted/scattered spilled export would otherwise cause O(B^2) disk reads."""
    if total_rows <= batch_size or not columns:
        return False

    has_multi_batch_spilled_source = False
    seen_paths: set[Path] = set()
    for col in columns:
        if col.ipc_path is None or col.ipc_path in seen_paths:
            continue
        seen_paths.add(col.ipc_path)
        if temp_store.is_path_spilled(col.ipc_path):
            if temp_store.open_reader(col.ipc_path).num_record_batches >= 2:
                has_multi_batch_spilled_source = True
                break
    if not has_multi_batch_spilled_source:
        return False

    base_ids = first_phys_ids[first_phys_ids < np.uint32(INSERTED_ROW_BIT)]
    if base_ids.size < 2:
        return False
    src_batches = base_ids // np.uint32(BATCH_SIZE)
    unique_batches = np.unique(src_batches)
    if unique_batches.size >= 3:
        return True
    return unique_batches.size >= 2 and not bool(np.all(src_batches[1:] >= src_batches[:-1]))


def _export_bucketed_spill_passes(
    columns: Sequence[ColumnRef],
    row_ids_path: Path,
    total_rows: int,
    first_phys_ids: np.ndarray,
    temp_store: TempStore,
    overlay: OverlayMapping | None,
    batch_size: int,
    cancel: CancelToken | None,
    emit_chunk: Any,
    on_progress: Any,
) -> int:
    """Export scattered/sorted rows from spilled files in sequential bucketed passes (O(B) I/O).

    Processes output rows in windows of up to `_SPILL_EXPORT_MAX_BUCKETS_PER_PASS` output batches:
    - Pass 1 scans each referenced source batch sequentially **once** and writes rows into
      per-output-batch LZ4 TempStore buckets (`force_disk=True`).
    - Pass 2 emits each output bucket in exact row order, applies sparse `EditOverlay` + synthetic
      `INSERTED_ROW_BIT` rows, and immediately deletes the temporary bucket file.
    """
    by_path: dict[Path, list[ColumnRef]] = defaultdict(list)
    for col in columns:
        if col.ipc_path is not None:
            by_path[col.ipc_path].append(col)

    path_meta: list[tuple[Path, int, list[ColumnRef], list[str], list[pa.DataType]]] = []
    ipc_col_specs: list[tuple[ColumnRef, pa.DataType]] = []
    for ipc_path, file_cols in by_path.items():
        reader = temp_store.open_reader(ipc_path)
        num_batches = reader.num_record_batches
        schema = reader.schema
        valid_cols: list[ColumnRef] = []
        valid_names: list[str] = []
        valid_types: list[pa.DataType] = []
        for col in file_cols:
            f_idx = schema.get_field_index(col.physical_name)
            if f_idx >= 0 and num_batches > 0:
                f_type = schema.field(f_idx).type
                valid_cols.append(col)
                valid_names.append(col.physical_name)
                valid_types.append(f_type)
                ipc_col_specs.append((col, f_type))
        if valid_cols:
            path_meta.append((ipc_path, num_batches, valid_cols, valid_names, valid_types))

    bucket_schema = pa.schema(
        [
            pa.field("__pos", pa.uint32()),
            *(pa.field(col.col_id, pa_type) for col, pa_type in ipc_col_specs),
        ]
    )

    written_rows = 0
    window_rows = _SPILL_EXPORT_MAX_BUCKETS_PER_PASS * batch_size

    for win_start in range(0, total_rows, window_rows):
        if cancel is not None:
            cancel.raise_if_cancelled()

        win_len = min(window_rows, total_rows - win_start)
        if win_start == 0 and first_phys_ids.size == win_len:
            win_pids = first_phys_ids
        elif win_start == 0 and first_phys_ids.size < win_len:
            rest = read_row_ids_slice_numpy(
                row_ids_path,
                int(first_phys_ids.size),
                win_len - int(first_phys_ids.size),
                temp_store,
                use_cache=False,
            )
            win_pids = np.concatenate((first_phys_ids, rest))
        else:
            win_pids = read_row_ids_slice_numpy(
                row_ids_path, win_start, win_len, temp_store, use_cache=False
            )

        if len(win_pids) != win_len:
            raise RuntimeError(
                t(
                    "engine.exporter.row_count_mismatch",
                    expected=win_len,
                    actual=len(win_pids),
                    offset=win_start,
                )
            )

        num_win_buckets = (win_len + batch_size - 1) // batch_size
        bucket_paths: dict[int, Path] = {}
        bucket_writers: dict[int, ManagedIpcWriter] = {}
        bucket_pins: dict[int, AbstractContextManager[None]] = {}

        try:
            base_mask = win_pids < np.uint32(INSERTED_ROW_BIT)
            if ipc_col_specs and bool(np.any(base_mask)):
                base_rel_pos = np.flatnonzero(base_mask).astype(np.uint32)
                base_pids = win_pids[base_rel_pos]
                src_b = (base_pids // np.uint32(BATCH_SIZE)).astype(np.int64)
                local_offs = (base_pids % np.uint32(BATCH_SIZE)).astype(np.int32)
                bucket_ids = (base_rel_pos // np.uint32(batch_size)).astype(np.int32)

                order = np.lexsort((bucket_ids, src_b))
                sorted_src_b = src_b[order]
                sorted_bkt = bucket_ids[order]
                sorted_offs = local_offs[order]
                sorted_rel_pos = base_rel_pos[order]

                src_splits = np.flatnonzero(sorted_src_b[1:] != sorted_src_b[:-1]) + 1
                src_starts = np.empty(src_splits.size + 1, dtype=np.intp)
                src_starts[0] = 0
                src_starts[1:] = src_splits
                src_ends = np.empty(src_splits.size + 1, dtype=np.intp)
                src_ends[:-1] = src_splits
                src_ends[-1] = sorted_src_b.size

                # Pass 1: single sequential read of each referenced source batch
                for s_start, s_end in zip(src_starts, src_ends, strict=True):
                    if cancel is not None:
                        cancel.raise_if_cancelled()

                    b_idx = int(sorted_src_b[s_start])
                    sub_bkt = sorted_bkt[s_start:s_end]
                    sub_offs = sorted_offs[s_start:s_end]
                    sub_rel = sorted_rel_pos[s_start:s_end]

                    src_arrays_by_meta: list[tuple[list[pa.Array] | None, list[pa.DataType]]] = []
                    for ipc_path, num_batches, _vcols, valid_names, valid_types in path_meta:
                        if b_idx < num_batches:
                            arrs = temp_store.get_columns_batch(
                                ipc_path, b_idx, valid_names, use_cache=False
                            )
                            src_arrays_by_meta.append((arrs, valid_types))
                        else:
                            src_arrays_by_meta.append((None, valid_types))

                    bkt_splits = np.flatnonzero(sub_bkt[1:] != sub_bkt[:-1]) + 1
                    bkt_starts = np.empty(bkt_splits.size + 1, dtype=np.intp)
                    bkt_starts[0] = 0
                    bkt_starts[1:] = bkt_splits
                    bkt_ends = np.empty(bkt_splits.size + 1, dtype=np.intp)
                    bkt_ends[:-1] = bkt_splits
                    bkt_ends[-1] = sub_bkt.size

                    for b_s, b_e in zip(bkt_starts, bkt_ends, strict=True):
                        k = int(sub_bkt[b_s])
                        g_offs = sub_offs[b_s:b_e]
                        g_local_pos = (sub_rel[b_s:b_e] - np.uint32(k * batch_size)).astype(
                            np.uint32, copy=False
                        )
                        rb_arrays: list[pa.Array] = [pa.array(g_local_pos, type=pa.uint32())]
                        for src_arrs, valid_types in src_arrays_by_meta:
                            if src_arrs is None:
                                for vt in valid_types:
                                    rb_arrays.append(pa.nulls(len(g_offs), type=vt))
                            else:
                                batch_len = len(src_arrs[0])
                                oob = g_offs >= batch_len
                                if np.any(oob):
                                    idx_pa = pa.array(g_offs, mask=oob, type=pa.int32())
                                else:
                                    idx_pa = pa.array(g_offs, type=pa.int32())
                                for col_arr in src_arrs:
                                    rb_arrays.append(pc.take(col_arr, idx_pa))

                        writer = bucket_writers.get(k)
                        if writer is None:
                            b_path = temp_store.next_path("export_bkt")
                            pin_cm = temp_store.pin_paths(b_path)
                            pin_cm.__enter__()
                            bucket_pins[k] = pin_cm
                            writer = temp_store.create_writer(
                                b_path, bucket_schema, force_disk=True
                            )
                            bucket_paths[k] = b_path
                            bucket_writers[k] = writer
                        writer.write_batch(
                            pa.RecordBatch.from_arrays(rb_arrays, schema=bucket_schema)
                        )

                    del src_arrays_by_meta

                for k in list(bucket_writers):
                    bucket_writers.pop(k).close()

            # Pass 2: emit buckets in exact output order and unlink immediately
            for k in range(num_win_buckets):
                if cancel is not None:
                    cancel.raise_if_cancelled()

                local_start = k * batch_size
                chunk_len = min(batch_size, win_len - local_start)
                chunk_pids = win_pids[local_start : local_start + chunk_len]
                series_by_id: dict[str, pl.Series] = {}

                b_path_opt: Path | None = bucket_paths.pop(k, None)
                if b_path_opt is not None:
                    try:
                        b_reader = temp_store.open_reader(b_path_opt)
                        n_b = b_reader.num_record_batches
                        pos_parts: list[pa.Array] = []
                        col_parts: list[list[pa.Array]] = [[] for _ in ipc_col_specs]
                        for bi in range(n_b):
                            rb = b_reader.get_batch(bi)
                            pos_parts.append(rb.column(0))
                            for ci in range(len(ipc_col_specs)):
                                col_parts[ci].append(rb.column(ci + 1))
                    finally:
                        temp_store.remove_file(b_path_opt)
                        pin_cm_opt = bucket_pins.pop(k, None)
                        if pin_cm_opt is not None:
                            pin_cm_opt.__exit__(None, None, None)

                    if pos_parts:
                        all_pos_arr = (
                            pos_parts[0] if len(pos_parts) == 1 else pa.concat_arrays(pos_parts)
                        )
                        all_pos_np = all_pos_arr.to_numpy(zero_copy_only=False)
                        gather_idx = np.zeros(chunk_len, dtype=np.int32)
                        null_mask = np.ones(chunk_len, dtype=np.bool_)
                        gather_idx[all_pos_np] = np.arange(all_pos_np.size, dtype=np.int32)
                        null_mask[all_pos_np] = False
                        gather_pa = pa.array(gather_idx, mask=null_mask, type=pa.int32())
                        bkt_cols: list[ColumnRef] = []
                        bkt_arrs: list[pa.Array] = []
                        for ci, (col, _pa_type) in enumerate(ipc_col_specs):
                            parts = col_parts[ci]
                            merged = parts[0] if len(parts) == 1 else pa.concat_arrays(parts)
                            bkt_cols.append(col)
                            bkt_arrs.append(pc.take(merged, gather_pa))
                        if bkt_cols:
                            series_by_id.update(
                                _arrow_columns_to_polars_series(bkt_cols, bkt_arrs)
                            )

                for col in columns:
                    if col.col_id not in series_by_id:
                        series_by_id[col.col_id] = _null_polars_series(
                            col.col_id, chunk_len, col.dtype
                        )

                if overlay:
                    for col in columns:
                        col_edits = overlay.get(col.col_id)
                        if not col_edits:
                            continue
                        series_by_id[col.col_id] = _apply_sparse_overlay_to_series(
                            series_by_id[col.col_id],
                            col_edits,
                            is_contiguous=False,
                            start_id=0,
                            n_rows=chunk_len,
                            pids_np=chunk_pids,
                            physical_row_ids=chunk_pids,
                        )

                chunk_df = pl.DataFrame([series_by_id[col.col_id] for col in columns])
                emit_chunk(chunk_df)
                written_rows += chunk_len
                on_progress(written_rows)
        finally:
            for writer in list(bucket_writers.values()):
                writer.abort()
            bucket_writers.clear()
            for rem_path in list(bucket_paths.values()):
                temp_store.remove_file(rem_path)
            bucket_paths.clear()
            for rem_pin in list(bucket_pins.values()):
                rem_pin.__exit__(None, None, None)
            bucket_pins.clear()

    return written_rows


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
    _validate_csv_export_dialect(cfg)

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
    sanitize = bool(cfg.sanitize_formulas)
    written_rows = 0

    def _report_progress(done: int) -> None:
        pct = min(99, int((done * 100) // total_rows)) if total_rows > 0 else 99
        progress(pct, t("engine.exporter.progress", written=done, total=total_rows))

    use_polars_fast = _can_use_polars_csv_fast_path(cfg, len(columns))

    replaced = False
    try:
        try:
            if use_polars_fast:
                norm_enc = cfg.encoding.strip().lower().replace("_", "-")
                is_utf8_plain = norm_enc in _UTF8_DIRECT_ENCODINGS
                is_utf8_sig = norm_enc in _UTF8_SIG_ENCODINGS
                is_utf8_direct = is_utf8_plain or is_utf8_sig
                inc_encoder: codecs.IncrementalEncoder | None = (
                    None
                    if is_utf8_direct
                    else codecs.getincrementalencoder(cfg.encoding)(errors=error_policy)
                )
                single_col = len(columns) == 1

                with open(
                    tmp_path,
                    mode="wb",
                    buffering=_CSV_WRITE_BUFFER_BYTES,
                ) as fh_bin:
                    bom_written = False

                    def _ensure_utf8_sig_bom() -> None:
                        nonlocal bom_written
                        if is_utf8_sig and not bom_written:
                            fh_bin.write(codecs.BOM_UTF8)
                            bom_written = True

                    if cfg.include_header:
                        hdr_buf = io.StringIO()
                        hdr_writer = _make_csv_writer(hdr_buf, cfg)
                        hdr_writer.writerow(
                            [
                                _format_csv_cell(col.name, sanitize_formulas=sanitize)
                                for col in columns
                            ]
                        )
                        hdr_text = hdr_buf.getvalue()
                        if is_utf8_direct:
                            _ensure_utf8_sig_bom()
                            fh_bin.write(hdr_text.encode("utf-8"))
                        else:
                            assert inc_encoder is not None
                            hdr_bytes = inc_encoder.encode(hdr_text, final=False)
                            if hdr_bytes:
                                fh_bin.write(hdr_bytes)

                    def _emit_df_fast(chunk_df: pl.DataFrame) -> None:
                        if is_utf8_direct:
                            _ensure_utf8_sig_bom()
                        _write_polars_chunk_to_binary(
                            chunk_df,
                            fh_bin,
                            cfg,
                            is_utf8_direct=is_utf8_direct,
                            inc_encoder=inc_encoder,
                            sanitize_formulas=sanitize,
                            single_col=single_col,
                        )

                    first_phys_np: np.ndarray | None = None
                    use_bucketed = False
                    if row_ids_path is not None and total_rows > 0:
                        if cancel is not None:
                            cancel.raise_if_cancelled()
                        first_chunk_len = min(batch_size, total_rows)
                        first_phys_np = read_row_ids_slice_numpy(
                            row_ids_path, 0, first_chunk_len, temp_store, use_cache=False
                        )
                        if len(first_phys_np) != first_chunk_len:
                            raise RuntimeError(
                                t(
                                    "engine.exporter.row_count_mismatch",
                                    expected=first_chunk_len,
                                    actual=len(first_phys_np),
                                    offset=0,
                                )
                            )
                        use_bucketed = _should_use_bucketed_spill_export(
                            columns, first_phys_np, total_rows, batch_size, temp_store
                        )

                    if use_bucketed:
                        assert row_ids_path is not None and first_phys_np is not None
                        written_rows = _export_bucketed_spill_passes(
                            columns=columns,
                            row_ids_path=row_ids_path,
                            total_rows=total_rows,
                            first_phys_ids=first_phys_np,
                            temp_store=temp_store,
                            overlay=overlay,
                            batch_size=batch_size,
                            cancel=cancel,
                            emit_chunk=_emit_df_fast,
                            on_progress=_report_progress,
                        )
                    else:
                        while written_rows < total_rows:
                            if cancel is not None:
                                cancel.raise_if_cancelled()

                            chunk_len = min(batch_size, total_rows - written_rows)
                            phys_ids_arg: Sequence[int] | np.ndarray
                            if row_ids_path is not None:
                                if written_rows == 0 and first_phys_np is not None:
                                    phys_ids_arg = first_phys_np
                                else:
                                    phys_ids_arg = read_row_ids_slice_numpy(
                                        row_ids_path,
                                        written_rows,
                                        chunk_len,
                                        temp_store,
                                        use_cache=False,
                                    )
                            else:
                                phys_ids_arg = range(written_rows, written_rows + chunk_len)

                            actual_chunk = len(phys_ids_arg)
                            if actual_chunk != chunk_len:
                                raise RuntimeError(
                                    t(
                                        "engine.exporter.row_count_mismatch",
                                        expected=chunk_len,
                                        actual=actual_chunk,
                                        offset=written_rows,
                                    )
                                )

                            chunk_df = read_columns_as_polars_frame(
                                columns,
                                phys_ids_arg,
                                temp_store,
                                overlay=overlay,
                                use_cache=False,
                            )
                            _emit_df_fast(chunk_df)
                            written_rows += actual_chunk
                            _report_progress(written_rows)

                    if inc_encoder is not None:
                        tail_bytes = inc_encoder.encode("", final=True)
                        if tail_bytes:
                            fh_bin.write(tail_bytes)

                    fh_bin.flush()
                    try:
                        os.fsync(fh_bin.fileno())
                    except OSError as exc:
                        if exc.errno not in _FSYNC_IGNORABLE_ERRNOS:
                            raise
            else:
                with open(
                    tmp_path,
                    mode="w",
                    encoding=cfg.encoding,
                    errors=error_policy,
                    newline="",
                    buffering=_CSV_WRITE_BUFFER_BYTES,
                ) as fh:
                    writer = _make_csv_writer(fh, cfg)

                    if cfg.include_header:
                        writer.writerow(
                            [
                                _format_csv_cell(col.name, sanitize_formulas=sanitize)
                                for col in columns
                            ]
                        )

                    def _write_ordered_cols(
                        ordered_cols: list[list[Any]], chunk_count: int
                    ) -> None:
                        if ordered_cols:
                            if sanitize:
                                writer.writerows(
                                    [
                                        _format_csv_cell(v, sanitize_formulas=True)
                                        for v in row
                                    ]
                                    for row in zip(*ordered_cols, strict=True)
                                )
                            else:
                                writer.writerows(zip(*ordered_cols, strict=True))
                        else:
                            writer.writerows([] for _ in range(chunk_count))

                    first_phys_np_fb: np.ndarray | None = None
                    use_bucketed_fb = False
                    if row_ids_path is not None and total_rows > 0 and columns:
                        if cancel is not None:
                            cancel.raise_if_cancelled()
                        first_chunk_len = min(batch_size, total_rows)
                        first_phys_np_fb = read_row_ids_slice_numpy(
                            row_ids_path, 0, first_chunk_len, temp_store, use_cache=False
                        )
                        if len(first_phys_np_fb) != first_chunk_len:
                            raise RuntimeError(
                                t(
                                    "engine.exporter.row_count_mismatch",
                                    expected=first_chunk_len,
                                    actual=len(first_phys_np_fb),
                                    offset=0,
                                )
                            )
                        use_bucketed_fb = _should_use_bucketed_spill_export(
                            columns, first_phys_np_fb, total_rows, batch_size, temp_store
                        )

                    if use_bucketed_fb:
                        assert row_ids_path is not None and first_phys_np_fb is not None

                        def _emit_df_fallback(chunk_df: pl.DataFrame) -> None:
                            ordered = [chunk_df[cid].to_list() for cid in col_ids]
                            _write_ordered_cols(ordered, chunk_df.height)

                        written_rows = _export_bucketed_spill_passes(
                            columns=columns,
                            row_ids_path=row_ids_path,
                            total_rows=total_rows,
                            first_phys_ids=first_phys_np_fb,
                            temp_store=temp_store,
                            overlay=overlay,
                            batch_size=batch_size,
                            cancel=cancel,
                            emit_chunk=_emit_df_fallback,
                            on_progress=_report_progress,
                        )
                    else:
                        while written_rows < total_rows:
                            if cancel is not None:
                                cancel.raise_if_cancelled()

                            chunk_len = min(batch_size, total_rows - written_rows)
                            if row_ids_path is not None:
                                if written_rows == 0 and first_phys_np_fb is not None:
                                    phys_ids: Sequence[int] = first_phys_np_fb.tolist()
                                else:
                                    phys_ids = read_row_ids_slice(
                                        row_ids_path,
                                        written_rows,
                                        chunk_len,
                                        temp_store,
                                        use_cache=False,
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
                            _write_ordered_cols(ordered_cols, actual_chunk)

                            written_rows += actual_chunk
                            _report_progress(written_rows)

                    fh.flush()
                    try:
                        os.fsync(fh.fileno())
                    except OSError as exc:
                        if exc.errno not in _FSYNC_IGNORABLE_ERRNOS:
                            raise
        except UnicodeEncodeError as exc:
            raise _format_encoding_error(exc, cfg.encoding) from exc
        except csv.Error as exc:
            if not cfg.quote_char:
                raise ValueError(
                    t(
                        "engine.exporter.quote_none_unrepresentable",
                        delimiter=cfg.delimiter,
                    )
                ) from exc
            raise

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
        replaced = True
        try:
            _fsync_directory_posix(out_path.parent)
        except OSError as exc:
            _logger.warning(
                "Best-effort directory fsync failed after atomic replace of '%s': %s",
                out_path,
                exc,
            )
        progress(100, t("engine.exporter.done", rows=total_rows))
    except BaseException:
        if not replaced:
            tmp_path.unlink(missing_ok=True)
        raise
