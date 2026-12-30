"""Shared Arrow/Polars type conversion, RowIndex streaming, and formula-map helpers.

Internal shared module for `src/csv_editor/engine/` eliminating private cross-module
imports between `csv_engine`, `overlay`, `formulas`, `operations`, `dates`, and `mojibake`.

No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc

from csv_editor.engine.exporter import (
    read_columns_for_physical_ids,
    read_row_ids_and_base_indices_slice,
    read_row_ids_slice,
)
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    INSERTED_ROW_BIT,
    CancelToken,
    ColumnRef,
    ProgressCallback,
    TableSnapshot,
)
from csv_editor.i18n import t

ROW_ID_SCHEMA: pa.Schema = pa.schema([pa.field("row_id", pa.uint32())])
BASE_ROW_IDX_COL: str = "base_row_idx"
ROW_ID_WITH_BASE_IDX_SCHEMA: pa.Schema = pa.schema(
    [pa.field("row_id", pa.uint32()), pa.field(BASE_ROW_IDX_COL, pa.uint32())]
)
INT64_MIN: int = -(1 << 63)
INT64_MAX: int = (1 << 63) - 1
MAX_SAFE_FLOAT_INT: int = 1 << 53
_DE_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3})+(?:,\d+)?$")
_US_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")


# ---------------------------------------------------------------------------
# Arrow <-> Polars Type & Coercion Helpers
# ---------------------------------------------------------------------------


def polars_to_arrow_type(dtype: pl.DataType) -> pa.DataType:
    """Map a Polars column dtype to its canonical Arrow IPC storage type."""
    if dtype == pl.Int64:
        return pa.int64()
    if dtype == pl.Float64:
        return pa.float64()
    if dtype == pl.Boolean:
        return pa.bool_()
    return pa.string()


def to_sidecar_arrow_type(arrow_type: pa.DataType) -> pa.DataType:
    """Normalize 32-bit `pa.string()` to 64-bit `pa.large_string()` for sidecar writers."""
    if pa.types.is_string(arrow_type):
        return pa.large_string()
    return arrow_type


def guard_int64_to_float64_precision(
    col_ref: ColumnRef,
    base_arrow_type: pa.DataType,
    target_arrow_type: pa.DataType,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
) -> pa.DataType:
    """Promote Int64 -> Float64 sidecar target to LargeString if any IPC value exceeds 2^53."""
    if not (
        pa.types.is_int64(base_arrow_type)
        and pa.types.is_float64(target_arrow_type)
        and col_ref.ipc_path is not None
    ):
        return target_arrow_type
    use_batch_cache = temp_store.memory_mode != "eco"
    probe_reader = temp_store.open_reader(col_ref.ipc_path)
    for pb_idx in range(probe_reader.num_record_batches):
        if cancel is not None:
            cancel.raise_if_cancelled()
        p_arr = temp_store.get_column_batch(
            col_ref.ipc_path,
            pb_idx,
            col_ref.physical_name,
            use_cache=use_batch_cache,
        )
        if pa.types.is_int64(p_arr.type) and len(p_arr) > 0:
            mm = pc.min_max(p_arr).as_py()
            if mm is not None:
                lo, hi = mm.get("min"), mm.get("max")
                if (lo is not None and abs(int(lo)) > MAX_SAFE_FLOAT_INT) or (
                    hi is not None and abs(int(hi)) > MAX_SAFE_FLOAT_INT
                ):
                    return pa.large_string()
    return target_arrow_type


def polars_col_to_display_str_expr(col_expr: pl.Expr, dtype: pl.DataType) -> pl.Expr:
    """Cast a Polars column expression to display String with Python Boolean casing."""
    if dtype == pl.Boolean:
        return (
            pl.when(col_expr)
            .then(pl.lit("True"))
            .when(~col_expr)
            .then(pl.lit("False"))
            .otherwise(None)
        )
    return col_expr.cast(pl.String, strict=False)


def polars_series_to_display_str(series: pl.Series) -> pl.Series:
    """Cast a Polars Series to display String with Python Boolean casing (`True`/`False`)."""
    if series.dtype == pl.String:
        return series
    if series.dtype == pl.Boolean:
        return (
            pl.DataFrame({"_v": series})
            .select(
                pl.when(pl.col("_v"))
                .then(pl.lit("True"))
                .when(~pl.col("_v"))
                .then(pl.lit("False"))
                .otherwise(None)
                .alias(series.name)
            )
            .to_series()
        )
    return series.cast(pl.String, strict=False)


def arrow_to_polars_type(arrow_type: pa.DataType) -> pl.DataType:
    """Map an Arrow storage type to its canonical Polars dtype."""
    if pa.types.is_int64(arrow_type):
        return pl.Int64()
    if pa.types.is_float64(arrow_type):
        return pl.Float64()
    if pa.types.is_boolean(arrow_type):
        return pl.Boolean()
    return pl.String()


def resolve_target_arrow_type(
    base_arrow_type: pa.DataType,
    values: Iterable[Any],
) -> pa.DataType:
    """Determine a lossless Arrow type capable of storing `base_arrow_type` plus `values`."""
    if pa.types.is_string(base_arrow_type) or pa.types.is_large_string(base_arrow_type):
        return pa.string()

    if pa.types.is_int64(base_arrow_type):
        saw_float = False
        saw_large_int = False
        for v in values:
            if v is None:
                continue
            if isinstance(v, bool):
                return pa.string()
            if isinstance(v, int):
                if not (INT64_MIN <= v <= INT64_MAX):
                    return pa.string()
                if abs(v) > MAX_SAFE_FLOAT_INT:
                    saw_large_int = True
                continue
            if isinstance(v, float):
                if not math.isfinite(v):
                    return pa.string()
                saw_float = True
                continue
            return pa.string()
        if saw_float:
            return pa.string() if saw_large_int else pa.float64()
        return pa.int64()

    if pa.types.is_float64(base_arrow_type):
        for v in values:
            if v is None:
                continue
            if isinstance(v, bool):
                return pa.string()
            if isinstance(v, int):
                if abs(v) > MAX_SAFE_FLOAT_INT:
                    return pa.string()
                continue
            if isinstance(v, float):
                if not math.isfinite(v):
                    return pa.string()
                continue
            return pa.string()
        return pa.float64()

    if pa.types.is_boolean(base_arrow_type):
        for v in values:
            if v is None or isinstance(v, bool):
                continue
            return pa.string()
        return pa.bool_()

    return pa.string()


def infer_arrow_type_from_sample(values: Sequence[Any]) -> pa.DataType:
    """Infer the narrowest lossless Arrow storage type from a Python value sample."""
    saw_int = False
    saw_float = False
    saw_bool = False
    saw_large_int = False
    for v in values:
        if v is None:
            continue
        if isinstance(v, bool):
            saw_bool = True
        elif isinstance(v, int):
            if not (INT64_MIN <= v <= INT64_MAX):
                return pa.string()
            if abs(v) > MAX_SAFE_FLOAT_INT:
                saw_large_int = True
            saw_int = True
        elif isinstance(v, float):
            if not math.isfinite(v):
                return pa.string()
            saw_float = True
        else:
            return pa.string()
    if saw_bool and (saw_int or saw_float):
        return pa.string()
    if saw_bool:
        return pa.bool_()
    if saw_float:
        return pa.string() if saw_large_int else pa.float64()
    if saw_int:
        return pa.int64()
    return pa.string()


def coerce_for_arrow(value: Any, target_type: pa.DataType) -> Any:
    """Coerce a Python scalar for `pa.array(..., target_type)`."""
    if value is None:
        return None
    if pa.types.is_string(target_type) or pa.types.is_large_string(target_type):
        return value if isinstance(value, str) else str(value)
    if pa.types.is_float64(target_type):
        return float(value)
    if pa.types.is_int64(target_type):
        return int(value)
    if pa.types.is_boolean(target_type):
        return bool(value)
    return value


def cast_arrow_array_lossless(
    src_col: pa.Array,
    target_arrow_type: pa.DataType,
) -> pa.Array:
    """Vectorized Arrow/Polars cast preserving Python string parity (`True`, `2.0`)."""
    if src_col.type == target_arrow_type:
        return src_col
    if pa.types.is_large_string(target_arrow_type) or pa.types.is_string(target_arrow_type):
        if pa.types.is_boolean(src_col.type):
            return pc.if_else(
                src_col,
                pa.scalar("True", type=target_arrow_type),
                pa.scalar("False", type=target_arrow_type),
            )
        if pa.types.is_floating(src_col.type):
            s_flt = pl.from_arrow(src_col)
            if isinstance(s_flt, pl.Series):
                casted = s_flt.cast(pl.String, strict=False).to_arrow()
                if isinstance(casted, pa.ChunkedArray):
                    casted = casted.combine_chunks()
                if casted.type != target_arrow_type:
                    casted = pc.cast(casted, target_arrow_type)
                return casted
        return pc.cast(src_col, target_arrow_type)
    return pc.cast(src_col, target_arrow_type)


def try_parse_float(value: Any) -> float | None:
    """Parse a Python scalar or numeric-looking string (including German comma decimal)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, str):
        s = value.strip()
        if not s or "_" in s:
            return None
        if "," not in s:
            try:
                f = float(s)
                return f if math.isfinite(f) else None
            except ValueError:
                return None
        # Handle German decimal comma ("12,50"), DE ("1.234,56") & US ("1,234.56") thousands
        if "." in s:
            if s.rfind(",") > s.rfind(".") and _DE_THOUSANDS_RE.match(s):
                candidate = s.replace(".", "").replace(",", ".")
            elif s.rfind(".") > s.rfind(",") and _US_THOUSANDS_RE.match(s):
                candidate = s.replace(",", "")
            else:
                return None
        elif s.count(",") == 1:
            candidate = s.replace(",", ".")
        elif _US_THOUSANDS_RE.match(s):
            candidate = s.replace(",", "")
        else:
            return None
        try:
            f = float(candidate)
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# Out-of-Core Row-ID Streaming & Membership Helpers
# ---------------------------------------------------------------------------


def active_row_ids_path(snapshot: TableSnapshot) -> Path | None:
    """Return the active UInt32 row-ID index path (`view` if set, otherwise `base`)."""
    return (
        snapshot.view_row_ids_path
        if snapshot.view_row_ids_path is not None
        else snapshot.base_row_ids_path
    )


def is_filtered_unsorted(snapshot: TableSnapshot) -> bool:
    """Return True when at least one filter is active and no sort is active."""
    return bool(snapshot.active_filters) and not bool(snapshot.active_sorts)


def iter_view_row_id_and_base_idx_chunks(
    view_row_ids_path: Path,
    temp_store: TempStore,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield `(row_id, base_row_idx)` UInt32 chunks from `view_row_ids_path` in one batch read.

    If `base_row_idx` is not stored (because `base_row_ids_path` was `None` when the filter ran),
    `row_id` itself is the exact 0-based unfiltered index and is yielded for both elements.
    """
    reader = temp_store.open_reader(view_row_ids_path)
    num_batches = reader.num_record_batches
    if num_batches == 0:
        return
    col0_name = reader.schema.field(0).name
    has_base_idx = reader.schema.get_field_index(BASE_ROW_IDX_COL) >= 0
    use_cache = temp_store.memory_mode != "eco"
    for b_idx in range(num_batches):
        if has_base_idx:
            cols = temp_store.get_columns_batch(
                view_row_ids_path, b_idx, (col0_name, BASE_ROW_IDX_COL), use_cache=use_cache
            )
            ids_arr = cols[0].to_numpy(zero_copy_only=False)
            base_arr = cols[1].to_numpy(zero_copy_only=False)
            if ids_arr.dtype != np.uint32:
                ids_arr = ids_arr.astype(np.uint32, copy=False)
            if base_arr.dtype != np.uint32:
                base_arr = base_arr.astype(np.uint32, copy=False)
            yield ids_arr, base_arr
        else:
            col = temp_store.get_column_batch(
                view_row_ids_path, b_idx, col0_name, use_cache=use_cache
            )
            ids_arr = col.to_numpy(zero_copy_only=False)
            if ids_arr.dtype != np.uint32:
                ids_arr = ids_arr.astype(np.uint32, copy=False)
            yield ids_arr, ids_arr


def write_view_row_id_chunks_with_base_idx(
    chunks: Iterable[tuple[np.ndarray, np.ndarray]],
    temp_store: TempStore,
    prefix: str = "view_row_ids",
    cancel: CancelToken | None = None,
) -> tuple[Path, int]:
    """Stream `(row_id, base_row_idx)` UInt32 chunks into `BATCH_SIZE` Arrow IPC batches."""
    out_path = temp_store.next_path(prefix=prefix, suffix=".arrow")
    total_written = 0
    with temp_store.create_writer(out_path, ROW_ID_WITH_BASE_IDX_SCHEMA) as writer:
        pending_ids: list[np.ndarray] = []
        pending_base: list[np.ndarray] = []
        pending_len = 0

        for ids_chunk, base_chunk in chunks:
            if cancel is not None:
                cancel.raise_if_cancelled()
            if ids_chunk.size == 0:
                continue
            id_arr = (
                ids_chunk
                if ids_chunk.dtype == np.uint32
                else ids_chunk.astype(np.uint32, copy=False)
            )
            base_arr = (
                base_chunk
                if base_chunk.dtype == np.uint32
                else base_chunk.astype(np.uint32, copy=False)
            )
            offset = 0
            while offset < id_arr.size:
                need = BATCH_SIZE - pending_len
                take = min(need, id_arr.size - offset)
                pending_ids.append(id_arr[offset : offset + take])
                pending_base.append(base_arr[offset : offset + take])
                pending_len += take
                offset += take
                if pending_len == BATCH_SIZE:
                    m_ids = (
                        pending_ids[0] if len(pending_ids) == 1 else np.concatenate(pending_ids)
                    )
                    m_base = (
                        pending_base[0]
                        if len(pending_base) == 1
                        else np.concatenate(pending_base)
                    )
                    writer.write_batch(
                        pa.RecordBatch.from_arrays(
                            [pa.array(m_ids, type=pa.uint32()), pa.array(m_base, type=pa.uint32())],
                            schema=ROW_ID_WITH_BASE_IDX_SCHEMA,
                        )
                    )
                    total_written += BATCH_SIZE
                    pending_ids.clear()
                    pending_base.clear()
                    pending_len = 0

        if pending_len > 0:
            m_ids = pending_ids[0] if len(pending_ids) == 1 else np.concatenate(pending_ids)
            m_base = pending_base[0] if len(pending_base) == 1 else np.concatenate(pending_base)
            writer.write_batch(
                pa.RecordBatch.from_arrays(
                    [pa.array(m_ids, type=pa.uint32()), pa.array(m_base, type=pa.uint32())],
                    schema=ROW_ID_WITH_BASE_IDX_SCHEMA,
                )
            )
            total_written += pending_len
    return out_path, total_written


def insert_into_view_row_ids_with_base_idx(
    view_row_ids_path: Path,
    visible_rows: int,
    insert_pos: int,
    new_ids: np.ndarray,
    new_base_indices: np.ndarray,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback | None = None,
    *,
    shift_following_base_by: int = 0,
) -> Path:
    """Return a new 2-column `view_row_ids` IPC file with `(new_ids, new_base_indices)` inserted.

    When `shift_following_base_by > 0`, every existing `base_row_idx` at or after `insert_pos`
    is incremented by `shift_following_base_by` in the same stream so `base_row_idx` remains
    strictly monotonic and matches `base_row_ids_path` 1:1.
    """
    expected_total = max(1, visible_rows + int(new_ids.size))
    shift_u32 = np.uint32(shift_following_base_by) if shift_following_base_by > 0 else None

    def _gen() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        pos = 0
        inserted = False
        for ids_chunk, base_chunk in iter_view_row_id_and_base_idx_chunks(
            view_row_ids_path, temp_store
        ):
            n = int(ids_chunk.size)
            if not inserted and pos <= insert_pos <= pos + n:
                local = insert_pos - pos
                if local > 0:
                    yield ids_chunk[:local], base_chunk[:local]
                yield new_ids, new_base_indices
                inserted = True
                if local < n:
                    tail_base = (
                        (base_chunk[local:] + shift_u32).astype(np.uint32, copy=False)
                        if shift_u32 is not None
                        else base_chunk[local:]
                    )
                    yield ids_chunk[local:], tail_base
            elif inserted and shift_u32 is not None:
                yield ids_chunk, (base_chunk + shift_u32).astype(np.uint32, copy=False)
            else:
                yield ids_chunk, base_chunk
            pos += n
            if progress is not None and visible_rows > BATCH_SIZE:
                pct = min(95, int((pos * 95) // expected_total))
                progress(pct, t("engine.csv_engine.extending_row_index", pct=pct))
        if not inserted:
            yield new_ids, new_base_indices

    out_path, _written = write_view_row_id_chunks_with_base_idx(
        _gen(), temp_store, prefix="view_row_ids", cancel=cancel
    )
    return out_path


def iter_row_id_chunks(
    row_ids_path: Path | None,
    total_rows: int,
    temp_store: TempStore,
) -> Iterator[np.ndarray]:
    """Yield `UInt32` NumPy chunks of row IDs without loading the entire vector into RAM."""
    if total_rows <= 0:
        return
    if row_ids_path is None:
        pos = 0
        while pos < total_rows:
            end = min(total_rows, pos + BATCH_SIZE)
            yield np.arange(pos, end, dtype=np.uint32)
            pos = end
        return

    reader = temp_store.open_reader(row_ids_path)
    num_batches = reader.num_record_batches
    if num_batches == 0:
        return
    col_name = reader.schema.field(0).name
    use_cache = temp_store.memory_mode != "eco"
    for b_idx in range(num_batches):
        col = temp_store.get_column_batch(row_ids_path, b_idx, col_name, use_cache=use_cache)
        arr = col.to_numpy(zero_copy_only=False)
        if arr.dtype != np.uint32:
            arr = arr.astype(np.uint32, copy=False)
        yield arr


def write_row_id_chunks(
    chunks: Iterable[np.ndarray],
    temp_store: TempStore,
    prefix: str = "rows",
    cancel: CancelToken | None = None,
) -> tuple[Path, int]:
    """Stream `UInt32` row-ID chunks into a new Arrow IPC store entry (`BATCH_SIZE` batches)."""
    out_path = temp_store.next_path(prefix=prefix, suffix=".arrow")
    total_written = 0
    with temp_store.create_writer(out_path, ROW_ID_SCHEMA) as writer:
        pending: list[np.ndarray] = []
        pending_len = 0

        for chunk in chunks:
            if cancel is not None:
                cancel.raise_if_cancelled()
            if chunk.size == 0:
                continue
            arr = chunk if chunk.dtype == np.uint32 else chunk.astype(np.uint32, copy=False)
            offset = 0
            while offset < arr.size:
                need = BATCH_SIZE - pending_len
                take = min(need, arr.size - offset)
                pending.append(arr[offset : offset + take])
                pending_len += take
                offset += take
                if pending_len == BATCH_SIZE:
                    merged = pending[0] if len(pending) == 1 else np.concatenate(pending)
                    writer.write_batch(
                        pa.RecordBatch.from_arrays(
                            [pa.array(merged, type=pa.uint32())],
                            schema=ROW_ID_SCHEMA,
                        )
                    )
                    total_written += BATCH_SIZE
                    pending.clear()
                    pending_len = 0

        if pending_len > 0:
            merged = pending[0] if len(pending) == 1 else np.concatenate(pending)
            writer.write_batch(
                pa.RecordBatch.from_arrays(
                    [pa.array(merged, type=pa.uint32())],
                    schema=ROW_ID_SCHEMA,
                )
            )
            total_written += pending_len
    return out_path, total_written


def insert_into_row_ids(
    row_ids_path: Path | None,
    total_rows: int,
    insert_pos: int,
    new_ids: np.ndarray,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback | None = None,
) -> Path:
    """Return a new `rows_XXXX.arrow` with `new_ids` inserted at `insert_pos`."""
    expected_total = max(1, total_rows + int(new_ids.size))

    def _gen() -> Iterator[np.ndarray]:
        pos = 0
        inserted = False
        for chunk in iter_row_id_chunks(row_ids_path, total_rows, temp_store):
            n = int(chunk.size)
            if not inserted and pos <= insert_pos <= pos + n:
                local = insert_pos - pos
                if local > 0:
                    yield chunk[:local]
                yield new_ids
                inserted = True
                if local < n:
                    yield chunk[local:]
            else:
                yield chunk
            pos += n
            if progress is not None and total_rows > BATCH_SIZE:
                pct = min(95, int((pos * 95) // expected_total))
                progress(pct, t("engine.csv_engine.extending_row_index", pct=pct))
        if not inserted:
            yield new_ids

    out_path, _written = write_row_id_chunks(_gen(), temp_store, prefix="rows", cancel=cancel)
    return out_path


def materialize_extra_rows(
    snapshot: TableSnapshot,
    extra_rows: int,
    temp_store: TempStore,
    reserve_inserted_row_ids: Callable[[int], np.ndarray],
    cancel: CancelToken | None = None,
    progress: ProgressCallback | None = None,
) -> tuple[Path | None, Path | None, list[int]]:
    """Append `extra_rows` synthetic (`INSERTED_ROW_BIT`) rows to base/view row indices."""
    if extra_rows <= 0:
        return snapshot.base_row_ids_path, snapshot.view_row_ids_path, []

    new_ids = reserve_inserted_row_ids(extra_rows)
    appended_pids = [int(x) for x in new_ids.tolist()]

    created_paths: list[Path] = []
    try:
        if snapshot.view_row_ids_path is None:
            new_base_path = insert_into_row_ids(
                snapshot.base_row_ids_path,
                snapshot.total_rows,
                snapshot.total_rows,
                new_ids,
                temp_store,
                cancel=cancel,
                progress=progress,
            )
            created_paths.append(new_base_path)
            new_view_path: Path | None = None
        else:
            if is_filtered_unsorted(snapshot):
                new_base_indices = np.arange(
                    snapshot.total_rows,
                    snapshot.total_rows + extra_rows,
                    dtype=np.uint32,
                )
                new_view_path = insert_into_view_row_ids_with_base_idx(
                    snapshot.view_row_ids_path,
                    snapshot.visible_rows,
                    snapshot.visible_rows,
                    new_ids,
                    new_base_indices,
                    temp_store,
                    cancel=cancel,
                    progress=progress,
                )
            else:
                new_view_path = insert_into_row_ids(
                    snapshot.view_row_ids_path,
                    snapshot.visible_rows,
                    snapshot.visible_rows,
                    new_ids,
                    temp_store,
                    cancel=cancel,
                    progress=progress,
                )
            created_paths.append(new_view_path)
            new_base_path = insert_into_row_ids(
                snapshot.base_row_ids_path,
                snapshot.total_rows,
                snapshot.total_rows,
                new_ids,
                temp_store,
                cancel=cancel,
                progress=progress,
            )
            created_paths.append(new_base_path)
    except BaseException:
        for p in created_paths:
            temp_store.remove_file(p)
        raise

    return new_base_path, new_view_path, appended_pids


def resolve_visual_rows(
    snapshot: TableSnapshot,
    visual_rows: Sequence[int],
    temp_store: TempStore,
) -> list[int]:
    """Map visual row indices to physical row IDs in bulk using O(1) batch seeks."""
    if not visual_rows:
        return []
    row_ids_path = active_row_ids_path(snapshot)
    if row_ids_path is None:
        return list(visual_rows)

    reader = temp_store.open_reader(row_ids_path)
    num_batches = reader.num_record_batches
    if num_batches == 0:
        return []
    col_name = reader.schema.field(0).name
    batch0_rows = reader.batch0_rows
    uniform = num_batches <= 1 or batch0_rows == BATCH_SIZE

    if not uniform:
        return [
            read_row_ids_slice(row_ids_path, vrow, 1, temp_store)[0]
            for vrow in visual_rows
        ]

    if len(visual_rows) == 1:
        vrow = visual_rows[0]
        col = temp_store.get_column_batch(
            row_ids_path, vrow // BATCH_SIZE, col_name, use_cache=True
        )
        arr = col.to_numpy(zero_copy_only=False)
        return [int(arr[vrow % BATCH_SIZE])]

    vrows_np = np.asarray(visual_rows, dtype=np.int64)
    b_ids = vrows_np // BATCH_SIZE
    b_offs = vrows_np % BATCH_SIZE
    first_b = int(b_ids[0])
    if bool(np.all(b_ids == first_b)):
        col = temp_store.get_column_batch(row_ids_path, first_b, col_name, use_cache=True)
        arr = col.to_numpy(zero_copy_only=False)
        return [int(x) for x in arr[b_offs].tolist()]

    by_batch: dict[int, tuple[list[int], list[int]]] = {}
    for out_pos, (b_val, off_val) in enumerate(zip(b_ids.tolist(), b_offs.tolist(), strict=True)):
        bucket = by_batch.get(b_val)
        if bucket is None:
            by_batch[b_val] = ([out_pos], [off_val])
        else:
            bucket[0].append(out_pos)
            bucket[1].append(off_val)

    out_np = np.empty(len(visual_rows), dtype=np.uint32)
    for b_idx, (out_positions, offs) in by_batch.items():
        col = temp_store.get_column_batch(row_ids_path, b_idx, col_name, use_cache=True)
        arr = col.to_numpy(zero_copy_only=False)
        out_np[out_positions] = arr[offs]
    return [int(x) for x in out_np.tolist()]


def build_pid_membership(
    row_ids_path: Path | None,
    total_rows: int,
    physical_row_count: int,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
) -> tuple[np.ndarray, set[int]]:
    """Build an O(1)-lookup membership mask (for base IDs) + set (for synthetic IDs)."""
    phys_mask = np.zeros(max(physical_row_count, 0), dtype=np.bool_)
    inserted_set: set[int] = set()
    for chunk in iter_row_id_chunks(row_ids_path, total_rows, temp_store):
        if cancel is not None:
            cancel.raise_if_cancelled()
        base_mask = chunk < INSERTED_ROW_BIT
        if np.any(base_mask):
            base_ids = chunk[base_mask]
            if physical_row_count > 0:
                valid = base_ids[base_ids < physical_row_count]
                phys_mask[valid] = True
        if not np.all(base_mask):
            inserted_set.update(int(x) for x in chunk[~base_mask].tolist())
    return phys_mask, inserted_set


# ---------------------------------------------------------------------------
# Formula-Map & Column Naming Helpers
# ---------------------------------------------------------------------------


def drop_formulas_for_columns(
    cur_formulas: dict[str, dict[int, str]],
    col_ids: Iterable[str],
) -> dict[str, dict[int, str]] | None:
    """Return a new formulas map with `col_ids` removed (CoW), or `None` if unchanged."""
    remove_set = set(col_ids)
    if not any(cid in cur_formulas for cid in remove_set):
        return None
    return {cid: fmap for cid, fmap in cur_formulas.items() if cid not in remove_set}


def drop_formulas_for_edits(
    cur_formulas: dict[str, dict[int, str]],
    edits_by_col: Mapping[str, Iterable[int]],
) -> dict[str, dict[int, str]] | None:
    """Return a new formulas map with overwritten `(col_id, pid)` entries removed (CoW)."""
    if not cur_formulas or not edits_by_col:
        return None
    out: dict[str, dict[int, str]] | None = None
    for cid, pids in edits_by_col.items():
        src_fmap = cur_formulas.get(cid)
        if not src_fmap:
            continue
        col_copy: dict[int, str] | None = None
        for pid in pids:
            if pid in src_fmap:
                if col_copy is None:
                    col_copy = dict(src_fmap)
                col_copy.pop(pid, None)
        if col_copy is not None:
            if out is None:
                out = dict(cur_formulas)
            if col_copy:
                out[cid] = col_copy
            else:
                out.pop(cid, None)
    return out


def next_default_column_name(existing_names: set[str], target_1based_idx: int) -> str:
    """Return a collision-free default column name like `Spalte_4` / `Column_4`."""
    prefix = t("common.column_prefix")
    n = max(1, target_1based_idx)
    candidate = f"{prefix}_{n}"
    while candidate in existing_names:
        n += 1
        candidate = f"{prefix}_{n}"
    return candidate


# ---------------------------------------------------------------------------
# Viewport Page Read Helpers
# ---------------------------------------------------------------------------


def fetch_page_from_snapshot(
    snapshot: TableSnapshot,
    overlay: Mapping[str, Mapping[int, Any]],
    temp_store: TempStore,
    start_visual_row: int,
    count: int,
    col_ids: list[str] | None = None,
    *,
    max_display_chars: int | None = None,
    truncated_out: set[tuple[int, str]] | None = None,
) -> dict[str, list[Any]]:
    """Fetch a visual-row slice as plain Python lists without exposing live Arrow buffers."""
    if col_ids is None:
        target_cols = snapshot.columns
    else:
        col_map = {c.col_id: c for c in snapshot.columns}
        target_cols = tuple(col_map[cid] for cid in col_ids if cid in col_map)
    if count <= 0 or snapshot.visible_rows <= 0:
        return {c.col_id: [] for c in target_cols}
    start = max(0, start_visual_row)
    if start >= snapshot.visible_rows:
        return {c.col_id: [] for c in target_cols}
    actual_count = min(count, snapshot.visible_rows - start)
    row_ids_path = active_row_ids_path(snapshot)
    phys_ids: Sequence[int] = (
        read_row_ids_slice(row_ids_path, start, actual_count, temp_store)
        if row_ids_path is not None
        else range(start, start + actual_count)
    )
    return read_columns_for_physical_ids(
        target_cols,
        phys_ids,
        temp_store,
        overlay=overlay,
        max_str_chars=max_display_chars,
        truncated_out=truncated_out,
        visual_row_offset=start,
    )


def get_cell_value_from_snapshot(
    snapshot: TableSnapshot,
    overlay: Mapping[str, Mapping[int, Any]],
    temp_store: TempStore,
    visual_row: int,
    col_id: str,
) -> Any:
    """Fetch the full, untruncated value of a single cell at ``(visual_row, col_id)``."""
    if visual_row < 0 or visual_row >= snapshot.visible_rows:
        return None
    col_ref = next((c for c in snapshot.columns if c.col_id == col_id), None)
    if col_ref is None:
        return None
    row_ids_path = active_row_ids_path(snapshot)
    phys_ids: Sequence[int] = (
        read_row_ids_slice(row_ids_path, visual_row, 1, temp_store)
        if row_ids_path is not None
        else range(visual_row, visual_row + 1)
    )
    if not phys_ids:
        return None
    data = read_columns_for_physical_ids((col_ref,), phys_ids, temp_store, overlay=overlay)
    vals = data.get(col_id)
    return vals[0] if vals else None


def fetch_page_formulas_from_snapshot(
    snapshot: TableSnapshot,
    formulas: Mapping[str, Mapping[int, str]],
    temp_store: TempStore,
    start_visual_row: int,
    count: int,
    col_ids: list[str] | None = None,
) -> dict[tuple[int, str], str]:
    """Fetch session-cached Calc formulas for a visual-row slice."""
    start = max(0, start_visual_row)
    if not formulas or count <= 0 or start >= snapshot.visible_rows:
        return {}
    allowed_cols = (
        [c.col_id for c in snapshot.columns if c.col_id in formulas]
        if col_ids is None
        else [cid for cid in col_ids if cid in formulas]
    )
    if not allowed_cols:
        return {}
    actual_count = min(count, snapshot.visible_rows - start)
    row_ids_path = active_row_ids_path(snapshot)
    phys_ids: Sequence[int] = (
        read_row_ids_slice(row_ids_path, start, actual_count, temp_store)
        if row_ids_path is not None
        else range(start, start + actual_count)
    )
    out: dict[tuple[int, str], str] = {}
    for cid in allowed_cols:
        col_fmap = formulas.get(cid)
        if col_fmap:
            for off, pid in enumerate(phys_ids):
                f_str = col_fmap.get(pid)
                if f_str is not None:
                    out[(start + off, cid)] = f_str
    return out


def fetch_page_bundle_from_snapshot(
    snapshot: TableSnapshot,
    overlay: Mapping[str, Mapping[int, Any]],
    formulas: Mapping[str, Mapping[int, str]],
    temp_store: TempStore,
    start_visual_row: int,
    count: int,
    col_ids: list[str] | None = None,
    *,
    max_display_chars: int | None = None,
    truncated_out: set[tuple[int, str]] | None = None,
) -> tuple[dict[str, list[Any]], dict[tuple[int, str], str], list[int] | None]:
    """Fetch `(data, formulas, unfiltered_row_numbers_1based_or_None)` with a single row-ID read."""
    if col_ids is None:
        target_cols = snapshot.columns
    else:
        col_map = {c.col_id: c for c in snapshot.columns}
        target_cols = tuple(col_map[cid] for cid in col_ids if cid in col_map)
    filtered_only = is_filtered_unsorted(snapshot)
    if count <= 0 or snapshot.visible_rows <= 0:
        return {c.col_id: [] for c in target_cols}, {}, ([] if filtered_only else None)
    start = max(0, start_visual_row)
    if start >= snapshot.visible_rows:
        return {c.col_id: [] for c in target_cols}, {}, ([] if filtered_only else None)
    actual_count = min(count, snapshot.visible_rows - start)
    row_ids_path = active_row_ids_path(snapshot)

    row_numbers: list[int] | None = None
    if filtered_only and snapshot.view_row_ids_path is not None:
        phys_ids_list, base_indices = read_row_ids_and_base_indices_slice(
            snapshot.view_row_ids_path, start, actual_count, temp_store
        )
        phys_ids: Sequence[int] = phys_ids_list
        if base_indices is not None:
            row_numbers = [idx + 1 for idx in base_indices]
        else:
            row_numbers = [pid + 1 for pid in phys_ids_list]
    else:
        phys_ids = (
            read_row_ids_slice(row_ids_path, start, actual_count, temp_store)
            if row_ids_path is not None
            else range(start, start + actual_count)
        )
        if filtered_only:
            row_numbers = list(range(start + 1, start + actual_count + 1))

    data = read_columns_for_physical_ids(
        target_cols,
        phys_ids,
        temp_store,
        overlay=overlay,
        max_str_chars=max_display_chars,
        truncated_out=truncated_out,
        visual_row_offset=start,
    )
    out_formulas: dict[tuple[int, str], str] = {}
    if formulas:
        allowed_cols = (
            [c.col_id for c in snapshot.columns if c.col_id in formulas]
            if col_ids is None
            else [cid for cid in col_ids if cid in formulas]
        )
        for cid in allowed_cols:
            col_fmap = formulas.get(cid)
            if col_fmap:
                for off, pid in enumerate(phys_ids):
                    f_str = col_fmap.get(pid)
                    if f_str is not None:
                        out_formulas[(start + off, cid)] = f_str
    return data, out_formulas, row_numbers


def find_visual_row_for_unfiltered_row_from_snapshot(
    snapshot: TableSnapshot,
    temp_store: TempStore,
    unfiltered_row_1based: int,
) -> tuple[int, bool, int]:
    """Map 1-based unfiltered row to `(visual_row, exact_match, actual_1based)` in O(log N).

    When `visible_rows == 0`, returns `(-1, False, 0)`.
    When no filter is active or sorting is active, clamps in O(1) to `[1, visible_rows]`.
    """
    n_vis = snapshot.visible_rows
    if n_vis <= 0:
        return (-1, False, 0)

    if not is_filtered_unsorted(snapshot) or snapshot.view_row_ids_path is None:
        clamped = max(1, min(int(unfiltered_row_1based), n_vis))
        return (clamped - 1, clamped == unfiltered_row_1based, clamped)

    view_path = snapshot.view_row_ids_path
    reader = temp_store.open_reader(view_path)
    num_batches = reader.num_record_batches
    if num_batches == 0:
        return (-1, False, 0)

    has_base_idx = reader.schema.get_field_index(BASE_ROW_IDX_COL) >= 0
    idx_col = BASE_ROW_IDX_COL if has_base_idx else reader.schema.field(0).name
    batch0_rows = reader.batch0_rows
    uniform = num_batches <= 1 or batch0_rows == BATCH_SIZE

    target_0 = max(0, int(unfiltered_row_1based) - 1)

    # Step 1: O(log(N / BATCH_SIZE)) binary search over strictly increasing batches
    lo = 0
    hi = num_batches - 1
    while lo < hi:
        mid = (lo + hi) // 2
        col_mid = temp_store.get_column_batch(view_path, mid, idx_col, use_cache=True)
        arr_mid = col_mid.to_numpy(zero_copy_only=False)
        if arr_mid.size == 0 or int(arr_mid[-1]) < target_0:
            lo = mid + 1
        else:
            hi = mid

    # Step 2: O(log(BATCH_SIZE)) binary search within batch `lo`
    col_lo = temp_store.get_column_batch(view_path, lo, idx_col, use_cache=True)
    arr_lo = col_lo.to_numpy(zero_copy_only=False)
    if arr_lo.size == 0:
        return (-1, False, 0)

    if uniform:
        batch_start_vis = lo * BATCH_SIZE
    else:
        batch_start_vis = sum(
            len(temp_store.get_column_batch(view_path, b_i, idx_col, use_cache=True))
            for b_i in range(lo)
        )

    local_pos = int(np.searchsorted(arr_lo, target_0, side="left"))
    if local_pos < arr_lo.size:
        right_val = int(arr_lo[local_pos])
        if right_val == target_0 and unfiltered_row_1based >= 1:
            return (batch_start_vis + local_pos, True, unfiltered_row_1based)
        right_cand: tuple[int, int] | None = (batch_start_vis + local_pos, right_val)
    else:
        right_cand = None

    left_cand: tuple[int, int] | None = None
    if local_pos > 0:
        left_cand = (batch_start_vis + local_pos - 1, int(arr_lo[local_pos - 1]))
    elif lo > 0:
        col_prev = temp_store.get_column_batch(view_path, lo - 1, idx_col, use_cache=True)
        arr_prev = col_prev.to_numpy(zero_copy_only=False)
        if arr_prev.size > 0:
            left_cand = (batch_start_vis - 1, int(arr_prev[-1]))

    if left_cand is not None and right_cand is not None:
        left_dist = abs(target_0 - left_cand[1])
        right_dist = abs(right_cand[1] - target_0)
        best_vis, best_base_0 = left_cand if left_dist <= right_dist else right_cand
        return (best_vis, False, best_base_0 + 1)
    if right_cand is not None:
        return (right_cand[0], False, right_cand[1] + 1)
    assert left_cand is not None
    return (left_cand[0], False, left_cand[1] + 1)


def fetch_page_with_formulas_from_snapshot(
    snapshot: TableSnapshot,
    overlay: Mapping[str, Mapping[int, Any]],
    formulas: Mapping[str, Mapping[int, str]],
    temp_store: TempStore,
    start_visual_row: int,
    count: int,
    col_ids: list[str] | None = None,
    *,
    max_display_chars: int | None = None,
    truncated_out: set[tuple[int, str]] | None = None,
) -> tuple[dict[str, list[Any]], dict[tuple[int, str], str]]:
    """Fetch visual-row values and session-cached Calc formulas with a single row-ID lookup."""
    if col_ids is None:
        target_cols = snapshot.columns
    else:
        col_map = {c.col_id: c for c in snapshot.columns}
        target_cols = tuple(col_map[cid] for cid in col_ids if cid in col_map)
    if count <= 0 or snapshot.visible_rows <= 0:
        return {c.col_id: [] for c in target_cols}, {}
    start = max(0, start_visual_row)
    if start >= snapshot.visible_rows:
        return {c.col_id: [] for c in target_cols}, {}
    actual_count = min(count, snapshot.visible_rows - start)
    row_ids_path = active_row_ids_path(snapshot)
    phys_ids: Sequence[int] = (
        read_row_ids_slice(row_ids_path, start, actual_count, temp_store)
        if row_ids_path is not None
        else range(start, start + actual_count)
    )
    data = read_columns_for_physical_ids(
        target_cols,
        phys_ids,
        temp_store,
        overlay=overlay,
        max_str_chars=max_display_chars,
        truncated_out=truncated_out,
        visual_row_offset=start,
    )
    out_formulas: dict[tuple[int, str], str] = {}
    if formulas:
        allowed_cols = (
            [c.col_id for c in snapshot.columns if c.col_id in formulas]
            if col_ids is None
            else [cid for cid in col_ids if cid in formulas]
        )
        for cid in allowed_cols:
            col_fmap = formulas.get(cid)
            if col_fmap:
                for off, pid in enumerate(phys_ids):
                    f_str = col_fmap.get(pid)
                    if f_str is not None:
                        out_formulas[(start + off, cid)] = f_str
    return data, out_formulas


def resolve_cell_formula_pid_and_str(
    snapshot: TableSnapshot,
    formulas: Mapping[str, Mapping[int, str]],
    temp_store: TempStore,
    visual_row: int,
    col_id: str,
) -> tuple[int, str] | None:
    """Resolve `(physical_row_id, formula_str)` for `(visual_row, col_id)`, or None."""
    if visual_row < 0 or visual_row >= snapshot.visible_rows:
        return None
    col_fmap = formulas.get(col_id)
    if not col_fmap:
        return None
    pid = resolve_visual_rows(snapshot, [visual_row], temp_store)[0]
    formula = col_fmap.get(pid)
    return (pid, formula) if formula else None


def get_cell_formula_from_snapshot(
    snapshot: TableSnapshot,
    formulas: Mapping[str, Mapping[int, str]],
    temp_store: TempStore,
    visual_row: int,
    col_id: str,
) -> str | None:
    """Return the session-cached Calc formula for `(visual_row, col_id)`, or None."""
    if visual_row < 0 or visual_row >= snapshot.visible_rows:
        return None
    col_formulas = formulas.get(col_id)
    if not col_formulas:
        return None
    pid = resolve_visual_rows(snapshot, [visual_row], temp_store)[0]
    return col_formulas.get(pid)


def collect_referenced_paths(snapshots: Iterable[TableSnapshot]) -> set[Path]:
    """Collect all Arrow IPC paths referenced by the given snapshots."""
    refs: set[Path] = set()
    for snap in snapshots:
        if snap.base_row_ids_path is not None:
            refs.add(snap.base_row_ids_path)
        if snap.view_row_ids_path is not None:
            refs.add(snap.view_row_ids_path)
        for col in snap.columns:
            if col.ipc_path is not None:
                refs.add(col.ipc_path)
    return refs


def arrow_to_string_series_with_batch_edits(
    arr: pa.Array | None,
    expected_rows: int,
    physical_name: str,
    batch_edits: list[tuple[int, Any]] | None,
) -> pl.Series:
    """Convert an Arrow column batch to `pl.String` and scatter pre-bucketed batch edits."""
    if arr is None:
        str_series = pl.repeat(None, expected_rows, dtype=pl.String, eager=True).alias(
            physical_name
        )
    else:
        if len(arr) > expected_rows:
            arr = arr.slice(0, expected_rows)
        s = pl.from_arrow(arr)
        if not isinstance(s, pl.Series):
            s = pl.Series(physical_name, arr.to_pylist())
        str_series = polars_series_to_display_str(s).alias(physical_name)
        if len(str_series) < expected_rows:
            pad = pl.repeat(None, expected_rows - len(str_series), dtype=pl.String, eager=True)
            str_series = pl.concat([str_series, pad], rechunk=False).alias(physical_name)

    if batch_edits:
        offs: list[int] = []
        vals: list[str | None] = []
        for off, val in batch_edits:
            if 0 <= off < expected_rows:
                offs.append(off)
                vals.append(None if val is None else (val if isinstance(val, str) else str(val)))
        if offs:
            str_series = str_series.clone().scatter(
                offs, pl.Series(physical_name, vals, dtype=pl.String)
            )
    return str_series
