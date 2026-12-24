"""Sparse copy-on-write EditOverlay and automatic Arrow sidecar promotion.

All edits are keyed by `physical_row_id` (NEVER `visual_row`) so manual edits remain
attached to their physical rows across filtering, sorting, and row deletions.

When a column's dirty cell count exceeds `OVERLAY_PROMOTION_THRESHOLD` (100,000),
`promote_overlay_column` streams that column batch-by-batch (`BATCH_SIZE = 65_536`)
into a new uncompressed Arrow IPC sidecar file and clears the promoted entries from
the in-memory overlay.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc

from csv_editor.engine._arrow_utils import (
    MAX_SAFE_FLOAT_INT,
    arrow_to_polars_type,
    coerce_for_arrow,
    polars_to_arrow_type,
    resolve_target_arrow_type,
)
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    INSERTED_ROW_BIT,
    OVERLAY_PROMOTION_THRESHOLD,
    CancelToken,
    ColumnRef,
    MemoryMode,
    ProgressCallback,
    noop_progress,
)
from csv_editor.i18n import t

# Global total dirty-cell cap across ALL columns to bound RAM on wide (50-200 col) tables.
GLOBAL_OVERLAY_LIMIT_ECO: int = 200_000
GLOBAL_OVERLAY_LIMIT_AUTO: int = 1_000_000


def global_overlay_limit_for_mode(memory_mode: MemoryMode) -> int:
    """Return the global total overlay cell limit for the active memory profile."""
    return GLOBAL_OVERLAY_LIMIT_ECO if memory_mode == "eco" else GLOBAL_OVERLAY_LIMIT_AUTO


class EditOverlay(Mapping[str, Mapping[int, Any]]):
    """Immutable copy-on-write mapping of `col_id -> {physical_row_id: value}`.

    Implements `Mapping[str, Mapping[int, Any]]` so it can be passed directly to
    `read_columns_for_physical_ids` and `export_snapshot_to_csv`.
    """

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Mapping[int, Any]] | None = None) -> None:
        if not data:
            self._data: dict[str, dict[int, Any]] = {}
        else:
            self._data = {
                col_id: dict(row_map)
                for col_id, row_map in data.items()
                if row_map
            }

    @classmethod
    def _from_owned(cls, owned: dict[str, dict[int, Any]]) -> EditOverlay:
        obj = cls.__new__(cls)
        obj._data = owned
        return obj

    def __getitem__(self, col_id: str) -> Mapping[int, Any]:
        return self._data[col_id]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __bool__(self) -> bool:
        return bool(self._data)

    def get_cell(self, col_id: str, physical_row_id: int, default: Any = None) -> Any:
        """Look up a single cell override by `(col_id, physical_row_id)`."""
        col_map = self._data.get(col_id)
        if col_map is None:
            return default
        return col_map.get(physical_row_id, default)

    def has_cell(self, col_id: str, physical_row_id: int) -> bool:
        """Return True if `(col_id, physical_row_id)` has an override in this overlay."""
        col_map = self._data.get(col_id)
        return col_map is not None and physical_row_id in col_map

    def col_edit_count(self, col_id: str) -> int:
        """Return the number of dirty cells currently stored for `col_id`."""
        col_map = self._data.get(col_id)
        return len(col_map) if col_map is not None else 0

    def physical_edit_count(self, col_id: str, physical_row_count: int) -> int:
        """Return the number of dirty physical-row cells (`0 <= pid < physical_row_count`)."""
        col_map = self._data.get(col_id)
        if not col_map:
            return 0
        return sum(1 for pid in col_map if 0 <= pid < physical_row_count)

    def total_edit_count(self) -> int:
        """Return the total number of dirty cells across all columns."""
        return sum(len(col_map) for col_map in self._data.values())

    def columns_exceeding(
        self,
        threshold: int = OVERLAY_PROMOTION_THRESHOLD,
        physical_row_count: int | None = None,
        *,
        global_threshold: int | None = None,
    ) -> list[str]:
        """Return `col_id`s exceeding per-column `threshold` or global `global_threshold`."""
        result: list[str] = []
        remaining_promotable: list[tuple[int, str]] = []
        remaining_total = 0

        for col_id, col_map in self._data.items():
            promotable = (
                self.physical_edit_count(col_id, physical_row_count)
                if physical_row_count is not None
                else len(col_map)
            )
            if promotable > threshold:
                result.append(col_id)
                remaining_total += len(col_map) - promotable
            else:
                remaining_total += len(col_map)
                if promotable > 0:
                    remaining_promotable.append((promotable, col_id))

        if (
            global_threshold is not None
            and remaining_total > global_threshold
            and remaining_promotable
        ):
            remaining_promotable.sort(key=lambda pair: pair[0], reverse=True)
            for promotable, col_id in remaining_promotable:
                if remaining_total <= global_threshold:
                    break
                result.append(col_id)
                remaining_total -= promotable

        return result

    def with_edits(self, edits_by_col: Mapping[str, Mapping[int, Any]]) -> EditOverlay:
        """Return a new `EditOverlay` applying `edits_by_col` via copy-on-write.

        Unmodified column dicts are shared without copying.
        """
        if not edits_by_col:
            return self
        new_data: dict[str, dict[int, Any]] = dict(self._data)
        changed = False
        for col_id, row_updates in edits_by_col.items():
            if not row_updates:
                continue
            existing = self._data.get(col_id)
            merged = dict(existing) if existing is not None else {}
            merged.update(row_updates)
            new_data[col_id] = merged
            changed = True
        if not changed:
            return self
        return EditOverlay._from_owned(new_data)

    def with_mutable_scratch(
        self, col_ids: Iterable[str]
    ) -> tuple[EditOverlay, dict[str, dict[int, Any]]]:
        """Return a private `EditOverlay` + mutable per-column scratch dicts for `O(1)` updates.

        Unlisted columns are shared CoW with `self`; writing into `scratch[col_id][pid] = val`
        updates the returned view in `O(1)` without mutating `self` or copying dicts per row.
        """
        new_data: dict[str, dict[int, Any]] = dict(self._data)
        scratch: dict[str, dict[int, Any]] = {}
        for col_id in col_ids:
            existing = self._data.get(col_id)
            col_copy = dict(existing) if existing is not None else {}
            new_data[col_id] = col_copy
            scratch[col_id] = col_copy
        return EditOverlay._from_owned(new_data), scratch

    def without_columns(self, col_ids: Iterable[str]) -> EditOverlay:
        """Return a new `EditOverlay` with the specified columns removed (CoW)."""
        remove_set = set(col_ids)
        if not remove_set or not any(cid in self._data for cid in remove_set):
            return self
        new_data = {cid: cmap for cid, cmap in self._data.items() if cid not in remove_set}
        return EditOverlay._from_owned(new_data)

    def without_physical_edits(self, col_id: str, physical_row_count: int) -> EditOverlay:
        """Return a new `EditOverlay` with promoted physical-row edits for `col_id` cleared.

        Any synthetic inserted-row edits (`pid >= INSERTED_ROW_BIT`) are preserved.
        """
        col_map = self._data.get(col_id)
        if not col_map:
            return self
        remaining = {
            pid: val
            for pid, val in col_map.items()
            if pid >= INSERTED_ROW_BIT or pid >= physical_row_count
        }
        new_data = dict(self._data)
        if remaining:
            new_data[col_id] = remaining
        else:
            new_data.pop(col_id, None)
        return EditOverlay._from_owned(new_data)


# Backwards-compatible aliases (canonical implementations live in `_arrow_utils.py`).
_polars_to_arrow_type = polars_to_arrow_type
_arrow_to_polars_type = arrow_to_polars_type
_resolve_target_arrow_type = resolve_target_arrow_type
_coerce_for_arrow = coerce_for_arrow


def _cast_arrow_array_for_promotion(
    src_col: pa.Array,
    target_arrow_type: pa.DataType,
) -> pa.Array:
    """Vectorized Arrow/Polars cast preserving exact Python string parity (`True`/`2.0`)."""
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


def _scatter_batch_edits(
    base_arr: pa.Array | None,
    expected_rows: int,
    batch_edits: list[tuple[int, Any]] | None,
    physical_name: str,
    target_arrow_type: pa.DataType,
    target_pl_dtype: pl.DataType,
) -> pa.Array:
    """Apply sparse batch edits to an Arrow array via Polars `Series.scatter` (no `to_pylist`)."""
    valid_offs: list[int] = []
    valid_vals: list[Any] = []
    if batch_edits:
        for off, val in batch_edits:
            if 0 <= off < expected_rows:
                valid_offs.append(off)
                valid_vals.append(_coerce_for_arrow(val, target_arrow_type))

    if not valid_offs:
        if base_arr is not None:
            return base_arr
        return pa.nulls(expected_rows, type=target_arrow_type)

    if base_arr is not None:
        base_s = pl.from_arrow(base_arr)
        if not isinstance(base_s, pl.Series):
            base_s = pl.repeat(None, expected_rows, dtype=target_pl_dtype, eager=True)
        elif base_s.dtype != target_pl_dtype:
            base_s = base_s.cast(target_pl_dtype, strict=False)
        target_s = base_s.clone()
    else:
        target_s = pl.repeat(None, expected_rows, dtype=target_pl_dtype, eager=True)

    patch = pl.Series(physical_name, valid_vals, dtype=target_pl_dtype)
    scattered = target_s.scatter(valid_offs, patch)
    arr = scattered.to_arrow()
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    if arr.type != target_arrow_type:
        arr = pc.cast(arr, target_arrow_type)
    return arr


def promote_overlay_column(
    col_ref: ColumnRef,
    physical_row_count: int,
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    batch_size: int = BATCH_SIZE,
) -> tuple[ColumnRef, EditOverlay]:
    """Materialize a column's physical-row overlay edits into a new Arrow IPC sidecar file.

    Streams in fixed `batch_size` (65,536) RecordBatches with bounded memory using vectorized
    `pc.cast` and Polars `Series.scatter`, clearing all promoted physical-row entries.
    """
    col_edits = overlay.get(col_ref.col_id)
    if not col_edits or physical_row_count <= 0:
        return col_ref, overlay

    # Bucket physical-row edits by batch index for O(1) lookup per 65k batch
    edits_by_batch: dict[int, list[tuple[int, Any]]] = {}
    for pid, val in col_edits.items():
        if 0 <= pid < physical_row_count:
            b_idx = pid // batch_size
            b_off = pid % batch_size
            bucket = edits_by_batch.get(b_idx)
            if bucket is None:
                edits_by_batch[b_idx] = [(b_off, val)]
            else:
                bucket.append((b_off, val))

    if not edits_by_batch:
        return col_ref, overlay

    base_arrow_type = _polars_to_arrow_type(col_ref.dtype)
    target_arrow_type = _resolve_target_arrow_type(
        base_arrow_type,
        (val for bucket in edits_by_batch.values() for _, val in bucket),
    )

    use_batch_cache = temp_store.memory_mode != "eco"

    # Guard against Int64 -> Float64 precision loss for existing >53-bit IDs in IPC column
    if (
        pa.types.is_int64(base_arrow_type)
        and pa.types.is_float64(target_arrow_type)
        and col_ref.ipc_path is not None
    ):
        probe_reader = temp_store.open_reader(col_ref.ipc_path)
        for pb_idx in range(probe_reader.num_record_batches):
            if cancel is not None:
                cancel.raise_if_cancelled()
            p_arr = temp_store.get_column_batch(
                col_ref.ipc_path, pb_idx, col_ref.physical_name, use_cache=use_batch_cache
            )
            if pa.types.is_int64(p_arr.type) and len(p_arr) > 0:
                mm = pc.min_max(p_arr).as_py()
                if mm is not None:
                    lo, hi = mm.get("min"), mm.get("max")
                    if (lo is not None and abs(int(lo)) > MAX_SAFE_FLOAT_INT) or (
                        hi is not None and abs(int(hi)) > MAX_SAFE_FLOAT_INT
                    ):
                        target_arrow_type = pa.string()
                        break

    # Use pa.large_string() for string sidecars to avoid 32-bit 2 GiB Arrow offset overflow
    if pa.types.is_string(target_arrow_type):
        target_arrow_type = pa.large_string()

    target_pl_dtype = _arrow_to_polars_type(target_arrow_type)
    physical_name = col_ref.physical_name or col_ref.col_id
    schema = pa.schema([pa.field(physical_name, target_arrow_type)])
    sidecar_path: Path = temp_store.next_path(prefix="sidecar", suffix=".arrow")

    src_reader = (
        temp_store.open_reader(col_ref.ipc_path)
        if col_ref.ipc_path is not None
        else None
    )
    src_col_idx = (
        src_reader.schema.get_field_index(col_ref.physical_name)
        if src_reader is not None
        else -1
    )
    num_batches = (physical_row_count + batch_size - 1) // batch_size

    with temp_store.create_writer(sidecar_path, schema) as writer:
        for b_idx in range(num_batches):
            if cancel is not None:
                cancel.raise_if_cancelled()

            expected_rows = min(batch_size, physical_row_count - b_idx * batch_size)
            batch_edits = edits_by_batch.get(b_idx)

            if (
                src_reader is not None
                and col_ref.ipc_path is not None
                and src_col_idx >= 0
                and b_idx < src_reader.num_record_batches
            ):
                src_col = temp_store.get_column_batch(
                    col_ref.ipc_path, b_idx, col_ref.physical_name, use_cache=use_batch_cache
                )
                if len(src_col) > expected_rows:
                    src_col = src_col.slice(0, expected_rows)
                elif len(src_col) < expected_rows:
                    src_col = pa.concat_arrays(
                        [src_col, pa.nulls(expected_rows - len(src_col), type=src_col.type)]
                    )
                casted = _cast_arrow_array_for_promotion(src_col, target_arrow_type)
                arr = _scatter_batch_edits(
                    casted,
                    expected_rows,
                    batch_edits,
                    physical_name,
                    target_arrow_type,
                    target_pl_dtype,
                )
            else:
                arr = _scatter_batch_edits(
                    None,
                    expected_rows,
                    batch_edits,
                    physical_name,
                    target_arrow_type,
                    target_pl_dtype,
                )

            writer.write_batch(pa.RecordBatch.from_arrays([arr], schema=schema))
            pct = min(99, int(((b_idx + 1) * 100) // max(num_batches, 1)))
            progress(pct, t("engine.overlay.materializing", name=col_ref.name, pct=pct))

    new_col_ref = replace(
        col_ref,
        ipc_path=sidecar_path,
        physical_name=physical_name,
        dtype=target_pl_dtype,
    )
    new_overlay = overlay.without_physical_edits(col_ref.col_id, physical_row_count)
    return new_col_ref, new_overlay


def promote_oversized_columns(
    columns: tuple[ColumnRef, ...],
    physical_row_count: int,
    overlay: EditOverlay,
    temp_store: TempStore,
    threshold: int = OVERLAY_PROMOTION_THRESHOLD,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    *,
    global_threshold: int | None = None,
) -> tuple[tuple[ColumnRef, ...], EditOverlay]:
    """Promote columns exceeding per-column `threshold` or global overlay cap into sidecars."""
    eff_global = (
        global_threshold
        if global_threshold is not None
        else global_overlay_limit_for_mode(temp_store.memory_mode)
    )
    oversized = set(
        overlay.columns_exceeding(
            threshold,
            physical_row_count=physical_row_count,
            global_threshold=eff_global,
        )
    )
    if not oversized:
        return columns, overlay

    updated_cols: list[ColumnRef] = []
    created_paths: list[Path] = []
    cur_overlay = overlay
    try:
        for col in columns:
            if col.col_id in oversized:
                new_col, cur_overlay = promote_overlay_column(
                    col_ref=col,
                    physical_row_count=physical_row_count,
                    overlay=cur_overlay,
                    temp_store=temp_store,
                    cancel=cancel,
                    progress=progress,
                )
                if new_col.ipc_path is not None and new_col.ipc_path != col.ipc_path:
                    created_paths.append(new_col.ipc_path)
                updated_cols.append(new_col)
            else:
                updated_cols.append(col)
    except BaseException:
        for p in created_paths:
            temp_store.remove_file(p)
        raise
    return tuple(updated_cols), cur_overlay
