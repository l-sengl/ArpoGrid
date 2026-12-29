"""Internal Calc-style auto-fill, series detection, selection fill, and fill-right logic.

Extracted from `csv_engine.py` in Phase 33 to keep `CsvEngine` a thin, readable facade.
No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa

from csv_editor.engine._arrow_utils import (
    active_row_ids_path,
    arrow_to_polars_type,
    cast_arrow_array_lossless,
    coerce_for_arrow,
    guard_int64_to_float64_precision,
    infer_arrow_type_from_sample,
    materialize_extra_rows,
    polars_to_arrow_type,
    resolve_target_arrow_type,
    resolve_visual_rows,
    to_sidecar_arrow_type,
    try_parse_float,
)
from csv_editor.engine._formula_recalc import (
    RecalcResult,
    has_active_formulas,
    recalculate_dependent_formulas,
)
from csv_editor.engine.dates import build_date_series_fn
from csv_editor.engine.exporter import (
    read_columns_as_polars_frame,
    read_columns_for_physical_ids,
    read_row_ids_slice,
    read_row_ids_slice_numpy,
)
from csv_editor.engine.formulas import (
    FormulaCompiler,
    collect_referenced_col_ids,
    eval_batch_polars_expr,
    eval_batch_polars_series,
    evaluate_calc_formula,
    shift_calc_formula,
)
from csv_editor.engine.numbers import (
    coerce_value_for_column_dtype,
    infer_arrow_type_from_series,
    safe_series_to_sidecar_batch,
    safe_values_to_sidecar_batch,
)
from csv_editor.engine.overlay import (
    EditOverlay,
    global_overlay_limit_for_mode,
    promote_oversized_columns,
)
from csv_editor.engine.recipe import RecipeStep
from csv_editor.engine.temp_store import ManagedIpcWriter, TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    INSERTED_ROW_BIT,
    OVERLAY_PROMOTION_THRESHOLD,
    CancelToken,
    ColumnRef,
    ProgressCallback,
    TableSnapshot,
    noop_progress,
)
from csv_editor.i18n import t

# ---------------------------------------------------------------------------
# Number & Date Series Detection (Phase 23)
# ---------------------------------------------------------------------------


_EXACT_INT_STR_RE = re.compile(r"^[+-]?\d+$")


def _try_exact_int(v: Any) -> int | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str):
        s = v.strip()
        if _EXACT_INT_STR_RE.match(s):
            try:
                return int(s)
            except ValueError:
                return None
    return None


def build_number_series_fn(src_vals: list[Any]) -> Callable[[int], Any] | None:
    """`fn(k)` continuing a numeric series (single value: +1; 2+: constant linear step).

    Uses exact Python `int` arithmetic for integer series (preserving >53-bit / >64-bit IDs)
    and exact `Decimal` arithmetic for floating-point series without truncating small values.
    Strings with leading zeros (`"00123"`) keep their width (`"00124"`).
    """
    if not src_vals:
        return None

    # 1. Exact integer path (preserves arbitrary-precision IDs beyond 2^53 and 2^63)
    exact_ints = [_try_exact_int(v) for v in src_vals]
    if all(x is not None for x in exact_ints):
        ints = [int(x) for x in exact_ints if x is not None]
        if len(ints) == 1:
            int_step = 1
        else:
            int_step = ints[1] - ints[0]
            for i in range(2, len(ints)):
                if ints[i] - ints[i - 1] != int_step:
                    return None
        width = 0
        if all(
            isinstance(v, str)
            and len(v.strip()) >= 2
            and v.strip().isdigit()
            and v.strip().startswith("0")
            for v in src_vals
        ):
            width = len(src_vals[0].strip())
        base_int = ints[0]
        preserve_str = all(isinstance(v, str) for v in src_vals) and (
            width > 0 or abs(base_int) >= (1 << 63)
        )

        def _int_fn(k: int) -> Any:
            iv = base_int + k * int_step
            if width:
                return str(iv).zfill(width) if iv >= 0 else str(iv)
            if preserve_str or not (-(1 << 63) <= iv <= (1 << 63) - 1):
                return str(iv)
            return iv

        return _int_fn

    # 2. Floating-point / Decimal path (no blanket round(val, 10) that destroys 1e-12)
    parsed = [try_parse_float(v) for v in src_vals]
    if any(x is None for x in parsed):
        return None
    nums = [float(x) for x in parsed if x is not None]
    if len(nums) == 1:
        step_val = 1.0
    else:
        step_val = nums[1] - nums[0]
        for i in range(2, len(nums)):
            if not math.isclose(nums[i] - nums[i - 1], step_val, rel_tol=1e-9, abs_tol=1e-15):
                return None

    try:
        dec_base = Decimal(str(nums[0]))
        dec_step = (
            Decimal("1")
            if len(nums) == 1
            else (Decimal(str(nums[1])) - dec_base)
        )
    except InvalidOperation:
        dec_base = None
        dec_step = None

    base = nums[0]

    def _float_fn(k: int) -> Any:
        if dec_base is not None and dec_step is not None:
            val = float(dec_base + dec_step * k)
        else:
            val = base + k * step_val
        return 0.0 if val == 0.0 else val

    return _float_fn


def build_series_fn(src_vals: list[Any]) -> Callable[[int], Any] | None:
    """Detect a date or number series in the fill source values (None = plain copy)."""
    fn = build_date_series_fn(src_vals)
    if fn is not None:
        return fn
    return build_number_series_fn(src_vals)


# ---------------------------------------------------------------------------
# Streaming Sidecar & Selection Mask Helpers
# ---------------------------------------------------------------------------


def build_selection_mask(
    snapshot: TableSnapshot,
    start: int,
    stop: int,
    step: int,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
) -> tuple[tuple[int, int] | None, np.ndarray | None, list[int]]:
    """Return `(contiguous_range, phys_mask, inserted_pids)` for a visual row slice."""
    row_ids_path = active_row_ids_path(snapshot)
    phys_count = snapshot.physical_row_count
    if row_ids_path is None and step == 1:
        return (start, stop), None, []

    mask = np.zeros(phys_count, dtype=np.bool_)
    ins: list[int] = []
    ins_bit = np.uint32(INSERTED_ROW_BIT)
    phys_lim = np.uint32(phys_count)
    use_cache = temp_store.memory_mode != "eco"

    if row_ids_path is None:
        if step > 0:
            lim = min(stop, phys_count)
            if start < lim:
                mask[start:lim:step] = True
        else:
            step_abs = -step
            if start >= 0 and stop < phys_count - 1:
                hi = (
                    start
                    if start < phys_count
                    else start - ((start - (phys_count - 1) + step_abs - 1) // step_abs) * step_abs
                )
                lo = max(stop + 1, 0)
                if hi >= lo:
                    lo_hit = hi - ((hi - lo) // step_abs) * step_abs
                    mask[lo_hit : hi + 1 : step_abs] = True
        return None, mask, ins

    if step == 1:
        pos = start
        while pos < stop:
            if cancel is not None:
                cancel.raise_if_cancelled()
            take = min(BATCH_SIZE, stop - pos)
            arr = read_row_ids_slice_numpy(
                row_ids_path, pos, take, temp_store, use_cache=use_cache
            )
            ins_sel = arr >= ins_bit
            if np.any(ins_sel):
                ins.extend(int(x) for x in arr[ins_sel].tolist())
                phys_arr = arr[~ins_sel]
            else:
                phys_arr = arr
            if phys_arr.size > 0:
                valid = phys_arr[phys_arr < phys_lim]
                if valid.size > 0:
                    mask[valid] = True
            pos += take
    else:
        vrow_range = range(start, stop, step)
        total = len(vrow_range)
        for chunk_start in range(0, total, BATCH_SIZE):
            if cancel is not None:
                cancel.raise_if_cancelled()
            chunk_vrows = list(vrow_range[chunk_start : chunk_start + BATCH_SIZE])
            chunk_pids = np.asarray(
                resolve_visual_rows(snapshot, chunk_vrows, temp_store), dtype=np.uint32
            )
            ins_sel = chunk_pids >= ins_bit
            if np.any(ins_sel):
                ins.extend(int(x) for x in chunk_pids[ins_sel].tolist())
                phys_arr = chunk_pids[~ins_sel]
            else:
                phys_arr = chunk_pids
            if phys_arr.size > 0:
                valid = phys_arr[phys_arr < phys_lim]
                if valid.size > 0:
                    mask[valid] = True
    return None, mask, ins


def build_phys_to_vrow_map(
    snapshot: TableSnapshot,
    start: int,
    stop: int,
    step: int,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Return `(phys_to_vrow, inserted_pairs)` mapping physical row IDs to target visual rows."""
    phys_count = snapshot.physical_row_count
    phys_to_vrow = np.full(phys_count, -1, dtype=np.int32)
    ins_pairs: list[tuple[int, int]] = []
    row_ids_path = active_row_ids_path(snapshot)
    ins_bit = np.uint32(INSERTED_ROW_BIT)
    phys_lim = np.uint32(phys_count)
    use_cache = temp_store.memory_mode != "eco"

    if row_ids_path is None:
        vrow_range = range(start, stop, step)
        total = len(vrow_range)
        for off in range(0, total, BATCH_SIZE):
            if cancel is not None:
                cancel.raise_if_cancelled()
            sub = vrow_range[off : off + BATCH_SIZE]
            v_arr = np.arange(sub.start, sub.stop, sub.step, dtype=np.int32)
            valid = (v_arr >= 0) & (v_arr < phys_count)
            if np.any(valid):
                v_ok = v_arr[valid]
                phys_to_vrow[v_ok] = v_ok
        return phys_to_vrow, ins_pairs

    if step == 1:
        pos = start
        while pos < stop:
            if cancel is not None:
                cancel.raise_if_cancelled()
            take = min(BATCH_SIZE, stop - pos)
            arr = read_row_ids_slice_numpy(
                row_ids_path, pos, take, temp_store, use_cache=use_cache
            )
            v_arr = np.arange(pos, pos + arr.size, dtype=np.int32)
            ins_sel = arr >= ins_bit
            if np.any(ins_sel):
                for pid_i, vr_i in zip(arr[ins_sel].tolist(), v_arr[ins_sel].tolist(), strict=True):
                    ins_pairs.append((int(pid_i), int(vr_i)))
            p_sel = arr < phys_lim
            if np.any(p_sel):
                phys_to_vrow[arr[p_sel]] = v_arr[p_sel]
            pos += take
    else:
        vrow_range = range(start, stop, step)
        total = len(vrow_range)
        for off in range(0, total, BATCH_SIZE):
            if cancel is not None:
                cancel.raise_if_cancelled()
            chunk_vrows = list(vrow_range[off : off + BATCH_SIZE])
            arr = np.asarray(
                resolve_visual_rows(snapshot, chunk_vrows, temp_store), dtype=np.uint32
            )
            v_arr = np.asarray(chunk_vrows, dtype=np.int32)
            ins_sel = arr >= ins_bit
            if np.any(ins_sel):
                for pid_i, vr_i in zip(arr[ins_sel].tolist(), v_arr[ins_sel].tolist(), strict=True):
                    ins_pairs.append((int(pid_i), int(vr_i)))
            p_sel = arr < phys_lim
            if np.any(p_sel):
                phys_to_vrow[arr[p_sel]] = v_arr[p_sel]
    return phys_to_vrow, ins_pairs


def stream_fill_column_to_sidecar(
    col_ref: ColumnRef,
    physical_row_count: int,
    overlay: EditOverlay,
    fill_value: Any,
    contiguous_range: tuple[int, int] | None,
    phys_mask: np.ndarray | None,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    series_fn: Callable[[int], Any] | None = None,
    *,
    phys_to_vrow: np.ndarray | None = None,
    series_sample_vals: Sequence[Any] | None = None,
    cyclic_pattern: Sequence[Any] | None = None,
    cyclic_origin: int = 0,
) -> tuple[ColumnRef, EditOverlay]:
    """Stream-write a filled column directly into a new sidecar `.arrow` file.

    Supports constant fills, number/date series, cyclic patterns (identity or filtered/sorted
    via `phys_to_vrow`), and zero-copy pass-through for untouched batches.
    """
    if series_fn is not None and contiguous_range is not None:
        fill_value = series_fn(contiguous_range[0])
    col_edits = overlay.get(col_ref.col_id) or {}
    edits_by_batch: dict[int, list[tuple[int, Any]]] = {}
    for pid, val in col_edits.items():
        if 0 <= pid < physical_row_count:
            b_idx = pid // BATCH_SIZE
            b_off = pid % BATCH_SIZE
            bucket = edits_by_batch.get(b_idx)
            if bucket is None:
                edits_by_batch[b_idx] = [(b_off, val)]
            else:
                bucket.append((b_off, val))

    base_arrow_type = polars_to_arrow_type(col_ref.dtype)
    sample_vals: list[Any] = [fill_value]
    if series_sample_vals is not None:
        sample_vals.extend(series_sample_vals)
    elif series_fn is not None and contiguous_range is not None:
        sample_vals.append(series_fn(max(contiguous_range[0], contiguous_range[1] - 1)))
    for bucket in edits_by_batch.values():
        for _, v in bucket:
            sample_vals.append(v)
    target_arrow_type = to_sidecar_arrow_type(
        guard_int64_to_float64_precision(
            col_ref,
            base_arrow_type,
            resolve_target_arrow_type(base_arrow_type, sample_vals),
            temp_store,
            cancel=cancel,
        )
    )
    coerced_fill = coerce_for_arrow(fill_value, target_arrow_type)
    coerced_cyclic: list[Any] | None = (
        [coerce_for_arrow(v, target_arrow_type) for v in cyclic_pattern]
        if cyclic_pattern
        else None
    )

    physical_name = col_ref.physical_name or col_ref.col_id
    schema = pa.schema([pa.field(physical_name, target_arrow_type)])
    sidecar_path = temp_store.next_path(prefix="sidecar", suffix=".arrow")
    use_batch_cache = temp_store.memory_mode != "eco"

    src_reader = (
        temp_store.open_reader(col_ref.ipc_path) if col_ref.ipc_path is not None else None
    )
    src_col_idx = (
        src_reader.schema.get_field_index(col_ref.physical_name)
        if src_reader is not None
        else -1
    )
    num_batches = (physical_row_count + BATCH_SIZE - 1) // BATCH_SIZE

    with temp_store.create_writer(sidecar_path, schema) as writer:
        for b_idx in range(num_batches):
            if cancel is not None:
                cancel.raise_if_cancelled()

            b_start = b_idx * BATCH_SIZE
            expected_rows = min(BATCH_SIZE, physical_row_count - b_start)
            b_end = b_start + expected_rows

            # Fast path 1: entire batch overwritten with constant, cyclic pattern, or series
            if (
                contiguous_range is not None
                and contiguous_range[0] <= b_start
                and contiguous_range[1] >= b_end
            ):
                if coerced_cyclic is not None:
                    pat_len = len(coerced_cyclic)
                    start_off = (b_start - cyclic_origin) % pat_len
                    repeats = (start_off + expected_rows + pat_len - 1) // pat_len
                    fast_vals = (coerced_cyclic * repeats)[start_off : start_off + expected_rows]
                elif series_fn is not None:
                    fast_vals = [
                        coerce_for_arrow(series_fn(p), target_arrow_type)
                        for p in range(b_start, b_end)
                    ]
                else:
                    fast_vals = [coerced_fill] * expected_rows
                arr = pa.array(fast_vals, type=target_arrow_type)
                writer.write_batch(pa.RecordBatch.from_arrays([arr], schema=schema))
                pct = min(99, int(((b_idx + 1) * 100) // max(num_batches, 1)))
                progress(
                    pct,
                    t("engine.csv_engine.fill_col_progress", col=col_ref.name, pct=pct),
                )
                continue

            # Determine whether this batch has any fill hits before decoding to Python
            batch_edits = edits_by_batch.get(b_idx)
            sub_mask: np.ndarray | None = None
            sub_vrows: np.ndarray | None = None
            hit_offs: np.ndarray | None = None
            has_fill_hits = False
            if contiguous_range is not None:
                has_fill_hits = not (
                    contiguous_range[1] <= b_start or contiguous_range[0] >= b_end
                )
            elif phys_to_vrow is not None:
                sub_vrows = phys_to_vrow[b_start:b_end]
                hit_offs = np.flatnonzero(sub_vrows >= 0)
                has_fill_hits = hit_offs.size > 0
            elif phys_mask is not None:
                sub_mask = phys_mask[b_start:b_end]
                hit_offs = np.flatnonzero(sub_mask)
                has_fill_hits = hit_offs.size > 0

            has_src_batch = (
                src_reader is not None
                and col_ref.ipc_path is not None
                and src_col_idx >= 0
                and b_idx < src_reader.num_record_batches
            )

            # Fast path 2: untouched batch -> zero-copy Arrow pass-through (no to_pylist)
            if not has_fill_hits and not batch_edits:
                if has_src_batch and col_ref.ipc_path is not None:
                    src_col = temp_store.get_column_batch(
                        col_ref.ipc_path,
                        b_idx,
                        col_ref.physical_name,
                        use_cache=use_batch_cache,
                    )
                    if len(src_col) > expected_rows:
                        src_col = src_col.slice(0, expected_rows)
                    if len(src_col) == expected_rows:
                        out_arr = cast_arrow_array_lossless(src_col, target_arrow_type)
                        writer.write_batch(pa.RecordBatch.from_arrays([out_arr], schema=schema))
                        pct = min(99, int(((b_idx + 1) * 100) // max(num_batches, 1)))
                        progress(
                            pct,
                            t("engine.csv_engine.fill_col_progress", col=col_ref.name, pct=pct),
                        )
                        continue
                else:
                    writer.write_batch(
                        pa.RecordBatch.from_arrays(
                            [pa.nulls(expected_rows, type=target_arrow_type)], schema=schema
                        )
                    )
                    pct = min(99, int(((b_idx + 1) * 100) // max(num_batches, 1)))
                    progress(
                        pct,
                        t("engine.csv_engine.fill_col_progress", col=col_ref.name, pct=pct),
                    )
                    continue

            if has_src_batch and col_ref.ipc_path is not None:
                src_col = temp_store.get_column_batch(
                    col_ref.ipc_path,
                    b_idx,
                    col_ref.physical_name,
                    use_cache=use_batch_cache,
                )
                if len(src_col) > expected_rows:
                    src_col = src_col.slice(0, expected_rows)
                values = src_col.to_pylist()
                if len(values) < expected_rows:
                    values.extend([None] * (expected_rows - len(values)))
                if src_col.type != target_arrow_type:
                    values = [coerce_for_arrow(v, target_arrow_type) for v in values]
            else:
                values = [None] * expected_rows

            if batch_edits:
                for off, val in batch_edits:
                    if 0 <= off < expected_rows:
                        values[off] = coerce_for_arrow(val, target_arrow_type)

            if contiguous_range is not None and has_fill_hits:
                ov_start = max(b_start, contiguous_range[0])
                ov_end = min(b_end, contiguous_range[1])
                if coerced_cyclic is not None:
                    pat_len = len(coerced_cyclic)
                    for off in range(ov_start - b_start, ov_end - b_start):
                        values[off] = coerced_cyclic[(b_start + off - cyclic_origin) % pat_len]
                elif series_fn is not None:
                    for off in range(ov_start - b_start, ov_end - b_start):
                        values[off] = coerce_for_arrow(
                            series_fn(b_start + off), target_arrow_type
                        )
                else:
                    for off in range(ov_start - b_start, ov_end - b_start):
                        values[off] = coerced_fill
            elif phys_to_vrow is not None and hit_offs is not None and hit_offs.size > 0:
                assert sub_vrows is not None
                if coerced_cyclic is not None:
                    pat_len = len(coerced_cyclic)
                    for mask_off in hit_offs.tolist():
                        values[mask_off] = coerced_cyclic[
                            (int(sub_vrows[mask_off]) - cyclic_origin) % pat_len
                        ]
                elif series_fn is not None:
                    for mask_off in hit_offs.tolist():
                        values[mask_off] = coerce_for_arrow(
                            series_fn(int(sub_vrows[mask_off])), target_arrow_type
                        )
                else:
                    for mask_off in hit_offs.tolist():
                        values[mask_off] = coerced_fill
            elif phys_mask is not None and hit_offs is not None and hit_offs.size > 0:
                for mask_off in hit_offs.tolist():
                    values[mask_off] = coerced_fill

            arr = pa.array(values, type=target_arrow_type)
            writer.write_batch(pa.RecordBatch.from_arrays([arr], schema=schema))
            pct = min(99, int(((b_idx + 1) * 100) // max(num_batches, 1)))
            progress(pct, t("engine.csv_engine.fill_col_progress", col=col_ref.name, pct=pct))

    new_col_ref = replace(
        col_ref,
        ipc_path=sidecar_path,
        physical_name=physical_name,
        dtype=arrow_to_polars_type(target_arrow_type),
    )
    new_overlay = overlay.without_physical_edits(col_ref.col_id, physical_row_count)
    return new_col_ref, new_overlay


def stream_compiled_formula_to_sidecar(
    col_ref: ColumnRef,
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    expr: pl.Expr,
    ref_cols: tuple[ColumnRef, ...],
    contiguous_range: tuple[int, int] | None,
    phys_mask: np.ndarray | None,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    err_expr: pl.Expr | None = None,
    normalize_int: bool = False,
    *,
    precompute: tuple[pl.Expr, ...] = (),
    date_precompute: tuple[tuple[str, str, str], ...] = (),
    cond_agg_lookups: tuple[Any, ...] = (),
) -> tuple[ColumnRef, EditOverlay]:
    """Stream a compiled Polars formula expr into a new sidecar `.arrow` in 65k batches."""
    phys_count = snapshot.physical_row_count
    num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE if phys_count > 0 else 0
    physical_name = col_ref.physical_name or col_ref.col_id
    sidecar_path = temp_store.next_path(prefix="sidecar", suffix=".arrow")

    writer: ManagedIpcWriter | None = None
    schema: pa.Schema | None = None
    target_arrow_type: pa.DataType = pa.large_string()
    date_format_hints: dict[str, list[str]] = {}

    try:
        for b_idx in range(num_batches):
            if cancel is not None:
                cancel.raise_if_cancelled()

            b_start = b_idx * BATCH_SIZE
            expected = min(BATCH_SIZE, phys_count - b_start)
            b_end = b_start + expected
            pids = range(b_start, b_end)

            full_overwrite = (
                contiguous_range is not None
                and contiguous_range[0] <= b_start
                and contiguous_range[1] >= b_end
            )
            no_overlap = contiguous_range is not None and (
                contiguous_range[1] <= b_start or contiguous_range[0] >= b_end
            )

            use_batch_cache = temp_store.memory_mode != "eco"
            batch_series: pl.Series | None = None
            vals: list[Any] | None = None

            if full_overwrite:
                res = eval_batch_polars_series(
                    expr,
                    ref_cols,
                    pids,
                    overlay,
                    temp_store,
                    err_expr=err_expr,
                    normalize_int=normalize_int,
                    use_cache=use_batch_cache,
                    precompute=precompute,
                    date_precompute=date_precompute,
                    cond_agg_lookups=cond_agg_lookups,
                    date_format_hints=date_format_hints,
                    cancel=cancel,
                )
                if isinstance(res, pl.Series):
                    batch_series = res
                else:
                    vals = res
            elif no_overlap:
                batch_series = read_columns_as_polars_frame(
                    (col_ref,),
                    pids,
                    temp_store,
                    overlay=overlay,
                    use_cache=use_batch_cache,
                )[col_ref.col_id]
            else:
                orig_vals = read_columns_for_physical_ids(
                    (col_ref,),
                    pids,
                    temp_store,
                    overlay=overlay,
                    use_cache=use_batch_cache,
                )[col_ref.col_id]
                comp_vals = eval_batch_polars_expr(
                    expr,
                    ref_cols,
                    pids,
                    overlay,
                    temp_store,
                    err_expr=err_expr,
                    normalize_int=normalize_int,
                    use_cache=use_batch_cache,
                    precompute=precompute,
                    date_precompute=date_precompute,
                    cond_agg_lookups=cond_agg_lookups,
                    date_format_hints=date_format_hints,
                    cancel=cancel,
                )
                vals = orig_vals
                if contiguous_range is not None:
                    ov_s = max(b_start, contiguous_range[0]) - b_start
                    ov_e = min(b_end, contiguous_range[1]) - b_start
                    for i in range(ov_s, ov_e):
                        vals[i] = comp_vals[i]
                elif phys_mask is not None:
                    sub_mask = phys_mask[b_start:b_end]
                    for off in np.flatnonzero(sub_mask):
                        vals[int(off)] = comp_vals[int(off)]

            if batch_series is not None:
                if writer is None:
                    target_arrow_type = infer_arrow_type_from_series(batch_series)
                    schema = pa.schema([pa.field(physical_name, target_arrow_type)])
                    writer = temp_store.create_writer(sidecar_path, schema)

                assert schema is not None
                sidecar_path, schema, writer, target_arrow_type = safe_series_to_sidecar_batch(
                    batch_series,
                    physical_name,
                    sidecar_path,
                    schema,
                    writer,
                    target_arrow_type,
                    temp_store,
                    cancel=cancel,
                )
            else:
                assert vals is not None
                if writer is None:
                    target_arrow_type = to_sidecar_arrow_type(
                        infer_arrow_type_from_sample(vals)
                    )
                    schema = pa.schema([pa.field(physical_name, target_arrow_type)])
                    writer = temp_store.create_writer(sidecar_path, schema)

                assert schema is not None
                sidecar_path, schema, writer, target_arrow_type = safe_values_to_sidecar_batch(
                    vals,
                    physical_name,
                    sidecar_path,
                    schema,
                    writer,
                    target_arrow_type,
                    temp_store,
                    cancel=cancel,
                )

            pct = min(99, int(((b_idx + 1) * 100) // max(num_batches, 1)))
            progress(
                pct,
                t("engine.csv_engine.autofill_col_progress", col=col_ref.name, pct=pct),
            )
    except BaseException:
        if writer is not None:
            writer.abort()
        else:
            temp_store.remove_file(sidecar_path)
        raise
    else:
        if writer is not None:
            writer.close()

    new_ref = replace(
        col_ref,
        ipc_path=sidecar_path,
        physical_name=physical_name,
        dtype=arrow_to_polars_type(target_arrow_type),
    )
    new_overlay = overlay.without_physical_edits(col_ref.col_id, phys_count)
    return new_ref, new_overlay


# ---------------------------------------------------------------------------
# Selection Fill, Auto-Fill & Fill-Right Operations
# ---------------------------------------------------------------------------


def _drop_formulas_in_target_selection(
    formulas: dict[str, dict[int, str]],
    col_id: str,
    *,
    contiguous_range: tuple[int, int] | None = None,
    phys_mask: np.ndarray | None = None,
    phys_to_vrow: np.ndarray | None = None,
    inserted_pids: Sequence[int] | None = None,
) -> None:
    """Remove formula entries in `col_id` ONLY for physical rows inside the target selection.

    Runs in O(len(formulas[col_id])) so >10k/1M sidecar fills preserve source formulas and
    unrelated formulas outside `target_rows` with zero O(N) overhead.
    """
    fmap = formulas.get(col_id)
    if not fmap:
        return
    ins_set = set(inserted_pids) if inserted_pids else None
    to_remove: list[int] = []
    for pid in fmap:
        if pid >= INSERTED_ROW_BIT:
            if ins_set is not None and pid in ins_set:
                to_remove.append(pid)
        elif contiguous_range is not None:
            if contiguous_range[0] <= pid < contiguous_range[1]:
                to_remove.append(pid)
        elif phys_mask is not None:
            if 0 <= pid < len(phys_mask) and bool(phys_mask[pid]):
                to_remove.append(pid)
        elif phys_to_vrow is not None:
            if 0 <= pid < len(phys_to_vrow) and int(phys_to_vrow[pid]) >= 0:
                to_remove.append(pid)
    for pid in to_remove:
        fmap.pop(pid, None)
    if not fmap:
        formulas.pop(col_id, None)


def fill_selection_on_snapshot(
    snapshot: TableSnapshot,
    row_slice: slice,
    col_ids: list[str],
    value_or_formula: str,
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    *,
    formula_errors_out: dict[str, dict[int, str | None]] | None = None,
    recalc_out: list[RecalcResult] | None = None,
    run_recalc: bool = True,
) -> tuple[tuple[ColumnRef, ...], EditOverlay, dict[str, dict[int, str]]] | None:
    """Core `fill_selection` implementation returning `(final_cols, overlay, formulas)`."""
    start, stop, step = row_slice.indices(snapshot.visible_rows)
    target_vrows = range(start, stop, step)
    target_count = len(target_vrows)
    if target_count == 0 or not col_ids:
        return None

    col_map = {c.col_id: c for c in snapshot.columns}
    unique_col_ids: list[str] = []
    seen: set[str] = set()
    for cid in col_ids:
        if cid not in col_map:
            raise KeyError(f"Unknown column id: {cid!r}")
        if cid not in seen:
            seen.add(cid)
            unique_col_ids.append(cid)

    progress(0, t("engine.csv_engine.filling_selection"))
    new_formulas = {k: dict(v) for k, v in cur_formulas.items()}
    row_ids_path = active_row_ids_path(snapshot)
    updated_cols = list(snapshot.columns)
    col_idx_map = {c.col_id: idx for idx, c in enumerate(updated_cols)}
    created_sidecars: list[Path] = []

    try:
        if isinstance(value_or_formula, str) and value_or_formula.lstrip().startswith("="):
            work_snapshot = snapshot
            base_col_idx = col_idx_map[unique_col_ids[0]]
            cached_mask: tuple[tuple[int, int] | None, np.ndarray | None, list[int]] | None = None
            cached_vlist: list[int] | None = None
            cached_pids: Sequence[int] | None = None

            for cid in unique_col_ids:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                c_idx = col_idx_map[cid]
                col_formula = shift_calc_formula(
                    value_or_formula, row_delta=0, col_delta=c_idx - base_col_idx
                )
                use_sidecar_fill = snapshot.physical_row_count > 0 and (
                    target_count + cur_overlay.col_edit_count(cid) > OVERLAY_PROMOTION_THRESHOLD
                    or target_count > 10_000
                )
                compiler = FormulaCompiler(work_snapshot, cur_overlay, temp_store)
                compiled = compiler.try_compile(
                    col_formula,
                    source_row=start,
                    allow_string_coercion=use_sidecar_fill,
                    cancel=cancel,
                )
                try:
                    if compiled is not None and use_sidecar_fill:
                        if cached_mask is None:
                            cached_mask = build_selection_mask(
                                snapshot, start, stop, step, temp_store, cancel=cancel
                            )
                        contig, pmask, ins_pids = cached_mask
                        ref_cols = tuple(col_map[rcid] for rcid in compiled.referenced_col_ids)
                        new_ref, cur_overlay = stream_compiled_formula_to_sidecar(
                            col_ref=updated_cols[c_idx],
                            snapshot=work_snapshot,
                            overlay=cur_overlay,
                            expr=compiled.expr,
                            ref_cols=ref_cols,
                            contiguous_range=contig,
                            phys_mask=pmask,
                            temp_store=temp_store,
                            cancel=cancel,
                            progress=progress,
                            err_expr=compiled.err_expr,
                            normalize_int=compiled.normalize_int,
                            precompute=compiled.precompute,
                            date_precompute=compiled.date_precompute,
                            cond_agg_lookups=compiled.cond_agg_lookups,
                        )
                        if new_ref.ipc_path is not None:
                            created_sidecars.append(new_ref.ipc_path)
                        updated_cols[c_idx] = new_ref
                        col_map[cid] = new_ref
                        work_snapshot = replace(snapshot, columns=tuple(updated_cols))
                        _drop_formulas_in_target_selection(
                            new_formulas,
                            cid,
                            contiguous_range=contig,
                            phys_mask=pmask,
                            inserted_pids=ins_pids,
                        )
                        if ins_pids:
                            ins_vals = eval_batch_polars_expr(
                                compiled.expr,
                                ref_cols,
                                ins_pids,
                                cur_overlay,
                                temp_store,
                                err_expr=compiled.err_expr,
                                normalize_int=compiled.normalize_int,
                                precompute=compiled.precompute,
                                date_precompute=compiled.date_precompute,
                                cond_agg_lookups=compiled.cond_agg_lookups,
                                cancel=cancel,
                            )
                            cur_overlay = cur_overlay.with_edits(
                                {cid: dict(zip(ins_pids, ins_vals, strict=True))}
                            )
                        continue

                    if cached_vlist is None or cached_pids is None:
                        cached_vlist = list(target_vrows)
                        if row_ids_path is None:
                            cached_pids = list(target_vrows)
                        elif step == 1:
                            cached_pids = read_row_ids_slice(
                                row_ids_path, start, target_count, temp_store
                            )
                        else:
                            cached_pids = resolve_visual_rows(snapshot, cached_vlist, temp_store)

                    col_fmap = new_formulas.setdefault(cid, {})
                    if compiled is not None:
                        ref_cols = tuple(col_map[rcid] for rcid in compiled.referenced_col_ids)
                        comp_vals = eval_batch_polars_expr(
                            compiled.expr,
                            ref_cols,
                            cached_pids,
                            cur_overlay,
                            temp_store,
                            err_expr=compiled.err_expr,
                            normalize_int=compiled.normalize_int,
                            precompute=compiled.precompute,
                            date_precompute=compiled.date_precompute,
                            cond_agg_lookups=compiled.cond_agg_lookups,
                            cancel=cancel,
                        )
                        cur_overlay = cur_overlay.with_edits(
                            {cid: dict(zip(cached_pids, comp_vals, strict=True))}
                        )
                        for vrow, pid in zip(cached_vlist, cached_pids, strict=True):
                            col_fmap[pid] = shift_calc_formula(col_formula, vrow - start)
                    else:
                        refs_self = cid in collect_referenced_col_ids(col_formula, work_snapshot)
                        col_updates: dict[int, Any] = {}
                        if refs_self:
                            eval_overlay, scratch_map = cur_overlay.with_mutable_scratch((cid,))
                            scratch_col = scratch_map[cid]
                        else:
                            eval_overlay = cur_overlay
                            scratch_col = None
                        for idx_r, (vrow, pid) in enumerate(
                            zip(cached_vlist, cached_pids, strict=True)
                        ):
                            if (idx_r & 1023) == 0 and cancel is not None:
                                cancel.raise_if_cancelled()
                            delta = vrow - start
                            val_r = evaluate_calc_formula(
                                col_formula,
                                work_snapshot,
                                eval_overlay,
                                temp_store,
                                row_shift=delta,
                            )
                            col_updates[pid] = val_r
                            if scratch_col is not None:
                                scratch_col[pid] = val_r
                            if target_count <= 10_000:
                                col_fmap[pid] = shift_calc_formula(col_formula, delta)
                            else:
                                col_fmap.pop(pid, None)
                        if not col_fmap:
                            new_formulas.pop(cid, None)
                        cur_overlay = cur_overlay.with_edits({cid: col_updates})
                finally:
                    if compiled is not None:
                        compiled.close()
        else:
            # Determine which columns will exceed OVERLAY_PROMOTION_THRESHOLD
            streaming_col_ids: set[str] = set()
            for cid in unique_col_ids:
                if (
                    snapshot.physical_row_count > 0
                    and target_count + cur_overlay.col_edit_count(cid)
                    > OVERLAY_PROMOTION_THRESHOLD
                ):
                    streaming_col_ids.add(cid)

            # 1. Handle large (> 100k) columns directly via streaming sidecar (bounded RAM)
            if streaming_col_ids:
                contiguous_range, phys_mask, inserted_pids = build_selection_mask(
                    snapshot, start, stop, step, temp_store, cancel=cancel
                )
                for cid in unique_col_ids:
                    if cid not in streaming_col_ids:
                        continue
                    c_idx = col_idx_map[cid]
                    coerced_fill = coerce_value_for_column_dtype(
                        value_or_formula, updated_cols[c_idx].dtype
                    )
                    new_col_ref, cur_overlay = stream_fill_column_to_sidecar(
                        col_ref=updated_cols[c_idx],
                        physical_row_count=snapshot.physical_row_count,
                        overlay=cur_overlay,
                        fill_value=coerced_fill,
                        contiguous_range=contiguous_range,
                        phys_mask=phys_mask,
                        temp_store=temp_store,
                        cancel=cancel,
                        progress=progress,
                    )
                    if new_col_ref.ipc_path is not None:
                        created_sidecars.append(new_col_ref.ipc_path)
                    updated_cols[c_idx] = new_col_ref
                    _drop_formulas_in_target_selection(
                        new_formulas,
                        cid,
                        contiguous_range=contiguous_range,
                        phys_mask=phys_mask,
                        inserted_pids=inserted_pids,
                    )
                    if inserted_pids:
                        cur_overlay = cur_overlay.with_edits(
                            {cid: {pid: coerced_fill for pid in inserted_pids}}
                        )

            # 2. Handle small/medium columns in EditOverlay
            overlay_col_ids = [cid for cid in unique_col_ids if cid not in streaming_col_ids]
            if overlay_col_ids:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                if row_ids_path is None:
                    phys_ids = list(target_vrows)
                elif step == 1:
                    phys_ids = read_row_ids_slice(row_ids_path, start, target_count, temp_store)
                else:
                    phys_ids = resolve_visual_rows(snapshot, list(target_vrows), temp_store)

                edits_by_col: dict[str, dict[int, Any]] = {}
                for cid in overlay_col_ids:
                    c_idx = col_idx_map[cid]
                    coerced_fill = coerce_value_for_column_dtype(
                        value_or_formula, updated_cols[c_idx].dtype
                    )
                    edits_by_col[cid] = {pid: coerced_fill for pid in phys_ids}
                    if cid in new_formulas:
                        fmap = new_formulas[cid]
                        for pid in phys_ids:
                            fmap.pop(pid, None)
                        if not fmap:
                            new_formulas.pop(cid, None)
                cur_overlay = cur_overlay.with_edits(edits_by_col)

        if run_recalc and has_active_formulas(new_formulas):
            recalc_snap = replace(snapshot, columns=tuple(updated_cols))
            last_vrow = target_vrows[-1]
            changed_ranges = [(col_idx_map[cid], start, last_vrow) for cid in unique_col_ids]
            recalc = recalculate_dependent_formulas(
                snapshot=recalc_snap,
                overlay=cur_overlay,
                cur_formulas=new_formulas,
                temp_store=temp_store,
                changed_ranges=changed_ranges,
                include_changed_formulas=False,
                formula_errors_out=formula_errors_out,
                cancel=cancel,
                progress=progress,
            )
            cur_overlay = recalc.overlay
            if recalc_out is not None:
                recalc_out.append(recalc)

        pre_promo_paths = {c.ipc_path for c in updated_cols if c.ipc_path is not None}
        final_cols, cur_overlay = promote_oversized_columns(
            columns=tuple(updated_cols),
            physical_row_count=snapshot.physical_row_count,
            overlay=cur_overlay,
            temp_store=temp_store,
            threshold=OVERLAY_PROMOTION_THRESHOLD,
            cancel=cancel,
            progress=progress,
        )
        for c in final_cols:
            if c.ipc_path is not None and c.ipc_path not in pre_promo_paths:
                created_sidecars.append(c.ipc_path)
    except BaseException:
        for p in created_sidecars:
            temp_store.remove_file(p)
        raise

    progress(100, t("engine.csv_engine.selection_filled"))
    return final_cols, cur_overlay, new_formulas


def fill_selection_blocks_on_snapshot(
    snapshot: TableSnapshot,
    blocks: Sequence[tuple[slice, list[str]]],
    value_or_formula: str,
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    *,
    formula_errors_out: dict[str, dict[int, str | None]] | None = None,
    recalc_out: list[RecalcResult] | None = None,
) -> tuple[tuple[ColumnRef, ...], EditOverlay, dict[str, dict[int, str]]] | None:
    """Stream-fill multiple disjoint `(row_slice, col_ids)` blocks in a single Undo step."""
    valid_blocks = [(sl, list(cids)) for sl, cids in blocks if cids]
    if not valid_blocks:
        return None

    cur_snap = snapshot
    working_overlay = cur_overlay
    working_formulas = cur_formulas
    orig_paths = {c.ipc_path for c in snapshot.columns if c.ipc_path is not None}
    created_paths: list[Path] = []
    any_changed = False
    n_blocks = len(valid_blocks)
    col_idx_map = {c.col_id: idx for idx, c in enumerate(snapshot.columns)}
    changed_ranges: list[tuple[int, int, int]] = []

    try:
        for b_idx, (row_slice, col_ids) in enumerate(valid_blocks):
            if cancel is not None:
                cancel.raise_if_cancelled()

            def _sub_progress(pct: int, msg: str, _bi: int = b_idx) -> None:
                overall = int(((_bi * 100) + max(0, min(100, pct))) // n_blocks)
                progress(overall, msg)

            res = fill_selection_on_snapshot(
                cur_snap,
                row_slice,
                col_ids,
                value_or_formula,
                working_overlay,
                working_formulas,
                temp_store,
                cancel=cancel,
                progress=_sub_progress,
                run_recalc=False,
            )
            if res is None:
                continue
            any_changed = True
            start_r, stop_r, step_r = row_slice.indices(cur_snap.visible_rows)
            vrange = range(start_r, stop_r, step_r)
            if vrange:
                last_r = vrange[-1]
                for cid in col_ids:
                    c_idx = col_idx_map.get(cid)
                    if c_idx is not None:
                        changed_ranges.append((c_idx, start_r, last_r))
            new_cols, working_overlay, working_formulas = res
            for c in new_cols:
                if (
                    c.ipc_path is not None
                    and c.ipc_path not in orig_paths
                    and c.ipc_path not in created_paths
                ):
                    created_paths.append(c.ipc_path)
            cur_snap = replace(cur_snap, columns=new_cols)

        if any_changed and changed_ranges and has_active_formulas(working_formulas):
            recalc = recalculate_dependent_formulas(
                snapshot=cur_snap,
                overlay=working_overlay,
                cur_formulas=working_formulas,
                temp_store=temp_store,
                changed_ranges=changed_ranges,
                include_changed_formulas=False,
                formula_errors_out=formula_errors_out,
                cancel=cancel,
                progress=progress,
            )
            working_overlay = recalc.overlay
            if recalc_out is not None:
                recalc_out.append(recalc)
            if recalc.changed_count > 0:
                pre_promo = {c.ipc_path for c in cur_snap.columns if c.ipc_path is not None}
                promo_cols, working_overlay = promote_oversized_columns(
                    columns=cur_snap.columns,
                    physical_row_count=cur_snap.physical_row_count,
                    overlay=working_overlay,
                    temp_store=temp_store,
                    threshold=OVERLAY_PROMOTION_THRESHOLD,
                    cancel=cancel,
                    progress=progress,
                )
                for c in promo_cols:
                    if (
                        c.ipc_path is not None
                        and c.ipc_path not in pre_promo
                        and c.ipc_path not in orig_paths
                        and c.ipc_path not in created_paths
                    ):
                        created_paths.append(c.ipc_path)
                cur_snap = replace(cur_snap, columns=promo_cols)
    except BaseException:
        for p in created_paths:
            temp_store.remove_file(p)
        raise

    if not any_changed:
        return None

    # Clean up intermediate sidecar files superseded by later blocks on the same column
    final_paths = {c.ipc_path for c in cur_snap.columns if c.ipc_path is not None}
    for p in created_paths:
        if p not in final_paths:
            temp_store.remove_file(p)

    progress(100, t("engine.csv_engine.selection_filled"))
    return cur_snap.columns, working_overlay, working_formulas


def auto_fill_op(
    orig_snapshot: TableSnapshot,
    source_rows: slice,
    target_rows: slice,
    col_ids: list[str],
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    temp_store: TempStore,
    reserve_inserted_row_ids: Callable[[int], np.ndarray],
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    copy_only: bool = False,
    *,
    formula_errors_out: dict[str, dict[int, str | None]] | None = None,
    recalc_out: list[RecalcResult] | None = None,
) -> tuple[TableSnapshot, EditOverlay, dict[str, dict[int, str]], RecipeStep] | None:
    """Calc-style fill handle operation (constants, number/date series, or formulas)."""
    s_start, s_stop, s_step = source_rows.indices(orig_snapshot.visible_rows)
    src_vrows = list(range(s_start, s_stop, s_step))
    if not src_vrows or not col_ids:
        return None

    # Support dragging Auto-Fill past the last data row into phantom rows in 1 Undo step
    extra_rows = 0
    if (
        target_rows.stop is not None
        and target_rows.stop > orig_snapshot.visible_rows
        and target_rows.step in (None, 1)
    ):
        extra_rows = target_rows.stop - orig_snapshot.visible_rows

    created_paths: list[Path] = []
    if extra_rows > 0:
        new_base_path, new_view_path, _appended_pids = materialize_extra_rows(
            orig_snapshot,
            extra_rows,
            temp_store,
            reserve_inserted_row_ids,
            cancel=cancel,
            progress=progress,
        )
        if new_base_path is not orig_snapshot.base_row_ids_path and new_base_path is not None:
            created_paths.append(new_base_path)
        if new_view_path is not orig_snapshot.view_row_ids_path and new_view_path is not None:
            created_paths.append(new_view_path)
        snapshot = replace(
            orig_snapshot,
            base_row_ids_path=new_base_path,
            total_rows=orig_snapshot.total_rows + extra_rows,
            view_row_ids_path=new_view_path,
            visible_rows=orig_snapshot.visible_rows + extra_rows,
        )
    else:
        snapshot = orig_snapshot

    try:
        t_start, t_stop, t_step = target_rows.indices(snapshot.visible_rows)
        tgt_vrows_range = range(t_start, t_stop, t_step)
        target_count = len(tgt_vrows_range)
        if target_count == 0:
            for p in created_paths:
                temp_store.remove_file(p)
            return None

        col_map = {c.col_id: c for c in snapshot.columns}
        unique_col_ids: list[str] = []
        seen: set[str] = set()
        for cid in col_ids:
            if cid not in col_map:
                raise KeyError(f"Unknown column id: {cid!r}")
            if cid not in seen:
                seen.add(cid)
                unique_col_ids.append(cid)

        progress(0, t("engine.csv_engine.autofill_running"))
        new_formulas = {k: dict(v) for k, v in cur_formulas.items()}
        updated_cols = list(snapshot.columns)
        col_idx_map = {c.col_id: idx for idx, c in enumerate(updated_cols)}
        row_ids_path = active_row_ids_path(snapshot)

        src_pids = resolve_visual_rows(snapshot, src_vrows, temp_store)
        src_col_refs = tuple(col_map[cid] for cid in unique_col_ids)
        src_data = read_columns_for_physical_ids(
            src_col_refs, src_pids, temp_store, overlay=cur_overlay
        )

        cached_mask: tuple[tuple[int, int] | None, np.ndarray | None, list[int]] | None = None
        cached_phys_to_vrow: tuple[np.ndarray, list[tuple[int, int]]] | None = None
        global_limit = global_overlay_limit_for_mode(temp_store.memory_mode)

        for cid in unique_col_ids:
            if cancel is not None:
                cancel.raise_if_cancelled()
            c_idx = col_idx_map[cid]
            col_ref = updated_cols[c_idx]
            src_vals = src_data[cid]

            # 1. Check if source cell(s) contain Calc formulas
            col_src_fmap = cur_formulas.get(cid, {})
            src_formulas_list = [col_src_fmap.get(spid) for spid in src_pids]
            src_formula: str | None = src_formulas_list[0] if len(src_vrows) == 1 else None
            all_src_formulas = len(src_vrows) > 1 and all(
                f is not None for f in src_formulas_list
            )

            if src_formula is not None:
                cur_snap = replace(snapshot, columns=tuple(updated_cols))
                use_sidecar_af = cur_snap.physical_row_count > 0 and (
                    target_count + cur_overlay.col_edit_count(cid) > OVERLAY_PROMOTION_THRESHOLD
                    or target_count > 10_000
                )
                compiler = FormulaCompiler(cur_snap, cur_overlay, temp_store)
                compiled = compiler.try_compile(
                    src_formula,
                    source_row=src_vrows[0],
                    allow_string_coercion=use_sidecar_af,
                    cancel=cancel,
                )
                if compiled is not None:
                    try:
                        ref_cols = tuple(col_map[rcid] for rcid in compiled.referenced_col_ids)
                        if use_sidecar_af:
                            if cached_mask is None:
                                cached_mask = build_selection_mask(
                                    cur_snap, t_start, t_stop, t_step, temp_store, cancel=cancel
                                )
                            contig, pmask, ins_pids = cached_mask
                            new_ref, cur_overlay = stream_compiled_formula_to_sidecar(
                                col_ref=col_ref,
                                snapshot=cur_snap,
                                overlay=cur_overlay,
                                expr=compiled.expr,
                                ref_cols=ref_cols,
                                contiguous_range=contig,
                                phys_mask=pmask,
                                temp_store=temp_store,
                                cancel=cancel,
                                progress=progress,
                                err_expr=compiled.err_expr,
                                normalize_int=compiled.normalize_int,
                                precompute=compiled.precompute,
                                date_precompute=compiled.date_precompute,
                                cond_agg_lookups=compiled.cond_agg_lookups,
                            )
                            if new_ref.ipc_path is not None:
                                created_paths.append(new_ref.ipc_path)
                            updated_cols[c_idx] = new_ref
                            col_map[cid] = new_ref
                            _drop_formulas_in_target_selection(
                                new_formulas,
                                cid,
                                contiguous_range=contig,
                                phys_mask=pmask,
                                inserted_pids=ins_pids,
                            )
                            if ins_pids:
                                ins_vals = eval_batch_polars_expr(
                                    compiled.expr,
                                    ref_cols,
                                    ins_pids,
                                    cur_overlay,
                                    temp_store,
                                    err_expr=compiled.err_expr,
                                    normalize_int=compiled.normalize_int,
                                    precompute=compiled.precompute,
                                    date_precompute=compiled.date_precompute,
                                    cond_agg_lookups=compiled.cond_agg_lookups,
                                    cancel=cancel,
                                )
                                cur_overlay = cur_overlay.with_edits(
                                    {cid: dict(zip(ins_pids, ins_vals, strict=True))}
                                )
                            continue

                        # Small vectorized formula fill -> EditOverlay + cached shifted formulas
                        tgt_vlist = list(tgt_vrows_range)
                        tgt_pids = resolve_visual_rows(cur_snap, tgt_vlist, temp_store)
                        comp_vals = eval_batch_polars_expr(
                            compiled.expr,
                            ref_cols,
                            tgt_pids,
                            cur_overlay,
                            temp_store,
                            err_expr=compiled.err_expr,
                            normalize_int=compiled.normalize_int,
                            precompute=compiled.precompute,
                            date_precompute=compiled.date_precompute,
                            cond_agg_lookups=compiled.cond_agg_lookups,
                            cancel=cancel,
                        )
                        cur_overlay = cur_overlay.with_edits(
                            {cid: dict(zip(tgt_pids, comp_vals, strict=True))}
                        )
                        col_fmap = new_formulas.setdefault(cid, {})
                        for vrow, pid in zip(tgt_vlist, tgt_pids, strict=True):
                            col_fmap[pid] = shift_calc_formula(src_formula, vrow - src_vrows[0])
                        continue
                    finally:
                        compiled.close()

                # Non-vectorizable formula fallback: row-by-row batch evaluation (O(1) scratch)
                tgt_vlist = list(tgt_vrows_range)
                tgt_pids = resolve_visual_rows(cur_snap, tgt_vlist, temp_store)
                refs_self = cid in collect_referenced_col_ids(src_formula, cur_snap)
                pairs = list(zip(tgt_vlist, tgt_pids, strict=True))
                if refs_self and t_start < src_vrows[0] and t_stop <= src_vrows[-1] + 1:
                    pairs.reverse()
                col_updates: dict[int, Any] = {}
                col_fmap = new_formulas.setdefault(cid, {})
                if refs_self:
                    eval_overlay, scratch_map = cur_overlay.with_mutable_scratch((cid,))
                    scratch_col: dict[int, Any] | None = scratch_map[cid]
                else:
                    eval_overlay = cur_overlay
                    scratch_col = None
                for idx_r, (vrow, pid) in enumerate(pairs):
                    if (idx_r & 1023) == 0 and cancel is not None:
                        cancel.raise_if_cancelled()
                    delta = vrow - src_vrows[0]
                    val_r = evaluate_calc_formula(
                        src_formula,
                        cur_snap,
                        eval_overlay,
                        temp_store,
                        row_shift=delta,
                    )
                    col_updates[pid] = val_r
                    if scratch_col is not None:
                        scratch_col[pid] = val_r
                    if target_count <= 10_000:
                        col_fmap[pid] = shift_calc_formula(src_formula, delta)
                    else:
                        col_fmap.pop(pid, None)
                cur_overlay = cur_overlay.with_edits({cid: col_updates})
                continue

            if all_src_formulas:
                cur_snap = replace(snapshot, columns=tuple(updated_cols))
                tgt_vlist = list(tgt_vrows_range)
                tgt_pids = resolve_visual_rows(cur_snap, tgt_vlist, temp_store)
                pat_len = len(src_vrows)
                refs_self = any(
                    cid in collect_referenced_col_ids(f, cur_snap)
                    for f in src_formulas_list
                    if f is not None
                )
                pairs = list(zip(tgt_vlist, tgt_pids, strict=True))
                if refs_self and t_start < src_vrows[0] and t_stop <= src_vrows[-1] + 1:
                    pairs.reverse()
                col_updates = {}
                col_fmap = new_formulas.setdefault(cid, {})
                if refs_self:
                    eval_overlay, scratch_map = cur_overlay.with_mutable_scratch((cid,))
                    scratch_col = scratch_map[cid]
                else:
                    eval_overlay = cur_overlay
                    scratch_col = None
                for idx_r, (vrow, pid) in enumerate(pairs):
                    if (idx_r & 1023) == 0 and cancel is not None:
                        cancel.raise_if_cancelled()
                    pat_idx = (vrow - src_vrows[0]) % pat_len
                    base_f = src_formulas_list[pat_idx]
                    assert base_f is not None
                    delta = vrow - src_vrows[pat_idx]
                    val_r = evaluate_calc_formula(
                        base_f,
                        cur_snap,
                        eval_overlay,
                        temp_store,
                        row_shift=delta,
                    )
                    col_updates[pid] = val_r
                    if scratch_col is not None:
                        scratch_col[pid] = val_r
                    if target_count <= 10_000:
                        col_fmap[pid] = shift_calc_formula(base_f, delta)
                    else:
                        col_fmap.pop(pid, None)
                cur_overlay = cur_overlay.with_edits({cid: col_updates})
                continue

            use_sidecar_val = snapshot.physical_row_count > 0 and (
                target_count + cur_overlay.col_edit_count(cid) > OVERLAY_PROMOTION_THRESHOLD
                or cur_overlay.total_edit_count() + target_count > global_limit
            )
            is_identity_contig = (
                row_ids_path is None
                and t_step == 1
                and t_stop <= snapshot.physical_row_count
            )

            # 2. Number / date series (Phase 23; skipped for Ctrl + drag copy)
            series_base_fn = None if copy_only else build_series_fn(src_vals)
            if series_base_fn is not None:
                src0 = src_vrows[0]

                def series_fn(
                    vrow: int,
                    _f: Callable[[int], Any] = series_base_fn,
                    _s0: int = src0,
                ) -> Any:
                    return _f(vrow - _s0)

                if use_sidecar_val:
                    last_vrow = tgt_vrows_range[-1]
                    s_samples = [series_fn(t_start), series_fn(last_vrow)]
                    if is_identity_contig:
                        new_ref, cur_overlay = stream_fill_column_to_sidecar(
                            col_ref=col_ref,
                            physical_row_count=snapshot.physical_row_count,
                            overlay=cur_overlay,
                            fill_value=s_samples[0],
                            contiguous_range=(t_start, t_stop),
                            phys_mask=None,
                            temp_store=temp_store,
                            cancel=cancel,
                            progress=progress,
                            series_fn=series_fn,
                            series_sample_vals=s_samples,
                        )
                        if new_ref.ipc_path is not None:
                            created_paths.append(new_ref.ipc_path)
                        updated_cols[c_idx] = new_ref
                        col_map[cid] = new_ref
                        _drop_formulas_in_target_selection(
                            new_formulas,
                            cid,
                            contiguous_range=(t_start, t_stop),
                        )
                        continue
                    if cached_phys_to_vrow is None:
                        cached_phys_to_vrow = build_phys_to_vrow_map(
                            snapshot, t_start, t_stop, t_step, temp_store, cancel=cancel
                        )
                    p2v, ins_pairs = cached_phys_to_vrow
                    new_ref, cur_overlay = stream_fill_column_to_sidecar(
                        col_ref=col_ref,
                        physical_row_count=snapshot.physical_row_count,
                        overlay=cur_overlay,
                        fill_value=s_samples[0],
                        contiguous_range=None,
                        phys_mask=None,
                        temp_store=temp_store,
                        cancel=cancel,
                        progress=progress,
                        series_fn=series_fn,
                        phys_to_vrow=p2v,
                        series_sample_vals=s_samples,
                    )
                    if new_ref.ipc_path is not None:
                        created_paths.append(new_ref.ipc_path)
                    updated_cols[c_idx] = new_ref
                    col_map[cid] = new_ref
                    _drop_formulas_in_target_selection(
                        new_formulas,
                        cid,
                        phys_to_vrow=p2v,
                        inserted_pids=[pid for pid, _vr in ins_pairs],
                    )
                    if ins_pairs:
                        cur_overlay = cur_overlay.with_edits(
                            {cid: {pid: series_fn(vr) for pid, vr in ins_pairs}}
                        )
                    continue

                tgt_vlist = list(tgt_vrows_range)
                tgt_pids = resolve_visual_rows(snapshot, tgt_vlist, temp_store)
                col_updates = {}
                fmap_existing = new_formulas.get(cid)
                for idx_r, (vrow, pid) in enumerate(zip(tgt_vlist, tgt_pids, strict=True)):
                    if (idx_r & 1023) == 0 and cancel is not None:
                        cancel.raise_if_cancelled()
                    col_updates[pid] = series_fn(vrow)
                    if fmap_existing is not None:
                        fmap_existing.pop(pid, None)
                if fmap_existing is not None and not fmap_existing:
                    new_formulas.pop(cid, None)
                cur_overlay = cur_overlay.with_edits({cid: col_updates})
                continue

            # 3. Constant or cyclic pattern fill
            if len(src_vals) == 1 and use_sidecar_val:
                if cached_mask is None:
                    cached_mask = build_selection_mask(
                        snapshot, t_start, t_stop, t_step, temp_store, cancel=cancel
                    )
                contig, pmask, ins_pids = cached_mask
                new_ref, cur_overlay = stream_fill_column_to_sidecar(
                    col_ref=col_ref,
                    physical_row_count=snapshot.physical_row_count,
                    overlay=cur_overlay,
                    fill_value=src_vals[0],
                    contiguous_range=contig,
                    phys_mask=pmask,
                    temp_store=temp_store,
                    cancel=cancel,
                    progress=progress,
                )
                if new_ref.ipc_path is not None:
                    created_paths.append(new_ref.ipc_path)
                updated_cols[c_idx] = new_ref
                col_map[cid] = new_ref
                _drop_formulas_in_target_selection(
                    new_formulas,
                    cid,
                    contiguous_range=contig,
                    phys_mask=pmask,
                    inserted_pids=ins_pids,
                )
                if ins_pids:
                    cur_overlay = cur_overlay.with_edits(
                        {cid: {pid: src_vals[0] for pid in ins_pids}}
                    )
                continue

            if len(src_vals) > 1 and use_sidecar_val:
                src0 = src_vrows[0]
                pat_len = len(src_vals)
                if is_identity_contig:
                    new_ref, cur_overlay = stream_fill_column_to_sidecar(
                        col_ref=col_ref,
                        physical_row_count=snapshot.physical_row_count,
                        overlay=cur_overlay,
                        fill_value=src_vals[0],
                        contiguous_range=(t_start, t_stop),
                        phys_mask=None,
                        temp_store=temp_store,
                        cancel=cancel,
                        progress=progress,
                        series_sample_vals=src_vals,
                        cyclic_pattern=src_vals,
                        cyclic_origin=src0,
                    )
                    if new_ref.ipc_path is not None:
                        created_paths.append(new_ref.ipc_path)
                    updated_cols[c_idx] = new_ref
                    col_map[cid] = new_ref
                    _drop_formulas_in_target_selection(
                        new_formulas,
                        cid,
                        contiguous_range=(t_start, t_stop),
                    )
                    continue
                if cached_phys_to_vrow is None:
                    cached_phys_to_vrow = build_phys_to_vrow_map(
                        snapshot, t_start, t_stop, t_step, temp_store, cancel=cancel
                    )
                p2v, ins_pairs = cached_phys_to_vrow
                new_ref, cur_overlay = stream_fill_column_to_sidecar(
                    col_ref=col_ref,
                    physical_row_count=snapshot.physical_row_count,
                    overlay=cur_overlay,
                    fill_value=src_vals[0],
                    contiguous_range=None,
                    phys_mask=None,
                    temp_store=temp_store,
                    cancel=cancel,
                    progress=progress,
                    phys_to_vrow=p2v,
                    series_sample_vals=src_vals,
                    cyclic_pattern=src_vals,
                    cyclic_origin=src0,
                )
                if new_ref.ipc_path is not None:
                    created_paths.append(new_ref.ipc_path)
                updated_cols[c_idx] = new_ref
                col_map[cid] = new_ref
                _drop_formulas_in_target_selection(
                    new_formulas,
                    cid,
                    phys_to_vrow=p2v,
                    inserted_pids=[pid for pid, _vr in ins_pairs],
                )
                if ins_pairs:
                    cur_overlay = cur_overlay.with_edits(
                        {
                            cid: {
                                pid: src_vals[(vr - src0) % pat_len]
                                for pid, vr in ins_pairs
                            }
                        }
                    )
                continue

            tgt_vlist = list(tgt_vrows_range)
            tgt_pids = resolve_visual_rows(snapshot, tgt_vlist, temp_store)
            pat_len = len(src_vals)
            col_updates = {
                pid: src_vals[(vrow - src_vrows[0]) % pat_len]
                for vrow, pid in zip(tgt_vlist, tgt_pids, strict=True)
            }
            if cid in new_formulas:
                fmap_existing = new_formulas[cid]
                for pid in tgt_pids:
                    fmap_existing.pop(pid, None)
                if not fmap_existing:
                    new_formulas.pop(cid, None)
            cur_overlay = cur_overlay.with_edits({cid: col_updates})

        pre_promo_paths = {c.ipc_path for c in updated_cols if c.ipc_path is not None}
        final_cols, cur_overlay = promote_oversized_columns(
            columns=tuple(updated_cols),
            physical_row_count=snapshot.physical_row_count,
            overlay=cur_overlay,
            temp_store=temp_store,
            threshold=OVERLAY_PROMOTION_THRESHOLD,
            cancel=cancel,
            progress=progress,
        )
        for c in final_cols:
            if c.ipc_path is not None and c.ipc_path not in pre_promo_paths:
                created_paths.append(c.ipc_path)

        if has_active_formulas(new_formulas):
            recalc_snap = replace(snapshot, columns=final_cols)
            last_vrow = tgt_vrows_range[-1]
            first_vrow = tgt_vrows_range[0]
            lo_r, hi_r = (
                (first_vrow, last_vrow) if first_vrow <= last_vrow else (last_vrow, first_vrow)
            )
            changed_ranges = [(col_idx_map[cid], lo_r, hi_r) for cid in unique_col_ids]
            recalc = recalculate_dependent_formulas(
                snapshot=recalc_snap,
                overlay=cur_overlay,
                cur_formulas=new_formulas,
                temp_store=temp_store,
                changed_ranges=changed_ranges,
                formula_errors_out=formula_errors_out,
                cancel=cancel,
                progress=progress,
            )
            cur_overlay = recalc.overlay
            if recalc_out is not None:
                recalc_out.append(recalc)
            if recalc.changed_count > 0:
                pre_rc_paths = {c.ipc_path for c in final_cols if c.ipc_path is not None}
                final_cols, cur_overlay = promote_oversized_columns(
                    columns=final_cols,
                    physical_row_count=snapshot.physical_row_count,
                    overlay=cur_overlay,
                    temp_store=temp_store,
                    threshold=OVERLAY_PROMOTION_THRESHOLD,
                    cancel=cancel,
                    progress=progress,
                )
                for c in final_cols:
                    if c.ipc_path is not None and c.ipc_path not in pre_rc_paths:
                        created_paths.append(c.ipc_path)

        col_names = [col_map[cid].name for cid in unique_col_ids]
        src_formula_map = (
            {
                col_map[cid].name: cur_formulas.get(cid, {}).get(src_pids[0])
                for cid in unique_col_ids
                if cur_formulas.get(cid, {}).get(src_pids[0]) is not None
            }
            if len(src_vrows) == 1
            else {}
        )
        step = RecipeStep(
            kind="auto_fill",
            params={
                "cols": col_names,
                "source_start": s_start,
                "source_stop": s_stop,
                "source_step": s_step,
                "target_start": t_start,
                "target_stop": t_stop,
                "target_step": t_step,
                "fill_to_end": bool(t_stop == snapshot.visible_rows and t_step == 1),
                "source_formulas": src_formula_map,
                "copy_only": bool(copy_only),
            },
            label=t("engine.csv_engine.autofill_label", cols=", ".join(col_names[:3])),
        )

        progress(100, t("engine.csv_engine.autofill_done"))
        new_snap_template = replace(
            snapshot,
            description=t("engine.csv_engine.autofill_desc"),
            columns=final_cols,
        )
        return new_snap_template, cur_overlay, new_formulas, step
    except BaseException:
        for p in created_paths:
            temp_store.remove_file(p)
        raise


def fill_right_columns_op(
    snapshot: TableSnapshot,
    src_col_id: str,
    dst_col_ids: list[str],
    row_slice: slice,
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    temp_store: TempStore,
    col_deltas: list[int] | None = None,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    *,
    formula_errors_out: dict[str, dict[int, str | None]] | None = None,
    recalc_out: list[RecalcResult] | None = None,
    run_recalc: bool = True,
) -> tuple[tuple[ColumnRef, ...], EditOverlay, dict[str, dict[int, str]]] | None:
    """Copy/shift values and Calc formulas from `src_col_id` into `dst_col_ids`."""
    start, stop, step = row_slice.indices(snapshot.visible_rows)
    tgt_vrows = range(start, stop, step)
    target_count = len(tgt_vrows)
    if target_count == 0 or not dst_col_ids:
        return None

    col_idx_map = {c.col_id: idx for idx, c in enumerate(snapshot.columns)}
    if src_col_id not in col_idx_map:
        raise KeyError(f"Unknown source column id: {src_col_id!r}")
    for cid in dst_col_ids:
        if cid not in col_idx_map:
            raise KeyError(f"Unknown target column id: {cid!r}")

    src_idx = col_idx_map[src_col_id]
    deltas = (
        list(col_deltas)
        if col_deltas is not None and len(col_deltas) == len(dst_col_ids)
        else [col_idx_map[cid] - src_idx for cid in dst_col_ids]
    )

    src_fmap = cur_formulas.get(src_col_id) or {}
    new_formulas = {k: dict(v) for k, v in cur_formulas.items()}
    src_col_ref = snapshot.columns[src_idx]
    created_sidecars: list[Path] = []
    last_vrow = tgt_vrows[-1]

    def _finish_fill_right(
        cols_tuple: tuple[ColumnRef, ...],
        ov: EditOverlay,
    ) -> tuple[tuple[ColumnRef, ...], EditOverlay, dict[str, dict[int, str]]]:
        final_cols = cols_tuple
        final_ov = ov
        if run_recalc and has_active_formulas(new_formulas):
            recalc_snap = replace(snapshot, columns=final_cols)
            changed_ranges = [(col_idx_map[cid], start, last_vrow) for cid in dst_col_ids]
            recalc = recalculate_dependent_formulas(
                snapshot=recalc_snap,
                overlay=final_ov,
                cur_formulas=new_formulas,
                temp_store=temp_store,
                changed_ranges=changed_ranges,
                include_changed_formulas=False,
                formula_errors_out=formula_errors_out,
                cancel=cancel,
                progress=progress,
            )
            final_ov = recalc.overlay
            if recalc_out is not None:
                recalc_out.append(recalc)
        pre_promo = {c.ipc_path for c in final_cols if c.ipc_path is not None}
        final_cols, final_ov = promote_oversized_columns(
            columns=final_cols,
            physical_row_count=snapshot.physical_row_count,
            overlay=final_ov,
            temp_store=temp_store,
            threshold=OVERLAY_PROMOTION_THRESHOLD,
            cancel=cancel,
            progress=progress,
        )
        for c in final_cols:
            if c.ipc_path is not None and c.ipc_path not in pre_promo:
                created_sidecars.append(c.ipc_path)
        progress(100, t("engine.csv_engine.fill_right_done"))
        return final_cols, final_ov, new_formulas

    try:
        global_limit = global_overlay_limit_for_mode(temp_store.memory_mode)
        src_edits_count = cur_overlay.col_edit_count(src_col_id)

        # Fast path 0: O(1) CoW-share when filling full columns without formulas or active filters
        if (
            not src_fmap
            and start == 0
            and stop == snapshot.visible_rows
            and step == 1
            and not snapshot.active_filters
            and snapshot.visible_rows == snapshot.total_rows
            and src_edits_count * len(dst_col_ids) <= OVERLAY_PROMOTION_THRESHOLD
        ):
            updated_cols = list(snapshot.columns)
            src_edits = cur_overlay.get(src_col_id)
            cur_overlay = cur_overlay.without_columns(dst_col_ids)
            if src_edits:
                cur_overlay = cur_overlay.with_edits(
                    {dst_cid: dict(src_edits) for dst_cid in dst_col_ids}
                )
            for dst_cid in dst_col_ids:
                d_idx = col_idx_map[dst_cid]
                dst_ref = updated_cols[d_idx]
                updated_cols[d_idx] = replace(
                    dst_ref,
                    ipc_path=src_col_ref.ipc_path,
                    physical_name=src_col_ref.physical_name,
                    dtype=src_col_ref.dtype,
                    is_date=src_col_ref.is_date,
                )
                new_formulas.pop(dst_cid, None)
            return _finish_fill_right(tuple(updated_cols), cur_overlay)

        # Bounded-RAM streaming sidecar path (works for identity, filtered, sorted & stepped views)
        needs_stream_fr = (
            not src_fmap
            and snapshot.physical_row_count > 0
            and (
                target_count > OVERLAY_PROMOTION_THRESHOLD
                or cur_overlay.total_edit_count() + target_count * len(dst_col_ids) > global_limit
            )
        )
        if needs_stream_fr:
            updated_cols = list(snapshot.columns)
            phys_count = snapshot.physical_row_count
            num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE
            use_batch_cache = temp_store.memory_mode != "eco"
            contig, pmask, ins_pids = build_selection_mask(
                snapshot, start, stop, step, temp_store, cancel=cancel
            )
            for dst_i, dst_cid in enumerate(dst_col_ids):
                d_idx = col_idx_map[dst_cid]
                dst_ref = updated_cols[d_idx]
                physical_name = dst_ref.physical_name or dst_ref.col_id
                sidecar_path = temp_store.next_path(prefix="sidecar", suffix=".arrow")
                writer: ManagedIpcWriter | None = None
                schema: pa.Schema | None = None
                target_arrow_type: pa.DataType = pa.large_string()
                try:
                    for b_idx in range(num_batches):
                        if cancel is not None:
                            cancel.raise_if_cancelled()
                        b_start = b_idx * BATCH_SIZE
                        expected = min(BATCH_SIZE, phys_count - b_start)
                        b_end = b_start + expected
                        pids = range(b_start, b_end)

                        if contig is not None:
                            full_ov = contig[0] <= b_start and contig[1] >= b_end
                            no_ov = contig[1] <= b_start or contig[0] >= b_end
                            sub_mask: np.ndarray | None = None
                        else:
                            assert pmask is not None
                            sub_mask = pmask[b_start:b_end]
                            hits = int(np.count_nonzero(sub_mask))
                            full_ov = hits == expected
                            no_ov = hits == 0

                        batch_series: pl.Series | None = None
                        vals: list[Any] | None = None
                        if full_ov:
                            batch_series = read_columns_as_polars_frame(
                                (src_col_ref,),
                                pids,
                                temp_store,
                                overlay=cur_overlay,
                                use_cache=use_batch_cache,
                            )[src_col_id]
                        elif no_ov:
                            batch_series = read_columns_as_polars_frame(
                                (dst_ref,),
                                pids,
                                temp_store,
                                overlay=cur_overlay,
                                use_cache=use_batch_cache,
                            )[dst_cid]
                        else:
                            df_both = read_columns_as_polars_frame(
                                (dst_ref, src_col_ref),
                                pids,
                                temp_store,
                                overlay=cur_overlay,
                                use_cache=use_batch_cache,
                            )
                            dst_s = df_both[dst_cid]
                            src_s = df_both[src_col_id]
                            if sub_mask is None:
                                assert contig is not None
                                sub_mask = np.zeros(expected, dtype=np.bool_)
                                sub_mask[
                                    max(b_start, contig[0]) - b_start : min(b_end, contig[1])
                                    - b_start
                                ] = True
                            if dst_s.dtype == src_s.dtype:
                                batch_series = (
                                    pl.DataFrame(
                                        {"m": pl.Series("m", sub_mask), "d": dst_s, "s": src_s}
                                    )
                                    .select(
                                        pl.when(pl.col("m"))
                                        .then(pl.col("s"))
                                        .otherwise(pl.col("d"))
                                        .alias("o")
                                    )["o"]
                                )
                            else:
                                d_list = dst_s.to_list()
                                s_list = src_s.to_list()
                                for off in np.flatnonzero(sub_mask).tolist():
                                    d_list[off] = s_list[off]
                                vals = d_list

                        if batch_series is not None:
                            if writer is None:
                                target_arrow_type = infer_arrow_type_from_series(batch_series)
                                schema = pa.schema([pa.field(physical_name, target_arrow_type)])
                                writer = temp_store.create_writer(sidecar_path, schema)
                            assert schema is not None
                            sidecar_path, schema, writer, target_arrow_type = (
                                safe_series_to_sidecar_batch(
                                    batch_series,
                                    physical_name,
                                    sidecar_path,
                                    schema,
                                    writer,
                                    target_arrow_type,
                                    temp_store,
                                    cancel=cancel,
                                )
                            )
                        else:
                            assert vals is not None
                            if writer is None:
                                target_arrow_type = to_sidecar_arrow_type(
                                    infer_arrow_type_from_sample(vals)
                                )
                                schema = pa.schema([pa.field(physical_name, target_arrow_type)])
                                writer = temp_store.create_writer(sidecar_path, schema)
                            assert schema is not None
                            sidecar_path, schema, writer, target_arrow_type = (
                                safe_values_to_sidecar_batch(
                                    vals,
                                    physical_name,
                                    sidecar_path,
                                    schema,
                                    writer,
                                    target_arrow_type,
                                    temp_store,
                                    cancel=cancel,
                                )
                            )
                        pct = min(
                            99,
                            int(
                                ((dst_i * num_batches + b_idx + 1) * 100)
                                // max(len(dst_col_ids) * num_batches, 1)
                            ),
                        )
                        progress(pct, t("engine.csv_engine.fill_right_pct", pct=pct))
                except BaseException:
                    if writer is not None:
                        writer.abort()
                    else:
                        temp_store.remove_file(sidecar_path)
                    raise
                else:
                    if writer is not None:
                        writer.close()

                created_sidecars.append(sidecar_path)
                updated_cols[d_idx] = replace(
                    dst_ref,
                    ipc_path=sidecar_path,
                    physical_name=physical_name,
                    dtype=arrow_to_polars_type(target_arrow_type),
                )
                if dst_cid == src_col_id:
                    src_col_ref = updated_cols[d_idx]
                cur_overlay = cur_overlay.without_physical_edits(dst_cid, phys_count)
                _drop_formulas_in_target_selection(
                    new_formulas,
                    dst_cid,
                    contiguous_range=contig,
                    phys_mask=pmask,
                    inserted_pids=ins_pids,
                )

            if ins_pids:
                ins_vals = read_columns_for_physical_ids(
                    (src_col_ref,), ins_pids, temp_store, overlay=cur_overlay
                )[src_col_id]
                ins_map = dict(zip(ins_pids, ins_vals, strict=True))
                cur_overlay = cur_overlay.with_edits(
                    {dst_cid: dict(ins_map) for dst_cid in dst_col_ids}
                )

            return _finish_fill_right(tuple(updated_cols), cur_overlay)

        # Standard chunked overlay path (+ automatic sidecar promotion if > 100k)
        edits_by_col: dict[str, dict[int, Any]] = {cid: {} for cid in dst_col_ids}
        vlist = list(tgt_vrows)
        done = 0
        eval_overlay, scratch_map = cur_overlay.with_mutable_scratch(dst_col_ids)
        for off in range(0, len(vlist), BATCH_SIZE):
            if cancel is not None:
                cancel.raise_if_cancelled()
            chunk_vrows = vlist[off : off + BATCH_SIZE]
            chunk_pids = resolve_visual_rows(snapshot, chunk_vrows, temp_store)
            src_vals = read_columns_for_physical_ids(
                (src_col_ref,), chunk_pids, temp_store, overlay=cur_overlay
            )[src_col_id]

            for pid, sval in zip(chunk_pids, src_vals, strict=True):
                f_str = src_fmap.get(pid)
                if f_str is not None:
                    for dst_cid, c_delta in zip(dst_col_ids, deltas, strict=True):
                        shifted_f = shift_calc_formula(f_str, row_delta=0, col_delta=c_delta)
                        c_val = evaluate_calc_formula(
                            shifted_f, snapshot, eval_overlay, temp_store
                        )
                        edits_by_col[dst_cid][pid] = c_val
                        scratch_map[dst_cid][pid] = c_val
                        new_formulas.setdefault(dst_cid, {})[pid] = shifted_f
                else:
                    for dst_cid in dst_col_ids:
                        edits_by_col[dst_cid][pid] = sval
                        scratch_map[dst_cid][pid] = sval
                        if dst_cid in new_formulas:
                            new_formulas[dst_cid].pop(pid, None)
            done += len(chunk_vrows)
            pct = min(90, int((done * 90) // max(target_count, 1)))
            progress(pct, t("engine.csv_engine.fill_right_running"))

        new_overlay = cur_overlay.with_edits(edits_by_col)
        return _finish_fill_right(snapshot.columns, new_overlay)
    except BaseException:
        for p in created_sidecars:
            temp_store.remove_file(p)
        raise
