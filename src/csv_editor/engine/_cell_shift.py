"""Cell-shift deletion strategies (vertical up/down and horizontal left/right).

Extracted from `_editing.py` in Phase 48a and structured cleanly by strategy:
- Small overlay fast path (vertical & horizontal)
- Out-of-core 65,536-row streaming for unfiltered/identity rows (vertical)
- Single-pass O(N) sidecar streaming for filtered/sorted/inserted-row views (vertical & horizontal)

No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import pyarrow as pa

from csv_editor.engine._arrow_utils import (
    active_row_ids_path,
    arrow_to_polars_type,
    cast_arrow_array_lossless,
    coerce_for_arrow,
    drop_formulas_for_edits,
    guard_int64_to_float64_precision,
    polars_to_arrow_type,
    resolve_target_arrow_type,
    to_sidecar_arrow_type,
)
from csv_editor.engine._autofill import build_selection_mask
from csv_editor.engine.exporter import (
    read_columns_as_polars_frame,
    read_columns_for_physical_ids,
    read_row_ids_slice,
    read_row_ids_slice_numpy,
)
from csv_editor.engine.numbers import (
    infer_arrow_type_from_series,
    safe_series_to_sidecar_batch,
    safe_values_to_sidecar_batch,
)
from csv_editor.engine.overlay import (
    EditOverlay,
    global_overlay_limit_for_mode,
    promote_oversized_columns,
)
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

PromoteColumnsFn = Callable[..., tuple[tuple[ColumnRef, ...], EditOverlay]]
ShiftResult = tuple[tuple[ColumnRef, ...], EditOverlay, dict[str, dict[int, str]], str]


# ---------------------------------------------------------------------------
# Vertical shift strategies (up / down — affects only selected columns)
# ---------------------------------------------------------------------------


def _shift_vertical_small_overlay(
    snapshot: TableSnapshot,
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    target_cols: list[ColumnRef],
    start_row: int,
    stop_row: int,
    direction: Literal["up", "down"],
    row_ids_path: Path | None,
    temp_store: TempStore,
    desc: str,
    orig_col_paths: set[Path],
    created_sidecars: list[Path],
    cancel: CancelToken | None,
    progress: ProgressCallback,
    *,
    overlay_promotion_threshold: int,
    promote_fn: PromoteColumnsFn,
) -> ShiftResult:
    """Fast overlay path for small vertical shifts."""
    n_rows = snapshot.visible_rows
    row_span = stop_row - start_row
    edits_by_col: dict[str, dict[int, Any]] = {}

    if direction == "up":
        dst_vrows = range(start_row, n_rows)
        src_count = max(0, n_rows - stop_row)
        src_pids: Sequence[int] = (
            read_row_ids_slice(row_ids_path, stop_row, src_count, temp_store)
            if (row_ids_path is not None and src_count > 0)
            else range(stop_row, n_rows)
        )
        dst_pids: Sequence[int] = (
            read_row_ids_slice(row_ids_path, start_row, n_rows - start_row, temp_store)
            if row_ids_path is not None
            else dst_vrows
        )
        src_data = (
            read_columns_for_physical_ids(target_cols, src_pids, temp_store, overlay=cur_overlay)
            if src_count > 0
            else {c.col_id: [] for c in target_cols}
        )
        for col in target_cols:
            vals = src_data[col.col_id]
            edits_by_col[col.col_id] = {
                pid: (vals[i] if i < src_count else None) for i, pid in enumerate(dst_pids)
            }
    else:
        src_count = start_row
        src_pids = (
            read_row_ids_slice(row_ids_path, 0, src_count, temp_store)
            if (row_ids_path is not None and src_count > 0)
            else range(0, src_count)
        )
        dst_pids = (
            read_row_ids_slice(row_ids_path, 0, stop_row, temp_store)
            if row_ids_path is not None
            else range(0, stop_row)
        )
        src_data = (
            read_columns_for_physical_ids(target_cols, src_pids, temp_store, overlay=cur_overlay)
            if src_count > 0
            else {c.col_id: [] for c in target_cols}
        )
        for col in target_cols:
            vals = src_data[col.col_id]
            edits_by_col[col.col_id] = {
                pid: (None if i < row_span else vals[i - row_span])
                for i, pid in enumerate(dst_pids)
            }

    new_overlay = cur_overlay.with_edits(edits_by_col)
    new_cols = snapshot.columns
    if new_overlay.columns_exceeding(
        overlay_promotion_threshold,
        physical_row_count=snapshot.physical_row_count,
        global_threshold=global_overlay_limit_for_mode(temp_store.memory_mode),
    ):
        new_cols, new_overlay = promote_fn(
            columns=new_cols,
            physical_row_count=snapshot.physical_row_count,
            overlay=new_overlay,
            temp_store=temp_store,
            cancel=cancel,
            progress=progress,
        )
        for c in new_cols:
            if c.ipc_path is not None and c.ipc_path not in orig_col_paths:
                created_sidecars.append(c.ipc_path)
    cleaned_formulas = drop_formulas_for_edits(cur_formulas, edits_by_col)
    return (
        new_cols,
        new_overlay,
        cleaned_formulas if cleaned_formulas is not None else cur_formulas,
        desc,
    )


def _shift_vertical_identity_streaming(
    snapshot: TableSnapshot,
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    sel_col_indices: list[int],
    target_cols: list[ColumnRef],
    start_row: int,
    stop_row: int,
    direction: Literal["up", "down"],
    temp_store: TempStore,
    desc: str,
    created_sidecars: list[Path],
    cancel: CancelToken | None,
    progress: ProgressCallback,
) -> ShiftResult:
    """Out-of-core 65k-batch streaming vertical shift for unfiltered/identity rows."""
    n_rows = snapshot.visible_rows
    row_span = stop_row - start_row
    new_cols_list = list(snapshot.columns)
    working_overlay = cur_overlay
    total_batches = max(
        1,
        len(target_cols) * ((n_rows + BATCH_SIZE - 1) // BATCH_SIZE),
    )
    done_batches = 0

    for col_i in sel_col_indices:
        col_ref = snapshot.columns[col_i]
        base_arrow_type = polars_to_arrow_type(col_ref.dtype)
        col_edits = cur_overlay.get(col_ref.col_id) or {}
        target_arrow_type = to_sidecar_arrow_type(
            guard_int64_to_float64_precision(
                col_ref,
                base_arrow_type,
                resolve_target_arrow_type(
                    base_arrow_type,
                    col_edits.values() if col_edits else [None],
                ),
                temp_store,
                cancel=cancel,
            )
        )
        physical_name = col_ref.physical_name or col_ref.col_id
        schema = pa.schema([pa.field(physical_name, target_arrow_type)])
        sidecar_path = temp_store.next_path(prefix="sidecar", suffix=".arrow")
        num_batches = (n_rows + BATCH_SIZE - 1) // BATCH_SIZE

        with temp_store.create_writer(sidecar_path, schema) as writer:
            for b_idx in range(num_batches):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                b_start = b_idx * BATCH_SIZE
                b_len = min(BATCH_SIZE, n_rows - b_start)
                b_end = b_start + b_len
                values: list[Any] = []

                if direction == "up":
                    if b_start < start_row:
                        seg_end = min(b_end, start_row)
                        seg = read_columns_for_physical_ids(
                            [col_ref],
                            range(b_start, seg_end),
                            temp_store,
                            overlay=cur_overlay,
                        )[col_ref.col_id]
                        values.extend(seg)
                    sh_s = max(b_start, start_row)
                    sh_e = min(b_end, n_rows - row_span)
                    if sh_s < sh_e:
                        seg = read_columns_for_physical_ids(
                            [col_ref],
                            range(sh_s + row_span, sh_e + row_span),
                            temp_store,
                            overlay=cur_overlay,
                        )[col_ref.col_id]
                        values.extend(seg)
                    null_s = max(b_start, n_rows - row_span)
                    if null_s < b_end:
                        values.extend([None] * (b_end - null_s))
                else:
                    if b_start < row_span:
                        null_end = min(b_end, row_span)
                        values.extend([None] * (null_end - b_start))
                    sh_s = max(b_start, row_span)
                    sh_e = min(b_end, stop_row)
                    if sh_s < sh_e:
                        seg = read_columns_for_physical_ids(
                            [col_ref],
                            range(sh_s - row_span, sh_e - row_span),
                            temp_store,
                            overlay=cur_overlay,
                        )[col_ref.col_id]
                        values.extend(seg)
                    unt_s = max(b_start, stop_row)
                    if unt_s < b_end:
                        seg = read_columns_for_physical_ids(
                            [col_ref],
                            range(unt_s, b_end),
                            temp_store,
                            overlay=cur_overlay,
                        )[col_ref.col_id]
                        values.extend(seg)

                coerced = [coerce_for_arrow(v, target_arrow_type) for v in values]
                arr = pa.array(coerced, type=target_arrow_type)
                writer.write_batch(pa.RecordBatch.from_arrays([arr], schema=schema))
                done_batches += 1
                pct = min(99, int((done_batches * 100) // total_batches))
                progress(
                    pct,
                    t("engine.csv_engine.shifting_col_pct", col=col_ref.name, pct=pct),
                )

        created_sidecars.append(sidecar_path)
        new_cols_list[col_i] = replace(
            col_ref,
            ipc_path=sidecar_path,
            physical_name=physical_name,
            dtype=arrow_to_polars_type(target_arrow_type),
        )
        working_overlay = working_overlay.without_physical_edits(
            col_ref.col_id, snapshot.physical_row_count
        )

    affected_formula_edits: dict[str, dict[int, Any]] = {}
    for c in target_cols:
        fmap = cur_formulas.get(c.col_id)
        if not fmap:
            continue
        hit_pids = {
            pid: None
            for pid in fmap
            if (pid >= start_row if direction == "up" else pid < stop_row)
        }
        if hit_pids:
            affected_formula_edits[c.col_id] = hit_pids
    cleaned_formulas = (
        drop_formulas_for_edits(cur_formulas, affected_formula_edits)
        if affected_formula_edits
        else None
    )
    return (
        tuple(new_cols_list),
        working_overlay,
        cleaned_formulas if cleaned_formulas is not None else cur_formulas,
        desc,
    )


def _shift_vertical_filtered_streaming(
    snapshot: TableSnapshot,
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    sel_col_indices: list[int],
    target_cols: list[ColumnRef],
    start_row: int,
    stop_row: int,
    direction: Literal["up", "down"],
    row_ids_path: Path,
    temp_store: TempStore,
    desc: str,
    created_sidecars: list[Path],
    cancel: CancelToken | None,
    progress: ProgressCallback,
) -> ShiftResult:
    """Single O(N) sidecar streaming vertical shift for filtered/sorted/inserted views."""
    n_rows = snapshot.visible_rows
    row_span = stop_row - start_row
    phys_count = snapshot.physical_row_count
    use_batch_cache = temp_store.memory_mode != "eco"
    span_start = start_row if direction == "up" else 0
    span_end = n_rows if direction == "up" else stop_row
    total_span = max(1, span_end - span_start)

    dst_kind = np.zeros(phys_count, dtype=np.uint8)  # 0=keep, 1=null, 2=copy
    dst_src_pid = np.zeros(phys_count, dtype=np.uint32)
    ins_dst_pairs: list[tuple[int, int | None]] = []
    ins_bit = np.uint32(INSERTED_ROW_BIT)
    phys_lim = np.uint32(phys_count)

    pos = span_start
    while pos < span_end:
        if cancel is not None:
            cancel.raise_if_cancelled()
        chunk_len = min(BATCH_SIZE, span_end - pos)
        dst_arr = read_row_ids_slice_numpy(
            row_ids_path, pos, chunk_len, temp_store, use_cache=use_batch_cache
        )
        if direction == "up":
            valid_src = max(0, min(chunk_len, (n_rows - row_span) - pos))
            if valid_src > 0:
                src_arr = read_row_ids_slice_numpy(
                    row_ids_path,
                    pos + row_span,
                    valid_src,
                    temp_store,
                    use_cache=use_batch_cache,
                )
                d_copy = dst_arr[:valid_src]
                p_mask = d_copy < phys_lim
                if np.any(p_mask):
                    p_dst = d_copy[p_mask]
                    dst_kind[p_dst] = 2
                    dst_src_pid[p_dst] = src_arr[p_mask]
                ins_mask = d_copy >= ins_bit
                if np.any(ins_mask):
                    for d_i, s_i in zip(
                        d_copy[ins_mask].tolist(),
                        src_arr[ins_mask].tolist(),
                        strict=True,
                    ):
                        ins_dst_pairs.append((int(d_i), int(s_i)))
            if valid_src < chunk_len:
                d_null = dst_arr[valid_src:]
                p_mask = d_null < phys_lim
                if np.any(p_mask):
                    dst_kind[d_null[p_mask]] = 1
                ins_mask = d_null >= ins_bit
                if np.any(ins_mask):
                    for d_i in d_null[ins_mask].tolist():
                        ins_dst_pairs.append((int(d_i), None))
        else:
            null_prefix = max(0, min(chunk_len, row_span - pos))
            src_len = chunk_len - null_prefix
            if null_prefix > 0:
                d_null = dst_arr[:null_prefix]
                p_mask = d_null < phys_lim
                if np.any(p_mask):
                    dst_kind[d_null[p_mask]] = 1
                ins_mask = d_null >= ins_bit
                if np.any(ins_mask):
                    for d_i in d_null[ins_mask].tolist():
                        ins_dst_pairs.append((int(d_i), None))
            if src_len > 0:
                src_arr = read_row_ids_slice_numpy(
                    row_ids_path,
                    pos + null_prefix - row_span,
                    src_len,
                    temp_store,
                    use_cache=use_batch_cache,
                )
                d_copy = dst_arr[null_prefix:]
                p_mask = d_copy < phys_lim
                if np.any(p_mask):
                    p_dst = d_copy[p_mask]
                    dst_kind[p_dst] = 2
                    dst_src_pid[p_dst] = src_arr[p_mask]
                ins_mask = d_copy >= ins_bit
                if np.any(ins_mask):
                    for d_i, s_i in zip(
                        d_copy[ins_mask].tolist(),
                        src_arr[ins_mask].tolist(),
                        strict=True,
                    ):
                        ins_dst_pairs.append((int(d_i), int(s_i)))
        pos += chunk_len
        pct = min(20, int(((pos - span_start) * 20) // total_span))
        progress(pct, t("engine.csv_engine.shifting_cells_pct", pct=pct))

    num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE
    col_meta: list[
        tuple[
            int,
            ColumnRef,
            str,
            pa.DataType,
            pa.Schema,
            Path,
            ManagedIpcWriter,
            dict[int, list[tuple[int, Any]]],
        ]
    ] = []
    open_writers: list[ManagedIpcWriter] = []
    # Group target columns by ipc_path for single-read batch-outer I/O
    ipc_groups: dict[Path, list[tuple[int, ColumnRef]]] = {}
    for t_pos, col_i in enumerate(sel_col_indices):
        c_ref = snapshot.columns[col_i]
        if c_ref.ipc_path is not None:
            ipc_groups.setdefault(c_ref.ipc_path, []).append((t_pos, c_ref))

    try:
        for col_i in sel_col_indices:
            c_ref = snapshot.columns[col_i]
            col_edits = cur_overlay.get(c_ref.col_id) or {}
            edits_by_b: dict[int, list[tuple[int, Any]]] = {}
            for pid, val in col_edits.items():
                if 0 <= pid < phys_count:
                    edits_by_b.setdefault(pid // BATCH_SIZE, []).append((pid % BATCH_SIZE, val))
            base_t = polars_to_arrow_type(c_ref.dtype)
            tgt_type = to_sidecar_arrow_type(
                guard_int64_to_float64_precision(
                    c_ref,
                    base_t,
                    resolve_target_arrow_type(
                        base_t,
                        col_edits.values() if col_edits else [None],
                    ),
                    temp_store,
                    cancel=cancel,
                )
            )
            phys_name = c_ref.physical_name or c_ref.col_id
            schema = pa.schema([pa.field(phys_name, tgt_type)])
            sc_path = temp_store.next_path(prefix="sidecar", suffix=".arrow")
            writer = temp_store.create_writer(sc_path, schema)
            open_writers.append(writer)
            created_sidecars.append(sc_path)
            col_meta.append(
                (col_i, c_ref, phys_name, tgt_type, schema, sc_path, writer, edits_by_b)
            )

        group_readers = {p: temp_store.open_reader(p) for p in ipc_groups}

        for b_idx in range(num_batches):
            if cancel is not None:
                cancel.raise_if_cancelled()
            b_start = b_idx * BATCH_SIZE
            b_len = min(BATCH_SIZE, phys_count - b_start)
            b_end = b_start + b_len
            sub_kind = dst_kind[b_start:b_end]
            copy_offs = np.flatnonzero(sub_kind == 2)
            null_offs = np.flatnonzero(sub_kind == 1)

            src_data_batch: dict[str, list[Any]] = {}
            if copy_offs.size > 0:
                needed_pids = dst_src_pid[b_start + copy_offs].tolist()
                src_data_batch = read_columns_for_physical_ids(
                    target_cols,
                    needed_pids,
                    temp_store,
                    overlay=cur_overlay,
                    use_cache=use_batch_cache,
                )

            base_arrays: list[pa.Array | None] = [None] * len(col_meta)
            for g_path, g_entries in ipc_groups.items():
                reader = group_readers[g_path]
                if b_idx >= reader.num_record_batches:
                    continue
                req_names: list[str] = []
                req_positions: list[int] = []
                for t_pos, c_ref in g_entries:
                    if reader.schema.get_field_index(c_ref.physical_name) >= 0:
                        req_names.append(c_ref.physical_name)
                        req_positions.append(t_pos)
                if req_names:
                    arrs = temp_store.get_columns_batch(
                        g_path, b_idx, req_names, use_cache=use_batch_cache
                    )
                    for t_pos, arr in zip(req_positions, arrs, strict=True):
                        base_arrays[t_pos] = arr.slice(0, b_len) if len(arr) > b_len else arr

            for t_pos, (
                _col_i,
                c_ref,
                _phys_name,
                tgt_type,
                schema,
                _sc_path,
                writer,
                edits_by_b,
            ) in enumerate(col_meta):
                b_edits = edits_by_b.get(b_idx)
                base_arr = base_arrays[t_pos]
                if (
                    copy_offs.size == 0
                    and null_offs.size == 0
                    and not b_edits
                    and base_arr is not None
                    and len(base_arr) == b_len
                ):
                    out_arr = cast_arrow_array_lossless(base_arr, tgt_type)
                    writer.write_batch(pa.RecordBatch.from_arrays([out_arr], schema=schema))
                    continue

                if base_arr is not None:
                    values = base_arr.to_pylist()
                    if len(values) < b_len:
                        values.extend([None] * (b_len - len(values)))
                    if base_arr.type != tgt_type:
                        values = [coerce_for_arrow(v, tgt_type) for v in values]
                else:
                    values = [None] * b_len

                if b_edits:
                    for off, val in b_edits:
                        if 0 <= off < b_len:
                            values[off] = coerce_for_arrow(val, tgt_type)
                for off in null_offs.tolist():
                    values[off] = None
                if copy_offs.size > 0:
                    copied_vals = src_data_batch[c_ref.col_id]
                    for off, cval in zip(copy_offs.tolist(), copied_vals, strict=True):
                        values[off] = coerce_for_arrow(cval, tgt_type)

                writer.write_batch(
                    pa.RecordBatch.from_arrays([pa.array(values, type=tgt_type)], schema=schema)
                )

            pct = 20 + min(79, int(((b_idx + 1) * 79) // max(num_batches, 1)))
            progress(pct, t("engine.csv_engine.shifting_cells_pct", pct=pct))
    except BaseException:
        for w in open_writers:
            try:
                w.abort()
            except Exception:
                pass
        raise
    else:
        for w in open_writers:
            w.close()

    new_cols_list = list(snapshot.columns)
    working_overlay = cur_overlay
    for col_i, c_ref, phys_name, tgt_type, _schema, sc_path, _w, _eb in col_meta:
        new_cols_list[col_i] = replace(
            c_ref,
            ipc_path=sc_path,
            physical_name=phys_name,
            dtype=arrow_to_polars_type(tgt_type),
        )
        working_overlay = working_overlay.without_physical_edits(c_ref.col_id, phys_count)

    if ins_dst_pairs:
        src_pids_needed = [s for _d, s in ins_dst_pairs if s is not None]
        ins_src_data = (
            read_columns_for_physical_ids(
                target_cols, src_pids_needed, temp_store, overlay=cur_overlay
            )
            if src_pids_needed
            else {c.col_id: [] for c in target_cols}
        )
        ins_edits: dict[str, dict[int, Any]] = {c.col_id: {} for c in target_cols}
        s_cursor = 0
        for d_pid, s_pid in ins_dst_pairs:
            if s_pid is None:
                for col in target_cols:
                    ins_edits[col.col_id][d_pid] = None
            else:
                for col in target_cols:
                    ins_edits[col.col_id][d_pid] = ins_src_data[col.col_id][s_cursor]
                s_cursor += 1
        working_overlay = working_overlay.with_edits(ins_edits)

    ins_dst_set = {d_pid for d_pid, _s_pid in ins_dst_pairs}
    affected_formula_edits: dict[str, dict[int, Any]] = {}
    for c in target_cols:
        fmap = cur_formulas.get(c.col_id)
        if not fmap:
            continue
        hit_pids = {
            pid: None
            for pid in fmap
            if (0 <= pid < phys_count and int(dst_kind[pid]) != 0) or (pid in ins_dst_set)
        }
        if hit_pids:
            affected_formula_edits[c.col_id] = hit_pids
    cleaned_formulas = (
        drop_formulas_for_edits(cur_formulas, affected_formula_edits)
        if affected_formula_edits
        else None
    )
    return (
        tuple(new_cols_list),
        working_overlay,
        cleaned_formulas if cleaned_formulas is not None else cur_formulas,
        desc,
    )


def _shift_vertical_filtered_small_overlay(
    snapshot: TableSnapshot,
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    target_cols: list[ColumnRef],
    start_row: int,
    stop_row: int,
    direction: Literal["up", "down"],
    row_ids_path: Path,
    temp_store: TempStore,
    desc: str,
    created_sidecars: list[Path],
    cancel: CancelToken | None,
    progress: ProgressCallback,
    *,
    overlay_promotion_threshold: int,
    global_limit: int,
    promote_fn: PromoteColumnsFn,
) -> ShiftResult:
    """Chunked overlay vertical shift for small filtered/sorted/inserted views."""
    n_rows = snapshot.visible_rows
    row_span = stop_row - start_row
    span_start = start_row if direction == "up" else 0
    span_end = n_rows if direction == "up" else stop_row
    total_span = max(1, span_end - span_start)

    working_overlay = cur_overlay
    new_cols_tuple = snapshot.columns
    affected_formula_edits: dict[str, dict[int, Any]] = {}
    pos = span_start
    while pos < span_end:
        if cancel is not None:
            cancel.raise_if_cancelled()
        chunk_len = min(BATCH_SIZE, span_end - pos)
        dst_pids = read_row_ids_slice(row_ids_path, pos, chunk_len, temp_store)
        chunk_edits: dict[str, dict[int, Any]] = {c.col_id: {} for c in target_cols}
        if direction == "up":
            valid_src = max(0, min(chunk_len, (n_rows - row_span) - pos))
            if valid_src > 0:
                src_pids = read_row_ids_slice(
                    row_ids_path, pos + row_span, valid_src, temp_store
                )
                src_data = read_columns_for_physical_ids(
                    target_cols, src_pids, temp_store, overlay=cur_overlay
                )
            else:
                src_data = {c.col_id: [] for c in target_cols}
            for col in target_cols:
                vals = src_data[col.col_id]
                fmap = cur_formulas.get(col.col_id)
                for i, pid in enumerate(dst_pids):
                    chunk_edits[col.col_id][pid] = vals[i] if i < valid_src else None
                    if fmap and pid in fmap:
                        affected_formula_edits.setdefault(col.col_id, {})[pid] = None
        else:
            null_prefix = max(0, min(chunk_len, row_span - pos))
            src_len = chunk_len - null_prefix
            if src_len > 0:
                src_pids = read_row_ids_slice(
                    row_ids_path,
                    pos + null_prefix - row_span,
                    src_len,
                    temp_store,
                )
                src_data = read_columns_for_physical_ids(
                    target_cols, src_pids, temp_store, overlay=cur_overlay
                )
            else:
                src_data = {c.col_id: [] for c in target_cols}
            for col in target_cols:
                vals = src_data[col.col_id]
                fmap = cur_formulas.get(col.col_id)
                for i, pid in enumerate(dst_pids):
                    chunk_edits[col.col_id][pid] = (
                        None if i < null_prefix else vals[i - null_prefix]
                    )
                    if fmap and pid in fmap:
                        affected_formula_edits.setdefault(col.col_id, {})[pid] = None

        working_overlay = working_overlay.with_edits(chunk_edits)
        pos += chunk_len
        pct = min(90, int(((pos - span_start) * 90) // total_span))
        progress(pct, t("engine.csv_engine.shifting_cells_pct", pct=pct))

    if working_overlay.columns_exceeding(
        overlay_promotion_threshold,
        physical_row_count=snapshot.physical_row_count,
        global_threshold=global_limit,
    ):
        pre_p = {c.ipc_path for c in new_cols_tuple if c.ipc_path is not None}
        new_cols_tuple, working_overlay = promote_fn(
            columns=new_cols_tuple,
            physical_row_count=snapshot.physical_row_count,
            overlay=working_overlay,
            temp_store=temp_store,
            cancel=cancel,
            progress=progress,
        )
        for c in new_cols_tuple:
            if c.ipc_path is not None and c.ipc_path not in pre_p:
                created_sidecars.append(c.ipc_path)

    cleaned_formulas = (
        drop_formulas_for_edits(cur_formulas, affected_formula_edits)
        if affected_formula_edits
        else None
    )
    return (
        new_cols_tuple,
        working_overlay,
        cleaned_formulas if cleaned_formulas is not None else cur_formulas,
        desc,
    )


# ---------------------------------------------------------------------------
# Horizontal shift strategies (left / right — affects only rows in row_slice)
# ---------------------------------------------------------------------------


def _shift_horizontal_streaming(
    snapshot: TableSnapshot,
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    start_row: int,
    stop_row: int,
    affected_col_indices: list[int],
    read_col_indices: list[int],
    src_col_map: dict[int, int | None],
    temp_store: TempStore,
    desc: str,
    created_sidecars: list[Path],
    cancel: CancelToken | None,
    progress: ProgressCallback,
) -> ShiftResult:
    """Single O(N) batch-outer sidecar stream for horizontal shifts."""
    phys_count = snapshot.physical_row_count
    read_cols = [snapshot.columns[i] for i in read_col_indices]
    affected_cols = [snapshot.columns[i] for i in affected_col_indices]
    use_batch_cache = temp_store.memory_mode != "eco"

    contig, pmask, ins_pids = build_selection_mask(
        snapshot, start_row, stop_row, 1, temp_store, cancel=cancel
    )
    num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE
    all_needed_indices = sorted(set(affected_col_indices) | set(read_col_indices))
    all_needed_cols = tuple(snapshot.columns[i] for i in all_needed_indices)

    sc_paths: dict[int, Path] = {}
    sc_writers: dict[int, ManagedIpcWriter | None] = {}
    sc_schemas: dict[int, pa.Schema | None] = {}
    sc_types: dict[int, pa.DataType] = {}
    sc_phys_names: dict[int, str] = {}
    for dst_idx in affected_col_indices:
        dst_ref = snapshot.columns[dst_idx]
        p = temp_store.next_path(prefix="sidecar", suffix=".arrow")
        sc_paths[dst_idx] = p
        sc_writers[dst_idx] = None
        sc_schemas[dst_idx] = None
        sc_types[dst_idx] = pa.large_string()
        sc_phys_names[dst_idx] = dst_ref.physical_name or dst_ref.col_id
        created_sidecars.append(p)

    try:
        for b_idx in range(num_batches):
            if cancel is not None:
                cancel.raise_if_cancelled()
            b_start = b_idx * BATCH_SIZE
            b_len = min(BATCH_SIZE, phys_count - b_start)
            b_end = b_start + b_len

            if contig is not None:
                no_ov = contig[1] <= b_start or contig[0] >= b_end
                full_ov = contig[0] <= b_start and contig[1] >= b_end
                sub_mask: np.ndarray | None = None
                if not no_ov and not full_ov:
                    sub_mask = np.zeros(b_len, dtype=np.bool_)
                    sub_mask[
                        max(b_start, contig[0]) - b_start : min(b_end, contig[1]) - b_start
                    ] = True
            else:
                assert pmask is not None
                sub_mask = pmask[b_start:b_end]
                hits = int(np.count_nonzero(sub_mask))
                no_ov = hits == 0
                full_ov = hits == b_len

            batch_cols = (
                tuple(affected_cols)
                if no_ov
                else (tuple(read_cols) if full_ov else all_needed_cols)
            )
            df = (
                read_columns_as_polars_frame(
                    batch_cols,
                    range(b_start, b_end),
                    temp_store,
                    overlay=cur_overlay,
                    use_cache=use_batch_cache,
                )
                if batch_cols
                else pl.DataFrame()
            )
            mask_s = (
                pl.Series("_m", sub_mask)
                if (sub_mask is not None and not no_ov and not full_ov)
                else None
            )

            for dst_idx in affected_col_indices:
                dst_ref = snapshot.columns[dst_idx]
                src_idx = src_col_map[dst_idx]
                out_series: pl.Series | None = None
                out_vals: list[Any] | None = None

                if no_ov:
                    out_series = df[dst_ref.col_id]
                elif full_ov:
                    if src_idx is None:
                        out_series = pl.repeat(None, b_len, dtype=dst_ref.dtype, eager=True)
                    else:
                        out_series = df[snapshot.columns[src_idx].col_id]
                else:
                    assert mask_s is not None and sub_mask is not None
                    dst_s = df[dst_ref.col_id]
                    if src_idx is None:
                        out_series = (
                            pl.DataFrame({"m": mask_s, "d": dst_s})
                            .select(
                                pl.when(pl.col("m"))
                                .then(pl.lit(None, dtype=dst_s.dtype))
                                .otherwise(pl.col("d"))
                                .alias("o")
                            )["o"]
                        )
                    else:
                        src_s = df[snapshot.columns[src_idx].col_id]
                        if dst_s.dtype == src_s.dtype:
                            out_series = (
                                pl.DataFrame({"m": mask_s, "d": dst_s, "s": src_s})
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
                            out_vals = d_list

                h_writer = sc_writers[dst_idx]
                p_name = sc_phys_names[dst_idx]
                cur_path = sc_paths[dst_idx]
                if out_series is not None:
                    if h_writer is None:
                        tgt_t = infer_arrow_type_from_series(out_series)
                        sc_types[dst_idx] = tgt_t
                        sc_schemas[dst_idx] = pa.schema([pa.field(p_name, tgt_t)])
                        h_writer = temp_store.create_writer(cur_path, sc_schemas[dst_idx])
                        sc_writers[dst_idx] = h_writer
                    cur_schema = sc_schemas[dst_idx]
                    assert cur_schema is not None
                    new_p, new_s, new_w, new_t = safe_series_to_sidecar_batch(
                        out_series,
                        p_name,
                        cur_path,
                        cur_schema,
                        h_writer,
                        sc_types[dst_idx],
                        temp_store,
                        cancel=cancel,
                    )
                else:
                    assert out_vals is not None
                    if h_writer is None:
                        tgt_t = to_sidecar_arrow_type(
                            resolve_target_arrow_type(
                                polars_to_arrow_type(dst_ref.dtype), out_vals
                            )
                        )
                        sc_types[dst_idx] = tgt_t
                        sc_schemas[dst_idx] = pa.schema([pa.field(p_name, tgt_t)])
                        h_writer = temp_store.create_writer(cur_path, sc_schemas[dst_idx])
                        sc_writers[dst_idx] = h_writer
                    cur_schema = sc_schemas[dst_idx]
                    assert cur_schema is not None
                    new_p, new_s, new_w, new_t = safe_values_to_sidecar_batch(
                        out_vals,
                        p_name,
                        cur_path,
                        cur_schema,
                        h_writer,
                        sc_types[dst_idx],
                        temp_store,
                        cancel=cancel,
                    )
                if new_p != cur_path:
                    created_sidecars.append(new_p)
                sc_paths[dst_idx] = new_p
                sc_schemas[dst_idx] = new_s
                sc_writers[dst_idx] = new_w
                sc_types[dst_idx] = new_t

            pct = min(99, int(((b_idx + 1) * 100) // max(num_batches, 1)))
            progress(pct, t("engine.csv_engine.shifting_cells_pct", pct=pct))
    except BaseException:
        for hw in sc_writers.values():
            if hw is not None:
                try:
                    hw.abort()
                except Exception:
                    pass
        raise
    else:
        for hw in sc_writers.values():
            if hw is not None:
                hw.close()

    new_cols_list = list(snapshot.columns)
    working_overlay = cur_overlay
    for dst_idx in affected_col_indices:
        dst_ref = snapshot.columns[dst_idx]
        new_cols_list[dst_idx] = replace(
            dst_ref,
            ipc_path=sc_paths[dst_idx],
            physical_name=sc_phys_names[dst_idx],
            dtype=arrow_to_polars_type(sc_types[dst_idx]),
        )
        working_overlay = working_overlay.without_physical_edits(dst_ref.col_id, phys_count)

    if ins_pids:
        ins_src = (
            read_columns_for_physical_ids(read_cols, ins_pids, temp_store, overlay=cur_overlay)
            if read_cols
            else {}
        )
        ins_edits_h: dict[str, dict[int, Any]] = {}
        for dst_idx in affected_col_indices:
            dst_cid = snapshot.columns[dst_idx].col_id
            src_idx = src_col_map[dst_idx]
            if src_idx is None:
                ins_edits_h[dst_cid] = {pid: None for pid in ins_pids}
            else:
                s_vals = ins_src[snapshot.columns[src_idx].col_id]
                ins_edits_h[dst_cid] = dict(zip(ins_pids, s_vals, strict=True))
        working_overlay = working_overlay.with_edits(ins_edits_h)

    ins_pid_set = set(ins_pids)
    affected_formula_edits: dict[str, dict[int, Any]] = {}
    for dst_idx in affected_col_indices:
        dst_cid = snapshot.columns[dst_idx].col_id
        fmap = cur_formulas.get(dst_cid)
        if not fmap:
            continue
        hit_pids: dict[int, Any] = {}
        for pid in fmap:
            if pid in ins_pid_set:
                hit_pids[pid] = None
            elif 0 <= pid < phys_count:
                if contig is not None:
                    if contig[0] <= pid < contig[1]:
                        hit_pids[pid] = None
                elif pmask is not None and bool(pmask[pid]):
                    hit_pids[pid] = None
        if hit_pids:
            affected_formula_edits[dst_cid] = hit_pids
    cleaned_formulas = (
        drop_formulas_for_edits(cur_formulas, affected_formula_edits)
        if affected_formula_edits
        else None
    )
    return (
        tuple(new_cols_list),
        working_overlay,
        cleaned_formulas if cleaned_formulas is not None else cur_formulas,
        desc,
    )


def _shift_horizontal_small_overlay(
    snapshot: TableSnapshot,
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    start_row: int,
    stop_row: int,
    affected_col_indices: list[int],
    read_cols: list[ColumnRef],
    src_col_map: dict[int, int | None],
    row_ids_path: Path | None,
    temp_store: TempStore,
    desc: str,
    created_sidecars: list[Path],
    cancel: CancelToken | None,
    progress: ProgressCallback,
    *,
    overlay_promotion_threshold: int,
    global_limit: int,
    promote_fn: PromoteColumnsFn,
) -> ShiftResult:
    """Chunked overlay path for small horizontal shifts."""
    row_span = stop_row - start_row
    working_overlay = cur_overlay
    new_cols_tuple = snapshot.columns
    affected_formula_edits: dict[str, dict[int, Any]] = {}
    pos = start_row
    while pos < stop_row:
        if cancel is not None:
            cancel.raise_if_cancelled()
        chunk_len = min(BATCH_SIZE, stop_row - pos)
        chunk_pids: Sequence[int] = (
            read_row_ids_slice(row_ids_path, pos, chunk_len, temp_store)
            if row_ids_path is not None
            else range(pos, pos + chunk_len)
        )
        src_data = (
            read_columns_for_physical_ids(read_cols, chunk_pids, temp_store, overlay=cur_overlay)
            if read_cols
            else {}
        )
        chunk_edits: dict[str, dict[int, Any]] = {}
        for dst_idx in affected_col_indices:
            dst_cid = snapshot.columns[dst_idx].col_id
            src_idx = src_col_map[dst_idx]
            if src_idx is None:
                chunk_edits[dst_cid] = {pid: None for pid in chunk_pids}
            else:
                src_vals = src_data[snapshot.columns[src_idx].col_id]
                chunk_edits[dst_cid] = {pid: src_vals[i] for i, pid in enumerate(chunk_pids)}
            fmap = cur_formulas.get(dst_cid)
            if fmap:
                for pid in chunk_pids:
                    if pid in fmap:
                        affected_formula_edits.setdefault(dst_cid, {})[pid] = None

        working_overlay = working_overlay.with_edits(chunk_edits)
        pos += chunk_len
        pct = min(90, int(((pos - start_row) * 90) // max(1, row_span)))
        progress(pct, t("engine.csv_engine.shifting_cells_pct", pct=pct))

    if working_overlay.columns_exceeding(
        overlay_promotion_threshold,
        physical_row_count=snapshot.physical_row_count,
        global_threshold=global_limit,
    ):
        pre_p = {c.ipc_path for c in new_cols_tuple if c.ipc_path is not None}
        new_cols_tuple, working_overlay = promote_fn(
            columns=new_cols_tuple,
            physical_row_count=snapshot.physical_row_count,
            overlay=working_overlay,
            temp_store=temp_store,
            cancel=cancel,
            progress=progress,
        )
        for c in new_cols_tuple:
            if c.ipc_path is not None and c.ipc_path not in pre_p:
                created_sidecars.append(c.ipc_path)

    cleaned_formulas = (
        drop_formulas_for_edits(cur_formulas, affected_formula_edits)
        if affected_formula_edits
        else None
    )
    return (
        new_cols_tuple,
        working_overlay,
        cleaned_formulas if cleaned_formulas is not None else cur_formulas,
        desc,
    )


# ---------------------------------------------------------------------------
# Public dispatcher
# ---------------------------------------------------------------------------


def delete_cells_shift_op(
    snapshot: TableSnapshot,
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    row_slice: slice,
    col_ids: Sequence[str],
    direction: Literal["up", "down", "left", "right"],
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    *,
    overlay_promotion_threshold: int = OVERLAY_PROMOTION_THRESHOLD,
    promote_fn: PromoteColumnsFn = promote_oversized_columns,
) -> ShiftResult | None:
    """Delete cells in `(row_slice, col_ids)` and shift neighboring cells in `direction`."""
    if row_slice.step not in (None, 1):
        raise ValueError(
            f"delete_cells_shift requires a contiguous slice (step=1), got step={row_slice.step!r}"
        )
    n_rows = snapshot.visible_rows
    n_cols = len(snapshot.columns)
    if n_rows <= 0 or n_cols <= 0:
        return None

    start_row, stop_row, step = row_slice.indices(n_rows)
    if step != 1:
        raise ValueError(
            f"delete_cells_shift requires a contiguous slice (step=1), got step={step}"
        )
    if start_row >= stop_row:
        return None
    row_span = stop_row - start_row

    col_idx_by_id = {c.col_id: idx for idx, c in enumerate(snapshot.columns)}
    sel_col_indices = sorted({col_idx_by_id[cid] for cid in col_ids if cid in col_idx_by_id})
    if not sel_col_indices:
        return None

    row_ids_path = active_row_ids_path(snapshot)
    is_identity_rows = row_ids_path is None and n_rows == snapshot.physical_row_count
    dir_labels = {
        "up": t("engine.csv_engine.delete_cells_dir_up"),
        "down": t("engine.csv_engine.delete_cells_dir_down"),
        "left": t("engine.csv_engine.delete_cells_dir_left"),
        "right": t("engine.csv_engine.delete_cells_dir_right"),
    }
    desc = t("engine.csv_engine.delete_cells_desc", dir=dir_labels[direction])
    orig_col_paths = {c.ipc_path for c in snapshot.columns if c.ipc_path is not None}
    created_sidecars: list[Path] = []

    try:
        if direction in ("up", "down"):
            target_cols = [snapshot.columns[i] for i in sel_col_indices]
            affected_rows = (n_rows - start_row) if direction == "up" else stop_row
            est_cells = affected_rows * len(target_cols)

            if est_cells <= min(20_000, overlay_promotion_threshold):
                return _shift_vertical_small_overlay(
                    snapshot,
                    cur_overlay,
                    cur_formulas,
                    target_cols,
                    start_row,
                    stop_row,
                    direction,
                    row_ids_path,
                    temp_store,
                    desc,
                    orig_col_paths,
                    created_sidecars,
                    cancel,
                    progress,
                    overlay_promotion_threshold=overlay_promotion_threshold,
                    promote_fn=promote_fn,
                )

            if is_identity_rows:
                return _shift_vertical_identity_streaming(
                    snapshot,
                    cur_overlay,
                    cur_formulas,
                    sel_col_indices,
                    target_cols,
                    start_row,
                    stop_row,
                    direction,
                    temp_store,
                    desc,
                    created_sidecars,
                    cancel,
                    progress,
                )

            assert row_ids_path is not None
            phys_count = snapshot.physical_row_count
            global_limit = global_overlay_limit_for_mode(temp_store.memory_mode)
            needs_stream = phys_count > 0 and (
                any(
                    affected_rows + cur_overlay.col_edit_count(c.col_id)
                    > overlay_promotion_threshold
                    for c in target_cols
                )
                or cur_overlay.total_edit_count() + est_cells > global_limit
            )
            if needs_stream:
                return _shift_vertical_filtered_streaming(
                    snapshot,
                    cur_overlay,
                    cur_formulas,
                    sel_col_indices,
                    target_cols,
                    start_row,
                    stop_row,
                    direction,
                    row_ids_path,
                    temp_store,
                    desc,
                    created_sidecars,
                    cancel,
                    progress,
                )

            return _shift_vertical_filtered_small_overlay(
                snapshot,
                cur_overlay,
                cur_formulas,
                target_cols,
                start_row,
                stop_row,
                direction,
                row_ids_path,
                temp_store,
                desc,
                created_sidecars,
                cancel,
                progress,
                overlay_promotion_threshold=overlay_promotion_threshold,
                global_limit=global_limit,
                promote_fn=promote_fn,
            )

        # Horizontal shift: left / right (affects only rows in row_slice).
        # Never touch or shift unselected/hidden intermediate columns between left_idx..right_idx.
        sel_set = set(sel_col_indices)
        left_idx = sel_col_indices[0]
        right_idx = sel_col_indices[-1]
        gap_cols = {i for i in range(left_idx, right_idx + 1) if i not in sel_set}

        if direction == "left":
            affected_col_indices = [i for i in range(left_idx, n_cols) if i not in gap_cols]
            survivors = [i for i in affected_col_indices if i not in sel_set]
            src_col_map: dict[int, int | None] = {
                dst: (survivors[k] if k < len(survivors) else None)
                for k, dst in enumerate(affected_col_indices)
            }
        else:
            affected_col_indices = [i for i in range(0, right_idx + 1) if i not in gap_cols]
            survivors = [i for i in affected_col_indices if i not in sel_set]
            pad = len(affected_col_indices) - len(survivors)
            src_col_map = {
                dst: (survivors[k - pad] if k >= pad else None)
                for k, dst in enumerate(affected_col_indices)
            }

        read_col_indices = sorted({s for s in src_col_map.values() if s is not None})
        read_cols = [snapshot.columns[i] for i in read_col_indices]
        affected_cols = [snapshot.columns[i] for i in affected_col_indices]
        phys_count = snapshot.physical_row_count
        global_limit = global_overlay_limit_for_mode(temp_store.memory_mode)
        needs_h_stream = phys_count > 0 and (
            any(
                row_span + cur_overlay.col_edit_count(c.col_id) > overlay_promotion_threshold
                for c in affected_cols
            )
            or cur_overlay.total_edit_count() + row_span * len(affected_cols) > global_limit
        )

        if needs_h_stream:
            return _shift_horizontal_streaming(
                snapshot,
                cur_overlay,
                cur_formulas,
                start_row,
                stop_row,
                affected_col_indices,
                read_col_indices,
                src_col_map,
                temp_store,
                desc,
                created_sidecars,
                cancel,
                progress,
            )

        return _shift_horizontal_small_overlay(
            snapshot,
            cur_overlay,
            cur_formulas,
            start_row,
            stop_row,
            affected_col_indices,
            read_cols,
            src_col_map,
            row_ids_path,
            temp_store,
            desc,
            created_sidecars,
            cancel,
            progress,
            overlay_promotion_threshold=overlay_promotion_threshold,
            global_limit=global_limit,
            promote_fn=promote_fn,
        )
    except BaseException:
        for p in created_sidecars:
            temp_store.remove_file(p)
        raise
