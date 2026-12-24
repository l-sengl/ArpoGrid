"""Internal cell editing, TSV clipboard paste, row insert/delete, and cell shift operations.

Extracted from `csv_engine.py` in Phase 33 to keep `CsvEngine` a thin, readable facade.
No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

import csv
import io
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa

from csv_editor.engine._arrow_utils import (
    active_row_ids_path,
    arrow_to_polars_type,
    coerce_for_arrow,
    drop_formulas_for_columns,
    drop_formulas_for_edits,
    insert_into_row_ids,
    iter_row_id_chunks,
    materialize_extra_rows,
    polars_to_arrow_type,
    resolve_target_arrow_type,
    resolve_visual_rows,
    write_row_id_chunks,
)
from csv_editor.engine._autofill import fill_selection_on_snapshot
from csv_editor.engine._columns import materialize_extra_columns
from csv_editor.engine.exporter import (
    read_columns_for_physical_ids,
    read_row_ids_slice,
)
from csv_editor.engine.formulas import evaluate_calc_formula
from csv_editor.engine.numbers import coerce_value_for_column_dtype
from csv_editor.engine.overlay import (
    EditOverlay,
    global_overlay_limit_for_mode,
    promote_oversized_columns,
)
from csv_editor.engine.recipe import RecipeStep
from csv_editor.engine.temp_store import TempStore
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

# Windows-safe CSV field size limit (C long is 32-bit on 64-bit Windows).
csv.field_size_limit(min(sys.maxsize, 2_147_483_647))


# ---------------------------------------------------------------------------
# Cell Edits & Phantom Grid Materialization
# ---------------------------------------------------------------------------


def set_cells_op(
    snapshot: TableSnapshot,
    edits: list[tuple[int, str, Any]],
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    temp_store: TempStore,
    description: str = "Zellen bearbeiten",
) -> tuple[tuple[ColumnRef, ...], EditOverlay, dict[str, dict[int, str]], str] | None:
    """Apply cell edits given as `(visual_row, col_id, value_or_formula)` tuples."""
    if not edits:
        return None

    col_dtype_map = {c.col_id: c.dtype for c in snapshot.columns}
    valid_col_ids = set(col_dtype_map)
    visual_rows: list[int] = []
    for vrow, col_id, _val in edits:
        if col_id not in valid_col_ids:
            raise KeyError(f"Unknown column id: {col_id!r}")
        if vrow < 0 or vrow >= snapshot.visible_rows:
            raise IndexError(
                f"Visual row {vrow} out of bounds for {snapshot.visible_rows} visible rows."
            )
        visual_rows.append(vrow)

    phys_ids = resolve_visual_rows(snapshot, visual_rows, temp_store)
    new_formulas: dict[str, dict[int, str]] | None = None

    edits_by_col: dict[str, dict[int, Any]] = {}
    for (_vrow, col_id, raw_val), pid in zip(edits, phys_ids, strict=True):
        if isinstance(raw_val, str) and raw_val.startswith("="):
            computed_val = evaluate_calc_formula(raw_val, snapshot, cur_overlay, temp_store)
            if new_formulas is None:
                new_formulas = {k: dict(v) for k, v in cur_formulas.items()}
            new_formulas.setdefault(col_id, {})[pid] = raw_val
            val = computed_val
        else:
            val = coerce_value_for_column_dtype(raw_val, col_dtype_map[col_id])
            if col_id in cur_formulas and pid in cur_formulas[col_id]:
                if new_formulas is None:
                    new_formulas = {k: dict(v) for k, v in cur_formulas.items()}
                new_formulas.get(col_id, {}).pop(pid, None)

        col_map = edits_by_col.get(col_id)
        if col_map is None:
            edits_by_col[col_id] = {pid: val}
        else:
            col_map[pid] = val

    new_overlay = cur_overlay.with_edits(edits_by_col)
    new_cols, new_overlay = promote_oversized_columns(
        columns=snapshot.columns,
        physical_row_count=snapshot.physical_row_count,
        overlay=new_overlay,
        temp_store=temp_store,
        threshold=OVERLAY_PROMOTION_THRESHOLD,
    )

    effective_desc = (
        t("engine.csv_engine.edit_cells") if description == "Zellen bearbeiten" else description
    )
    return (
        new_cols,
        new_overlay,
        new_formulas if new_formulas is not None else cur_formulas,
        effective_desc,
    )


def materialize_and_set_cells_op(
    snapshot: TableSnapshot,
    edits: Sequence[tuple[int, int, Any]],
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    temp_store: TempStore,
    reserve_inserted_row_ids: Callable[[int], np.ndarray],
    *,
    target_min_rows: int | None = None,
    target_min_cols: int | None = None,
    description: str = "Zellen bearbeiten",
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> (
    tuple[TableSnapshot, EditOverlay | None, dict[str, dict[int, str]], list[RecipeStep], bool]
    | None
):
    """Atomically materialize phantom columns/rows and write `(row, col_idx, value)` edits."""
    if cancel is not None:
        cancel.raise_if_cancelled()

    for vrow, col_idx, _val in edits:
        if vrow < 0:
            raise IndexError(f"Visual row must be >= 0, got {vrow}")
        if col_idx < 0:
            raise IndexError(f"Column index must be >= 0, got {col_idx}")

    max_edit_row = max((r for r, _, _ in edits), default=-1)
    max_edit_col = max((c for _, c, _ in edits), default=-1)
    needed_rows = max(
        snapshot.visible_rows,
        max_edit_row + 1,
        int(target_min_rows) if target_min_rows is not None else 0,
    )
    needed_cols = max(
        len(snapshot.columns),
        max_edit_col + 1,
        int(target_min_cols) if target_min_cols is not None else 0,
    )

    extra_cols = needed_cols - len(snapshot.columns)
    extra_rows = needed_rows - snapshot.visible_rows
    if not edits and extra_cols <= 0 and extra_rows <= 0:
        return None

    progress(0, t("engine.csv_engine.materializing_workspace"))
    cols, col_steps = materialize_extra_columns(snapshot, needed_cols)

    created_paths: list[Path] = []
    new_base_path, new_view_path, appended_pids = materialize_extra_rows(
        snapshot,
        extra_rows,
        temp_store,
        reserve_inserted_row_ids,
        cancel=cancel,
        progress=progress,
    )
    if new_base_path is not snapshot.base_row_ids_path and new_base_path is not None:
        created_paths.append(new_base_path)
    if new_view_path is not snapshot.view_row_ids_path and new_view_path is not None:
        created_paths.append(new_view_path)

    try:
        new_total_rows = snapshot.total_rows + max(0, extra_rows)
        new_visible_rows = snapshot.visible_rows + max(0, extra_rows)

        expanded_snap = replace(
            snapshot,
            columns=tuple(cols),
            base_row_ids_path=new_base_path,
            total_rows=new_total_rows,
            view_row_ids_path=new_view_path,
            visible_rows=new_visible_rows,
        )

        new_formulas: dict[str, dict[int, str]] | None = None

        existing_vrows = [r for r, _, _ in edits if r < snapshot.visible_rows]
        resolved_existing = (
            resolve_visual_rows(snapshot, existing_vrows, temp_store) if existing_vrows else []
        )
        existing_iter = iter(resolved_existing)

        edits_by_col: dict[str, dict[int, Any]] = {}
        for vrow, col_idx, raw_val in edits:
            if cancel is not None:
                cancel.raise_if_cancelled()
            pid = (
                next(existing_iter)
                if vrow < snapshot.visible_rows
                else appended_pids[vrow - snapshot.visible_rows]
            )
            col_ref = cols[col_idx]
            col_id = col_ref.col_id

            if isinstance(raw_val, str) and raw_val.startswith("="):
                computed_val = evaluate_calc_formula(
                    raw_val, expanded_snap, cur_overlay, temp_store
                )
                if new_formulas is None:
                    new_formulas = {k: dict(v) for k, v in cur_formulas.items()}
                new_formulas.setdefault(col_id, {})[pid] = raw_val
                val = computed_val
            else:
                val = coerce_value_for_column_dtype(raw_val, col_ref.dtype)
                if col_id in cur_formulas and pid in cur_formulas[col_id]:
                    if new_formulas is None:
                        new_formulas = {k: dict(v) for k, v in cur_formulas.items()}
                    new_formulas.get(col_id, {}).pop(pid, None)

            col_map = edits_by_col.get(col_id)
            if col_map is None:
                edits_by_col[col_id] = {pid: val}
            else:
                col_map[pid] = val

        new_overlay = cur_overlay.with_edits(edits_by_col) if edits_by_col else cur_overlay
        pre_promo_paths = {c.ipc_path for c in cols if c.ipc_path is not None}
        final_cols, new_overlay = promote_oversized_columns(
            columns=tuple(cols),
            physical_row_count=snapshot.physical_row_count,
            overlay=new_overlay,
            temp_store=temp_store,
            threshold=OVERLAY_PROMOTION_THRESHOLD,
            cancel=cancel,
            progress=progress,
        )
        for c in final_cols:
            if c.ipc_path is not None and c.ipc_path not in pre_promo_paths:
                created_paths.append(c.ipc_path)

        effective_desc = (
            t("engine.csv_engine.edit_cells") if description == "Zellen bearbeiten" else description
        )
        progress(100, t("engine.csv_engine.cells_updated"))
        needs_new_overlay_ver = bool(edits_by_col or new_formulas is not None)
        new_snap_template = replace(
            expanded_snap,
            description=effective_desc,
            columns=final_cols,
        )
        return (
            new_snap_template,
            new_overlay if needs_new_overlay_ver else None,
            new_formulas if new_formulas is not None else cur_formulas,
            col_steps,
            needs_new_overlay_ver,
        )
    except BaseException:
        for p in created_paths:
            temp_store.remove_file(p)
        raise


def materialize_and_fill_selection_op(
    snapshot: TableSnapshot,
    row_slice: slice,
    col_indices: Sequence[int],
    value_or_formula: str,
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    temp_store: TempStore,
    reserve_inserted_row_ids: Callable[[int], np.ndarray],
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> (
    tuple[TableSnapshot, EditOverlay | None, dict[str, dict[int, str]], list[RecipeStep], bool]
    | None
):
    """Atomically materialize phantom columns/rows and fill a rectangular selection."""
    unique_col_indices = sorted({c for c in col_indices if c >= 0})
    if not unique_col_indices:
        return None

    raw_start = 0 if row_slice.start is None else max(0, row_slice.start)
    raw_stop = snapshot.visible_rows if row_slice.stop is None else max(0, row_slice.stop)
    raw_step = 1 if row_slice.step is None else row_slice.step
    if raw_step <= 0 or raw_stop <= raw_start:
        return None

    # Clearing ("") must never materialize unused phantom cells
    if value_or_formula == "":
        real_col_ids = [
            snapshot.columns[c].col_id
            for c in unique_col_indices
            if c < len(snapshot.columns)
        ]
        clipped_stop = min(raw_stop, snapshot.visible_rows)
        if not real_col_ids or clipped_stop <= raw_start:
            return None
        fill_res = fill_selection_on_snapshot(
            snapshot=snapshot,
            row_slice=slice(raw_start, clipped_stop, raw_step),
            col_ids=real_col_ids,
            value_or_formula="",
            cur_overlay=cur_overlay,
            cur_formulas=cur_formulas,
            temp_store=temp_store,
            cancel=cancel,
            progress=progress,
        )
        if fill_res is None:
            return None
        final_cols, new_overlay, new_formulas = fill_res
        new_snap_template = replace(
            snapshot,
            description=t("engine.csv_engine.fill_selection"),
            columns=final_cols,
        )
        return new_snap_template, new_overlay, new_formulas, [], True

    needed_cols = max(len(snapshot.columns), unique_col_indices[-1] + 1)
    needed_rows = max(snapshot.visible_rows, raw_stop)
    extra_cols = needed_cols - len(snapshot.columns)
    extra_rows = needed_rows - snapshot.visible_rows

    if extra_cols <= 0 and extra_rows <= 0:
        col_ids = [snapshot.columns[c].col_id for c in unique_col_indices]
        fill_res = fill_selection_on_snapshot(
            snapshot=snapshot,
            row_slice=slice(raw_start, raw_stop, raw_step),
            col_ids=col_ids,
            value_or_formula=value_or_formula,
            cur_overlay=cur_overlay,
            cur_formulas=cur_formulas,
            temp_store=temp_store,
            cancel=cancel,
            progress=progress,
        )
        if fill_res is None:
            return None
        final_cols, new_overlay, new_formulas = fill_res
        new_snap_template = replace(
            snapshot,
            description=t("engine.csv_engine.fill_selection"),
            columns=final_cols,
        )
        return new_snap_template, new_overlay, new_formulas, [], True

    # Fast atomic path via materialize_and_set_cells_op for moderate cell counts
    row_count = len(range(raw_start, raw_stop, raw_step))
    if row_count * len(unique_col_indices) <= 50_000 and not (
        isinstance(value_or_formula, str) and value_or_formula.startswith("=")
    ):
        edits = [
            (r, c, value_or_formula)
            for r in range(raw_start, raw_stop, raw_step)
            for c in unique_col_indices
        ]
        return materialize_and_set_cells_op(
            snapshot=snapshot,
            edits=edits,
            cur_overlay=cur_overlay,
            cur_formulas=cur_formulas,
            temp_store=temp_store,
            reserve_inserted_row_ids=reserve_inserted_row_ids,
            target_min_rows=needed_rows,
            target_min_cols=needed_cols,
            description=t("engine.csv_engine.fill_selection"),
            cancel=cancel,
            progress=progress,
        )

    # Large / formula rectangular fill extending into phantom cols/rows in 1 Undo step
    progress(0, t("engine.csv_engine.filling_selection"))
    cols, col_steps = materialize_extra_columns(snapshot, needed_cols)
    created_row_paths: list[Path] = []
    new_base_path, new_view_path, _appended_pids = materialize_extra_rows(
        snapshot,
        extra_rows,
        temp_store,
        reserve_inserted_row_ids,
        cancel=cancel,
        progress=progress,
    )
    if new_base_path is not snapshot.base_row_ids_path and new_base_path is not None:
        created_row_paths.append(new_base_path)
    if new_view_path is not snapshot.view_row_ids_path and new_view_path is not None:
        created_row_paths.append(new_view_path)

    try:
        expanded_snap = replace(
            snapshot,
            columns=tuple(cols),
            base_row_ids_path=new_base_path,
            total_rows=snapshot.total_rows + max(0, extra_rows),
            view_row_ids_path=new_view_path,
            visible_rows=snapshot.visible_rows + max(0, extra_rows),
        )
        col_ids = [cols[c].col_id for c in unique_col_indices]
        fill_res = fill_selection_on_snapshot(
            snapshot=expanded_snap,
            row_slice=slice(raw_start, raw_stop, raw_step),
            col_ids=col_ids,
            value_or_formula=value_or_formula,
            cur_overlay=cur_overlay,
            cur_formulas=cur_formulas,
            temp_store=temp_store,
            cancel=cancel,
            progress=progress,
        )
        if fill_res is None:
            for p in created_row_paths:
                temp_store.remove_file(p)
            return None
        final_cols, new_overlay, new_formulas = fill_res
        new_snap_template = replace(
            expanded_snap,
            description=t("engine.csv_engine.fill_selection"),
            columns=final_cols,
        )
        return new_snap_template, new_overlay, new_formulas, col_steps, True
    except BaseException:
        for p in created_row_paths:
            temp_store.remove_file(p)
        raise


# ---------------------------------------------------------------------------
# Clipboard TSV Paste, Row Insert/Delete & Cell Shift
# ---------------------------------------------------------------------------


def paste_tsv_block_op(
    snapshot: TableSnapshot,
    start_row: int,
    start_col_idx: int,
    tsv_text: str,
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    temp_store: TempStore,
    reserve_inserted_row_ids: Callable[[int], np.ndarray],
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    *,
    target_col_indices: Sequence[int] | None = None,
) -> tuple[TableSnapshot, EditOverlay, dict[str, dict[int, str]], list[RecipeStep]] | None:
    """Parse RFC-4180 TSV clipboard data (Calc/Excel compatible) and write into the grid."""
    if not tsv_text:
        return None

    # Sanitize NUL bytes before csv.reader (prevents csv.Error: line contains NUL)
    if "\x00" in tsv_text:
        tsv_text = tsv_text.replace("\x00", "\ufffd")

    reader = csv.reader(io.StringIO(tsv_text, newline=""), delimiter="\t", quotechar='"')
    parsed_rows: list[list[str]] = []
    for idx, row in enumerate(reader):
        if (idx & 4095) == 0 and cancel is not None:
            cancel.raise_if_cancelled()
        # Preserve single-column empty cells (csv.reader yields [] for blank lines)
        parsed_rows.append(row if row else [""])

    if not parsed_rows:
        return None

    max_width = max((len(r) for r in parsed_rows), default=0)
    if max_width <= 0:
        return None

    start_r = max(0, start_row)
    start_c = max(0, start_col_idx)
    orig_col_count = len(snapshot.columns)
    if target_col_indices is not None:
        mapped_cols = [c for c in target_col_indices if c >= 0]
        if len(mapped_cols) < max_width:
            next_c = max(orig_col_count, (mapped_cols[-1] + 1) if mapped_cols else start_c)
            while len(mapped_cols) < max_width:
                mapped_cols.append(next_c)
                next_c += 1
        needed_cols = max(orig_col_count, max(mapped_cols[:max_width]) + 1)
    else:
        mapped_cols = list(range(start_c, start_c + max_width))
        needed_cols = max(orig_col_count, start_c + max_width)
    cols, col_steps = materialize_extra_columns(snapshot, needed_cols)

    progress(5, t("engine.csv_engine.pasting_start", count=len(parsed_rows)))

    # Auto-grow table if paste extends past the current visible_rows
    needed_end = start_r + len(parsed_rows)
    extra_rows = max(0, needed_end - snapshot.visible_rows)
    created_paths: list[Path] = []
    new_base_path, new_view_path, appended_pids = materialize_extra_rows(
        snapshot,
        extra_rows,
        temp_store,
        reserve_inserted_row_ids,
        cancel=cancel,
        progress=progress,
    )
    if new_base_path is not snapshot.base_row_ids_path and new_base_path is not None:
        created_paths.append(new_base_path)
    if new_view_path is not snapshot.view_row_ids_path and new_view_path is not None:
        created_paths.append(new_view_path)

    try:
        new_total_rows = snapshot.total_rows + extra_rows
        new_visible_rows = snapshot.visible_rows + extra_rows

        existing_end = min(needed_end, snapshot.visible_rows)
        existing_count = max(0, existing_end - start_r)
        if existing_count > 0:
            row_ids_path = active_row_ids_path(snapshot)
            if row_ids_path is None:
                existing_pids = list(range(start_r, start_r + existing_count))
            else:
                existing_pids = read_row_ids_slice(
                    row_ids_path, start_r, existing_count, temp_store
                )
        else:
            existing_pids = []

        gap_before_start = max(0, start_r - snapshot.visible_rows)
        target_pids = existing_pids + appended_pids[gap_before_start:]

        edits_by_col: dict[str, dict[int, Any]] = {}
        total_paste_rows = len(parsed_rows)
        num_cols = len(cols)
        for row_offset, row_vals in enumerate(parsed_rows):
            if (row_offset & 4095) == 0:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                pct = 10 + int((row_offset * 70) // max(total_paste_rows, 1))
                progress(
                    pct,
                    t(
                        "engine.csv_engine.pasting_progress",
                        offset=row_offset,
                        total=total_paste_rows,
                    ),
                )
            pid = target_pids[row_offset]
            max_c = min(len(row_vals), len(mapped_cols))
            for col_offset in range(max_c):
                dst_c = mapped_cols[col_offset]
                if dst_c >= num_cols:
                    continue
                col_obj = cols[dst_c]
                cid = col_obj.col_id
                coerced_v = coerce_value_for_column_dtype(row_vals[col_offset], col_obj.dtype)
                col_dict = edits_by_col.get(cid)
                if col_dict is None:
                    edits_by_col[cid] = {pid: coerced_v}
                else:
                    col_dict[pid] = coerced_v

        cleaned_formulas = drop_formulas_for_edits(cur_formulas, edits_by_col)
        new_overlay = cur_overlay.with_edits(edits_by_col)
        pre_promo_paths = {c.ipc_path for c in cols if c.ipc_path is not None}
        new_cols, new_overlay = promote_oversized_columns(
            columns=tuple(cols),
            physical_row_count=snapshot.physical_row_count,
            overlay=new_overlay,
            temp_store=temp_store,
            threshold=OVERLAY_PROMOTION_THRESHOLD,
            cancel=cancel,
            progress=progress,
        )
        for c in new_cols:
            if c.ipc_path is not None and c.ipc_path not in pre_promo_paths:
                created_paths.append(c.ipc_path)

        progress(100, t("engine.csv_engine.pasting_done", count=total_paste_rows))
        new_snap_template = replace(
            snapshot,
            description=t("engine.csv_engine.paste_tsv"),
            columns=new_cols,
            base_row_ids_path=new_base_path,
            total_rows=new_total_rows,
            view_row_ids_path=new_view_path,
            visible_rows=new_visible_rows,
        )
        return (
            new_snap_template,
            new_overlay,
            cleaned_formulas if cleaned_formulas is not None else cur_formulas,
            col_steps,
        )
    except BaseException:
        for p in created_paths:
            temp_store.remove_file(p)
        raise


def insert_rows_op(
    snapshot: TableSnapshot,
    visual_row: int,
    count: int,
    temp_store: TempStore,
    reserve_inserted_row_ids: Callable[[int], np.ndarray],
) -> TableSnapshot | None:
    """Insert empty rows at `visual_row` using synthetic row IDs without rewriting IPC files."""
    if count <= 0:
        return None

    pos = max(0, min(visual_row, snapshot.visible_rows))
    new_ids = reserve_inserted_row_ids(count)

    if snapshot.view_row_ids_path is None:
        new_base_path = insert_into_row_ids(
            snapshot.base_row_ids_path,
            snapshot.total_rows,
            pos,
            new_ids,
            temp_store,
        )
        new_view_path: Path | None = None
    else:
        new_view_path = insert_into_row_ids(
            snapshot.view_row_ids_path,
            snapshot.visible_rows,
            pos,
            new_ids,
            temp_store,
        )
        try:
            new_base_path = insert_into_row_ids(
                snapshot.base_row_ids_path,
                snapshot.total_rows,
                snapshot.total_rows,
                new_ids,
                temp_store,
            )
        except BaseException:
            temp_store.remove_file(new_view_path)
            raise

    return replace(
        snapshot,
        description=t("engine.csv_engine.insert_rows_desc", count=count),
        base_row_ids_path=new_base_path,
        total_rows=snapshot.total_rows + count,
        view_row_ids_path=new_view_path,
        visible_rows=snapshot.visible_rows + count,
    )


def delete_visual_rows_op(
    snapshot: TableSnapshot,
    row_ranges: list[slice],
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> TableSnapshot | None:
    """Delete one or more visual row slices by updating `base_row_ids` (and `view_row_ids`)."""
    if not row_ranges or snapshot.visible_rows <= 0:
        return None

    n_visible = snapshot.visible_rows
    intervals: list[tuple[int, int]] = []
    step_slices: list[tuple[int, int, int]] = []
    for sl in row_ranges:
        start, stop, step = sl.indices(n_visible)
        if step == 1:
            if start < stop:
                intervals.append((start, stop))
        else:
            if len(range(start, stop, step)) > 0:
                step_slices.append((start, stop, step))

    if not intervals and not step_slices:
        return None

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

    progress(0, t("engine.csv_engine.deleting_selected_rows"))

    def _deleted_mask_for_chunk(chunk_start: int, chunk_len: int) -> np.ndarray:
        mask = np.zeros(chunk_len, dtype=np.bool_)
        chunk_end = chunk_start + chunk_len
        for s, e in merged_intervals:
            if e <= chunk_start:
                continue
            if s >= chunk_end:
                break
            ov_s = max(chunk_start, s) - chunk_start
            ov_e = min(chunk_end, e) - chunk_start
            mask[ov_s:ov_e] = True
        for s, e, st in step_slices:
            for idx in range(s, e, st):
                if chunk_start <= idx < chunk_end:
                    mask[idx - chunk_start] = True
        return mask

    deleted_count = 0

    if snapshot.view_row_ids_path is None:

        def _gen_base() -> Iterator[np.ndarray]:
            nonlocal deleted_count
            pos = 0
            for chunk in iter_row_id_chunks(
                snapshot.base_row_ids_path, snapshot.total_rows, temp_store
            ):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                n = int(chunk.size)
                del_mask = _deleted_mask_for_chunk(pos, n)
                d_here = int(np.count_nonzero(del_mask))
                deleted_count += d_here
                if d_here == 0:
                    yield chunk
                elif d_here < n:
                    yield chunk[~del_mask]
                pos += n
                pct = min(99, int((pos * 100) // max(n_visible, 1)))
                progress(pct, t("engine.csv_engine.deleting_rows_pct", pct=pct))

        new_base_path, _written = write_row_id_chunks(
            _gen_base(), temp_store, prefix="rows", cancel=cancel
        )
        if deleted_count == 0:
            temp_store.remove_file(new_base_path)
            return None
        new_view_path: Path | None = None
        new_total = snapshot.total_rows - deleted_count
        new_visible = snapshot.visible_rows - deleted_count
    else:
        # Compact O(N) bitmask for physical IDs (1 MB / 1M rows vs ~400 MB Python set[int])
        phys_count = snapshot.physical_row_count
        deleted_phys_mask = np.zeros(phys_count, dtype=np.bool_)
        deleted_inserted_ids: set[int] = set()
        ins_bit = np.uint32(INSERTED_ROW_BIT)

        def _gen_view() -> Iterator[np.ndarray]:
            nonlocal deleted_count
            pos = 0
            for chunk in iter_row_id_chunks(
                snapshot.view_row_ids_path, snapshot.visible_rows, temp_store
            ):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                n = int(chunk.size)
                del_mask = _deleted_mask_for_chunk(pos, n)
                d_here = int(np.count_nonzero(del_mask))
                if d_here > 0:
                    deleted_count += d_here
                    del_ids = chunk[del_mask]
                    phys_del = del_ids[del_ids < ins_bit]
                    if phys_del.size > 0:
                        in_range = phys_del[phys_del < np.uint32(phys_count)]
                        if in_range.size > 0:
                            deleted_phys_mask[in_range] = True
                    ins_del = del_ids[del_ids >= ins_bit]
                    if ins_del.size > 0:
                        deleted_inserted_ids.update(int(x) for x in ins_del.tolist())
                if d_here == 0:
                    yield chunk
                elif d_here < n:
                    yield chunk[~del_mask]
                pos += n
                pct = min(50, int((pos * 50) // max(n_visible, 1)))
                progress(pct, t("engine.csv_engine.updating_view_pct", pct=pct))

        new_view_path, _view_written = write_row_id_chunks(
            _gen_view(), temp_store, prefix="rows", cancel=cancel
        )
        if deleted_count == 0:
            temp_store.remove_file(new_view_path)
            return None

        ins_del_arr = (
            np.fromiter(deleted_inserted_ids, dtype=np.uint32, count=len(deleted_inserted_ids))
            if deleted_inserted_ids
            else None
        )
        base_removed = 0

        def _gen_filtered_base() -> Iterator[np.ndarray]:
            nonlocal base_removed
            pos = 0
            for chunk in iter_row_id_chunks(
                snapshot.base_row_ids_path, snapshot.total_rows, temp_store
            ):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                n = int(chunk.size)
                keep_mask = np.ones(n, dtype=np.bool_)
                phys_sel = chunk < ins_bit
                if np.any(phys_sel):
                    p_ids = chunk[phys_sel]
                    p_in_range = p_ids < np.uint32(phys_count)
                    if np.all(p_in_range):
                        keep_mask[phys_sel] = ~deleted_phys_mask[p_ids]
                    else:
                        phys_keep = np.ones(p_ids.size, dtype=np.bool_)
                        phys_keep[p_in_range] = ~deleted_phys_mask[p_ids[p_in_range]]
                        keep_mask[phys_sel] = phys_keep
                if ins_del_arr is not None:
                    ins_sel = ~phys_sel
                    if np.any(ins_sel):
                        keep_mask[ins_sel] = ~np.isin(chunk[ins_sel], ins_del_arr)
                kept = int(np.count_nonzero(keep_mask))
                base_removed += n - kept
                if kept == n:
                    yield chunk
                elif kept > 0:
                    yield chunk[keep_mask]
                pos += n
                pct = 50 + min(49, int((pos * 49) // max(snapshot.total_rows, 1)))
                progress(pct, t("engine.csv_engine.updating_row_index_pct", pct=pct))

        try:
            new_base_path, _base_written = write_row_id_chunks(
                _gen_filtered_base(), temp_store, prefix="rows", cancel=cancel
            )
        except BaseException:
            temp_store.remove_file(new_view_path)
            raise
        new_total = snapshot.total_rows - base_removed
        new_visible = snapshot.visible_rows - deleted_count

    progress(100, t("engine.csv_engine.deleted_rows_done", count=deleted_count))
    return replace(
        snapshot,
        description=t("engine.csv_engine.delete_rows_desc", count=deleted_count),
        base_row_ids_path=new_base_path,
        total_rows=new_total,
        view_row_ids_path=new_view_path,
        visible_rows=new_visible,
    )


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
) -> tuple[tuple[ColumnRef, ...], EditOverlay, dict[str, dict[int, str]], str] | None:
    """Delete cells in `(row_slice, col_ids)` and shift neighboring cells in `direction`."""
    n_rows = snapshot.visible_rows
    n_cols = len(snapshot.columns)
    if n_rows <= 0 or n_cols <= 0:
        return None

    start_row, stop_row, _ = row_slice.indices(n_rows)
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
        # ------------------------------------------------------------------
        # Vertical shift: up / down (affects only selected columns)
        # ------------------------------------------------------------------
        if direction in ("up", "down"):
            target_cols = [snapshot.columns[i] for i in sel_col_indices]
            affected_rows = (n_rows - start_row) if direction == "up" else stop_row
            est_cells = affected_rows * len(target_cols)

            # Fast overlay path for small shifts
            if est_cells <= 20_000:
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
                        read_row_ids_slice(
                            row_ids_path, start_row, n_rows - start_row, temp_store
                        )
                        if row_ids_path is not None
                        else dst_vrows
                    )
                    src_data = (
                        read_columns_for_physical_ids(
                            target_cols, src_pids, temp_store, overlay=cur_overlay
                        )
                        if src_count > 0
                        else {c.col_id: [] for c in target_cols}
                    )
                    for col in target_cols:
                        vals = src_data[col.col_id]
                        col_map: dict[int, Any] = {}
                        for i, pid in enumerate(dst_pids):
                            col_map[pid] = vals[i] if i < src_count else None
                        edits_by_col[col.col_id] = col_map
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
                        read_columns_for_physical_ids(
                            target_cols, src_pids, temp_store, overlay=cur_overlay
                        )
                        if src_count > 0
                        else {c.col_id: [] for c in target_cols}
                    )
                    for col in target_cols:
                        vals = src_data[col.col_id]
                        col_map = {}
                        for i, pid in enumerate(dst_pids):
                            col_map[pid] = None if i < row_span else vals[i - row_span]
                        edits_by_col[col.col_id] = col_map

                new_overlay = cur_overlay.with_edits(edits_by_col)
                new_cols = snapshot.columns
                if new_overlay.columns_exceeding(
                    OVERLAY_PROMOTION_THRESHOLD,
                    physical_row_count=snapshot.physical_row_count,
                    global_threshold=global_overlay_limit_for_mode(temp_store.memory_mode),
                ):
                    new_cols, new_overlay = promote_oversized_columns(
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

            # Out-of-core 65k-batch streaming path for unfiltered/identity rows (1M-10M+ rows)
            if is_identity_rows:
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
                    target_arrow_type = resolve_target_arrow_type(
                        base_arrow_type,
                        col_edits.values() if col_edits else [None],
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

                cleaned_formulas = drop_formulas_for_columns(
                    cur_formulas, (c.col_id for c in target_cols)
                )
                return (
                    tuple(new_cols_list),
                    working_overlay,
                    cleaned_formulas if cleaned_formulas is not None else cur_formulas,
                    desc,
                )

            # Filtered/sorted/inserted-row view: chunked overlay update + promotion
            assert row_ids_path is not None
            working_overlay = cur_overlay
            new_cols_tuple = snapshot.columns
            span_start = start_row if direction == "up" else 0
            span_end = n_rows if direction == "up" else stop_row
            total_span = max(1, span_end - span_start)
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
                        for i, pid in enumerate(dst_pids):
                            chunk_edits[col.col_id][pid] = vals[i] if i < valid_src else None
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
                        for i, pid in enumerate(dst_pids):
                            chunk_edits[col.col_id][pid] = (
                                None if i < null_prefix else vals[i - null_prefix]
                            )

                working_overlay = working_overlay.with_edits(chunk_edits)
                if working_overlay.columns_exceeding(
                    OVERLAY_PROMOTION_THRESHOLD,
                    physical_row_count=snapshot.physical_row_count,
                    global_threshold=global_overlay_limit_for_mode(temp_store.memory_mode),
                ):
                    pre_p = {c.ipc_path for c in new_cols_tuple if c.ipc_path is not None}
                    new_cols_tuple, working_overlay = promote_oversized_columns(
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
                pos += chunk_len
                pct = min(99, int(((pos - span_start) * 100) // total_span))
                progress(pct, t("engine.csv_engine.shifting_cells_pct", pct=pct))

            cleaned_formulas = drop_formulas_for_columns(
                cur_formulas, (c.col_id for c in target_cols)
            )
            return (
                new_cols_tuple,
                working_overlay,
                cleaned_formulas if cleaned_formulas is not None else cur_formulas,
                desc,
            )

        # ------------------------------------------------------------------
        # Horizontal shift: left / right (affects only rows in row_slice)
        # ------------------------------------------------------------------
        left_idx = sel_col_indices[0]
        right_idx = sel_col_indices[-1]
        col_span = right_idx - left_idx + 1

        if direction == "left":
            affected_col_indices = list(range(left_idx, n_cols))
            src_col_map: dict[int, int | None] = {
                c: (c + col_span if c + col_span < n_cols else None)
                for c in affected_col_indices
            }
        else:
            affected_col_indices = list(range(0, right_idx + 1))
            src_col_map = {
                c: (c - col_span if c >= col_span else None)
                for c in affected_col_indices
            }

        read_col_indices = sorted({s for s in src_col_map.values() if s is not None})
        read_cols = [snapshot.columns[i] for i in read_col_indices]

        working_overlay = cur_overlay
        new_cols_tuple = snapshot.columns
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
                read_columns_for_physical_ids(
                    read_cols, chunk_pids, temp_store, overlay=cur_overlay
                )
                if read_cols
                else {}
            )
            chunk_edits = {}
            for dst_idx in affected_col_indices:
                dst_cid = snapshot.columns[dst_idx].col_id
                src_idx = src_col_map[dst_idx]
                if src_idx is None:
                    chunk_edits[dst_cid] = {pid: None for pid in chunk_pids}
                else:
                    src_vals = src_data[snapshot.columns[src_idx].col_id]
                    chunk_edits[dst_cid] = {
                        pid: src_vals[i] for i, pid in enumerate(chunk_pids)
                    }

            working_overlay = working_overlay.with_edits(chunk_edits)
            if working_overlay.columns_exceeding(
                OVERLAY_PROMOTION_THRESHOLD,
                physical_row_count=snapshot.physical_row_count,
                global_threshold=global_overlay_limit_for_mode(temp_store.memory_mode),
            ):
                pre_p = {c.ipc_path for c in new_cols_tuple if c.ipc_path is not None}
                new_cols_tuple, working_overlay = promote_oversized_columns(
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
            pos += chunk_len
            pct = min(99, int(((pos - start_row) * 100) // max(1, row_span)))
            progress(pct, t("engine.csv_engine.shifting_cells_pct", pct=pct))

        cleaned_formulas = drop_formulas_for_columns(
            cur_formulas, (snapshot.columns[i].col_id for i in affected_col_indices)
        )
        return (
            new_cols_tuple,
            working_overlay,
            cleaned_formulas if cleaned_formulas is not None else cur_formulas,
            desc,
        )
    except BaseException:
        for p in created_sidecars:
            temp_store.remove_file(p)
        raise
