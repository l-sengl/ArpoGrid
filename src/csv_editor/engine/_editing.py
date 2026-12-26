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
import polars as pl
import pyarrow as pa

from csv_editor.engine._arrow_utils import (
    active_row_ids_path,
    arrow_to_polars_type,
    cast_arrow_array_lossless,
    coerce_for_arrow,
    drop_formulas_for_columns,
    drop_formulas_for_edits,
    insert_into_row_ids,
    insert_into_view_row_ids_with_base_idx,
    is_filtered_unsorted,
    iter_row_id_chunks,
    iter_view_row_id_and_base_idx_chunks,
    materialize_extra_rows,
    polars_to_arrow_type,
    resolve_target_arrow_type,
    resolve_visual_rows,
    write_row_id_chunks,
    write_view_row_id_chunks_with_base_idx,
)
from csv_editor.engine._autofill import (
    build_selection_mask,
    fill_selection_blocks_on_snapshot,
    fill_selection_on_snapshot,
)
from csv_editor.engine._columns import materialize_extra_columns
from csv_editor.engine._formula_recalc import (
    RecalcResult,
    has_active_formulas,
    recalculate_dependent_formulas,
)
from csv_editor.engine.exporter import (
    read_columns_as_polars_frame,
    read_columns_for_physical_ids,
    read_row_ids_and_base_indices_slice,
    read_row_ids_slice,
    read_row_ids_slice_numpy,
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
    *,
    formula_errors_out: dict[str, dict[int, str | None]] | None = None,
    recalc_out: list[RecalcResult] | None = None,
) -> tuple[tuple[ColumnRef, ...], EditOverlay, dict[str, dict[int, str]], str] | None:
    """Apply cell edits given as `(visual_row, col_id, value_or_formula)` tuples."""
    if not edits:
        return None

    col_dtype_map = {c.col_id: c.dtype for c in snapshot.columns}
    col_idx_map = {c.col_id: idx for idx, c in enumerate(snapshot.columns)}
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
    changed_coords: list[tuple[int, int]] = []

    edits_by_col: dict[str, dict[int, Any]] = {}
    for (vrow, col_id, raw_val), pid in zip(edits, phys_ids, strict=True):
        changed_coords.append((col_idx_map[col_id], vrow))
        if isinstance(raw_val, str) and raw_val.startswith("="):
            if new_formulas is None:
                new_formulas = {k: dict(v) for k, v in cur_formulas.items()}
            new_formulas.setdefault(col_id, {})[pid] = raw_val
            continue

        val = coerce_value_for_column_dtype(raw_val, col_dtype_map[col_id])
        if col_id in cur_formulas and pid in cur_formulas[col_id]:
            if new_formulas is None:
                new_formulas = {k: dict(v) for k, v in cur_formulas.items()}
            fmap = new_formulas.get(col_id)
            if fmap is not None:
                fmap.pop(pid, None)
                if not fmap:
                    new_formulas.pop(col_id, None)
        elif new_formulas is not None:
            fmap = new_formulas.get(col_id)
            if fmap is not None:
                fmap.pop(pid, None)
                if not fmap:
                    new_formulas.pop(col_id, None)
        if formula_errors_out is not None:
            formula_errors_out.setdefault(col_id, {})[pid] = None

        col_map = edits_by_col.get(col_id)
        if col_map is None:
            edits_by_col[col_id] = {pid: val}
        else:
            col_map[pid] = val

    effective_formulas = new_formulas if new_formulas is not None else cur_formulas
    new_overlay = cur_overlay.with_edits(edits_by_col) if edits_by_col else cur_overlay

    # Zero-overhead O(1) guard: skip dependency graph entirely when no cell formulas exist
    if has_active_formulas(effective_formulas):
        recalc = recalculate_dependent_formulas(
            snapshot=snapshot,
            overlay=new_overlay,
            cur_formulas=effective_formulas,
            temp_store=temp_store,
            changed_cells=changed_coords,
            include_changed_formulas=True,
            formula_errors_out=formula_errors_out,
        )
        new_overlay = recalc.overlay
        if recalc_out is not None:
            recalc_out.append(recalc)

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
        effective_formulas,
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
    formula_errors_out: dict[str, dict[int, str | None]] | None = None,
    recalc_out: list[RecalcResult] | None = None,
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
        changed_coords: list[tuple[int, int]] = []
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
            changed_coords.append((col_idx, vrow))

            if isinstance(raw_val, str) and raw_val.startswith("="):
                if new_formulas is None:
                    new_formulas = {k: dict(v) for k, v in cur_formulas.items()}
                new_formulas.setdefault(col_id, {})[pid] = raw_val
                continue

            val = coerce_value_for_column_dtype(raw_val, col_ref.dtype)
            if col_id in cur_formulas and pid in cur_formulas[col_id]:
                if new_formulas is None:
                    new_formulas = {k: dict(v) for k, v in cur_formulas.items()}
                fmap = new_formulas.get(col_id)
                if fmap is not None:
                    fmap.pop(pid, None)
                    if not fmap:
                        new_formulas.pop(col_id, None)
            elif new_formulas is not None:
                fmap = new_formulas.get(col_id)
                if fmap is not None:
                    fmap.pop(pid, None)
                    if not fmap:
                        new_formulas.pop(col_id, None)
            if formula_errors_out is not None:
                formula_errors_out.setdefault(col_id, {})[pid] = None

            col_map = edits_by_col.get(col_id)
            if col_map is None:
                edits_by_col[col_id] = {pid: val}
            else:
                col_map[pid] = val

        effective_formulas = new_formulas if new_formulas is not None else cur_formulas
        new_overlay = cur_overlay.with_edits(edits_by_col) if edits_by_col else cur_overlay
        recalc_res: RecalcResult | None = None
        if changed_coords and has_active_formulas(effective_formulas):
            recalc_res = recalculate_dependent_formulas(
                snapshot=expanded_snap,
                overlay=new_overlay,
                cur_formulas=effective_formulas,
                temp_store=temp_store,
                changed_cells=changed_coords,
                include_changed_formulas=True,
                formula_errors_out=formula_errors_out,
                cancel=cancel,
                progress=progress,
            )
            new_overlay = recalc_res.overlay
            if recalc_out is not None:
                recalc_out.append(recalc_res)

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
        needs_new_overlay_ver = bool(
            edits_by_col
            or new_formulas is not None
            or (recalc_res is not None and recalc_res.recalculated_count > 0)
        )
        new_snap_template = replace(
            expanded_snap,
            description=effective_desc,
            columns=final_cols,
        )
        return (
            new_snap_template,
            new_overlay if needs_new_overlay_ver else None,
            effective_formulas,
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
    *,
    formula_errors_out: dict[str, dict[int, str | None]] | None = None,
    recalc_out: list[RecalcResult] | None = None,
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
            formula_errors_out=formula_errors_out,
            recalc_out=recalc_out,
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
            formula_errors_out=formula_errors_out,
            recalc_out=recalc_out,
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
            formula_errors_out=formula_errors_out,
            recalc_out=recalc_out,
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
            formula_errors_out=formula_errors_out,
            recalc_out=recalc_out,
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


def materialize_and_fill_selection_blocks_op(
    snapshot: TableSnapshot,
    blocks: Sequence[tuple[slice, Sequence[int]]],
    value_or_formula: str,
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    temp_store: TempStore,
    reserve_inserted_row_ids: Callable[[int], np.ndarray],
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    *,
    formula_errors_out: dict[str, dict[int, str | None]] | None = None,
    recalc_out: list[RecalcResult] | None = None,
) -> (
    tuple[TableSnapshot, EditOverlay | None, dict[str, dict[int, str]], list[RecipeStep], bool]
    | None
):
    """Atomically materialize phantom cells (if non-empty) and stream-fill disjoint blocks."""
    norm_blocks: list[tuple[int, int, int, list[int]]] = []
    for row_slice, col_indices in blocks:
        u_cols = sorted({c for c in col_indices if c >= 0})
        if not u_cols:
            continue
        raw_start = 0 if row_slice.start is None else max(0, row_slice.start)
        raw_stop = snapshot.visible_rows if row_slice.stop is None else max(0, row_slice.stop)
        raw_step = 1 if row_slice.step is None else row_slice.step
        if raw_step <= 0 or raw_stop <= raw_start:
            continue
        norm_blocks.append((raw_start, raw_stop, raw_step, u_cols))
    if not norm_blocks:
        return None

    # Clearing ("") never materializes unused phantom rows/columns
    if value_or_formula == "":
        real_blocks: list[tuple[slice, list[str]]] = []
        for rs, re_, rst, u_cols in norm_blocks:
            cids = [snapshot.columns[c].col_id for c in u_cols if c < len(snapshot.columns)]
            clipped_stop = min(re_, snapshot.visible_rows)
            if cids and clipped_stop > rs:
                real_blocks.append((slice(rs, clipped_stop, rst), cids))
        if not real_blocks:
            return None
        fill_res = fill_selection_blocks_on_snapshot(
            snapshot=snapshot,
            blocks=real_blocks,
            value_or_formula="",
            cur_overlay=cur_overlay,
            cur_formulas=cur_formulas,
            temp_store=temp_store,
            cancel=cancel,
            progress=progress,
            formula_errors_out=formula_errors_out,
            recalc_out=recalc_out,
        )
        if fill_res is None:
            return None
        final_cols, new_overlay, new_formulas = fill_res
        tpl = replace(
            snapshot,
            description=t("engine.csv_engine.fill_selection"),
            columns=final_cols,
        )
        return tpl, new_overlay, new_formulas, [], True

    needed_cols = max(len(snapshot.columns), max(u_cols[-1] for _, _, _, u_cols in norm_blocks) + 1)
    needed_rows = max(snapshot.visible_rows, max(re_ for _, re_, _, _ in norm_blocks))
    extra_cols = needed_cols - len(snapshot.columns)
    extra_rows = needed_rows - snapshot.visible_rows

    if extra_cols <= 0 and extra_rows <= 0:
        real_blocks = [
            (slice(rs, re_, rst), [snapshot.columns[c].col_id for c in u_cols])
            for rs, re_, rst, u_cols in norm_blocks
        ]
        fill_res = fill_selection_blocks_on_snapshot(
            snapshot=snapshot,
            blocks=real_blocks,
            value_or_formula=value_or_formula,
            cur_overlay=cur_overlay,
            cur_formulas=cur_formulas,
            temp_store=temp_store,
            cancel=cancel,
            progress=progress,
            formula_errors_out=formula_errors_out,
            recalc_out=recalc_out,
        )
        if fill_res is None:
            return None
        final_cols, new_overlay, new_formulas = fill_res
        tpl = replace(
            snapshot,
            description=t("engine.csv_engine.fill_selection"),
            columns=final_cols,
        )
        return tpl, new_overlay, new_formulas, [], True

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
        real_blocks = [
            (slice(rs, re_, rst), [cols[c].col_id for c in u_cols])
            for rs, re_, rst, u_cols in norm_blocks
        ]
        fill_res = fill_selection_blocks_on_snapshot(
            snapshot=expanded_snap,
            blocks=real_blocks,
            value_or_formula=value_or_formula,
            cur_overlay=cur_overlay,
            cur_formulas=cur_formulas,
            temp_store=temp_store,
            cancel=cancel,
            progress=progress,
            formula_errors_out=formula_errors_out,
            recalc_out=recalc_out,
        )
        if fill_res is None:
            final_cols = expanded_snap.columns
            new_overlay = cur_overlay
            new_formulas = cur_formulas
        else:
            final_cols, new_overlay, new_formulas = fill_res
    except BaseException:
        for p in created_row_paths:
            temp_store.remove_file(p)
        raise

    tpl = replace(
        expanded_snap,
        description=t("engine.csv_engine.fill_selection"),
        columns=final_cols,
    )
    return tpl, new_overlay, new_formulas, col_steps, True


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
    formula_errors_out: dict[str, dict[int, str | None]] | None = None,
    recalc_out: list[RecalcResult] | None = None,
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
        effective_formulas = cleaned_formulas if cleaned_formulas is not None else cur_formulas
        new_overlay = cur_overlay.with_edits(edits_by_col)

        if has_active_formulas(effective_formulas) and total_paste_rows > 0:
            paste_snap = replace(
                snapshot,
                columns=tuple(cols),
                base_row_ids_path=new_base_path,
                total_rows=new_total_rows,
                view_row_ids_path=new_view_path,
                visible_rows=new_visible_rows,
            )
            touched_cols = sorted({c for c in mapped_cols[:max_width] if 0 <= c < num_cols})
            changed_ranges = [
                (c, start_r, start_r + total_paste_rows - 1) for c in touched_cols
            ]
            recalc = recalculate_dependent_formulas(
                snapshot=paste_snap,
                overlay=new_overlay,
                cur_formulas=effective_formulas,
                temp_store=temp_store,
                changed_ranges=changed_ranges,
                include_changed_formulas=False,
                formula_errors_out=formula_errors_out,
                cancel=cancel,
                progress=progress,
            )
            new_overlay = recalc.overlay
            if recalc_out is not None:
                recalc_out.append(recalc)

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
            effective_formulas,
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
        if is_filtered_unsorted(snapshot):
            if pos < snapshot.visible_rows:
                vis_ids, base_indices = read_row_ids_and_base_indices_slice(
                    snapshot.view_row_ids_path,
                    pos,
                    1,
                    temp_store,
                    use_cache=True,
                )
                if base_indices is not None and base_indices:
                    base_pos = int(base_indices[0])
                elif vis_ids:
                    # Single-column view_row_ids (created when base_row_ids_path was None):
                    # row_id itself is the exact 0-based unfiltered index.
                    base_pos = int(vis_ids[0])
                else:
                    base_pos = snapshot.total_rows
                shift_by = count
            else:
                base_pos = snapshot.total_rows
                shift_by = 0

            new_base_indices = np.arange(base_pos, base_pos + count, dtype=np.uint32)
            new_view_path = insert_into_view_row_ids_with_base_idx(
                snapshot.view_row_ids_path,
                snapshot.visible_rows,
                pos,
                new_ids,
                new_base_indices,
                temp_store,
                shift_following_base_by=shift_by,
            )
        else:
            base_pos = snapshot.total_rows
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
                base_pos,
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
            if st > 0:
                if e <= chunk_start or s >= chunk_end:
                    continue
                first = (
                    s if s >= chunk_start else s + ((chunk_start - s + st - 1) // st) * st
                )
                limit = min(e, chunk_end)
                if first < limit:
                    mask[first - chunk_start : limit - chunk_start : st] = True
            else:
                step_abs = -st
                if s < chunk_start or e >= chunk_end - 1:
                    continue
                hi = (
                    s
                    if s < chunk_end
                    else s - ((s - (chunk_end - 1) + step_abs - 1) // step_abs) * step_abs
                )
                lo = max(e + 1, chunk_start)
                if hi >= lo:
                    lo_hit = hi - ((hi - lo) // step_abs) * step_abs
                    mask[lo_hit - chunk_start : hi - chunk_start + 1 : step_abs] = True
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

        if is_filtered_unsorted(snapshot):
            view_src_path = snapshot.view_row_ids_path

            def _gen_view_with_base() -> Iterator[tuple[np.ndarray, np.ndarray]]:
                nonlocal deleted_count
                pos = 0
                for chunk, base_chunk in iter_view_row_id_and_base_idx_chunks(
                    view_src_path, temp_store
                ):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    n = int(chunk.size)
                    del_mask = _deleted_mask_for_chunk(pos, n)
                    d_here = int(np.count_nonzero(del_mask))
                    deleted_before = deleted_count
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
                    if d_here < n:
                        keep_m = ~del_mask
                        del_prefix = np.cumsum(del_mask, dtype=np.uint32) + np.uint32(
                            deleted_before
                        )
                        kept_b = base_chunk[keep_m]
                        shift = del_prefix[keep_m]
                        adj_b = np.where(kept_b >= shift, kept_b - shift, np.uint32(0)).astype(
                            np.uint32, copy=False
                        )
                        yield chunk[keep_m], adj_b
                    pos += n
                    pct = min(50, int((pos * 50) // max(n_visible, 1)))
                    progress(pct, t("engine.csv_engine.updating_view_pct", pct=pct))

            new_view_path, _view_written = write_view_row_id_chunks_with_base_idx(
                _gen_view_with_base(), temp_store, prefix="view_row_ids", cancel=cancel
            )
        else:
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

            # Fast overlay path for small shifts (skip when shift alone exceeds promotion threshold)
            if est_cells <= min(20_000, OVERLAY_PROMOTION_THRESHOLD):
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

            # Filtered/sorted/inserted-row view
            assert row_ids_path is not None
            phys_count = snapshot.physical_row_count
            global_limit = global_overlay_limit_for_mode(temp_store.memory_mode)
            use_batch_cache = temp_store.memory_mode != "eco"
            needs_stream = phys_count > 0 and (
                any(
                    affected_rows + cur_overlay.col_edit_count(c.col_id)
                    > OVERLAY_PROMOTION_THRESHOLD
                    for c in target_cols
                )
                or cur_overlay.total_edit_count() + est_cells > global_limit
            )
            span_start = start_row if direction == "up" else 0
            span_end = n_rows if direction == "up" else stop_row
            total_span = max(1, span_end - span_start)

            if needs_stream:
                # Single O(N) streaming pass into new sidecars (avoids O(N^2) periodic promotions)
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
                                edits_by_b.setdefault(pid // BATCH_SIZE, []).append(
                                    (pid % BATCH_SIZE, val)
                                )
                        tgt_type = resolve_target_arrow_type(
                            polars_to_arrow_type(c_ref.dtype),
                            col_edits.values() if col_edits else [None],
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

                    group_readers = {
                        p: temp_store.open_reader(p) for p in ipc_groups
                    }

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
                                    base_arrays[t_pos] = (
                                        arr.slice(0, b_len) if len(arr) > b_len else arr
                                    )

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
                                writer.write_batch(
                                    pa.RecordBatch.from_arrays([out_arr], schema=schema)
                                )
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
                                pa.RecordBatch.from_arrays(
                                    [pa.array(values, type=tgt_type)], schema=schema
                                )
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
                    working_overlay = working_overlay.without_physical_edits(
                        c_ref.col_id, phys_count
                    )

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

                cleaned_formulas = drop_formulas_for_columns(
                    cur_formulas, (c.col_id for c in target_cols)
                )
                return (
                    tuple(new_cols_list),
                    working_overlay,
                    cleaned_formulas if cleaned_formulas is not None else cur_formulas,
                    desc,
                )

            # Small filtered/sorted/inserted-row shift: chunked overlay + single promotion at end
            working_overlay = cur_overlay
            new_cols_tuple = snapshot.columns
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
                pos += chunk_len
                pct = min(90, int(((pos - span_start) * 90) // total_span))
                progress(pct, t("engine.csv_engine.shifting_cells_pct", pct=pct))

            if working_overlay.columns_exceeding(
                OVERLAY_PROMOTION_THRESHOLD,
                physical_row_count=snapshot.physical_row_count,
                global_threshold=global_limit,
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
        affected_cols = [snapshot.columns[i] for i in affected_col_indices]
        phys_count = snapshot.physical_row_count
        global_limit = global_overlay_limit_for_mode(temp_store.memory_mode)
        needs_h_stream = phys_count > 0 and (
            any(
                row_span + cur_overlay.col_edit_count(c.col_id) > OVERLAY_PROMOTION_THRESHOLD
                for c in affected_cols
            )
            or cur_overlay.total_edit_count() + row_span * len(affected_cols) > global_limit
        )

        if needs_h_stream:
            # Single O(N) batch-outer sidecar stream for all affected columns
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
                sc_types[dst_idx] = pa.string()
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
                                out_series = pl.repeat(
                                    None, b_len, dtype=dst_ref.dtype, eager=True
                                )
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
                                tgt_t = resolve_target_arrow_type(
                                    polars_to_arrow_type(dst_ref.dtype), out_vals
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
                working_overlay = working_overlay.without_physical_edits(
                    dst_ref.col_id, phys_count
                )

            if ins_pids:
                ins_src = (
                    read_columns_for_physical_ids(
                        read_cols, ins_pids, temp_store, overlay=cur_overlay
                    )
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

            cleaned_formulas = drop_formulas_for_columns(
                cur_formulas, (snapshot.columns[i].col_id for i in affected_col_indices)
            )
            return (
                tuple(new_cols_list),
                working_overlay,
                cleaned_formulas if cleaned_formulas is not None else cur_formulas,
                desc,
            )

        # Small horizontal shift: chunked overlay + single promotion at end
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
            pos += chunk_len
            pct = min(90, int(((pos - start_row) * 90) // max(1, row_span)))
            progress(pct, t("engine.csv_engine.shifting_cells_pct", pct=pct))

        if working_overlay.columns_exceeding(
            OVERLAY_PROMOTION_THRESHOLD,
            physical_row_count=snapshot.physical_row_count,
            global_threshold=global_limit,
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
