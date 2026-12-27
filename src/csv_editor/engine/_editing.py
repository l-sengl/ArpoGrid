"""Internal cell editing, TSV clipboard paste, row insert/delete, and cell shift operations.

Extracted from `csv_engine.py` in Phase 33 to keep `CsvEngine` a thin, readable facade.
No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

import csv
import io
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from csv_editor.engine import _cell_shift
from csv_editor.engine._arrow_utils import (
    active_row_ids_path,
    drop_formulas_for_edits,
    insert_into_row_ids,
    insert_into_view_row_ids_with_base_idx,
    is_filtered_unsorted,
    iter_row_id_chunks,
    iter_view_row_id_and_base_idx_chunks,
    materialize_extra_rows,
    resolve_visual_rows,
    write_row_id_chunks,
    write_view_row_id_chunks_with_base_idx,
)
from csv_editor.engine._autofill import (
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
    read_row_ids_and_base_indices_slice,
    read_row_ids_slice,
)
from csv_editor.engine.numbers import coerce_value_for_column_dtype
from csv_editor.engine.overlay import (
    EditOverlay,
    promote_oversized_columns,
)
from csv_editor.engine.recipe import RecipeStep
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    INSERTED_ROW_BIT,
    OVERLAY_PROMOTION_THRESHOLD,
    CancelToken,
    ColumnRef,
    ProgressCallback,
    TableSnapshot,
    noop_progress,
)
from csv_editor.i18n import t

if TYPE_CHECKING:
    import polars as pl

# Windows-safe CSV field size limit (C long is 32-bit on 64-bit Windows).
csv.field_size_limit(min(sys.maxsize, 2_147_483_647))


# ---------------------------------------------------------------------------
# Internal Batch & Phantom-Materialization Helpers
# ---------------------------------------------------------------------------


def _collect_cell_and_formula_updates(
    items: Iterable[tuple[int, int, str, pl.DataType, int, Any]],
    cur_formulas: dict[str, dict[int, str]],
    *,
    formula_errors_out: dict[str, dict[int, str | None]] | None = None,
    cancel: CancelToken | None = None,
) -> tuple[
    dict[str, dict[int, Any]],
    dict[str, dict[int, str]] | None,
    list[tuple[int, int]],
]:
    """Split resolved cell updates into overlay edits, COW formula map, and visual coords."""
    edits_by_col: dict[str, dict[int, Any]] = {}
    new_formulas: dict[str, dict[int, str]] | None = None
    changed_coords: list[tuple[int, int]] = []

    for vrow, col_idx, col_id, col_dtype, pid, raw_val in items:
        if cancel is not None:
            cancel.raise_if_cancelled()
        changed_coords.append((col_idx, vrow))
        if isinstance(raw_val, str) and raw_val.startswith("="):
            if new_formulas is None:
                new_formulas = {k: dict(v) for k, v in cur_formulas.items()}
            new_formulas.setdefault(col_id, {})[pid] = raw_val
            continue

        val = coerce_value_for_column_dtype(raw_val, col_dtype)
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

    return edits_by_col, new_formulas, changed_coords


def _materialize_expanded_snapshot(
    snapshot: TableSnapshot,
    needed_cols: int,
    extra_rows: int,
    temp_store: TempStore,
    reserve_inserted_row_ids: Callable[[int], np.ndarray],
    *,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> tuple[TableSnapshot, list[RecipeStep], list[Path], list[int]]:
    """Materialize phantom cols/rows and return `(snap, col_steps, created_paths, appended)`."""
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

    expanded_snap = replace(
        snapshot,
        columns=tuple(cols),
        base_row_ids_path=new_base_path,
        total_rows=snapshot.total_rows + max(0, extra_rows),
        view_row_ids_path=new_view_path,
        visible_rows=snapshot.visible_rows + max(0, extra_rows),
    )
    return expanded_snap, col_steps, created_paths, appended_pids


def _run_materialized_fill(
    snapshot: TableSnapshot,
    needed_cols: int,
    extra_rows: int,
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    temp_store: TempStore,
    reserve_inserted_row_ids: Callable[[int], np.ndarray],
    fill_fn: Callable[
        [TableSnapshot],
        tuple[tuple[ColumnRef, ...], EditOverlay, dict[str, dict[int, str]]] | None,
    ],
    *,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    return_none_if_empty: bool = True,
) -> (
    tuple[TableSnapshot, EditOverlay | None, dict[str, dict[int, str]], list[RecipeStep], bool]
    | None
):
    """Materialize phantom workspace, run `fill_fn`, and clean up created row-ID files on error."""
    progress(0, t("engine.csv_engine.filling_selection"))
    expanded_snap, col_steps, created_row_paths, _appended_pids = _materialize_expanded_snapshot(
        snapshot,
        needed_cols,
        extra_rows,
        temp_store,
        reserve_inserted_row_ids,
        cancel=cancel,
        progress=progress,
    )
    try:
        fill_res = fill_fn(expanded_snap)
        if fill_res is None:
            if return_none_if_empty:
                for p in created_row_paths:
                    temp_store.remove_file(p)
                return None
            final_cols = expanded_snap.columns
            new_overlay = cur_overlay
            new_formulas = cur_formulas
        else:
            final_cols, new_overlay, new_formulas = fill_res
    except BaseException:
        for p in created_row_paths:
            temp_store.remove_file(p)
        raise

    new_snap_template = replace(
        expanded_snap,
        description=t("engine.csv_engine.fill_selection"),
        columns=final_cols,
    )
    return new_snap_template, new_overlay, new_formulas, col_steps, True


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
    resolved_items = (
        (vrow, col_idx_map[col_id], col_id, col_dtype_map[col_id], pid, raw_val)
        for (vrow, col_id, raw_val), pid in zip(edits, phys_ids, strict=True)
    )
    edits_by_col, new_formulas, changed_coords = _collect_cell_and_formula_updates(
        resolved_items,
        cur_formulas,
        formula_errors_out=formula_errors_out,
    )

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
    expanded_snap, col_steps, created_paths, appended_pids = _materialize_expanded_snapshot(
        snapshot,
        needed_cols,
        extra_rows,
        temp_store,
        reserve_inserted_row_ids,
        cancel=cancel,
        progress=progress,
    )
    cols = expanded_snap.columns

    try:
        existing_vrows = [r for r, _, _ in edits if r < snapshot.visible_rows]
        resolved_existing = (
            resolve_visual_rows(snapshot, existing_vrows, temp_store) if existing_vrows else []
        )
        existing_iter = iter(resolved_existing)
        orig_visible = snapshot.visible_rows

        def _iter_resolved() -> Iterator[tuple[int, int, str, pl.DataType, int, Any]]:
            for vrow, col_idx, raw_val in edits:
                pid = (
                    next(existing_iter)
                    if vrow < orig_visible
                    else appended_pids[vrow - orig_visible]
                )
                col_ref = cols[col_idx]
                yield vrow, col_idx, col_ref.col_id, col_ref.dtype, pid, raw_val

        edits_by_col, new_formulas, changed_coords = _collect_cell_and_formula_updates(
            _iter_resolved(),
            cur_formulas,
            formula_errors_out=formula_errors_out,
            cancel=cancel,
        )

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
            columns=cols,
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
    return _run_materialized_fill(
        snapshot,
        needed_cols,
        extra_rows,
        cur_overlay,
        cur_formulas,
        temp_store,
        reserve_inserted_row_ids,
        lambda expanded_snap: fill_selection_on_snapshot(
            snapshot=expanded_snap,
            row_slice=slice(raw_start, raw_stop, raw_step),
            col_ids=[expanded_snap.columns[c].col_id for c in unique_col_indices],
            value_or_formula=value_or_formula,
            cur_overlay=cur_overlay,
            cur_formulas=cur_formulas,
            temp_store=temp_store,
            cancel=cancel,
            progress=progress,
            formula_errors_out=formula_errors_out,
            recalc_out=recalc_out,
        ),
        cancel=cancel,
        progress=progress,
        return_none_if_empty=True,
    )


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

    return _run_materialized_fill(
        snapshot,
        needed_cols,
        extra_rows,
        cur_overlay,
        cur_formulas,
        temp_store,
        reserve_inserted_row_ids,
        lambda expanded_snap: fill_selection_blocks_on_snapshot(
            snapshot=expanded_snap,
            blocks=[
                (slice(rs, re_, rst), [expanded_snap.columns[c].col_id for c in u_cols])
                for rs, re_, rst, u_cols in norm_blocks
            ],
            value_or_formula=value_or_formula,
            cur_overlay=cur_overlay,
            cur_formulas=cur_formulas,
            temp_store=temp_store,
            cancel=cancel,
            progress=progress,
            formula_errors_out=formula_errors_out,
            recalc_out=recalc_out,
        ),
        cancel=cancel,
        progress=progress,
        return_none_if_empty=False,
    )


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
    header_renames: Mapping[int, str] | None = None,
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
    if header_renames:
        max_hdr_col = max((c for c in header_renames if c >= 0), default=-1)
        if max_hdr_col + 1 > needed_cols:
            needed_cols = max_hdr_col + 1
    cols, col_steps = materialize_extra_columns(snapshot, needed_cols)
    if header_renames:
        rename_steps: list[RecipeStep] = []
        for col_idx, raw_name in header_renames.items():
            if 0 <= col_idx < len(cols):
                col_obj = cols[col_idx]
                target_name = str(raw_name)
                if col_obj.name != target_name:
                    old_name = col_obj.name
                    cols[col_idx] = replace(col_obj, name=target_name)
                    rename_steps.append(
                        RecipeStep(
                            kind="rename_column",
                            params={"col_id": col_obj.col_id, "new_name": target_name},
                            label=t(
                                "engine.csv_engine.rename_col_label",
                                old=old_name,
                                new=target_name,
                            ),
                        )
                    )
        if rename_steps:
            col_steps = [*col_steps, *rename_steps]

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
    *,
    force_base_pos: int | None = None,
) -> TableSnapshot | None:
    """Insert empty rows at `visual_row` using synthetic row IDs without rewriting IPC files."""
    if count <= 0:
        return None

    pos = max(0, min(visual_row, snapshot.visible_rows))
    new_ids = reserve_inserted_row_ids(count)

    if snapshot.view_row_ids_path is None:
        base_insert_pos = (
            max(0, min(force_base_pos, snapshot.total_rows))
            if force_base_pos is not None
            else pos
        )
        new_base_path = insert_into_row_ids(
            snapshot.base_row_ids_path,
            snapshot.total_rows,
            base_insert_pos,
            new_ids,
            temp_store,
        )
        new_view_path: Path | None = None
    else:
        if is_filtered_unsorted(snapshot):
            if force_base_pos is not None:
                base_pos = max(0, min(force_base_pos, snapshot.total_rows))
                shift_by = count
            elif pos < snapshot.visible_rows:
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
            base_pos = (
                max(0, min(force_base_pos, snapshot.total_rows))
                if force_base_pos is not None
                else snapshot.total_rows
            )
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
    return _cell_shift.delete_cells_shift_op(
        snapshot=snapshot,
        cur_overlay=cur_overlay,
        cur_formulas=cur_formulas,
        row_slice=row_slice,
        col_ids=col_ids,
        direction=direction,
        temp_store=temp_store,
        cancel=cancel,
        progress=progress,
        overlay_promotion_threshold=OVERLAY_PROMOTION_THRESHOLD,
        promote_fn=promote_oversized_columns,
    )
