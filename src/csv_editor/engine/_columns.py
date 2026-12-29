"""Internal column metadata operations, conversion orchestration, and recipe-step builders.

Extracted from `csv_engine.py` in Phase 33 to keep `CsvEngine` a thin, readable facade.
No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import polars as pl
import pyarrow as pa

from csv_editor.engine._arrow_utils import (
    build_pid_membership,
    drop_formulas_for_columns,
    fetch_page_from_snapshot,
    next_default_column_name,
)
from csv_editor.engine.mojibake import MojibakeRepairConfig
from csv_editor.engine.operations import reconcile_view_after_column_drop
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.recipe import RecipeStep, RecipeStepKind
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    INSERTED_ROW_BIT,
    CancelToken,
    ColumnRef,
    ColumnTypeConversionConfig,
    CsvExportConfig,
    CsvImportConfig,
    DateConversionConfig,
    ExpressionMode,
    FilterCondition,
    ProgressCallback,
    SortSpec,
    TableSnapshot,
    TextTransformMode,
    noop_progress,
)
from csv_editor.i18n import t

# ---------------------------------------------------------------------------
# O(1) Column Metadata Operations
# ---------------------------------------------------------------------------


def materialize_extra_columns(
    snapshot: TableSnapshot,
    target_col_count: int,
) -> tuple[list[ColumnRef], list[RecipeStep]]:
    """Append empty O(1) logical columns up to `target_col_count` without touching IPC data."""
    cols = list(snapshot.columns)
    if target_col_count <= len(cols):
        return cols, []

    existing_names = {c.name for c in cols}
    steps: list[RecipeStep] = []
    while len(cols) < target_col_count:
        col_idx = len(cols)
        col_name = next_default_column_name(existing_names, col_idx + 1)
        existing_names.add(col_name)
        new_col_id = f"col_{uuid.uuid4().hex[:12]}"
        cols.append(
            ColumnRef(
                col_id=new_col_id,
                name=col_name,
                ipc_path=None,
                physical_name=new_col_id,
                dtype=pl.String(),
            )
        )
        steps.append(
            RecipeStep(
                kind="insert_column",
                params={"at_idx": col_idx, "name": col_name},
                label=t("engine.csv_engine.insert_col_label", name=col_name),
            )
        )
    return cols, steps


def rename_column_op(
    snapshot: TableSnapshot,
    col_id: str,
    new_name: str,
) -> tuple[TableSnapshot, RecipeStep]:
    """Rename a column via pure metadata update in O(1)."""
    found = False
    old_name = col_id
    new_cols: list[ColumnRef] = []
    for col in snapshot.columns:
        if col.col_id == col_id:
            found = True
            old_name = col.name
            new_cols.append(replace(col, name=new_name))
        else:
            new_cols.append(col)
    if not found:
        raise KeyError(f"Unknown column id: {col_id!r}")

    new_snap = replace(
        snapshot,
        description=t("engine.csv_engine.rename_col_desc", name=new_name),
        columns=tuple(new_cols),
    )
    step = RecipeStep(
        kind="rename_column",
        params={"old_name": old_name, "new_name": new_name},
        label=t("engine.csv_engine.rename_col_label", old=old_name, new=new_name),
    )
    return new_snap, step


def rename_columns_op(
    snapshot: TableSnapshot,
    renames: Mapping[str, str],
) -> tuple[TableSnapshot, list[RecipeStep]] | None:
    """Atomically rename multiple columns in O(cols) with zero disk I/O."""
    if not renames:
        return None
    known_ids = {c.col_id for c in snapshot.columns}
    for cid in renames:
        if cid not in known_ids:
            raise KeyError(f"Unknown column id: {cid!r}")

    new_cols: list[ColumnRef] = []
    steps: list[RecipeStep] = []
    last_new_name = ""
    for col in snapshot.columns:
        if col.col_id in renames:
            target_name = str(renames[col.col_id])
            if target_name != col.name:
                new_cols.append(replace(col, name=target_name))
                last_new_name = target_name
                steps.append(
                    RecipeStep(
                        kind="rename_column",
                        params={"old_name": col.name, "new_name": target_name},
                        label=t(
                            "engine.csv_engine.rename_col_label",
                            old=col.name,
                            new=target_name,
                        ),
                    )
                )
            else:
                new_cols.append(col)
        else:
            new_cols.append(col)

    if not steps:
        return None

    desc = (
        t("engine.csv_engine.rename_col_desc", name=last_new_name)
        if len(steps) == 1
        else t("engine.csv_engine.rename_cols_desc", count=len(steps))
    )
    new_snap = replace(snapshot, description=desc, columns=tuple(new_cols))
    return new_snap, steps


def _normalize_promoted_header_names(raw_values: list[Any], col_count: int) -> list[str]:
    """Normalize promoted row values into non-empty, unique column header names."""
    prefix = t("common.column_prefix")
    cleaned: list[str] = []
    for idx in range(col_count):
        val = raw_values[idx] if idx < len(raw_values) else None
        if val is None:
            txt = ""
        else:
            txt = val if isinstance(val, str) else str(val)
        txt = txt.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").strip()
        cleaned.append(txt if txt else f"{prefix}_{idx + 1}")

    used: set[str] = set()
    unique: list[str] = []
    for base in cleaned:
        cand = base
        if cand in used:
            suffix = 2
            while f"{base}_{suffix}" in used:
                suffix += 1
            cand = f"{base}_{suffix}"
        used.add(cand)
        unique.append(cand)
    return unique


def promote_row_to_header_op(
    snapshot: TableSnapshot,
    visual_row: int,
    overlay: EditOverlay,
    temp_store: TempStore,
    delete_rows_fn: Callable[
        [TableSnapshot, list[slice], TempStore, CancelToken | None, ProgressCallback],
        TableSnapshot | None,
    ],
    *,
    delete_above: bool = False,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> tuple[TableSnapshot, RecipeStep]:
    """Promote `visual_row` to column headers and remove it (and optionally rows above)."""
    if not snapshot.columns:
        raise ValueError("Cannot promote row to header on a table without columns.")
    if visual_row < 0 or visual_row >= snapshot.visible_rows:
        raise IndexError(
            f"Visual row {visual_row} out of bounds for {snapshot.visible_rows} visible rows."
        )

    page = fetch_page_from_snapshot(snapshot, overlay, temp_store, visual_row, 1)
    raw_values = [
        page[col.col_id][0] if page.get(col.col_id) else None for col in snapshot.columns
    ]
    new_names = _normalize_promoted_header_names(raw_values, len(snapshot.columns))
    new_cols = tuple(
        replace(col, name=new_names[i]) for i, col in enumerate(snapshot.columns)
    )

    row_slice = slice(0, visual_row + 1) if delete_above else slice(visual_row, visual_row + 1)
    deleted_snap = delete_rows_fn(snapshot, [row_slice], temp_store, cancel, progress)
    base_snap = deleted_snap if deleted_snap is not None else snapshot

    desc = (
        t("engine.csv_engine.promote_header_above_desc", row=visual_row + 1)
        if delete_above
        else t("engine.csv_engine.promote_header_desc", row=visual_row + 1)
    )
    final_snap = replace(base_snap, description=desc, columns=new_cols)
    step = RecipeStep(
        kind="promote_row_to_header",
        params={"row_index": int(visual_row), "delete_above": bool(delete_above)},
        label=desc,
    )
    return final_snap, step


class _InsertRowsFn(Protocol):
    def __call__(
        self,
        snapshot: TableSnapshot,
        visual_row: int,
        count: int,
        temp_store: TempStore,
        reserve_inserted_row_ids: Callable[[int], np.ndarray],
        *,
        force_base_pos: int | None = None,
    ) -> TableSnapshot | None: ...


def demote_header_to_row_op(
    snapshot: TableSnapshot,
    cur_overlay: EditOverlay,
    temp_store: TempStore,
    reserve_inserted_row_ids: Callable[[int], np.ndarray],
    insert_rows_fn: _InsertRowsFn,
) -> tuple[TableSnapshot, EditOverlay, RecipeStep]:
    """Insert current column headers as base row 0 (synthetic row) and reset headers to generic."""
    if not snapshot.columns:
        raise ValueError("Cannot demote header on a table without columns.")

    reserved_pids: list[int] = []

    def _capture_reserve(count: int) -> np.ndarray:
        ids = reserve_inserted_row_ids(count)
        reserved_pids.extend(int(x) for x in ids)
        return ids

    inserted_snap = insert_rows_fn(
        snapshot, 0, 1, temp_store, _capture_reserve, force_base_pos=0
    )
    if inserted_snap is None or not reserved_pids:
        raise RuntimeError("Failed to insert synthetic row for demoted headers.")

    new_pid = reserved_pids[0]
    edits: dict[str, dict[int, Any]] = {
        col.col_id: {new_pid: col.name} for col in snapshot.columns
    }
    new_overlay = cur_overlay.with_edits(edits)

    col_prefix = t("common.column_prefix")
    new_cols = tuple(
        replace(col, name=f"{col_prefix}_{i + 1}")
        for i, col in enumerate(snapshot.columns)
    )
    desc = t("engine.csv_engine.demote_header_desc")
    final_snap = replace(inserted_snap, description=desc, columns=new_cols)
    step = RecipeStep(
        kind="demote_header_to_row",
        params={},
        label=desc,
    )
    return final_snap, new_overlay, step


def insert_column_op(
    snapshot: TableSnapshot,
    at_idx: int,
    name: str,
) -> tuple[TableSnapshot, RecipeStep]:
    """Insert an empty logical column at 0-based position `at_idx`."""
    idx = max(0, min(at_idx, len(snapshot.columns)))
    new_col_id = f"col_{uuid.uuid4().hex[:12]}"
    new_col = ColumnRef(
        col_id=new_col_id,
        name=name,
        ipc_path=None,
        physical_name=new_col_id,
        dtype=pl.String(),
    )
    cols = list(snapshot.columns)
    cols.insert(idx, new_col)
    step = RecipeStep(
        kind="insert_column",
        params={"at_idx": idx, "name": name},
        label=t("engine.csv_engine.insert_col_label", name=name),
    )
    new_snap = replace(
        snapshot,
        description=t("engine.csv_engine.insert_col_desc", name=name),
        columns=tuple(cols),
    )
    return new_snap, step


def delete_columns_op(
    snapshot: TableSnapshot,
    col_ids: list[str],
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> (
    tuple[
        TableSnapshot,
        EditOverlay | None,
        dict[str, dict[int, str]] | None,
        RecipeStep,
        bool,
    ]
    | None
):
    """Remove columns from the snapshot metadata and reconcile active filters/sorts."""
    remove_set = set(col_ids)
    if not remove_set:
        return None

    removed_names = [c.name for c in snapshot.columns if c.col_id in remove_set]
    remaining = tuple(c for c in snapshot.columns if c.col_id not in remove_set)
    removed_count = len(snapshot.columns) - len(remaining)
    if removed_count == 0:
        return None

    step = RecipeStep(
        kind="drop_column",
        params={"cols": removed_names},
        label=t("engine.csv_engine.delete_cols_label", names=", ".join(removed_names)),
    )
    new_overlay = cur_overlay.without_columns(remove_set)
    cleaned_formulas = drop_formulas_for_columns(cur_formulas, remove_set)
    needs_new_ver = (new_overlay is not cur_overlay) or (cleaned_formulas is not None)

    candidate_snap = replace(
        snapshot,
        description=t("engine.csv_engine.delete_cols_desc", count=removed_count),
        columns=remaining,
    )
    reconciled_snap = reconcile_view_after_column_drop(
        candidate_snap,
        new_overlay,
        temp_store,
        cancel=cancel,
        progress=progress,
    )
    if not needs_new_ver:
        return reconciled_snap, None, None, step, False

    return (
        reconciled_snap,
        new_overlay,
        cleaned_formulas if cleaned_formulas is not None else cur_formulas,
        step,
        True,
    )


def reorder_columns_op(
    snapshot: TableSnapshot,
    col_ids: list[str],
) -> tuple[TableSnapshot, RecipeStep] | None:
    """Reorder columns via O(1) metadata update without rewriting Arrow IPC files."""
    col_map = {c.col_id: c for c in snapshot.columns}
    for cid in col_ids:
        if cid not in col_map:
            raise KeyError(f"Unknown column id: {cid!r}")
    ordered: list[ColumnRef] = []
    seen: set[str] = set()
    for cid in col_ids:
        if cid not in seen:
            seen.add(cid)
            ordered.append(col_map[cid])
    for c in snapshot.columns:
        if c.col_id not in seen:
            ordered.append(c)
    new_cols = tuple(ordered)
    if new_cols == snapshot.columns:
        return None

    ordered_names = [c.name for c in new_cols]
    step = RecipeStep(
        kind="reorder_columns",
        params={"cols": ordered_names},
        label=t(
            "engine.csv_engine.reorder_cols_label",
            names=", ".join(ordered_names[:4]),
        ),
    )
    new_snap = replace(
        snapshot,
        description=t("engine.csv_engine.reorder_cols_desc"),
        columns=new_cols,
    )
    return new_snap, step


def duplicate_column_op(
    snapshot: TableSnapshot,
    col_id: str,
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    alloc_overlay_version: Callable[[], int],
    target_idx: int | None = None,
    new_name: str | None = None,
) -> tuple[TableSnapshot, EditOverlay | None, dict[str, dict[int, str]] | None, RecipeStep]:
    """Duplicate a column in O(1) via Copy-on-Write Arrow metadata sharing."""
    src_idx = -1
    src_col: ColumnRef | None = None
    for idx, col in enumerate(snapshot.columns):
        if col.col_id == col_id:
            src_idx = idx
            src_col = col
            break
    if src_col is None:
        raise KeyError(f"Unknown column id: {col_id!r}")

    if new_name is not None and new_name.strip():
        resolved_name = new_name.strip()
    else:
        existing_names = {c.name for c in snapshot.columns}
        base = f"{src_col.name}_Kopie"
        resolved_name = base
        suffix = 2
        while resolved_name in existing_names:
            resolved_name = f"{base}_{suffix}"
            suffix += 1

    insert_at = (
        src_idx + 1
        if target_idx is None
        else max(0, min(target_idx, len(snapshot.columns)))
    )

    new_col_id = f"col_{uuid.uuid4().hex[:12]}"
    new_col = ColumnRef(
        col_id=new_col_id,
        name=resolved_name,
        ipc_path=src_col.ipc_path,
        physical_name=src_col.physical_name,
        dtype=src_col.dtype,
        is_date=src_col.is_date,
    )

    cols = list(snapshot.columns)
    cols.insert(insert_at, new_col)

    src_edits = cur_overlay.get(col_id)
    src_formulas = cur_formulas.get(col_id)

    new_overlay: EditOverlay | None = None
    new_formulas: dict[str, dict[int, str]] | None = None
    new_ver = snapshot.overlay_version

    if src_edits or src_formulas:
        new_ver = alloc_overlay_version()
        new_overlay = (
            cur_overlay.with_edits({new_col_id: dict(src_edits)})
            if src_edits
            else cur_overlay
        )
        if src_formulas:
            new_formulas = {cid: dict(fmap) for cid, fmap in cur_formulas.items()}
            new_formulas[new_col_id] = dict(src_formulas)

    step = RecipeStep(
        kind="duplicate_column",
        params={
            "col": src_col.name,
            "new_name": resolved_name,
            "target_idx": insert_at,
        },
        label=t(
            "engine.csv_engine.duplicate_col_label",
            src=src_col.name,
            dst=resolved_name,
        ),
    )
    new_snap = replace(
        snapshot,
        description=t("engine.csv_engine.duplicate_col_desc", src=src_col.name),
        columns=tuple(cols),
        overlay_version=new_ver,
    )
    return new_snap, new_overlay, new_formulas, step


# ---------------------------------------------------------------------------
# Multi-Column Non-ASCII Sampling Helper (Mojibake)
# ---------------------------------------------------------------------------


def sample_non_ascii_values_multi_op(
    snapshot: TableSnapshot,
    col_ids: list[str],
    overlay: EditOverlay,
    temp_store: TempStore,
    max_samples: int = 200,
    max_scan_batches: int = 20,
    cancel_token: CancelToken | None = None,
) -> list[str]:
    """Collect a balanced sample of non-ASCII values across columns (single mask + batch-outer)."""
    col_map = {c.col_id: c for c in snapshot.columns}
    target_refs = [col_map[cid] for cid in col_ids if cid in col_map]
    if not target_refs or max_samples <= 0:
        return []

    per_col_limit = max(20, (max_samples + len(target_refs) - 1) // len(target_refs))
    seen: set[str] = set()
    merged: list[str] = []
    col_counts: dict[str, int] = {c.col_id: 0 for c in target_refs}

    # 1. Include non-ASCII column header names (e.g. broken BOM 'ï»¿id')
    for col_ref in target_refs:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        if col_ref.name and not col_ref.name.isascii() and col_ref.name not in seen:
            seen.add(col_ref.name)
            merged.append(col_ref.name)
            if len(merged) >= max_samples:
                return merged

    # 2. Build live_phys_mask ONCE for all columns (instead of up to 200x)
    live_phys_mask = None
    live_inserted_set: set[int] | None = None
    if snapshot.base_row_ids_path is not None:
        live_phys_mask, live_inserted_set = build_pid_membership(
            snapshot.base_row_ids_path,
            snapshot.total_rows,
            snapshot.physical_row_count,
            temp_store,
            cancel=cancel_token,
        )

    def _add_for_col(cid: str, val: Any) -> bool:
        if val is None or col_counts[cid] >= per_col_limit:
            return False
        s = val if isinstance(val, str) else str(val)
        if not s or s.isascii() or s in seen:
            return False
        seen.add(s)
        merged.append(s)
        col_counts[cid] += 1
        return len(merged) >= max_samples

    # 3. Scan overlay edits first
    for col_ref in target_refs:
        cid = col_ref.col_id
        col_edits = overlay.get(cid)
        if not col_edits:
            continue
        for pid, val in col_edits.items():
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            if live_phys_mask is not None and 0 <= pid < len(live_phys_mask):
                if not live_phys_mask[pid]:
                    continue
            elif live_inserted_set is not None and pid >= INSERTED_ROW_BIT:
                if pid not in live_inserted_set:
                    continue
            if _add_for_col(cid, val):
                return merged
            if col_counts[cid] >= per_col_limit:
                break

    # 4. Batch-outer Polars scan grouped by ipc_path (single read per (file, batch))
    phys_count = snapshot.physical_row_count
    if phys_count <= 0 or max_scan_batches <= 0:
        return merged

    groups: dict[Path, list[ColumnRef]] = {}
    for col_ref in target_refs:
        if col_ref.ipc_path is not None and col_counts[col_ref.col_id] < per_col_limit:
            groups.setdefault(col_ref.ipc_path, []).append(col_ref)

    for g_path, g_cols in groups.items():
        if len(merged) >= max_samples:
            break
        reader = temp_store.open_reader(g_path)
        schema = reader.schema
        active_cols: list[ColumnRef] = []
        for col_ref in g_cols:
            f_idx = schema.get_field_index(col_ref.physical_name)
            if f_idx < 0:
                continue
            f_type = schema.field(f_idx).type
            if pa.types.is_string(f_type) or pa.types.is_large_string(f_type):
                active_cols.append(col_ref)
        if not active_cols:
            continue

        batches_to_scan = min(reader.num_record_batches, max_scan_batches)
        for b_idx in range(batches_to_scan):
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            still_needed = [c for c in active_cols if col_counts[c.col_id] < per_col_limit]
            if not still_needed or len(merged) >= max_samples:
                break
            b_start = b_idx * BATCH_SIZE
            expected = min(BATCH_SIZE, phys_count - b_start)
            if expected <= 0:
                break
            sub_live_s = (
                pl.Series("_m", live_phys_mask[b_start : b_start + expected])
                if live_phys_mask is not None
                else None
            )
            arrs = temp_store.get_columns_batch(
                g_path,
                b_idx,
                [c.physical_name for c in still_needed],
                use_cache=False,
            )
            for col_ref, arr in zip(still_needed, arrs, strict=True):
                cid = col_ref.col_id
                rem_col = per_col_limit - col_counts[cid]
                if rem_col <= 0:
                    continue
                if len(arr) > expected:
                    arr = arr.slice(0, expected)
                s_raw = pl.from_arrow(arr)
                if not isinstance(s_raw, pl.Series) or s_raw.dtype != pl.String:
                    continue
                if sub_live_s is not None and len(sub_live_s) == len(s_raw):
                    s_raw = s_raw.filter(sub_live_s)
                if len(s_raw) == 0:
                    continue
                non_ascii = s_raw.filter(
                    s_raw.str.contains(r"[^\x00-\x7F]", literal=False).fill_null(False)
                )
                if len(non_ascii) == 0:
                    continue
                for val in non_ascii.unique().head(rem_col + len(seen)).to_list():
                    if _add_for_col(cid, val):
                        return merged
                    if col_counts[cid] >= per_col_limit:
                        break
    return merged


# ---------------------------------------------------------------------------
# Recipe-Step & Formula-Cleanup Builders for Column & Bulk Operations
# ---------------------------------------------------------------------------


def _sorted_set_values(values: set[Any] | frozenset[Any]) -> list[Any]:
    """Deterministically serialize set filter values even when containing `None` or mixed types."""
    try:
        return sorted(values)
    except TypeError:
        return sorted(
            values,
            key=lambda v: (v is None, type(v).__name__, "" if v is None else str(v)),
        )


def build_filter_sort_recipe_steps(
    snapshot: TableSnapshot,
    filters: list[FilterCondition],
    sorts: list[SortSpec],
) -> list[RecipeStep]:
    """Build recipe steps describing filter and/or sort changes against `snapshot`."""
    col_name_map = {c.col_id: c.name for c in snapshot.columns}
    rec_steps: list[RecipeStep] = []
    if tuple(filters) != snapshot.active_filters:
        ser_filters = [
            {
                "col": col_name_map.get(f.col_id, f.col_id),
                "op": f.op,
                "value": (
                    _sorted_set_values(f.value)
                    if isinstance(f.value, (set, frozenset))
                    else (list(f.value) if isinstance(f.value, tuple) else f.value)
                ),
                "value2": f.value2,
                "case_sensitive": f.case_sensitive,
                "stage": f.stage,
                "combinator": f.combinator,
            }
            for f in filters
        ]
        if ser_filters:

            def _fmt_filter(sf: dict[str, Any]) -> str:
                op = sf["op"]
                if op == "regex":
                    cs = " [Aa]" if sf.get("case_sensitive") else ""
                    return f"{sf['col']} =~ /{sf['value']}/{cs}"
                if op == "not_regex":
                    cs = " [Aa]" if sf.get("case_sensitive") else ""
                    return f"{sf['col']} !~ /{sf['value']}/{cs}"
                if op in ("non_unique", "is_unique"):
                    cs = " [Aa]" if sf.get("case_sensitive") else ""
                    return f"{sf['col']} {op}{cs}"
                return f"{sf['col']} {op} {sf['value']!r}"

            summary = ", ".join(_fmt_filter(sf) for sf in ser_filters[:3])
            label = t("engine.csv_engine.filter_label", summary=summary)
        else:
            label = t("engine.csv_engine.reset_filters_label")
        rec_steps.append(RecipeStep(kind="filter", params={"filters": ser_filters}, label=label))
    if tuple(sorts) != snapshot.active_sorts:
        ser_sorts = [
            {
                "col": col_name_map.get(s.col_id, s.col_id),
                "descending": s.descending,
                "nulls_last": s.nulls_last,
            }
            for s in sorts
        ]
        if ser_sorts:
            summary = ", ".join(
                f"{ss['col']} {'DESC' if ss['descending'] else 'ASC'}" for ss in ser_sorts
            )
            rec_steps.append(
                RecipeStep(
                    kind="sort",
                    params={"sorts": ser_sorts},
                    label=t("engine.csv_engine.sort_label", summary=summary),
                )
            )
    return rec_steps


def build_replace_all_recipe_step(
    snapshot: TableSnapshot,
    query: str,
    replacement: str,
    col_ids: list[str] | None,
    regex: bool,
    case_sensitive: bool,
) -> RecipeStep:
    """Build a `find_replace` recipe step."""
    col_name_map = {c.col_id: c.name for c in snapshot.columns}
    col_names = [col_name_map.get(cid, cid) for cid in col_ids] if col_ids is not None else None
    return RecipeStep(
        kind="find_replace",
        params={
            "query": query,
            "replacement": replacement,
            "cols": col_names,
            "regex": regex,
            "case_sensitive": case_sensitive,
        },
        label=t("engine.csv_engine.replace_label", query=query, replacement=replacement),
    )


def build_transform_text_recipe_step(
    snapshot: TableSnapshot,
    col_ids: list[str],
    mode: TextTransformMode,
) -> RecipeStep:
    """Build a `trim` / text-transform recipe step."""
    col_name_map = {c.col_id: c.name for c in snapshot.columns}
    col_names = [col_name_map.get(cid, cid) for cid in col_ids]
    mode_labels = {
        "trim": t("engine.csv_engine.text_mode_trim"),
        "upper": t("engine.csv_engine.text_mode_upper"),
        "lower": t("engine.csv_engine.text_mode_lower"),
        "title": t("engine.csv_engine.text_mode_title"),
    }
    return RecipeStep(
        kind="trim",
        params={"cols": col_names, "mode": mode},
        label=f"{mode_labels.get(mode, mode)}: {', '.join(col_names)}",
    )


def build_split_text_recipe_step(
    snapshot: TableSnapshot,
    col_id: str,
    delimiter: str,
    max_splits: int,
    trim_whitespace: bool,
    quote_char: str = "",
) -> RecipeStep:
    """Build a `split_text_to_columns` recipe step."""
    col_name_map = {c.col_id: c.name for c in snapshot.columns}
    src_name = col_name_map.get(col_id, col_id)
    trim_suffix = t("engine.csv_engine.split_trim_suffix") if trim_whitespace else ""
    params: dict[str, Any] = {
        "col": src_name,
        "delimiter": delimiter,
        "max_splits": max_splits,
        "trim_whitespace": bool(trim_whitespace),
    }
    if quote_char:
        params["quote_char"] = quote_char
    return RecipeStep(
        kind="split_text_to_columns",
        params=params,
        label=t(
            "engine.csv_engine.split_label",
            col=src_name,
            delim=delimiter,
            trim=trim_suffix,
        ),
    )


def build_expression_column_recipe_step(
    snapshot: TableSnapshot,
    target_col_name: str,
    overwrite_col_id: str | None,
    expr_text: str,
    mode: ExpressionMode,
    only_visible: bool,
) -> RecipeStep:
    """Build a `formula_column` / `expression_column` recipe step."""
    col_name_map = {c.col_id: c.name for c in snapshot.columns}
    overwrite_name = (
        col_name_map.get(overwrite_col_id, overwrite_col_id)
        if overwrite_col_id is not None
        else None
    )
    step_kind: RecipeStepKind = "formula_column" if mode == "calc" else "expression_column"
    step_label = (
        t("engine.csv_engine.formula_col_label", name=target_col_name, expr=expr_text)
        if mode == "calc"
        else t(
            "engine.csv_engine.calc_col_label",
            name=target_col_name,
            mode=mode,
            expr=expr_text,
        )
    )
    return RecipeStep(
        kind=step_kind,
        params={
            "target_col_name": target_col_name,
            "overwrite_col": overwrite_name,
            "expr_text": expr_text,
            "mode": mode,
            "only_visible": only_visible,
            "col_names": [c.name for c in snapshot.columns],
        },
        label=step_label,
    )


def build_mojibake_repair_recipe_step(
    snapshot: TableSnapshot,
    config: MojibakeRepairConfig,
) -> RecipeStep:
    """Build a `mojibake_repair` recipe step."""
    col_name_map = {c.col_id: c.name for c in snapshot.columns}
    col_names = [col_name_map.get(cid, cid) for cid in config.col_ids]
    return RecipeStep(
        kind="mojibake_repair",
        params={
            "cols": col_names,
            "encode_as": config.encode_as,
            "decode_as": config.decode_as,
            "passes": config.passes,
            "only_suspicious": config.only_suspicious,
            "target_chars": config.target_chars,
            "in_place": config.in_place,
        },
        label=t(
            "engine.csv_engine.mojibake_label",
            enc=config.encode_as,
            dec=config.decode_as,
            count=len(col_names),
        ),
    )


def build_date_conversion_recipe_step(
    snapshot: TableSnapshot,
    config: DateConversionConfig,
) -> RecipeStep:
    """Build a `convert_date_format` recipe step."""
    col_name_map = {c.col_id: c.name for c in snapshot.columns}
    col_names = [col_name_map.get(cid, cid) for cid in config.col_ids]
    return RecipeStep(
        kind="convert_date_format",
        params={
            "cols": col_names,
            "source_mode": config.source_mode,
            "custom_source_format": config.custom_source_format,
            "target_format": config.target_format,
            "locale": config.locale,
            "keep_unparsed": config.keep_unparsed,
            "in_place": config.in_place,
            "new_col_name": config.new_col_name,
        },
        label=t(
            "engine.csv_engine.date_format_label",
            cols=", ".join(col_names),
            fmt=config.target_format,
        ),
    )


def build_column_type_recipe_step(
    snapshot: TableSnapshot,
    config: ColumnTypeConversionConfig,
) -> RecipeStep:
    """Build a `convert_column_type` recipe step."""
    col_name_map = {c.col_id: c.name for c in snapshot.columns}
    col_names = [col_name_map.get(cid, cid) for cid in config.col_ids]
    type_labels = {
        "text": t("engine.numbers.short_types.text"),
        "number": t("engine.numbers.short_types.number"),
        "float": t("engine.numbers.short_types.float"),
        "integer": t("engine.numbers.short_types.integer"),
    }
    t_lbl = type_labels.get(config.target_type, config.target_type)
    return RecipeStep(
        kind="convert_column_type",
        params={
            "cols": col_names,
            "target_type": config.target_type,
            "decimal_separator": config.decimal_separator,
            "on_unparsable": config.on_unparsable,
            "in_place": config.in_place,
            "new_col_name": config.new_col_name,
        },
        label=t(
            "engine.csv_engine.column_type_label",
            cols=", ".join(col_names),
            type=t_lbl,
        ),
    )


def drop_cleared_formulas(
    cur_formulas: dict[str, dict[int, str]],
    cleared_formulas: Mapping[str, Iterable[int]],
) -> dict[str, dict[int, str]] | None:
    """Return a copy of `cur_formulas` with `cleared_formulas` entries removed, or None."""
    new_formulas: dict[str, dict[int, str]] | None = None
    for cid, pids in cleared_formulas.items():
        col_f = cur_formulas.get(cid)
        if not col_f:
            continue
        hit = [pid for pid in pids if pid in col_f]
        if hit:
            if new_formulas is None:
                new_formulas = {k: dict(v) for k, v in cur_formulas.items()}
            for pid in hit:
                new_formulas[cid].pop(pid, None)
            if not new_formulas[cid]:
                new_formulas.pop(cid, None)
    return new_formulas


def build_delete_filtered_recipe_step(keep_instead_of_delete: bool) -> RecipeStep:
    """Build a `delete_filtered_rows` recipe step."""
    label = (
        t("engine.csv_engine.keep_filtered_label")
        if keep_instead_of_delete
        else t("engine.csv_engine.delete_filtered_label")
    )
    return RecipeStep(
        kind="delete_filtered_rows",
        params={"keep_instead_of_delete": keep_instead_of_delete},
        label=label,
    )


def build_delete_nth_recipe_step(n: int, offset: int, on_visible_only: bool) -> RecipeStep:
    """Build a `delete_every_nth_row` recipe step."""
    return RecipeStep(
        kind="delete_every_nth_row",
        params={"n": n, "offset": offset, "on_visible_only": on_visible_only},
        label=t("engine.csv_engine.delete_nth_label", n=n, offset=offset),
    )


def build_deduplicate_recipe_step(
    snapshot: TableSnapshot, subset_col_ids: list[str], keep: str
) -> RecipeStep:
    """Build a `deduplicate` recipe step."""
    col_name_map = {c.col_id: c.name for c in snapshot.columns}
    col_names = [col_name_map.get(cid, cid) for cid in subset_col_ids]
    return RecipeStep(
        kind="deduplicate",
        params={"cols": col_names, "keep": keep},
        label=t("engine.csv_engine.dedup_label", cols=", ".join(col_names), keep=keep),
    )


def build_new_document_snapshot(
    columns: list[str] | None = None,
    initial_rows: int = 0,
) -> TableSnapshot:
    """Construct an empty initial `TableSnapshot` for `CsvEngine.new_document`."""
    if initial_rows < 0:
        raise ValueError(f"initial_rows must be >= 0, got {initial_rows}")
    col_refs: list[ColumnRef] = []
    if columns is not None:
        for raw_name in columns:
            col_id = f"col_{uuid.uuid4().hex[:12]}"
            col_refs.append(
                ColumnRef(
                    col_id=col_id,
                    name=str(raw_name),
                    ipc_path=None,
                    physical_name=col_id,
                    dtype=pl.String(),
                )
            )
    return TableSnapshot(
        description=t("engine.csv_engine.new_csv"),
        physical_row_count=initial_rows,
        columns=tuple(col_refs),
        base_row_ids_path=None,
        total_rows=initial_rows,
        view_row_ids_path=None,
        visible_rows=initial_rows,
        active_filters=(),
        active_sorts=(),
        overlay_version=0,
    )


def serialize_import_config(cfg: CsvImportConfig) -> dict[str, Any]:
    """Serialize `CsvImportConfig` into the recipe-recorder metadata dict."""
    data: dict[str, Any] = {
        "encoding": cfg.encoding,
        "delimiter": cfg.delimiter,
        "quote_char": cfg.quote_char,
        "line_terminator": cfg.line_terminator,
        "has_header": cfg.has_header,
        "skip_rows": cfg.skip_rows,
        "all_as_text": cfg.all_as_text,
        "column_types": {str(k): v for k, v in cfg.column_types.items()},
        "import_date_target_format": cfg.import_date_target_format,
        "trim_whitespace": cfg.trim_whitespace,
    }
    if cfg.source_format != "auto":
        data["source_format"] = cfg.source_format
    if cfg.sheet_name is not None:
        data["sheet_name"] = cfg.sheet_name
    if cfg.json_array_path is not None:
        data["json_array_path"] = cfg.json_array_path
    if not cfg.json_flatten:
        data["json_flatten"] = False
    if cfg.json_flatten_depth:
        data["json_flatten_depth"] = cfg.json_flatten_depth
    if cfg.xml_record_path is not None:
        data["xml_record_path"] = cfg.xml_record_path
    if not cfg.xml_include_attributes:
        data["xml_include_attributes"] = False
    if not cfg.xml_strip_namespaces:
        data["xml_strip_namespaces"] = False
    return data


def serialize_export_config(cfg: CsvExportConfig, only_visible: bool) -> dict[str, Any]:
    """Serialize `CsvExportConfig` into the recipe-recorder metadata dict."""
    return {
        "encoding": cfg.encoding,
        "delimiter": cfg.delimiter,
        "quote_char": cfg.quote_char,
        "line_terminator": cfg.line_terminator,
        "include_header": cfg.include_header,
        "strict_encoding": cfg.strict_encoding,
        "sanitize_formulas": cfg.sanitize_formulas,
        "only_visible": only_visible,
    }
