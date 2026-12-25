"""Internal snapshot lifecycle, staging-scope, GC, and import-coordination helpers for `CsvEngine`.

All exported functions use non-underscore names to respect engine modularity rules
(no private `_...` cross-module imports and zero PySide6 imports).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from csv_editor.engine import _arrow_utils, formulas, jagged_repair, mojibake
from csv_editor.engine import types as eng_types
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.recipe import RecipeStep
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import CancelToken, TableSnapshot


@contextmanager
def staging_op_context(
    temp_store: TempStore,
    lock: threading.RLock,
    collect_referenced_paths: Callable[[], set[Path]],
) -> Iterator[None]:
    """Wrap an engine mutation in an atomic `TempStore.staging_scope()` with cleanup."""
    with temp_store.staging_scope() as scope:
        yield
    if scope.created_paths:
        if not scope.committed:
            scope.rollback()
        else:
            with lock:
                referenced = collect_referenced_paths()
            for path in scope.created_paths:
                if path not in referenced:
                    temp_store.remove_file(path)


def gc_engine_store(
    temp_store: TempStore,
    live_snapshots: list[TableSnapshot],
    pinned_snapshots: list[TableSnapshot],
    is_retained_fn: Callable[[TableSnapshot], bool],
    overlays: dict[int, EditOverlay],
    formulas_map: dict[int, dict[str, dict[int, str]]],
    formula_errors: dict[int, dict[str, dict[int, str | None]]],
    recipe_steps_by_snap: dict[int, tuple[RecipeStep, ...]],
) -> tuple[
    list[Path],
    dict[int, EditOverlay],
    dict[int, dict[str, dict[int, str]]],
    dict[int, dict[str, dict[int, str | None]]],
    dict[int, tuple[RecipeStep, ...]],
    bool,
]:
    """Release unreferenced temp files and prune per-snapshot engine caches."""
    removed = temp_store.release_unreferenced(
        _arrow_utils.collect_referenced_paths(live_snapshots)
    )
    active_vers = {0, *(s.overlay_version for s in live_snapshots)}
    new_overlays = {k: v for k, v in overlays.items() if k in active_vers}
    new_formulas = {k: v for k, v in formulas_map.items() if k in active_vers}
    new_errors = {k: v for k, v in formula_errors.items() if k in active_vers}
    active_sids = {id(s) for s in live_snapshots}
    new_steps = {k: v for k, v in recipe_steps_by_snap.items() if k in active_sids}
    gc_needed = temp_store.has_pending_deletes or any(
        not is_retained_fn(s) for s in pinned_snapshots
    )
    return removed, new_overlays, new_formulas, new_errors, new_steps, gc_needed


def check_commit_locked(
    *,
    closing: bool,
    current_snapshot: TableSnapshot | None,
    doc_generation: int,
    expected_snap: TableSnapshot | None,
    expected_gen: int | None,
    cancel: CancelToken | None,
    gc_fn: Callable[[], list[Path]],
) -> None:
    """Enforce closing, cancellation, and optimistic CAS guards before committing a snapshot."""
    if closing:
        raise eng_types.OperationCancelledError("Engine is closing.")
    if cancel is not None and cancel.is_cancelled:
        gc_fn()
        cancel.raise_if_cancelled()
    if (expected_gen is not None and doc_generation != expected_gen) or (
        expected_snap is not None and current_snapshot is not expected_snap
    ):
        gc_fn()
        raise eng_types.ConcurrentModificationError("Document snapshot changed concurrently.")


def check_import_commit_locked(
    *,
    closing: bool,
    cancel: CancelToken | None,
    my_seq: int,
    current_seq: int,
) -> None:
    """Validate closing/cancel/import-sequence atomically right before document reset."""
    if closing:
        raise eng_types.OperationCancelledError("Engine is closing.")
    if cancel is not None:
        cancel.raise_if_cancelled()
    if my_seq != current_seq:
        raise eng_types.ConcurrentModificationError(
            "Import superseded by a newer import or document reset."
        )


def run_staged_import(
    *,
    lock: threading.RLock,
    temp_store: TempStore,
    begin_import_locked: Callable[[], int],
    commit_import_locked: Callable[
        [
            int,
            TableSnapshot,
            EditOverlay,
            eng_types.ImportDiagnostics,
            jagged_repair.JaggedRepairSummary | None,
            CancelToken | None,
        ],
        TableSnapshot,
    ],
    run_fn: Callable[
        [],
        tuple[
            TableSnapshot,
            dict[str, dict[int, str]],
            eng_types.ImportDiagnostics,
            jagged_repair.JaggedRepairSummary | None,
        ],
    ],
    cancel: CancelToken | None,
) -> tuple[TableSnapshot, jagged_repair.JaggedRepairSummary | None]:
    """Execute an import inside `staging_scope()` with monotonic import-sequence gating."""
    with lock:
        my_seq = begin_import_locked()
    with temp_store.staging_scope() as scope:
        snap, unp, diag, summary = run_fn()
        overlay = EditOverlay(unp) if unp else EditOverlay()
        with lock:
            out = commit_import_locked(my_seq, snap, overlay, diag, summary, cancel)
            scope.mark_committed()
            return out, summary


def wait_for_pinned_drain_locked(
    pinned_snapshots: list[TableSnapshot],
    pin_cond: threading.Condition,
    timeout: float,
) -> bool:
    """Wait on `pin_cond` (releasing its lock while sleeping) until `pinned_snapshots` empties."""
    deadline = time.monotonic() + max(0.0, float(timeout))
    while pinned_snapshots:
        rem = deadline - time.monotonic()
        if rem <= 0:
            return False
        pin_cond.wait(timeout=min(0.05, rem))
    return True


def resolve_cell_formula_error(
    snap: TableSnapshot,
    ov: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    temp_store: TempStore,
    lock: threading.RLock,
    formulas_by_ver: dict[int, dict[str, dict[int, str]]],
    formula_errors_by_ver: dict[int, dict[str, dict[int, str | None]]],
    visual_row: int,
    col_id: str,
) -> str | None:
    """Diagnose and cache the Calc formula error for `(visual_row, col_id)`."""
    hit = _arrow_utils.resolve_cell_formula_pid_and_str(
        snap, cur_formulas, temp_store, visual_row, col_id
    )
    if hit is None:
        return None
    pid, formula, ver = hit[0], hit[1], snap.overlay_version
    with lock:
        col_errs = formula_errors_by_ver.get(ver, {}).get(col_id)
        if col_errs is not None and pid in col_errs:
            return col_errs[pid]
    _, err = formulas.diagnose_calc_formula(formula, snap, ov, temp_store)
    with lock:
        if ver in formulas_by_ver:
            formula_errors_by_ver.setdefault(ver, {}).setdefault(col_id, {})[pid] = err
    return err


def build_overlay_commit_payload(
    *,
    snapshot_tpl: TableSnapshot,
    source_snapshot: TableSnapshot,
    description: str | None,
    columns: tuple[Any, ...] | None,
    formulas_arg: dict[str, dict[int, str]] | None,
    drop_formula_cols: Any | None,
    get_formulas_for: Callable[[TableSnapshot], dict[str, dict[int, str]]],
    alloc_overlay_version: Callable[[], int],
    alloc_version: bool,
) -> tuple[TableSnapshot, dict[str, dict[int, str]] | None]:
    """Allocate overlay version, drop stale formulas if requested, and return updated snapshot."""
    from dataclasses import replace

    final_formulas = formulas_arg
    if final_formulas is None and drop_formula_cols is not None:
        cur_f = get_formulas_for(source_snapshot)
        cleaned = _arrow_utils.drop_formulas_for_columns(cur_f, drop_formula_cols)
        final_formulas = cleaned if cleaned is not None else cur_f
    new_ver = alloc_overlay_version() if alloc_version else source_snapshot.overlay_version
    updates: dict[str, Any] = {"overlay_version": new_ver}
    if description is not None:
        updates["description"] = description
    if columns is not None:
        updates["columns"] = columns
    return replace(snapshot_tpl, **updates), final_formulas


def apply_push_caches_locked(
    *,
    cur: TableSnapshot | None,
    snapshot: TableSnapshot,
    overlay: EditOverlay | Any | None,
    formulas_arg: dict[str, dict[int, str]] | None,
    formula_errors_arg: dict[str, dict[int, str | None]] | None,
    recipe_steps: tuple[RecipeStep, ...] | list[RecipeStep] | None,
    overlays: dict[int, EditOverlay],
    formulas_map: dict[int, dict[str, dict[int, str]]],
    formula_errors: dict[int, dict[str, dict[int, str | None]]],
    recipe_steps_by_snap: dict[int, tuple[RecipeStep, ...]],
    undo_stack: list[TableSnapshot],
    redo_stack: list[TableSnapshot],
    enable_undo: bool,
    next_overlay_version: int,
) -> tuple[int, bool, bool, bool]:
    """Update overlay/formula/recipe caches and undo/redo stacks for `_push_snapshot`."""
    prev_steps = recipe_steps_by_snap.get(id(cur), ()) if cur is not None else ()
    if overlay is not None:
        overlays[snapshot.overlay_version] = (
            overlay if isinstance(overlay, EditOverlay) else EditOverlay(overlay)
        )
    if formulas_arg is not None:
        formulas_map[snapshot.overlay_version] = formulas_arg
    elif snapshot.overlay_version not in formulas_map:
        prev_ver = cur.overlay_version if cur is not None else 0
        formulas_map[snapshot.overlay_version] = formulas_map.get(prev_ver, {})
    if formula_errors_arg is not None:
        formula_errors[snapshot.overlay_version] = formula_errors_arg
    elif snapshot.overlay_version not in formula_errors:
        formula_errors[snapshot.overlay_version] = {}
    if snapshot.overlay_version >= next_overlay_version:
        next_overlay_version = snapshot.overlay_version + 1
    had_redo, evicted_undo = bool(redo_stack), False
    undo_off_drop = cur is not None and not enable_undo
    if cur is not None and enable_undo:
        undo_stack.append(cur)
        while len(undo_stack) > eng_types.MAX_UNDO_STEPS:
            undo_stack.pop(0)
            evicted_undo = True
    redo_stack.clear()
    recipe_steps_by_snap[id(snapshot)] = prev_steps + tuple(recipe_steps or ())
    return next_overlay_version, had_redo, evicted_undo, undo_off_drop


def should_gc_after_push_locked(
    *,
    had_redo: bool,
    evicted_undo: bool,
    undo_off_drop: bool,
    gc_needed: bool,
    temp_store: TempStore,
    referenced_paths: set[Path],
) -> bool:
    """Return True only when `_push_snapshot()` could actually reclaim files or caches."""
    return (
        had_redo
        or evicted_undo
        or undo_off_drop
        or gc_needed
        or temp_store.has_pending_deletes
        or temp_store.has_unreferenced_tracked_paths(referenced_paths)
    )


def sample_non_ascii_single_col(
    snap: TableSnapshot,
    col_id: str,
    ov: EditOverlay,
    temp_store: TempStore,
    max_samples: int,
    max_scan_batches: int,
    cancel_token: CancelToken | None,
) -> list[str]:
    col_ref = next((c for c in snap.columns if c.col_id == col_id), None)
    if col_ref is None:
        raise KeyError(f"Unknown column id: {col_id!r}")
    return mojibake.collect_non_ascii_sample_from_snapshot(
        snapshot=snap,
        col_ref=col_ref,
        overlay=ov,
        temp_store=temp_store,
        max_samples=max_samples,
        max_scan_batches=max_scan_batches,
        cancel=cancel_token,
    )


def import_csv_payload(
    importers_mod: Any,
    cfg: eng_types.CsvImportConfig,
    temp_store: TempStore,
    cancel: CancelToken | None,
    progress: eng_types.ProgressCallback,
) -> tuple[
    TableSnapshot,
    dict[str, dict[int, str]],
    eng_types.ImportDiagnostics,
    jagged_repair.JaggedRepairSummary | None,
]:
    unp: dict[str, dict[int, str]] = {}
    diags: list[eng_types.ImportDiagnostics] = []
    snap = importers_mod.import_to_ipc(
        cfg,
        temp_store,
        cancel=cancel,
        progress=progress,
        memory_mode=temp_store.memory_mode,
        unparsable_overrides_out=unp,
        diagnostics_out=diags,
    )
    return snap, unp, (diags[0] if diags else eng_types.ImportDiagnostics()), None


def import_repaired_csv_payload(
    cfg: eng_types.CsvImportConfig,
    repair_cfg: jagged_repair.JaggedRepairConfig,
    temp_store: TempStore,
    cancel: CancelToken | None,
    progress: eng_types.ProgressCallback,
) -> tuple[
    TableSnapshot,
    dict[str, dict[int, str]],
    eng_types.ImportDiagnostics,
    jagged_repair.JaggedRepairSummary | None,
]:
    unp: dict[str, dict[int, str]] = {}
    diags: list[eng_types.ImportDiagnostics] = []
    summaries: list[jagged_repair.JaggedRepairSummary] = []
    snap = jagged_repair.import_repaired_csv_to_ipc(
        cfg,
        repair_cfg,
        temp_store,
        cancel=cancel,
        progress=progress,
        unparsable_overrides_out=unp,
        diagnostics_out=diags,
        summary_out=summaries,
    )
    return (
        snap,
        unp,
        diags[0] if diags else eng_types.ImportDiagnostics(),
        summaries[0] if summaries else jagged_repair.JaggedRepairSummary(),
    )
