"""Internal snapshot lifecycle, staging-scope, GC, and import-coordination helpers for `CsvEngine`.

All exported functions use non-underscore names to respect engine modularity rules
(no private `_...` cross-module imports and zero PySide6 imports).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from csv_editor.engine import (
    _arrow_utils,
    _columns,
    _formula_recalc,
    formulas,
    jagged_repair,
    mojibake,
    operations,
)
from csv_editor.engine import types as eng_types
from csv_editor.engine.mojibake import MojibakeRepairConfig
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.recipe import RecipeStep
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import CancelToken, TableSnapshot
from csv_editor.i18n import t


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


def prune_engine_caches_locked(
    temp_store: TempStore,
    live_snapshots: list[TableSnapshot],
    pinned_snapshots: list[TableSnapshot],
    is_retained_fn: Callable[[TableSnapshot], bool],
    overlays: dict[int, EditOverlay],
    formulas_map: dict[int, dict[str, dict[int, str]]],
    formula_errors: dict[int, dict[str, dict[int, str | None]]],
    recipe_steps_by_snap: dict[int, tuple[RecipeStep, ...]],
    stale_by_snap: dict[int, _formula_recalc.FilteredStaleState] | None = None,
) -> tuple[
    set[Path],
    int,
    dict[int, EditOverlay],
    dict[int, dict[str, dict[int, str]]],
    dict[int, dict[str, dict[int, str | None]]],
    dict[int, tuple[RecipeStep, ...]],
    bool,
]:
    """Prune per-snapshot caches under lock and build an unlocked TempStore GC plan."""
    referenced = _arrow_utils.collect_referenced_paths(live_snapshots)
    watermark, in_flight = temp_store.snapshot_gc_barrier()
    referenced.update(in_flight)
    active_vers = {0, *(s.overlay_version for s in live_snapshots)}
    new_overlays = {k: v for k, v in overlays.items() if k in active_vers}
    new_formulas = {k: v for k, v in formulas_map.items() if k in active_vers}
    new_errors = {k: v for k, v in formula_errors.items() if k in active_vers}
    active_sids = {id(s) for s in live_snapshots}
    new_steps = {k: v for k, v in recipe_steps_by_snap.items() if k in active_sids}
    if stale_by_snap:
        if not active_sids:
            stale_by_snap.clear()
        else:
            for sid in [k for k in stale_by_snap if k not in active_sids]:
                stale_by_snap.pop(sid, None)
    gc_needed = temp_store.has_pending_deletes or any(
        not is_retained_fn(s) for s in pinned_snapshots
    )
    return referenced, watermark, new_overlays, new_formulas, new_errors, new_steps, gc_needed


def gc_engine_store(
    temp_store: TempStore,
    live_snapshots: list[TableSnapshot],
    pinned_snapshots: list[TableSnapshot],
    is_retained_fn: Callable[[TableSnapshot], bool],
    overlays: dict[int, EditOverlay],
    formulas_map: dict[int, dict[str, dict[int, str]]],
    formula_errors: dict[int, dict[str, dict[int, str | None]]],
    recipe_steps_by_snap: dict[int, tuple[RecipeStep, ...]],
    stale_by_snap: dict[int, _formula_recalc.FilteredStaleState] | None = None,
) -> tuple[
    list[Path],
    dict[int, EditOverlay],
    dict[int, dict[str, dict[int, str]]],
    dict[int, dict[str, dict[int, str | None]]],
    dict[int, tuple[RecipeStep, ...]],
    bool,
]:
    """Release unreferenced temp files and prune per-snapshot engine caches."""
    (
        referenced,
        watermark,
        new_overlays,
        new_formulas,
        new_errors,
        new_steps,
        _gc_needed,
    ) = prune_engine_caches_locked(
        temp_store,
        live_snapshots,
        pinned_snapshots,
        is_retained_fn,
        overlays,
        formulas_map,
        formula_errors,
        recipe_steps_by_snap,
        stale_by_snap,
    )
    with temp_store.gc_watermark(watermark):
        removed = temp_store.release_unreferenced(referenced)
    gc_needed = temp_store.has_pending_deletes or any(
        not is_retained_fn(s) for s in pinned_snapshots
    )
    return removed, new_overlays, new_formulas, new_errors, new_steps, gc_needed


def finish_gc_unlocked(
    temp_store: TempStore,
    lock: threading.RLock,
    referenced: set[Path],
    watermark: int,
    pinned_snapshots: list[TableSnapshot],
    is_retained_fn: Callable[[TableSnapshot], bool],
    set_gc_needed_locked: Callable[[bool], None],
) -> list[Path]:
    """Run `TempStore.release_unreferenced` outside `lock`, then refresh `gc_needed`."""
    with temp_store.gc_watermark(watermark):
        removed = temp_store.release_unreferenced(referenced)
    with lock:
        set_gc_needed_locked(
            temp_store.has_pending_deletes
            or any(not is_retained_fn(s) for s in pinned_snapshots)
        )
    return removed


def run_commit_with_unlocked_gc(
    lock: threading.RLock,
    commit_locked_fn: Callable[[], tuple[TableSnapshot, tuple[set[Path], int] | None]],
    gc_on_abort: Callable[[], Any],
    finish_gc_unlocked: Callable[[set[Path], int], Any],
) -> TableSnapshot:
    """Execute a locked commit callback and run TempStore GC after releasing `lock`."""
    gc_plan: tuple[set[Path], int] | None = None
    try:
        with lock:
            pushed, gc_plan = commit_locked_fn()
    except (eng_types.OperationCancelledError, eng_types.ConcurrentModificationError):
        gc_on_abort()
        raise
    if gc_plan is not None:
        finish_gc_unlocked(gc_plan[0], gc_plan[1])
    return pushed


def check_commit_locked(
    *,
    closing: bool,
    current_snapshot: TableSnapshot | None,
    doc_generation: int,
    expected_snap: TableSnapshot | None,
    expected_gen: int | None,
    cancel: CancelToken | None,
    gc_fn: Callable[[], Any] | None = None,
) -> None:
    """Enforce closing, cancellation, and optimistic CAS guards before committing a snapshot."""
    if closing:
        raise eng_types.OperationCancelledError("Engine is closing.")
    if cancel is not None and cancel.is_cancelled:
        if gc_fn is not None:
            gc_fn()
        cancel.raise_if_cancelled()
    if (expected_gen is not None and doc_generation != expected_gen) or (
        expected_snap is not None and current_snapshot is not expected_snap
    ):
        if gc_fn is not None:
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
    post_commit_gc_unlocked: Callable[[], Any] | None = None,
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
    if post_commit_gc_unlocked is not None:
        post_commit_gc_unlocked()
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
    *,
    get_doc_generation_locked: Callable[[], int] | None = None,
    is_version_shared_locked: Callable[[int], bool] | None = None,
) -> str | None:
    """Diagnose and cache the Calc formula error for `(visual_row, col_id)`."""
    hit = _arrow_utils.resolve_cell_formula_pid_and_str(
        snap, cur_formulas, temp_store, visual_row, col_id
    )
    if hit is None:
        return None
    pid, formula, ver = hit[0], hit[1], snap.overlay_version
    with lock:
        doc_gen = get_doc_generation_locked() if get_doc_generation_locked is not None else None
        is_shared = (
            is_version_shared_locked(ver) if is_version_shared_locked is not None else False
        )
        if not snap.active_filters and not is_shared:
            col_errs = formula_errors_by_ver.get(ver, {}).get(col_id)
            if col_errs is not None and pid in col_errs:
                return col_errs[pid]
    _, err = formulas.diagnose_calc_formula(formula, snap, ov, temp_store)
    with lock:
        same_doc = (
            doc_gen is None
            or get_doc_generation_locked is None
            or get_doc_generation_locked() == doc_gen
        )
        shared_now = (
            is_version_shared_locked(ver) if is_version_shared_locked is not None else False
        )
        if same_doc and ver in formulas_by_ver and not snap.active_filters and not shared_now:
            prev_ver_map = formula_errors_by_ver.get(ver)
            next_ver_map = {c: dict(m) for c, m in prev_ver_map.items()} if prev_ver_map else {}
            next_ver_map.setdefault(col_id, {})[pid] = err
            formula_errors_by_ver[ver] = next_ver_map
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
    stale_by_snap: dict[int, _formula_recalc.FilteredStaleState] | None = None,
    stale_override: tuple[_formula_recalc.FilteredStaleState | None] | None = None,
    recalc_completed: bool = False,
) -> tuple[int, bool, bool, bool]:
    """Update overlay/formula/recipe caches and undo/redo stacks for `_push_snapshot`."""
    prev_steps = recipe_steps_by_snap.get(id(cur), ()) if cur is not None else ()
    prev_ov = overlays.get(cur.overlay_version, EditOverlay()) if cur is not None else EditOverlay()
    prev_stale = (
        stale_by_snap.get(id(cur)) if (stale_by_snap is not None and cur is not None) else None
    )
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
    if stale_by_snap is not None:
        _formula_recalc.update_stale_map_after_push(
            stale_by_snap,
            prev_snap=cur,
            new_snap=snapshot,
            prev_overlay=prev_ov,
            new_overlay=overlays.get(snapshot.overlay_version, EditOverlay()),
            new_formulas=formulas_map.get(snapshot.overlay_version, {}),
            prev_stale=prev_stale,
            stale_override=stale_override,
            recalc_completed=recalc_completed,
        )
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


def sample_non_ascii_scan_single_col(
    snap: TableSnapshot,
    col_id: str,
    ov: EditOverlay,
    temp_store: TempStore,
    max_samples: int,
    max_scan_batches: int,
    cancel_token: CancelToken | None,
    *,
    deep_scan: bool = False,
    progress: eng_types.ProgressCallback = eng_types.noop_progress,
) -> mojibake.NonAsciiSampleResult:
    col_ref = next((c for c in snap.columns if c.col_id == col_id), None)
    if col_ref is None:
        raise KeyError(f"Unknown column id: {col_id!r}")
    return mojibake.collect_non_ascii_scan_from_snapshot(
        snapshot=snap,
        col_ref=col_ref,
        overlay=ov,
        temp_store=temp_store,
        max_samples=max_samples,
        max_scan_batches=max_scan_batches,
        cancel=cancel_token,
        deep_scan=deep_scan,
        progress=progress,
    )


def sample_non_ascii_single_col(
    snap: TableSnapshot,
    col_id: str,
    ov: EditOverlay,
    temp_store: TempStore,
    max_samples: int,
    max_scan_batches: int,
    cancel_token: CancelToken | None,
    *,
    deep_scan: bool = False,
    progress: eng_types.ProgressCallback = eng_types.noop_progress,
) -> list[str]:
    return sample_non_ascii_scan_single_col(
        snap,
        col_id,
        ov,
        temp_store,
        max_samples,
        max_scan_batches,
        cancel_token,
        deep_scan=deep_scan,
        progress=progress,
    ).samples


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


@contextmanager
def try_pin_snapshot_context(
    *,
    lock: threading.RLock,
    pin_cond: threading.Condition,
    get_state_locked: Callable[[], tuple[bool, TableSnapshot | None]],
    get_overlay: Callable[[TableSnapshot], EditOverlay],
    get_formulas: Callable[[TableSnapshot], dict[str, dict[int, str]]],
    pinned_snapshots: list[TableSnapshot],
    is_retained_locked: Callable[[TableSnapshot], bool],
    mark_gc_and_collect_locked: Callable[[], Any],
    finish_gc_unlocked: Callable[[Any], Any] | None = None,
) -> Iterator[tuple[TableSnapshot, EditOverlay, dict[str, dict[int, str]]] | None]:
    """Pin the current snapshot + overlay + formulas safely across background reads/ops."""
    with lock:
        closing, cur = get_state_locked()
        snap = None if closing else cur
        if snap is None:
            yield None
            return
        ov, cur_f = get_overlay(snap), get_formulas(snap)
        pinned_snapshots.append(snap)
    try:
        yield snap, ov, cur_f
    finally:
        gc_plan: Any = None
        should_finish_gc = False
        with lock:
            if snap in pinned_snapshots:
                pinned_snapshots.remove(snap)
            if not pinned_snapshots:
                pin_cond.notify_all()
            closing_now, _ = get_state_locked()
            if (
                not closing_now
                and snap not in pinned_snapshots
                and not is_retained_locked(snap)
            ):
                gc_plan = mark_gc_and_collect_locked()
                should_finish_gc = finish_gc_unlocked is not None
        if should_finish_gc and finish_gc_unlocked is not None and gc_plan is not None:
            finish_gc_unlocked(gc_plan)


def replace_all_payload(
    snap: TableSnapshot,
    ov: EditOverlay,
    temp_store: TempStore,
    query: str,
    replacement: str,
    col_ids: list[str] | None,
    regex: bool,
    case_sensitive: bool,
    cancel: CancelToken | None,
    progress: eng_types.ProgressCallback,
) -> tuple[tuple[eng_types.ColumnRef, ...], EditOverlay, int, list[str], RecipeStep, str] | None:
    """Execute global replace and build commit metadata, or None when nothing matched."""
    new_cols, new_ov, total = operations.replace_all_op(
        snap, query, replacement, col_ids, regex, case_sensitive,
        ov, temp_store, cancel=cancel, progress=progress,
    )
    if total == 0:
        return None
    affected = col_ids if col_ids is not None else [c.col_id for c in snap.columns]
    step = _columns.build_replace_all_recipe_step(
        snap, query, replacement, col_ids, regex, case_sensitive
    )
    desc = t("engine.csv_engine.replace_all_desc", count=total)
    return new_cols, new_ov, total, affected, step, desc


def replace_in_selection_payload(
    snap: TableSnapshot,
    ov: EditOverlay,
    cur_f0: dict[str, dict[int, str]],
    temp_store: TempStore,
    query: str,
    replacement: str,
    selection_blocks: list[tuple[slice, list[str]]],
    regex: bool,
    case_sensitive: bool,
    cancel: CancelToken | None,
    progress: eng_types.ProgressCallback,
) -> tuple[tuple[eng_types.ColumnRef, ...], EditOverlay, int, dict[str, set[int]], str] | None:
    """Execute selection-scoped replace and return commit payload, or None when 0 hits."""
    tracked = {cid: set(fmap) for cid, fmap in cur_f0.items() if fmap}
    new_cols, new_ov, total, cleared = operations.replace_in_selection_op(
        snap, query, replacement, selection_blocks, regex, case_sensitive, ov,
        temp_store, cancel=cancel, progress=progress, tracked_formula_pids=tracked,
        promotion_threshold=eng_types.OVERLAY_PROMOTION_THRESHOLD,
    )
    if total == 0:
        return None
    desc = t("engine.csv_engine.replace_selection_desc", count=total)
    return new_cols, new_ov, total, cleared, desc


def execute_replace_all(
    *,
    snap: TableSnapshot,
    ov: EditOverlay,
    cur_f0: dict[str, dict[int, str]],
    temp_store: TempStore,
    lock: threading.RLock,
    get_formulas_for: Callable[[TableSnapshot], dict[str, dict[int, str]]],
    commit_with_overlay: Callable[..., TableSnapshot],
    query: str,
    replacement: str,
    col_ids: list[str] | None,
    regex: bool,
    case_sensitive: bool,
    cancel: CancelToken | None,
    progress: eng_types.ProgressCallback,
    selection_blocks: list[tuple[slice, list[str]]] | None,
) -> tuple[TableSnapshot, int]:
    """Execute global or selection-scoped replace and commit the resulting snapshot."""
    if selection_blocks is not None:
        res = replace_in_selection_payload(
            snap, ov, cur_f0, temp_store, query, replacement, selection_blocks,
            regex, case_sensitive, cancel, progress,
        )
        if res is None:
            return snap, 0
        with lock:
            cur_f = get_formulas_for(snap)
            new_f = _columns.drop_cleared_formulas(cur_f, res[3])
        return commit_with_overlay(
            snap, source_snapshot=snap, columns=res[0], overlay=res[1],
            description=res[4], formulas=new_f if new_f is not None else cur_f,
            cancel=cancel,
        ), res[2]
    glob = replace_all_payload(
        snap, ov, temp_store, query, replacement, col_ids,
        regex, case_sensitive, cancel, progress,
    )
    if glob is None:
        return snap, 0
    return commit_with_overlay(
        snap, source_snapshot=snap, columns=glob[0], overlay=glob[1], description=glob[5],
        drop_formula_cols=glob[3], recipe_steps=[glob[4]], cancel=cancel,
    ), glob[2]


def mojibake_repair_payload(
    snap: TableSnapshot,
    ov: EditOverlay,
    temp_store: TempStore,
    config: MojibakeRepairConfig,
    cancel: CancelToken | None,
    progress: eng_types.ProgressCallback,
) -> tuple[tuple[eng_types.ColumnRef, ...], EditOverlay, str, RecipeStep, list[str]] | None:
    """Run mojibake repair and return commit metadata + changed col_ids, or None on no-op."""
    changed_cell_cids: set[str] = set()
    new_cols, new_ov, changed = mojibake.repair_column_mojibake_op(
        snapshot=snap, config=config, overlay=ov, temp_store=temp_store,
        cancel=cancel, progress=progress,
        changed_cell_col_ids_out=changed_cell_cids,
    )
    if new_cols == snap.columns and new_ov is ov:
        return None
    changed_cols_ordered = [c.col_id for c in snap.columns if c.col_id in changed_cell_cids]
    step = _columns.build_mojibake_repair_recipe_step(snap, config)
    desc = t(
        "engine.csv_engine.mojibake_desc",
        enc=config.encode_as, dec=config.decode_as, changed=changed,
    )
    return new_cols, new_ov, desc, step, changed_cols_ordered


def execute_commit_with_overlay(
    *,
    lock: threading.RLock,
    snapshot_tpl: TableSnapshot,
    source_snapshot: TableSnapshot,
    description: str | None,
    columns: tuple[Any, ...] | None,
    overlay: EditOverlay | None,
    formulas_arg: dict[str, dict[int, str]] | None,
    drop_formula_cols: Any | None,
    recipe_steps: list[RecipeStep] | None,
    alloc_version: bool,
    expected_generation: int | None,
    cancel: CancelToken | None,
    formula_errors: dict[str, dict[int, str | None]] | None,
    recalc: _formula_recalc.RecalcResult | None,
    stale_override: tuple[_formula_recalc.FilteredStaleState | None] | None,
    check_commit_locked_fn: Callable[[TableSnapshot | None, int | None, CancelToken | None], None],
    get_formulas_for: Callable[[TableSnapshot], dict[str, dict[int, str]]],
    alloc_overlay_version: Callable[[], int],
    push_snapshot_locked_fn: Callable[..., tuple[TableSnapshot, tuple[set[Path], int] | None]],
    set_last_recalc_locked: Callable[[tuple[int, _formula_recalc.RecalcResult] | None], None],
    gc_on_abort: Callable[[], Any],
    finish_gc_unlocked_fn: Callable[[set[Path], int], Any],
) -> TableSnapshot:
    """Commit an overlay/column mutation under lock, then run any needed GC unlocked."""
    def _locked() -> tuple[TableSnapshot, tuple[set[Path], int] | None]:
        check_commit_locked_fn(source_snapshot, expected_generation, cancel)
        next_snap, final_formulas = build_overlay_commit_payload(
            snapshot_tpl=snapshot_tpl,
            source_snapshot=source_snapshot,
            description=description,
            columns=columns,
            formulas_arg=formulas_arg,
            drop_formula_cols=drop_formula_cols,
            get_formulas_for=get_formulas_for,
            alloc_overlay_version=alloc_overlay_version,
            alloc_version=alloc_version,
        )
        pushed, gc_plan = push_snapshot_locked_fn(
            next_snap,
            overlay=overlay,
            formulas=final_formulas,
            recipe_steps=recipe_steps,
            expected_snapshot=source_snapshot,
            expected_generation=expected_generation,
            cancel=cancel,
            formula_errors=formula_errors,
            stale_override=stale_override,
            recalc_completed=bool(recalc is not None and not recalc.limit_exceeded),
        )
        set_last_recalc_locked((pushed.overlay_version, recalc) if recalc else None)
        return pushed, gc_plan

    return run_commit_with_unlocked_gc(lock, _locked, gc_on_abort, finish_gc_unlocked_fn)


def clear_caches_on_close_locked(
    *,
    pinned_snapshots: list[TableSnapshot],
    pin_cond: threading.Condition,
    timeout: float,
    overlays: dict[int, EditOverlay],
    formulas_map: dict[int, dict[str, dict[int, str]]],
    formula_errors: dict[int, dict[str, dict[int, str | None]]],
    recipe_steps_by_snap: dict[int, tuple[RecipeStep, ...]],
    undo_stack: list[TableSnapshot],
    redo_stack: list[TableSnapshot],
) -> None:
    """Drain pinned snapshots and clear in-memory caches during `CsvEngine.close()`."""
    if wait_for_pinned_drain_locked(pinned_snapshots, pin_cond, timeout):
        overlays.clear()
        formulas_map.clear()
        formula_errors.clear()
        recipe_steps_by_snap.clear()
    undo_stack.clear()
    redo_stack.clear()


def run_engine_staged_import(
    *,
    lock: threading.RLock,
    temp_store: TempStore,
    cfg: eng_types.CsvImportConfig,
    cancel: CancelToken | None,
    run_fn: Any,
    get_state_locked: Callable[[], tuple[bool, int]],
    bump_import_seq_locked: Callable[[], int],
    reset_doc_locked: Callable[..., TableSnapshot],
    post_commit_gc_unlocked: Callable[[], Any] | None = None,
) -> tuple[TableSnapshot, jagged_repair.JaggedRepairSummary | None]:
    """Coordinate `_staged_import` begin/commit hooks for `CsvEngine`."""
    def _begin() -> int:
        closing, _seq = get_state_locked()
        if closing:
            raise eng_types.OperationCancelledError("Engine is closing.")
        return bump_import_seq_locked()

    def _commit(
        my_seq: int,
        snap: TableSnapshot,
        ov: EditOverlay,
        diag: eng_types.ImportDiagnostics,
        sm: jagged_repair.JaggedRepairSummary | None,
        c: CancelToken | None,
    ) -> TableSnapshot:
        closing, cur_seq = get_state_locked()
        check_import_commit_locked(
            closing=closing, cancel=c, my_seq=my_seq, current_seq=cur_seq
        )
        return reset_doc_locked(
            snap,
            ov,
            t("engine.recipe.named", stem=Path(cfg.path).stem),
            _columns.serialize_import_config(cfg),
            diagnostics=diag,
            import_cfg_obj=cfg,
            repair_summary=sm,
        )

    return run_staged_import(
        lock=lock,
        temp_store=temp_store,
        begin_import_locked=_begin,
        commit_import_locked=_commit,
        run_fn=run_fn,
        cancel=cancel,
        post_commit_gc_unlocked=post_commit_gc_unlocked,
    )


def execute_export_csv(
    *,
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    cfg: eng_types.CsvExportConfig,
    only_visible: bool,
    temp_store: TempStore,
    lock: threading.RLock,
    stale_by_snap: dict[int, _formula_recalc.FilteredStaleState],
    cancel: CancelToken | None,
    progress: eng_types.ProgressCallback,
    expected_fingerprint: Any | None,
    get_doc_gen_locked: Callable[[], int] | None = None,
    is_closing_locked: Callable[[], bool] | None = None,
    set_recipe_export_cfg_locked: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """Recalculate stale formulas (if any) and stream CSV export via `exporter`."""
    from csv_editor.engine import _giant_cell_guards
    from csv_editor.engine import exporter as exporter_mod

    # Phase 53c/53d (Option D): exact Pre-Flight RAM check summing unique IPC files
    export_paths = [c.ipc_path for c in snapshot.columns if c.ipc_path is not None]
    if export_paths:
        total_batch_b = temp_store.sum_max_batch_bytes_for_paths(export_paths)
        _giant_cell_guards.check_operation_memory_preflight("export", total_batch_b)

    with lock:
        stale_state = stale_by_snap.get(id(snapshot))
        export_gen = get_doc_gen_locked() if get_doc_gen_locked is not None else None
    export_snap = snapshot
    export_overlay = overlay
    if (
        stale_state is not None
        and not stale_state.is_empty
        and _formula_recalc.has_active_formulas(cur_formulas)
    ):
        eval_snap = (
            snapshot
            if (only_visible and snapshot.active_filters)
            else replace(
                snapshot,
                view_row_ids_path=None,
                visible_rows=snapshot.total_rows,
                active_filters=(),
                active_sorts=(),
            )
        )
        _rc, exp_cols, exp_ov = _formula_recalc.recalculate_stale_after_filter_change(
            eval_snap,
            overlay,
            cur_formulas,
            stale_state,
            temp_store,
            auto_limit=None,
            cancel=cancel,
            progress=progress,
        )
        if exp_cols is not None and exp_ov is not None:
            export_snap = replace(snapshot, columns=exp_cols)
            export_overlay = exp_ov
    exporter_mod.export_snapshot_to_csv(
        snapshot=export_snap,
        cfg=cfg,
        temp_store=temp_store,
        only_visible=only_visible,
        overlay=export_overlay,
        cancel=cancel,
        progress=progress,
        expected_fingerprint=expected_fingerprint,
    )
    if set_recipe_export_cfg_locked is not None:
        with lock:
            closing = is_closing_locked() if is_closing_locked is not None else False
            same_gen = (
                export_gen is None
                or get_doc_gen_locked is None
                or get_doc_gen_locked() == export_gen
            )
            if not closing and same_gen:
                set_recipe_export_cfg_locked(
                    _columns.serialize_export_config(cfg, only_visible)
                )


def execute_recalculate_formulas(
    *,
    snap: TableSnapshot,
    ov: EditOverlay,
    cur_f: dict[str, dict[int, str]],
    temp_store: TempStore,
    lock: threading.RLock,
    get_current_snapshot_locked: Callable[[], TableSnapshot | None],
    stale_by_snap: dict[int, _formula_recalc.FilteredStaleState],
    formula_errors: dict[int, dict[str, dict[int, str | None]]],
    set_last_recalc_locked: Callable[[tuple[int, _formula_recalc.RecalcResult] | None], None],
    commit_with_overlay: Callable[..., TableSnapshot],
    cancel: CancelToken | None,
    progress: eng_types.ProgressCallback,
    is_version_shared_locked: Callable[[int], bool] | None = None,
) -> TableSnapshot:
    """Coordinate `CsvEngine.recalculate_formulas` (`F9`) outside the facade."""
    with lock:
        prev_stale = stale_by_snap.get(id(snap))
    errs: dict[str, dict[int, str | None]] = {}
    recalc, final_cols, final_ov = _formula_recalc.recalculate_formulas_op(
        snap, ov, cur_f, temp_store, formula_errors_out=errs,
        cancel=cancel, progress=progress,
    )
    next_stale = prev_stale if snap.active_filters else None
    if final_cols is None or final_ov is None:
        with lock:
            if snap is get_current_snapshot_locked():
                shared_ver = (
                    is_version_shared_locked(snap.overlay_version)
                    if is_version_shared_locked is not None
                    else False
                )
                if errs and not shared_ver and not snap.active_filters:
                    formula_errors[snap.overlay_version] = {
                        c: dict(m) for c, m in errs.items()
                    }
                if not snap.active_filters:
                    stale_by_snap.pop(id(snap), None)
                set_last_recalc_locked((snap.overlay_version, recalc))
        return snap
    return commit_with_overlay(
        snap, source_snapshot=snap, description=t("engine.formulas.recalc_desc"),
        columns=final_cols, overlay=final_ov, formulas=cur_f, cancel=cancel,
        formula_errors=(errs or None) if not snap.active_filters else None,
        recalc=recalc, stale_override=(next_stale,),
    )


def execute_apply_filters_and_sort(
    *,
    snap: TableSnapshot,
    ov: EditOverlay,
    cur_f: dict[str, dict[int, str]],
    filters: list[eng_types.FilterCondition],
    sorts: list[eng_types.SortSpec],
    temp_store: TempStore,
    lock: threading.RLock,
    get_current_snapshot_locked: Callable[[], TableSnapshot | None],
    stale_by_snap: dict[int, _formula_recalc.FilteredStaleState],
    formula_errors: dict[int, dict[str, dict[int, str | None]]],
    set_last_recalc_locked: Callable[[tuple[int, _formula_recalc.RecalcResult] | None], None],
    commit_with_overlay: Callable[..., TableSnapshot],
    push_snapshot: Callable[..., TableSnapshot],
    cancel: CancelToken | None,
    progress: eng_types.ProgressCallback,
) -> TableSnapshot:
    """Coordinate `CsvEngine.apply_filters_and_sort` with stale-formula recalculation.

    Evaluates stale formulas BEFORE `apply_filters_and_sort_op` so filters and sorts never
    operate on outdated formula caches. When a filter remains active after a filter change,
    visible range-aggregate formulas (e.g. `=SUM(A:A)`) are also refreshed against the new
    filtered view.
    """
    if sorts:
        from csv_editor.engine import _giant_cell_guards

        col_by_id = {c.col_id: c for c in snap.columns}
        sort_paths = [
            col_by_id[sp.col_id].ipc_path
            for sp in sorts
            if sp.col_id in col_by_id and col_by_id[sp.col_id].ipc_path is not None
        ]
        if sort_paths:
            total_sort_b = temp_store.sum_max_batch_bytes_for_paths(
                [p for p in sort_paths if p is not None]
            )
            _giant_cell_guards.check_operation_memory_preflight("sort", total_sort_b)

    with lock:
        prev_stale = stale_by_snap.get(id(snap))

    errs: dict[str, dict[int, str | None]] = {}
    pre_recalc: _formula_recalc.RecalcResult | None = None
    pre_cols: tuple[eng_types.ColumnRef, ...] | None = None
    pre_ov: EditOverlay | None = None
    working_snap = snap
    working_ov = ov

    if (
        prev_stale is not None
        and not prev_stale.is_empty
        and _formula_recalc.has_active_formulas(cur_f)
    ):
        eval_base = (
            replace(
                snap,
                view_row_ids_path=None,
                visible_rows=snap.total_rows,
                active_filters=(),
                active_sorts=(),
            )
            if (snap.view_row_ids_path is not None or snap.active_filters or snap.active_sorts)
            else snap
        )
        pre_recalc, pre_cols, pre_ov = _formula_recalc.recalculate_stale_after_filter_change(
            eval_base,
            ov,
            cur_f,
            prev_stale,
            temp_store,
            auto_limit=_formula_recalc.AUTO_RECALC_CELL_LIMIT,
            formula_errors_out=errs,
            cancel=cancel,
            progress=progress,
        )
        if pre_cols is not None and pre_ov is not None:
            working_snap = replace(snap, columns=pre_cols)
            working_ov = pre_ov

    new_snap = operations.apply_filters_and_sort_op(
        working_snap, filters, sorts, working_ov, temp_store, cancel=cancel, progress=progress
    )
    steps = _columns.build_filter_sort_recipe_steps(snap, filters, sorts)

    post_recalc: _formula_recalc.RecalcResult | None = None
    final_cols: tuple[eng_types.ColumnRef, ...] | None = pre_cols
    final_ov: EditOverlay | None = pre_ov
    if (
        new_snap.active_filters
        and prev_stale is not None
        and not prev_stale.is_empty
        and _formula_recalc.has_active_formulas(cur_f)
    ):
        post_recalc, post_cols, post_ov = _formula_recalc.recalculate_stale_after_filter_change(
            new_snap,
            working_ov,
            cur_f,
            prev_stale,
            temp_store,
            auto_limit=_formula_recalc.AUTO_RECALC_CELL_LIMIT,
            formula_errors_out=errs,
            cancel=cancel,
            progress=progress,
        )
        if post_cols is not None and post_ov is not None:
            final_cols = post_cols
            final_ov = post_ov

    limit_exceeded = bool(
        (pre_recalc is not None and pre_recalc.limit_exceeded)
        or (post_recalc is not None and post_recalc.limit_exceeded)
    )
    recalc = post_recalc if post_recalc is not None else pre_recalc
    if recalc is not None and limit_exceeded and not recalc.limit_exceeded:
        recalc = replace(recalc, limit_exceeded=True)
    next_stale = prev_stale if (new_snap.active_filters or limit_exceeded) else None

    if final_cols is not None and final_ov is not None:
        return commit_with_overlay(
            new_snap, source_snapshot=snap, columns=final_cols, overlay=final_ov,
            formulas=cur_f, recipe_steps=steps, cancel=cancel,
            formula_errors=errs or None, recalc=recalc, stale_override=(next_stale,),
        )
    if errs:
        with lock:
            prev_errs = formula_errors.get(snap.overlay_version, {})
            merged_errs: dict[str, dict[int, str | None]] = {
                c: dict(m) for c, m in prev_errs.items()
            }
        for cid, col_m in errs.items():
            merged_errs.setdefault(cid, {}).update(col_m)
        return commit_with_overlay(
            new_snap, source_snapshot=snap, overlay=ov, formulas=cur_f,
            recipe_steps=steps, cancel=cancel, formula_errors=merged_errs,
            recalc=recalc, stale_override=(next_stale,),
        )
    pushed = push_snapshot(
        new_snap, recipe_steps=steps, expected_snapshot=snap, cancel=cancel,
        stale_override=(next_stale,),
    )
    if recalc is not None:
        with lock:
            if pushed is get_current_snapshot_locked():
                set_last_recalc_locked((pushed.overlay_version, recalc))
    return pushed


def execute_truncate_oversized_cells(
    *,
    snap: TableSnapshot,
    ov: EditOverlay,
    cur_f: dict[str, dict[int, str]],
    max_chars: int,
    temp_store: TempStore,
    commit_with_overlay: Callable[..., TableSnapshot],
    cancel: CancelToken | None,
    progress: eng_types.ProgressCallback,
) -> tuple[TableSnapshot, int]:
    """Coordinate out-of-core oversized-cell truncation with formula recalculation."""
    from csv_editor.engine import _giant_cell_guards

    cleared_cells: dict[str, set[int]] = {}
    new_snap, new_ov, count = _giant_cell_guards.truncate_snapshot_oversized_cells_op(
        snap,
        ov,
        max_chars,
        temp_store,
        cancel=cancel,
        progress=progress,
        cleared_formula_cells_out=cleared_cells,
    )
    if count == 0:
        return snap, 0

    next_f = _columns.drop_cleared_formulas(cur_f, cleared_cells)
    effective_f = next_f if next_f is not None else cur_f

    final_cols = new_snap.columns
    final_ov = new_ov
    errs: dict[str, dict[int, str | None]] = {}
    recalc: _formula_recalc.RecalcResult | None = None
    if _formula_recalc.has_active_formulas(effective_f):
        recalc, recalc_cols, recalc_ov = _formula_recalc.recalculate_formulas_op(
            new_snap,
            new_ov,
            effective_f,
            temp_store,
            formula_errors_out=errs,
            cancel=cancel,
            progress=progress,
        )
        if recalc_cols is not None and recalc_ov is not None:
            final_cols = recalc_cols
            final_ov = recalc_ov

    committed = commit_with_overlay(
        new_snap,
        source_snapshot=snap,
        columns=final_cols,
        overlay=final_ov,
        formulas=effective_f,
        formula_errors=errs or None,
        recalc=recalc,
        cancel=cancel,
    )
    return committed, count
