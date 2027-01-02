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
    recipe_steps_by_snap: dict[int, tuple[RecipeStep, ...]],
) -> tuple[
    set[Path],
    int,
    dict[int, EditOverlay],
    dict[int, tuple[RecipeStep, ...]],
    bool,
]:
    """Prune per-snapshot caches under lock and build an unlocked TempStore GC plan."""
    referenced = _arrow_utils.collect_referenced_paths(live_snapshots)
    watermark, in_flight = temp_store.snapshot_gc_barrier()
    referenced.update(in_flight)
    active_vers = {0, *(s.overlay_version for s in live_snapshots)}
    new_overlays = {k: v for k, v in overlays.items() if k in active_vers}
    active_sids = {id(s) for s in live_snapshots}
    new_steps = {k: v for k, v in recipe_steps_by_snap.items() if k in active_sids}
    gc_needed = temp_store.has_pending_deletes or any(
        not is_retained_fn(s) for s in pinned_snapshots
    )
    return referenced, watermark, new_overlays, new_steps, gc_needed


def gc_engine_store(
    temp_store: TempStore,
    live_snapshots: list[TableSnapshot],
    pinned_snapshots: list[TableSnapshot],
    is_retained_fn: Callable[[TableSnapshot], bool],
    overlays: dict[int, EditOverlay],
    recipe_steps_by_snap: dict[int, tuple[RecipeStep, ...]],
) -> tuple[
    list[Path],
    dict[int, EditOverlay],
    dict[int, tuple[RecipeStep, ...]],
    bool,
]:
    """Release unreferenced temp files and prune per-snapshot engine caches."""
    (
        referenced,
        watermark,
        new_overlays,
        new_steps,
        _gc_needed,
    ) = prune_engine_caches_locked(
        temp_store,
        live_snapshots,
        pinned_snapshots,
        is_retained_fn,
        overlays,
        recipe_steps_by_snap,
    )
    with temp_store.gc_watermark(watermark):
        removed = temp_store.release_unreferenced(referenced)
    gc_needed = temp_store.has_pending_deletes or any(
        not is_retained_fn(s) for s in pinned_snapshots
    )
    return removed, new_overlays, new_steps, gc_needed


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


def build_overlay_commit_payload(
    *,
    snapshot_tpl: TableSnapshot,
    source_snapshot: TableSnapshot,
    description: str | None,
    columns: tuple[Any, ...] | None,
    alloc_overlay_version: Callable[[], int],
    alloc_version: bool,
) -> TableSnapshot:
    """Allocate overlay version and return updated snapshot."""
    new_ver = alloc_overlay_version() if alloc_version else source_snapshot.overlay_version
    updates: dict[str, Any] = {"overlay_version": new_ver}
    if description is not None:
        updates["description"] = description
    if columns is not None:
        updates["columns"] = columns
    return replace(snapshot_tpl, **updates)


def apply_push_caches_locked(
    *,
    cur: TableSnapshot | None,
    snapshot: TableSnapshot,
    overlay: EditOverlay | Any | None,
    recipe_steps: tuple[RecipeStep, ...] | list[RecipeStep] | None,
    overlays: dict[int, EditOverlay],
    recipe_steps_by_snap: dict[int, tuple[RecipeStep, ...]],
    undo_stack: list[TableSnapshot],
    redo_stack: list[TableSnapshot],
    enable_undo: bool,
    next_overlay_version: int,
) -> tuple[int, bool, bool, bool]:
    """Update overlay/recipe caches and undo/redo stacks for `_push_snapshot`."""
    prev_steps = recipe_steps_by_snap.get(id(cur), ()) if cur is not None else ()
    if overlay is not None:
        overlays[snapshot.overlay_version] = (
            overlay if isinstance(overlay, EditOverlay) else EditOverlay(overlay)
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
    pinned_snapshots: list[TableSnapshot],
    is_retained_locked: Callable[[TableSnapshot], bool],
    mark_gc_and_collect_locked: Callable[[], Any],
    finish_gc_unlocked: Callable[[Any], Any] | None = None,
) -> Iterator[tuple[TableSnapshot, EditOverlay] | None]:
    """Pin the current snapshot + overlay safely across background reads/ops."""
    with lock:
        closing, cur = get_state_locked()
        snap = None if closing else cur
        if snap is None:
            yield None
            return
        ov = get_overlay(snap)
        pinned_snapshots.append(snap)
    try:
        yield snap, ov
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
) -> tuple[tuple[eng_types.ColumnRef, ...], EditOverlay, int, RecipeStep, str] | None:
    """Execute global replace and build commit metadata, or None when nothing matched."""
    new_cols, new_ov, total = operations.replace_all_op(
        snap, query, replacement, col_ids, regex, case_sensitive,
        ov, temp_store, cancel=cancel, progress=progress,
    )
    if total == 0:
        return None
    step = _columns.build_replace_all_recipe_step(
        snap, query, replacement, col_ids, regex, case_sensitive
    )
    desc = t("engine.csv_engine.replace_all_desc", count=total)
    return new_cols, new_ov, total, step, desc


def replace_in_selection_payload(
    snap: TableSnapshot,
    ov: EditOverlay,
    temp_store: TempStore,
    query: str,
    replacement: str,
    selection_blocks: list[tuple[slice, list[str]]],
    regex: bool,
    case_sensitive: bool,
    cancel: CancelToken | None,
    progress: eng_types.ProgressCallback,
) -> tuple[tuple[eng_types.ColumnRef, ...], EditOverlay, int, str] | None:
    """Execute selection-scoped replace and return commit payload, or None when 0 hits."""
    new_cols, new_ov, total = operations.replace_in_selection_op(
        snap, query, replacement, selection_blocks, regex, case_sensitive, ov,
        temp_store, cancel=cancel, progress=progress,
        promotion_threshold=eng_types.OVERLAY_PROMOTION_THRESHOLD,
    )
    if total == 0:
        return None
    desc = t("engine.csv_engine.replace_selection_desc", count=total)
    return new_cols, new_ov, total, desc


def execute_replace_all(
    *,
    snap: TableSnapshot,
    ov: EditOverlay,
    temp_store: TempStore,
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
            snap, ov, temp_store, query, replacement, selection_blocks,
            regex, case_sensitive, cancel, progress,
        )
        if res is None:
            return snap, 0
        return commit_with_overlay(
            snap, source_snapshot=snap, columns=res[0], overlay=res[1],
            description=res[3], cancel=cancel,
        ), res[2]
    glob = replace_all_payload(
        snap, ov, temp_store, query, replacement, col_ids,
        regex, case_sensitive, cancel, progress,
    )
    if glob is None:
        return snap, 0
    return commit_with_overlay(
        snap, source_snapshot=snap, columns=glob[0], overlay=glob[1], description=glob[4],
        recipe_steps=[glob[3]], cancel=cancel,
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
    recipe_steps: list[RecipeStep] | None,
    alloc_version: bool,
    expected_generation: int | None,
    cancel: CancelToken | None,
    check_commit_locked_fn: Callable[[TableSnapshot | None, int | None, CancelToken | None], None],
    alloc_overlay_version: Callable[[], int],
    push_snapshot_locked_fn: Callable[..., tuple[TableSnapshot, tuple[set[Path], int] | None]],
    gc_on_abort: Callable[[], Any],
    finish_gc_unlocked_fn: Callable[[set[Path], int], Any],
) -> TableSnapshot:
    """Commit an overlay/column mutation under lock, then run any needed GC unlocked."""
    def _locked() -> tuple[TableSnapshot, tuple[set[Path], int] | None]:
        check_commit_locked_fn(source_snapshot, expected_generation, cancel)
        next_snap = build_overlay_commit_payload(
            snapshot_tpl=snapshot_tpl,
            source_snapshot=source_snapshot,
            description=description,
            columns=columns,
            alloc_overlay_version=alloc_overlay_version,
            alloc_version=alloc_version,
        )
        pushed, gc_plan = push_snapshot_locked_fn(
            next_snap,
            overlay=overlay,
            recipe_steps=recipe_steps,
            expected_snapshot=source_snapshot,
            expected_generation=expected_generation,
            cancel=cancel,
        )
        return pushed, gc_plan

    return run_commit_with_unlocked_gc(lock, _locked, gc_on_abort, finish_gc_unlocked_fn)


def clear_caches_on_close_locked(
    *,
    pinned_snapshots: list[TableSnapshot],
    pin_cond: threading.Condition,
    timeout: float,
    overlays: dict[int, EditOverlay],
    recipe_steps_by_snap: dict[int, tuple[RecipeStep, ...]],
    undo_stack: list[TableSnapshot],
    redo_stack: list[TableSnapshot],
) -> None:
    """Drain pinned snapshots and clear in-memory caches during `CsvEngine.close()`."""
    if wait_for_pinned_drain_locked(pinned_snapshots, pin_cond, timeout):
        overlays.clear()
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
    cfg: eng_types.CsvExportConfig,
    only_visible: bool,
    temp_store: TempStore,
    lock: threading.RLock,
    cancel: CancelToken | None,
    progress: eng_types.ProgressCallback,
    expected_fingerprint: Any | None,
    get_doc_gen_locked: Callable[[], int] | None = None,
    is_closing_locked: Callable[[], bool] | None = None,
    set_recipe_export_cfg_locked: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """Stream CSV export via `exporter` with memory pre-flight check."""
    from csv_editor.engine import _giant_cell_guards
    from csv_editor.engine import exporter as exporter_mod

    # Phase 53c/53d (Option D): exact Pre-Flight RAM check summing unique IPC files
    export_paths = [c.ipc_path for c in snapshot.columns if c.ipc_path is not None]
    if export_paths:
        total_batch_b = temp_store.sum_max_batch_bytes_for_paths(export_paths)
        _giant_cell_guards.check_operation_memory_preflight("export", total_batch_b)

    with lock:
        export_gen = get_doc_gen_locked() if get_doc_gen_locked is not None else None
    exporter_mod.export_snapshot_to_csv(
        snapshot=snapshot,
        cfg=cfg,
        temp_store=temp_store,
        only_visible=only_visible,
        overlay=overlay,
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


def execute_apply_filters_and_sort(
    *,
    snap: TableSnapshot,
    ov: EditOverlay,
    filters: list[eng_types.FilterCondition],
    sorts: list[eng_types.SortSpec],
    temp_store: TempStore,
    push_snapshot: Callable[..., TableSnapshot],
    cancel: CancelToken | None,
    progress: eng_types.ProgressCallback,
) -> TableSnapshot:
    """Coordinate `CsvEngine.apply_filters_and_sort` with sort RAM pre-flight check."""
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

    new_snap = operations.apply_filters_and_sort_op(
        snap, filters, sorts, ov, temp_store, cancel=cancel, progress=progress
    )
    steps = _columns.build_filter_sort_recipe_steps(snap, filters, sorts)
    return push_snapshot(
        new_snap, recipe_steps=steps, expected_snapshot=snap, cancel=cancel,
    )


def execute_truncate_oversized_cells(
    *,
    snap: TableSnapshot,
    ov: EditOverlay,
    max_chars: int,
    temp_store: TempStore,
    commit_with_overlay: Callable[..., TableSnapshot],
    cancel: CancelToken | None,
    progress: eng_types.ProgressCallback,
) -> tuple[TableSnapshot, int]:
    """Coordinate out-of-core oversized-cell truncation."""
    from csv_editor.engine import _giant_cell_guards

    new_snap, new_ov, count = _giant_cell_guards.truncate_snapshot_oversized_cells_op(
        snap,
        ov,
        max_chars,
        temp_store,
        cancel=cancel,
        progress=progress,
    )
    if count == 0:
        return snap, 0

    committed = commit_with_overlay(
        new_snap,
        source_snapshot=snap,
        columns=new_snap.columns,
        overlay=new_ov,
        cancel=cancel,
    )
    return committed, count
