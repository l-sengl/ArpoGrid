"""Central backend facade for out-of-core CSV viewing, editing, filtering, and formulas.

NOTE:
Keep all public method signatures intact across phases (see AGENTS.md & IMPLEMENTATION_PLAN.md).
No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

import csv
import sys
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np

from csv_editor.engine import (
    _arrow_utils,
    _autofill,
    _columns,
    _editing,
    _formula_recalc,
    _lifecycle,
    dates,
    formulas,
    importers,
    jagged_repair,
    mojibake,
    numbers,
    operations,
    sniffer,
)
from csv_editor.engine import types as eng_types
from csv_editor.engine.mojibake import CHARSET_PRESETS, MojibakeCandidate, MojibakeRepairConfig
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.recipe import Recipe, RecipeStep
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    CancelToken,
    CsvExportConfig,
    CsvImportConfig,
    ProgressCallback,
    TableSnapshot,
    noop_progress,
)
from csv_editor.i18n import t

# Windows-safe CSV field size limit (C long is 32-bit on 64-bit Windows).
csv.field_size_limit(min(sys.maxsize, 2_147_483_647))

# Backwards-compatible internal re-exports for callers/tests.
_ROW_ID_SCHEMA = _arrow_utils.ROW_ID_SCHEMA
_build_number_series_fn = _autofill.build_number_series_fn
_build_series_fn = _autofill.build_series_fn


class CsvEngine:
    """Thread-safe out-of-core CSV document engine backed by 65k-row Arrow IPC batches."""

    def __init__(
        self, temp_root: Path | None = None, memory_mode: eng_types.MemoryMode = "eco",
        custom_budget_mb: int | None = None, *, enable_undo: bool = True,
    ) -> None:
        self._temp_root = temp_root
        self._temp_store = TempStore(
            temp_root=temp_root, memory_mode=memory_mode, custom_budget_mb=custom_budget_mb
        )
        self._enable_undo: bool = bool(enable_undo)
        self._lock = threading.RLock()
        self._pin_cond = threading.Condition(self._lock)
        self._doc_generation, self._import_seq, self._closing, self._gc_needed = 0, 0, False, False
        self._current_snapshot: TableSnapshot | None = None
        self._undo_stack: list[TableSnapshot] = []
        self._redo_stack: list[TableSnapshot] = []
        self._pinned_snapshots: list[TableSnapshot] = []
        self._overlays: dict[int, EditOverlay] = {0: EditOverlay()}
        self._formulas: dict[int, dict[str, dict[int, str]]] = {0: {}}
        self._formula_errors: dict[int, dict[str, dict[int, str | None]]] = {0: {}}
        self._next_overlay_version, self._next_inserted_row_idx = 1, 0
        self._recipe_source_name: str = t("engine.recipe.untitled")
        self._recipe_import_config: dict[str, Any] = {}
        self._recipe_export_config: dict[str, Any] = {}
        self._recipe_steps_by_snap: dict[int, tuple[RecipeStep, ...]] = {}
        self._last_import_diagnostics = eng_types.ImportDiagnostics()
        self._last_import_config: CsvImportConfig | None = None
        self._last_repair_summary: jagged_repair.JaggedRepairSummary | None = None
        self._last_recalc_info: tuple[int, _formula_recalc.RecalcResult] | None = None
        self._stale_formulas_by_snap: dict[int, _formula_recalc.FilteredStaleState] = {}

    # --- Internal Snapshot, Pinning, Commit & TempStore GC Helpers ---

    @property
    def document_generation(self) -> int:
        with self._lock:
            return self._doc_generation

    def _iter_live_snapshots(self) -> list[TableSnapshot]:
        cur = [self._current_snapshot] if self._current_snapshot is not None else []
        return [*cur, *self._undo_stack, *self._redo_stack, *self._pinned_snapshots]
    def _is_snapshot_retained_locked(self, s: TableSnapshot) -> bool:
        return s is self._current_snapshot or s in self._undo_stack or s in self._redo_stack
    def _is_version_shared_locked(self, ver: int) -> bool:
        cur = self._current_snapshot
        return any(
            s.overlay_version == ver and s is not cur
            for s in (*self._undo_stack, *self._redo_stack)
        )
    def _collect_referenced_paths(self) -> set[Path]:
        return _arrow_utils.collect_referenced_paths(self._iter_live_snapshots())

    def _prepare_gc_locked(self, *, mark_needed: bool = False) -> tuple[set[Path], int]:
        if mark_needed:
            self._gc_needed = True
        (
            refs, wm, self._overlays, self._formulas, self._formula_errors,
            self._recipe_steps_by_snap, self._gc_needed,
        ) = _lifecycle.prune_engine_caches_locked(
            self._temp_store, self._iter_live_snapshots(), self._pinned_snapshots,
            self._is_snapshot_retained_locked, self._overlays, self._formulas,
            self._formula_errors, self._recipe_steps_by_snap, self._stale_formulas_by_snap,
        )
        return refs, wm

    def _finish_gc_unlocked(self, referenced: set[Path], watermark: int) -> list[Path]:
        return _lifecycle.finish_gc_unlocked(
            self._temp_store, self._lock, referenced, watermark, self._pinned_snapshots,
            self._is_snapshot_retained_locked, lambda f: setattr(self, "_gc_needed", f),
        )
    def _gc_temp_store(self) -> list[Path]:
        with self._lock:
            plan = self._prepare_gc_locked()
        return self._finish_gc_unlocked(*plan)
    def _run_commit(
        self, fn: Callable[[], tuple[TableSnapshot, tuple[set[Path], int] | None]]
    ) -> TableSnapshot:
        return _lifecycle.run_commit_with_unlocked_gc(
            self._lock, fn, self._gc_temp_store, self._finish_gc_unlocked
        )

    @contextmanager
    def _staging_op(self) -> Iterator[None]:
        with _lifecycle.staging_op_context(
            self._temp_store, self._lock, self._collect_referenced_paths
        ):
            yield

    @contextmanager
    def _try_pin_snapshot_with_formulas(
        self,
    ) -> Iterator[tuple[TableSnapshot, EditOverlay, dict[str, dict[int, str]]] | None]:
        with _lifecycle.try_pin_snapshot_context(
            lock=self._lock, pin_cond=self._pin_cond,
            get_state_locked=lambda: (self._closing, self._current_snapshot),
            get_overlay=self._get_overlay_for, get_formulas=self._get_formulas_for,
            pinned_snapshots=self._pinned_snapshots,
            is_retained_locked=self._is_snapshot_retained_locked,
            mark_gc_and_collect_locked=lambda: self._prepare_gc_locked(mark_needed=True),
            finish_gc_unlocked=lambda plan: self._finish_gc_unlocked(*plan),
        ) as pinned:
            yield pinned
    @contextmanager
    def _pin_snapshot(self) -> Iterator[tuple[TableSnapshot, EditOverlay]]:
        with self._pin_snapshot_with_formulas() as (snap, ov, _f):
            yield snap, ov
    @contextmanager
    def _pin_snapshot_with_formulas(
        self,
    ) -> Iterator[tuple[TableSnapshot, EditOverlay, dict[str, dict[int, str]]]]:
        with self._try_pin_snapshot_with_formulas() as pinned:
            if pinned is None:
                raise RuntimeError("No CSV document is currently loaded.")
            yield pinned

    def _reserve_inserted_row_ids(self, count: int) -> np.ndarray:
        with self._lock:
            start_idx = self._next_inserted_row_idx
            self._next_inserted_row_idx = start_idx + count
        return np.arange(start_idx, start_idx + count, dtype=np.uint32) | np.uint32(
            eng_types.INSERTED_ROW_BIT
        )
    def _alloc_overlay_version(self) -> int:
        ver = self._next_overlay_version
        self._next_overlay_version += 1
        return ver

    def _reset_document_state_locked(
        self, snapshot: TableSnapshot, overlay: EditOverlay, source_name: str,
        import_config: dict[str, Any], *, diagnostics: eng_types.ImportDiagnostics | None = None,
        import_cfg_obj: CsvImportConfig | None = None,
        repair_summary: jagged_repair.JaggedRepairSummary | None = None,
    ) -> TableSnapshot:
        self._doc_generation += 1
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._overlays, self._formulas, self._formula_errors = {0: overlay}, {0: {}}, {0: {}}
        self._next_overlay_version, self._next_inserted_row_idx = 1, 0
        self._current_snapshot, self._recipe_source_name = snapshot, source_name
        self._recipe_import_config, self._recipe_export_config = import_config, {}
        self._recipe_steps_by_snap = {id(snapshot): ()}
        self._last_import_diagnostics = diagnostics or eng_types.ImportDiagnostics()
        self._last_import_config, self._last_repair_summary = import_cfg_obj, repair_summary
        self._last_recalc_info, self._stale_formulas_by_snap, self._gc_needed = None, {}, True
        self._prepare_gc_locked()
        return snapshot

    def _check_commit_locked(
        self, expected_snap: TableSnapshot | None, expected_gen: int | None,
        cancel: CancelToken | None,
    ) -> None:
        _lifecycle.check_commit_locked(
            closing=self._closing, current_snapshot=self._current_snapshot,
            doc_generation=self._doc_generation, expected_snap=expected_snap,
            expected_gen=expected_gen, cancel=cancel, gc_fn=None,
        )

    def _push_snapshot_locked(
        self, snapshot: TableSnapshot,
        overlay: EditOverlay | Mapping[str, Mapping[int, Any]] | None = None,
        formulas: dict[str, dict[int, str]] | None = None,
        recipe_steps: tuple[RecipeStep, ...] | list[RecipeStep] | None = None,
        *, expected_snapshot: TableSnapshot | None = None,
        expected_generation: int | None = None, cancel: CancelToken | None = None,
        formula_errors: dict[str, dict[int, str | None]] | None = None,
        stale_override: tuple[_formula_recalc.FilteredStaleState | None] | None = None,
        recalc_completed: bool = False,
    ) -> tuple[TableSnapshot, tuple[set[Path], int] | None]:
        self._check_commit_locked(expected_snapshot, expected_generation, cancel)
        self._next_overlay_version, had_redo, evicted_undo, undo_off = (
            _lifecycle.apply_push_caches_locked(
                cur=self._current_snapshot, snapshot=snapshot, overlay=overlay,
                formulas_arg=formulas, formula_errors_arg=formula_errors,
                recipe_steps=recipe_steps, overlays=self._overlays, formulas_map=self._formulas,
                formula_errors=self._formula_errors,
                recipe_steps_by_snap=self._recipe_steps_by_snap, undo_stack=self._undo_stack,
                redo_stack=self._redo_stack, enable_undo=self._enable_undo,
                next_overlay_version=self._next_overlay_version,
                stale_by_snap=self._stale_formulas_by_snap, stale_override=stale_override,
                recalc_completed=recalc_completed,
            )
        )
        self._current_snapshot = snapshot
        if (active_scope := self._temp_store.active_staging_scope()) is not None:
            active_scope.mark_committed()
        need_gc = _lifecycle.should_gc_after_push_locked(
            had_redo=had_redo, evicted_undo=evicted_undo, undo_off_drop=undo_off,
            gc_needed=self._gc_needed, temp_store=self._temp_store,
            referenced_paths=self._collect_referenced_paths(),
        )
        return snapshot, (self._prepare_gc_locked() if need_gc else None)

    def _push_snapshot(self, snapshot: TableSnapshot, *args: Any, **kwargs: Any) -> TableSnapshot:
        """Commit an immutable snapshot with CAS check, MAX_UNDO_STEPS, and unlocked GC."""
        return self._run_commit(lambda: self._push_snapshot_locked(snapshot, *args, **kwargs))

    def _commit_with_overlay(
        self, snapshot_tpl: TableSnapshot, *, source_snapshot: TableSnapshot,
        description: str | None = None, columns: tuple[Any, ...] | None = None,
        overlay: EditOverlay | None = None, formulas: dict[str, dict[int, str]] | None = None,
        drop_formula_cols: Iterable[str] | None = None,
        recipe_steps: list[RecipeStep] | None = None, alloc_version: bool = True,
        expected_generation: int | None = None, cancel: CancelToken | None = None,
        formula_errors: dict[str, dict[int, str | None]] | None = None,
        recalc: _formula_recalc.RecalcResult | None = None,
        stale_override: tuple[_formula_recalc.FilteredStaleState | None] | None = None,
    ) -> TableSnapshot:
        return _lifecycle.execute_commit_with_overlay(
            lock=self._lock, snapshot_tpl=snapshot_tpl, source_snapshot=source_snapshot,
            description=description, columns=columns, overlay=overlay, formulas_arg=formulas,
            drop_formula_cols=drop_formula_cols, recipe_steps=recipe_steps,
            alloc_version=alloc_version, expected_generation=expected_generation, cancel=cancel,
            formula_errors=formula_errors, recalc=recalc, stale_override=stale_override,
            check_commit_locked_fn=self._check_commit_locked,
            get_formulas_for=self._get_formulas_for,
            alloc_overlay_version=self._alloc_overlay_version,
            push_snapshot_locked_fn=self._push_snapshot_locked,
            set_last_recalc_locked=self._set_last_recalc_locked,
            gc_on_abort=self._gc_temp_store, finish_gc_unlocked_fn=self._finish_gc_unlocked,
        )

    def _commit_materialized_result(
        self, snapshot: TableSnapshot,
        res: tuple[Any, ...] | None,
        *, formula_errors: dict[str, dict[int, str | None]] | None = None,
        recalc: _formula_recalc.RecalcResult | None = None,
    ) -> TableSnapshot:
        if res is None:
            return snapshot
        return self._commit_with_overlay(
            res[0], source_snapshot=snapshot, overlay=res[1], formulas=res[2],
            recipe_steps=res[3], alloc_version=res[4] if len(res) > 4 else True,
            formula_errors=formula_errors, recalc=recalc,
        )

    def _get_overlay_for(self, s: TableSnapshot) -> EditOverlay:
        return self._overlays.get(s.overlay_version, EditOverlay())
    def _get_formulas_for(self, s: TableSnapshot) -> dict[str, dict[int, str]]:
        return self._formulas.get(s.overlay_version, {})
    def _active_row_ids_path(self, s: TableSnapshot) -> Path | None:
        return _arrow_utils.active_row_ids_path(s)
    def _resolve_visual_rows(self, s: TableSnapshot, visual_rows: Sequence[int]) -> list[int]:
        return _arrow_utils.resolve_visual_rows(s, visual_rows, self._temp_store)
    def __enter__(self) -> CsvEngine: return self
    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: self.close()

    # --- Lifecycle & CSV I/O (Phase 1 & Phase 2) ---

    def sniff(
        self, path: Path, override: CsvImportConfig | None = None,
        *, raw_sample: tuple[bytes, int] | None = None,
    ) -> eng_types.SniffResult:
        """Auto-detect encoding, delimiter, quote char, and EOL on 256 KB + 100-row preview."""
        return sniffer.sniff_csv(path, override=override, raw_sample=raw_sample)

    def _bump_import_seq_locked(self) -> int:
        self._import_seq += 1
        return self._import_seq

    def _staged_import(
        self, cfg: CsvImportConfig, cancel: CancelToken | None, run_fn: Any,
    ) -> tuple[TableSnapshot, jagged_repair.JaggedRepairSummary | None]:
        return _lifecycle.run_engine_staged_import(
            lock=self._lock, temp_store=self._temp_store, cfg=cfg, cancel=cancel, run_fn=run_fn,
            get_state_locked=lambda: (self._closing, self._import_seq),
            bump_import_seq_locked=self._bump_import_seq_locked,
            reset_doc_locked=self._reset_document_state_locked,
            post_commit_gc_unlocked=self._gc_temp_store,
        )

    def load_csv(
        self, cfg: CsvImportConfig, cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Stream-import a CSV file into 65,536-row uncompressed Arrow IPC batches."""
        return self._staged_import(
            cfg, cancel, lambda: _lifecycle.import_csv_payload(
                importers, cfg, self._temp_store, cancel, progress
            ),
        )[0]

    @property
    def last_import_diagnostics(self) -> eng_types.ImportDiagnostics:
        with self._lock:
            return self._last_import_diagnostics
    @property
    def last_import_config(self) -> CsvImportConfig | None:
        with self._lock:
            return self._last_import_config
    @property
    def last_repair_summary(self) -> jagged_repair.JaggedRepairSummary | None:
        with self._lock:
            return self._last_repair_summary

    def load_csv_repaired(
        self, cfg: CsvImportConfig, repair_cfg: jagged_repair.JaggedRepairConfig,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> tuple[TableSnapshot, jagged_repair.JaggedRepairSummary]:
        out, sm = self._staged_import(
            cfg, cancel,
            lambda: _lifecycle.import_repaired_csv_payload(
                cfg, repair_cfg, self._temp_store, cancel, progress
            ),
        )
        return out, sm or jagged_repair.JaggedRepairSummary()

    def new_document(
        self, columns: list[str] | None = None, initial_rows: int = 0
    ) -> TableSnapshot:
        snapshot = _columns.build_new_document_snapshot(columns, initial_rows)
        with self._lock:
            if self._closing:
                raise RuntimeError("CsvEngine is closing.")
            self._import_seq += 1
            out = self._reset_document_state_locked(
                snapshot, EditOverlay(), t("engine.recipe.untitled"), {}
            )
            gc_plan = self._prepare_gc_locked()
        self._finish_gc_unlocked(*gc_plan)
        return out

    def export_csv(
        self, cfg: CsvExportConfig, only_visible: bool = False,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
        *, expected_fingerprint: Any | None = None,
    ) -> None:
        with self._pin_snapshot_with_formulas() as (snap, ov, cur_f), self._staging_op():
            _lifecycle.execute_export_csv(
                snapshot=snap, overlay=ov, cur_formulas=cur_f, cfg=cfg, only_visible=only_visible,
                temp_store=self._temp_store, lock=self._lock,
                stale_by_snap=self._stale_formulas_by_snap, cancel=cancel, progress=progress,
                expected_fingerprint=expected_fingerprint,
                get_doc_gen_locked=lambda: self._doc_generation,
                is_closing_locked=lambda: self._closing,
                set_recipe_export_cfg_locked=lambda c: setattr(self, "_recipe_export_config", c),
            )

    def close(self, *, timeout: float = 5.0) -> None:
        with self._lock:
            if self._closing:
                return
            self._closing = True
            self._doc_generation, self._import_seq = self._doc_generation + 1, self._import_seq + 1
            _lifecycle.clear_caches_on_close_locked(
                pinned_snapshots=self._pinned_snapshots, pin_cond=self._pin_cond, timeout=timeout,
                overlays=self._overlays, formulas_map=self._formulas,
                formula_errors=self._formula_errors,
                recipe_steps_by_snap=self._recipe_steps_by_snap,
                undo_stack=self._undo_stack, redo_stack=self._redo_stack,
            )
            self._current_snapshot = None
            self._stale_formulas_by_snap.clear()
            self._last_import_diagnostics = eng_types.ImportDiagnostics()
            self._last_import_config, self._last_repair_summary, self._last_recalc_info = (
                None, None, None,
            )
        self._temp_store.close_all()

    # --- Viewport Access & Undo/Redo (Phase 2) ---

    @property
    def current_snapshot(self) -> TableSnapshot:
        """Return the active immutable TableSnapshot (raises RuntimeError if no file is loaded)."""
        with self._lock:
            if self._current_snapshot is None:
                raise RuntimeError("No CSV document is currently loaded.")
            return self._current_snapshot

    def fetch_page(
        self, start_visual_row: int, count: int, col_ids: list[str] | None = None, *,
        max_display_chars: int | None = None, truncated_out: set[tuple[int, str]] | None = None,
    ) -> dict[str, list[Any]]:
        return self._pin_read(lambda s, ov: _arrow_utils.fetch_page_from_snapshot(
            s, ov, self._temp_store, start_visual_row, count, col_ids,
            max_display_chars=max_display_chars, truncated_out=truncated_out,
        ))
    def get_cell_value(self, visual_row: int, col_id: str) -> Any:
        return self._pin_read(lambda s, ov: _arrow_utils.get_cell_value_from_snapshot(
            s, ov, self._temp_store, visual_row, col_id
        ))
    def fetch_page_formulas(
        self, start_visual_row: int, count: int, col_ids: list[str] | None = None
    ) -> dict[tuple[int, str], str]:
        with self._try_pin_snapshot_with_formulas() as p:
            return {} if p is None else _arrow_utils.fetch_page_formulas_from_snapshot(
                p[0], p[2], self._temp_store, start_visual_row, count, col_ids
            )
    def fetch_page_with_formulas(
        self, start_visual_row: int, count: int, col_ids: list[str] | None = None, *,
        max_display_chars: int | None = None, truncated_out: set[tuple[int, str]] | None = None,
    ) -> tuple[dict[str, list[Any]], dict[tuple[int, str], str]]:
        with self._pin_snapshot_with_formulas() as (s, ov, f):
            return _arrow_utils.fetch_page_with_formulas_from_snapshot(
                s, ov, f, self._temp_store, start_visual_row, count, col_ids,
                max_display_chars=max_display_chars, truncated_out=truncated_out,
            )
    def fetch_page_bundle(
        self, start_visual_row: int, count: int, col_ids: list[str] | None = None, *,
        max_display_chars: int | None = None, truncated_out: set[tuple[int, str]] | None = None,
    ) -> tuple[dict[str, list[Any]], dict[tuple[int, str], str], list[int] | None]:
        with self._pin_snapshot_with_formulas() as (s, ov, f):
            return _arrow_utils.fetch_page_bundle_from_snapshot(
                s, ov, f, self._temp_store, start_visual_row, count, col_ids,
                max_display_chars=max_display_chars, truncated_out=truncated_out,
            )
    def truncate_oversized_cells(
        self, max_chars: int, cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> tuple[TableSnapshot, int]:
        with self._staging_op(), self._pin_snapshot_with_formulas() as (snap, ov, cur_f):
            return _lifecycle.execute_truncate_oversized_cells(
                snap=snap, ov=ov, cur_f=cur_f, max_chars=max_chars, temp_store=self._temp_store,
                commit_with_overlay=self._commit_with_overlay, cancel=cancel, progress=progress,
            )
    def find_visual_row_for_unfiltered_row(
        self, unfiltered_row_1based: int
    ) -> tuple[int, bool, int]:
        fn = _arrow_utils.find_visual_row_for_unfiltered_row_from_snapshot
        return self._pin_read(lambda s, _: fn(s, self._temp_store, unfiltered_row_1based))
    def has_cell_formulas(self) -> bool: return self.active_formula_count() > 0
    def active_formula_count(self) -> int:
        with self._lock:
            s = self._current_snapshot
            return 0 if s is None else _formula_recalc.count_active_formulas(
                self._formulas.get(s.overlay_version)
            )
    def get_last_recalc_summary(self) -> tuple[int, int, int, bool]:
        with self._lock:
            return _formula_recalc.recalc_summary_tuple(self._last_recalc_info)

    def get_recalc_updates_for_snapshot(
        self, snapshot: TableSnapshot
    ) -> tuple[tuple[str, int, Any], ...]:
        with self._lock:
            return _formula_recalc.recalc_updates_for_version(
                self._last_recalc_info, snapshot.overlay_version
            )

    def _set_last_recalc_locked(
        self, info: tuple[int, _formula_recalc.RecalcResult] | None
    ) -> None: self._last_recalc_info = info

    def recalculate_formulas(
        self, cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Recalculate all active cell formulas in topological order (`F9`, Undo-able)."""
        with self._staging_op(), self._pin_snapshot_with_formulas() as (snap, ov, cur_f):
            return _lifecycle.execute_recalculate_formulas(
                snap=snap, ov=ov, cur_f=cur_f, temp_store=self._temp_store, lock=self._lock,
                get_current_snapshot_locked=lambda: self._current_snapshot,
                stale_by_snap=self._stale_formulas_by_snap, formula_errors=self._formula_errors,
                set_last_recalc_locked=self._set_last_recalc_locked,
                commit_with_overlay=self._commit_with_overlay, cancel=cancel, progress=progress,
                is_version_shared_locked=self._is_version_shared_locked,
            )

    def get_cell_formula(self, visual_row: int, col_id: str) -> str | None:
        with self._try_pin_snapshot_with_formulas() as p:
            return None if p is None else _arrow_utils.get_cell_formula_from_snapshot(
                p[0], p[2], self._temp_store, visual_row, col_id
            )

    def get_cell_formula_error(self, visual_row: int, col_id: str) -> str | None:
        with self._try_pin_snapshot_with_formulas() as p:
            return None if p is None else _lifecycle.resolve_cell_formula_error(
                p[0], p[1], p[2], self._temp_store, self._lock,
                self._formulas, self._formula_errors, visual_row, col_id,
                get_doc_generation_locked=lambda: self._doc_generation,
                is_version_shared_locked=self._is_version_shared_locked,
            )

    def can_undo(self) -> bool:
        with self._lock:
            return bool(self._undo_stack)
    def can_redo(self) -> bool:
        with self._lock:
            return bool(self._redo_stack)
    @property
    def undo_description(self) -> str | None:
        with self._lock:
            cur = self._current_snapshot
            return cur.description or None if self._undo_stack and cur is not None else None
    @property
    def redo_description(self) -> str | None:
        with self._lock:
            return self._redo_stack[-1].description or None if self._redo_stack else None

    def clear_history(self) -> list[Path]:
        with self._lock:
            self._undo_stack.clear()
            self._redo_stack.clear()
            gc_plan = self._prepare_gc_locked()
        return self._finish_gc_unlocked(*gc_plan)

    def _step_history(
        self, src: list[TableSnapshot], dst: list[TableSnapshot], msg: str
    ) -> TableSnapshot:
        with self._lock:
            if not src or self._current_snapshot is None:
                raise RuntimeError(msg)
            dst.append(self._current_snapshot)
            self._current_snapshot = src.pop()
            return self._current_snapshot

    def undo(self) -> TableSnapshot:
        return self._step_history(self._undo_stack, self._redo_stack, "Nothing to undo.")
    def redo(self) -> TableSnapshot:
        return self._step_history(self._redo_stack, self._undo_stack, "Nothing to redo.")

    # --- Interactive Grid Editing, Auto-Fill, Clipboard & Rows (Phase 3 & 6) ---

    def _run_materialized_edit(self, op_fn: Callable[..., Any]) -> TableSnapshot:
        with self._staging_op(), self._pin_snapshot_with_formulas() as (snap, ov, cur_f):
            errs: dict[str, dict[int, str | None]] = {}
            rc: list[_formula_recalc.RecalcResult] = []
            res = op_fn(snap, ov, cur_f, errs, rc)
            return self._commit_materialized_result(
                snap, res, formula_errors=errs or None, recalc=rc[-1] if rc else None
            )

    def _run_fill_overlay_edit(
        self, op_fn: Callable[..., Any], desc: str | None = None,
        *, cancel: CancelToken | None = None,
    ) -> TableSnapshot:
        with self._staging_op(), self._pin_snapshot_with_formulas() as (snap, ov, cur_f):
            errs: dict[str, dict[int, str | None]] = {}
            rc: list[_formula_recalc.RecalcResult] = []
            res = op_fn(snap, ov, cur_f, errs, rc)
            return snap if res is None else self._commit_with_overlay(
                snap, source_snapshot=snap, description=res[3] if desc is None else desc,
                columns=res[0], overlay=res[1], formulas=res[2], cancel=cancel,
                formula_errors=errs or None, recalc=rc[-1] if rc else None,
            )

    def set_cells(
        self, edits: list[tuple[int, str, Any]], description: str = "Zellen bearbeiten"
    ) -> TableSnapshot:
        return self._run_fill_overlay_edit(
            lambda snap, ov, cur_f, errs, rc: _editing.set_cells_op(
                snap, edits, ov, cur_f, self._temp_store, description,
                formula_errors_out=errs, recalc_out=rc,
            )
        )

    def materialize_and_set_cells(
        self, edits: Sequence[tuple[int, int, Any]], *,
        target_min_rows: int | None = None, target_min_cols: int | None = None,
        description: str = "Zellen bearbeiten", cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        return self._run_materialized_edit(
            lambda snap, ov, cur_f, errs, rc: _editing.materialize_and_set_cells_op(
                snap, edits, ov, cur_f, self._temp_store, self._reserve_inserted_row_ids,
                target_min_rows=target_min_rows, target_min_cols=target_min_cols,
                description=description, cancel=cancel, progress=progress,
                formula_errors_out=errs, recalc_out=rc,
            )
        )

    def materialize_and_fill_selection(
        self, row_slice: slice, col_indices: Sequence[int], value_or_formula: str,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        return self._run_materialized_edit(
            lambda snap, ov, cur_f, errs, rc: _editing.materialize_and_fill_selection_op(
                snap, row_slice, col_indices, value_or_formula, ov, cur_f, self._temp_store,
                self._reserve_inserted_row_ids, cancel=cancel, progress=progress,
                formula_errors_out=errs, recalc_out=rc,
            )
        )

    def fill_selection_blocks(
        self, blocks: Sequence[tuple[slice, list[str]]], value_or_formula: str,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        return self._run_fill_overlay_edit(
            lambda snap, ov, cur_f, errs, rc: _autofill.fill_selection_blocks_on_snapshot(
                snap, blocks, value_or_formula, ov, cur_f, self._temp_store,
                cancel=cancel, progress=progress, formula_errors_out=errs, recalc_out=rc,
            ),
            t("engine.csv_engine.fill_selection"), cancel=cancel,
        )

    def materialize_and_fill_selection_blocks(
        self, blocks: Sequence[tuple[slice, Sequence[int]]], value_or_formula: str,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        return self._run_materialized_edit(
            lambda snap, ov, cur_f, errs, rc: _editing.materialize_and_fill_selection_blocks_op(
                snap, blocks, value_or_formula, ov, cur_f, self._temp_store,
                self._reserve_inserted_row_ids, cancel=cancel, progress=progress,
                formula_errors_out=errs, recalc_out=rc,
            )
        )

    def fill_selection(
        self, row_slice: slice, col_ids: list[str], value_or_formula: str,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        return self._run_fill_overlay_edit(
            lambda snap, ov, cur_f, errs, rc: _autofill.fill_selection_on_snapshot(
                snap, row_slice, col_ids, value_or_formula, ov, cur_f, self._temp_store,
                cancel=cancel, progress=progress, formula_errors_out=errs, recalc_out=rc,
            ),
            t("engine.csv_engine.fill_selection"),
        )

    def auto_fill(
        self, source_rows: slice, target_rows: slice, col_ids: list[str],
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
        copy_only: bool = False,
    ) -> TableSnapshot:
        def _op(snap: TableSnapshot, ov: EditOverlay, cur_f: dict[str, dict[int, str]],
                errs: dict[str, dict[int, str | None]],
                rc: list[_formula_recalc.RecalcResult]) -> Any:
            r = _autofill.auto_fill_op(
                snap, source_rows, target_rows, col_ids, ov, cur_f, self._temp_store,
                self._reserve_inserted_row_ids, cancel=cancel, progress=progress,
                copy_only=copy_only, formula_errors_out=errs, recalc_out=rc,
            )
            return None if r is None else (r[0], r[1], r[2], [r[3]])
        return self._run_materialized_edit(_op)

    def paste_tsv_block(
        self, start_row: int, start_col_idx: int, tsv_text: str,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress, *,
        target_col_indices: Sequence[int] | None = None,
        header_renames: Mapping[int, str] | None = None,
    ) -> TableSnapshot:
        return self._run_materialized_edit(lambda s, ov, cf, errs, rc: _editing.paste_tsv_block_op(
            s, start_row, start_col_idx, tsv_text, ov, cf, self._temp_store,
            self._reserve_inserted_row_ids, cancel=cancel, progress=progress,
            target_col_indices=target_col_indices, header_renames=header_renames,
            formula_errors_out=errs, recalc_out=rc,
        ))

    def insert_rows(self, visual_row: int, count: int = 1) -> TableSnapshot:
        return self._pin_and_apply_row_op(lambda s, _ov: _editing.insert_rows_op(
            s, visual_row, count, self._temp_store, self._reserve_inserted_row_ids
        ))

    def delete_visual_rows(
        self, row_ranges: list[slice], cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        return self._pin_and_apply_row_op(lambda s, _ov: _editing.delete_visual_rows_op(
            s, row_ranges, self._temp_store, cancel=cancel, progress=progress
        ), cancel=cancel)

    def delete_cells_shift(
        self, row_slice: slice, col_ids: Sequence[str],
        direction: Literal["up", "down", "left", "right"],
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        if direction not in ("up", "down", "left", "right"):
            raise ValueError(f"Unsupported shift direction: {direction!r}")
        return self._run_fill_overlay_edit(lambda snap, ov, cur_f, _e, _r: (
            _editing.delete_cells_shift_op(
                snap, ov, cur_f, row_slice, col_ids, direction, self._temp_store,
                cancel=cancel, progress=progress,
            )
        ))

    def _fill_right_columns(
        self, src_col_id: str, dst_col_ids: list[str], row_slice: slice,
        col_deltas: list[int] | None = None, cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        return self._run_fill_overlay_edit(
            lambda snap, ov, cur_f, err_out, recalc_flag: _autofill.fill_right_columns_op(
                snap, src_col_id, dst_col_ids, row_slice, ov, cur_f, self._temp_store,
                col_deltas=col_deltas, cancel=cancel, progress=progress,
                formula_errors_out=err_out, recalc_out=recalc_flag,
            ), t("engine.csv_engine.fill_right_desc"), cancel=cancel,
        )

    # --- Column Structure Operations (O(1) Metadata / CoW) ---

    def _commit_meta_op(
        self, op_fn: Callable[[TableSnapshot], tuple[TableSnapshot, Any] | None]
    ) -> TableSnapshot:
        def _locked() -> tuple[TableSnapshot, tuple[set[Path], int] | None]:
            res = op_fn(self.current_snapshot)
            if res is None:
                return self.current_snapshot, None
            steps = res[1] if isinstance(res[1], list) else [res[1]]
            return self._push_snapshot_locked(res[0], recipe_steps=steps)
        return self._run_commit(_locked)

    def rename_column(self, col_id: str, new_name: str) -> TableSnapshot:
        return self._commit_meta_op(lambda s: _columns.rename_column_op(s, col_id, new_name))
    def rename_columns(self, renames: Mapping[str, str]) -> TableSnapshot:
        return self._commit_meta_op(lambda s: _columns.rename_columns_op(s, renames))
    def insert_column(self, at_idx: int, name: str) -> TableSnapshot:
        return self._commit_meta_op(lambda s: _columns.insert_column_op(s, at_idx, name))
    def reorder_columns(self, col_ids: list[str]) -> TableSnapshot:
        return self._commit_meta_op(lambda s: _columns.reorder_columns_op(s, col_ids))

    def promote_row_to_header(
        self, visual_row: int, *, delete_above: bool = False,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        return self._pin_and_apply_row_op(lambda s, ov: _columns.promote_row_to_header_op(
            s, visual_row, ov, self._temp_store, _editing.delete_visual_rows_op,
            delete_above=delete_above, cancel=cancel, progress=progress,
        ), cancel=cancel)

    def demote_header_to_row(self) -> TableSnapshot:
        with self._staging_op(), self._pin_snapshot() as (snap, cur_ov):
            new_snap, new_ov, step = _columns.demote_header_to_row_op(
                snap, cur_ov, self._temp_store, self._reserve_inserted_row_ids,
                _editing.insert_rows_op,
            )
            return self._commit_with_overlay(
                new_snap, source_snapshot=snap, overlay=new_ov, recipe_steps=[step]
            )

    def delete_columns(self, col_ids: list[str]) -> TableSnapshot:
        with self._staging_op(), self._pin_snapshot_with_formulas() as (snap, cur_ov, cur_f):
            res = _columns.delete_columns_op(snap, col_ids, cur_ov, cur_f, self._temp_store)
            return snap if res is None else self._commit_with_overlay(
                res[0], source_snapshot=snap, overlay=res[1], formulas=res[2],
                recipe_steps=[res[3]], alloc_version=res[4],
            )

    def duplicate_column(
        self, col_id: str, target_idx: int | None = None, new_name: str | None = None
    ) -> TableSnapshot:
        def _locked() -> tuple[TableSnapshot, tuple[set[Path], int] | None]:
            s = self.current_snapshot
            ns, ov, f, step = _columns.duplicate_column_op(
                s, col_id, self._get_overlay_for(s), self._get_formulas_for(s),
                self._alloc_overlay_version, target_idx=target_idx, new_name=new_name,
            )
            return self._push_snapshot_locked(ns, overlay=ov, formulas=f, recipe_steps=[step])
        return self._run_commit(_locked)

    # --- Filtering, Multi-Column Sorting, Search/Replace & Stats (Phase 4) ---

    @staticmethod
    def validate_regex_pattern(pattern: str, case_sensitive: bool = False) -> str | None:
        return operations.validate_regex_pattern(pattern, case_sensitive=case_sensitive)
    @staticmethod
    def get_regex_fallback_warning(pattern: str, case_sensitive: bool = False) -> str | None:
        return operations.get_regex_fallback_warning(pattern, case_sensitive=case_sensitive)
    def apply_filters_and_sort(
        self, filters: list[eng_types.FilterCondition], sorts: list[eng_types.SortSpec],
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        with self._staging_op(), self._pin_snapshot_with_formulas() as (snap, ov, cur_f):
            return _lifecycle.execute_apply_filters_and_sort(
                snap=snap, ov=ov, cur_f=cur_f, filters=filters, sorts=sorts,
                temp_store=self._temp_store, lock=self._lock,
                get_current_snapshot_locked=lambda: self._current_snapshot,
                stale_by_snap=self._stale_formulas_by_snap, formula_errors=self._formula_errors,
                set_last_recalc_locked=self._set_last_recalc_locked,
                commit_with_overlay=self._commit_with_overlay, push_snapshot=self._push_snapshot,
                cancel=cancel, progress=progress,
            )
    def distinct_column_sample(
        self, col_id: str, limit: int = 1_000, cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress, cascade: bool = True,
    ) -> tuple[list[str], bool]:
        with self._pin_snapshot() as (snap, ov):
            return operations.distinct_column_sample_op(
                snap, col_id, limit, ov, self._temp_store,
                cancel=cancel, progress=progress, cascade=cascade,
            )
    def find_next(
        self, query: str, start_row: int, start_col: int,
        col_ids: list[str] | None = None, regex: bool = False, case_sensitive: bool = False,
        cancel: CancelToken | None = None,
        selection_blocks: list[tuple[slice, list[str]]] | None = None,
    ) -> tuple[int, str] | None:
        with self._pin_snapshot() as (snap, ov):
            return operations.find_next_op(
                snap, query, start_row, start_col, col_ids, regex, case_sensitive,
                ov, self._temp_store, cancel=cancel, selection_blocks=selection_blocks,
            )
    def replace_all(
        self, query: str, replacement: str, col_ids: list[str] | None = None,
        regex: bool = False, case_sensitive: bool = False,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
        selection_blocks: list[tuple[slice, list[str]]] | None = None,
    ) -> tuple[TableSnapshot, int]:
        with self._staging_op(), self._pin_snapshot_with_formulas() as (snap, ov, cur_f0):
            return _lifecycle.execute_replace_all(
                snap=snap, ov=ov, cur_f0=cur_f0, temp_store=self._temp_store, lock=self._lock,
                get_formulas_for=self._get_formulas_for,
                commit_with_overlay=self._commit_with_overlay,
                query=query, replacement=replacement, col_ids=col_ids, regex=regex,
                case_sensitive=case_sensitive, cancel=cancel, progress=progress,
                selection_blocks=selection_blocks,
            )
    def compute_selection_stats(
        self, row_ranges: list[slice], col_ids: list[str],
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> eng_types.SelectionStats:
        """Compute Count, Non-Empty, Numeric Count, Sum, Avg, Min, Max for selected cells."""
        with self._pin_snapshot() as (snapshot, overlay):
            return operations.compute_selection_stats_op(
                snapshot, row_ranges, col_ids, overlay, self._temp_store,
                cancel=cancel, progress=progress,
            )

    # ------------------------------------------------------------------
    # Bulk Operations & Calculated / Python Columns (Phase 5 & Phase 6)
    # ------------------------------------------------------------------

    def _pin_and_apply_row_op(
        self, op_fn: Any, step_fn: Any = None, cancel: CancelToken | None = None,
    ) -> TableSnapshot:
        with self._staging_op(), self._pin_snapshot() as (snap, ov):
            res = op_fn(snap, ov)
            if res is None or res is snap:
                return snap
            new_snap, steps = (res[0], [res[1]]) if isinstance(res, tuple) else (
                res, [step_fn()] if step_fn is not None else None
            )
            return self._push_snapshot(
                new_snap, recipe_steps=steps, expected_snapshot=snap, cancel=cancel
            )

    def delete_filtered_rows(
        self, keep_instead_of_delete: bool = False,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        return self._pin_and_apply_row_op(
            lambda s, _ov: operations.delete_filtered_rows_op(
                s, keep_instead_of_delete, self._temp_store, cancel=cancel, progress=progress
            ), lambda: _columns.build_delete_filtered_recipe_step(keep_instead_of_delete), cancel
        )

    def delete_every_nth_row(
        self, n: int, offset: int = 0, on_visible_only: bool = True,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        return self._pin_and_apply_row_op(
            lambda s, _ov: operations.delete_every_nth_row_op(
                s, n, offset, on_visible_only, self._temp_store, cancel=cancel, progress=progress
            ), lambda: _columns.build_delete_nth_recipe_step(n, offset, on_visible_only), cancel
        )
    def deduplicate(
        self, subset_col_ids: list[str], keep: Literal["first", "last"] = "first",
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> tuple[TableSnapshot, int]:
        with self._staging_op(), self._pin_snapshot() as (snap, ov):
            new_snap, removed = operations.deduplicate_op(
                snap, subset_col_ids, keep, ov, self._temp_store, cancel=cancel, progress=progress
            )
            if removed == 0 or new_snap is snap:
                return snap, 0
            step = _columns.build_deduplicate_recipe_step(snap, subset_col_ids, keep)
            return self._push_snapshot(
                new_snap, recipe_steps=[step], expected_snapshot=snap, cancel=cancel
            ), removed
    def _run_col_transform(
        self, op_fn: Callable[[TableSnapshot, EditOverlay], tuple[Any, EditOverlay]],
        desc: str, step_fn: Callable[[TableSnapshot], RecipeStep],
        drop_cols: list[str] | None = None, cancel: CancelToken | None = None,
        *, skip_unchanged: bool = False,
    ) -> TableSnapshot:
        with self._staging_op(), self._pin_snapshot() as (snap, ov):
            new_cols, new_ov = op_fn(snap, ov)
            if skip_unchanged and new_cols == snap.columns and new_ov is ov:
                return snap
            return self._commit_with_overlay(
                snap, source_snapshot=snap, description=desc, columns=new_cols, overlay=new_ov,
                drop_formula_cols=drop_cols, recipe_steps=[step_fn(snap)], cancel=cancel,
            )
    def transform_text(
        self, col_ids: list[str], mode: eng_types.TextTransformMode,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        return self._run_col_transform(
            lambda s, ov: operations.transform_text_op(
                s, col_ids, mode, ov, self._temp_store, cancel=cancel, progress=progress
            ), t("engine.csv_engine.text_transform_desc", mode=mode),
            lambda s: _columns.build_transform_text_recipe_step(s, col_ids, mode),
            col_ids, cancel, skip_unchanged=True,
        )
    def split_text_to_columns(
        self, col_id: str, delimiter: str, max_splits: int = 0,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
        trim_whitespace: bool = False, quote_char: str = "",
    ) -> TableSnapshot:
        return self._run_col_transform(
            lambda s, ov: operations.split_text_to_columns_op(
                s, col_id, delimiter, max_splits, ov, self._temp_store, cancel=cancel,
                progress=progress, trim_whitespace=trim_whitespace, quote_char=quote_char,
            ), t("engine.csv_engine.split_desc"),
            lambda s: _columns.build_split_text_recipe_step(
                s, col_id, delimiter, max_splits, trim_whitespace, quote_char
            ), cancel=cancel,
        )

    def preview_expression(
        self, expr_text: str, mode: eng_types.ExpressionMode,
        source_col_id: str | None = None, sample_rows: int = 20,
        cancel: eng_types.CancelToken | None = None,
    ) -> list[tuple[Any, Any]]:
        return self._pin_read(lambda s, ov: formulas.preview_expression_op(
            s, expr_text, mode, source_col_id, sample_rows, ov, self._temp_store, cancel=cancel,
        ))
    def apply_expression_column(
        self, target_col_name: str, overwrite_col_id: str | None, expr_text: str,
        mode: eng_types.ExpressionMode, only_visible: bool = False,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        return self._run_col_transform(
            lambda s, ov: formulas.apply_expression_column_op(
                s, target_col_name, overwrite_col_id, expr_text, mode, only_visible,
                ov, self._temp_store, cancel=cancel, progress=progress,
            ), t("engine.csv_engine.calc_col_desc", name=target_col_name),
            lambda s: _columns.build_expression_column_recipe_step(
                s, target_col_name, overwrite_col_id, expr_text, mode, only_visible
            ), [overwrite_col_id] if overwrite_col_id is not None else None, cancel,
        )
    def sample_non_ascii_scan(
        self, col_id: str, max_samples: int = 200, max_scan_batches: int = 20,
        cancel_token: CancelToken | None = None, *, deep_scan: bool = False,
        progress_cb: ProgressCallback | None = None,
    ) -> mojibake.NonAsciiSampleResult:
        return self._pin_read(lambda s, ov: _lifecycle.sample_non_ascii_scan_single_col(
            s, col_id, ov, self._temp_store, max_samples, max_scan_batches,
            cancel_token, deep_scan=deep_scan, progress=progress_cb or noop_progress,
        ))
    def sample_non_ascii_values(
        self, col_id: str, max_samples: int = 200, max_scan_batches: int = 20,
        cancel_token: CancelToken | None = None, *, deep_scan: bool = False,
        progress_cb: ProgressCallback | None = None,
    ) -> list[str]:
        return self.sample_non_ascii_scan(
            col_id, max_samples, max_scan_batches, cancel_token,
            deep_scan=deep_scan, progress_cb=progress_cb).samples
    def sample_non_ascii_scan_multi(
        self, col_ids: list[str], max_samples: int = 200, max_scan_batches: int = 20,
        cancel_token: CancelToken | None = None, *, deep_scan: bool = False,
        progress_cb: ProgressCallback | None = None,
    ) -> mojibake.NonAsciiSampleResult:
        if not col_ids:
            return mojibake.NonAsciiSampleResult([], [])
        return self._pin_read(lambda s, ov: _columns.sample_non_ascii_scan_multi_op(
            s, col_ids, ov, self._temp_store, max_samples=max_samples,
            max_scan_batches=max_scan_batches, cancel_token=cancel_token,
            deep_scan=deep_scan, progress=progress_cb or noop_progress))
    def sample_non_ascii_values_multi(
        self, col_ids: list[str], max_samples: int = 200, max_scan_batches: int = 20,
        cancel_token: CancelToken | None = None, *, deep_scan: bool = False,
        progress_cb: ProgressCallback | None = None,
    ) -> list[str]:
        return self.sample_non_ascii_scan_multi(
            col_ids, max_samples, max_scan_batches, cancel_token,
            deep_scan=deep_scan, progress_cb=progress_cb).samples
    def analyze_mojibake(
        self, col_id: str, expected_chars: str = CHARSET_PRESETS["de"],
        max_samples: int = 200, max_scan_batches: int = 20,
        cancel_token: CancelToken | None = None,
    ) -> list[MojibakeCandidate]:
        return mojibake.detect_mojibake_candidates(self.sample_non_ascii_values(
            col_id, max_samples, max_scan_batches, cancel_token=cancel_token,
        ), expected_chars=expected_chars)
    def apply_mojibake_repair(
        self, config: MojibakeRepairConfig,
        progress_cb: ProgressCallback | None = None, cancel_token: CancelToken | None = None,
    ) -> TableSnapshot:
        eff_prog = progress_cb if progress_cb is not None else noop_progress
        with self._staging_op(), self._pin_snapshot() as (snap, ov):
            res = _lifecycle.mojibake_repair_payload(
                snap, ov, self._temp_store, config, cancel_token, eff_prog
            )
            return snap if res is None else self._commit_with_overlay(
                snap, source_snapshot=snap, description=res[2], columns=res[0], overlay=res[1],
                drop_formula_cols=(res[4] if (config.in_place and res[4]) else None),
                recipe_steps=[res[3]], cancel=cancel_token,
            )

    def _run_col_conversion(
        self, op_fn: Callable[[TableSnapshot, EditOverlay], tuple[TableSnapshot, EditOverlay, Any]],
        step_fn: Callable[[TableSnapshot], RecipeStep],
        drop_cols: list[str] | None, cancel: CancelToken | None,
    ) -> TableSnapshot:
        with self._staging_op(), self._pin_snapshot() as (snap, ov):
            new_snap, new_ov, _ = op_fn(snap, ov)
            return snap if new_snap is snap else self._commit_with_overlay(
                new_snap, source_snapshot=snap, overlay=new_ov,
                drop_formula_cols=drop_cols, recipe_steps=[step_fn(snap)], cancel=cancel,
            )
    def _pin_read(self, fn: Callable[[TableSnapshot, EditOverlay], Any]) -> Any:
        with self._pin_snapshot() as (snap, ov):
            return fn(snap, ov)
    def preview_date_conversion(
        self, config: eng_types.DateConversionConfig, max_samples: int = 20,
        *, samples_cache: dict[str, list[Any]] | None = None,
    ) -> list[tuple[Any, Any]]:
        return self._pin_read(lambda s, ov: dates.preview_date_conversion_from_snapshot(
            s, self._temp_store, ov, config, max_samples, samples_cache=samples_cache
        ))
    def convert_date_format(
        self, config: eng_types.DateConversionConfig,
        progress_cb: ProgressCallback | None = None, cancel_token: CancelToken | None = None,
    ) -> TableSnapshot:
        prog = progress_cb if progress_cb is not None else noop_progress
        return self._run_col_conversion(
            lambda s, ov: dates.apply_date_conversion_op(
                s, self._temp_store, ov, config, progress=prog, cancel=cancel_token
            ), lambda s: _columns.build_date_conversion_recipe_step(s, config),
            config.col_ids if config.in_place else None, cancel_token,
        )
    def preview_column_type_conversion(
        self, config: eng_types.ColumnTypeConversionConfig, max_samples: int = 20,
        *, samples_cache: dict[str, list[Any]] | None = None,
    ) -> list[tuple[Any, Any]]:
        return self._pin_read(lambda s, ov: numbers.preview_column_type_conversion_from_snapshot(
            s, self._temp_store, ov, config, max_samples, samples_cache=samples_cache
        ))
    def convert_column_type(
        self, config: eng_types.ColumnTypeConversionConfig,
        progress_cb: ProgressCallback | None = None, cancel_token: CancelToken | None = None,
    ) -> TableSnapshot:
        prog = progress_cb if progress_cb is not None else noop_progress
        return self._run_col_conversion(
            lambda s, ov: numbers.apply_column_type_conversion_op(
                s, self._temp_store, ov, config, progress=prog, cancel=cancel_token
            ), lambda s: _columns.build_column_type_recipe_step(s, config),
            config.col_ids if config.in_place else None, cancel_token,
        )

    def get_active_recipe(self, name: str | None = None) -> Recipe:
        with self._lock:
            cur = self._current_snapshot
            steps = self._recipe_steps_by_snap.get(id(cur), ()) if cur is not None else ()
            return Recipe(
                name=name or self._recipe_source_name,
                import_config=dict(self._recipe_import_config),
                steps=steps, export_config=dict(self._recipe_export_config),
            )
    def get_memory_status(self) -> eng_types.MemoryStatus:
        return self._temp_store.get_memory_status()
    def set_memory_mode(
        self, mode: eng_types.MemoryMode, custom_budget_mb: int | None = None
    ) -> eng_types.MemoryStatus:
        return self._temp_store.set_memory_mode(mode, custom_budget_mb=custom_budget_mb)
    def _run_jagged_op(
        self, op_fn: Callable[..., Any], empty_tail: tuple[Any, ...], cancel: CancelToken | None,
    ) -> tuple[Any, ...]:
        with self._staging_op(), self._pin_snapshot_with_formulas() as (snap, ov, cur_f):
            res = op_fn(snap, ov, cur_f)
            if res is None:
                return (snap, *empty_tail)
            return (
                self._commit_with_overlay(
                    res[0], source_snapshot=snap, overlay=res[1], formulas=res[2], cancel=cancel
                ), *res[3:],
            )
    def collapse_cells_and_shift_left(
        self, *, mode: jagged_repair.CollapseMode, start_col_idx: int,
        end_col_idx: int | None = None, target_col_count: int | None = None,
        scope: jagged_repair.CollapseScope = "selected", row_ranges: Sequence[slice] = (),
        joiner: str = ";", drop_empty_overhang_cols: bool = False,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> tuple[TableSnapshot, int, int]:
        out = self._run_jagged_op(
            lambda s, ov, cf: jagged_repair.collapse_cells_and_shift_left_op(
                s, ov, cf, self._temp_store, mode=mode, start_col_idx=start_col_idx,
                end_col_idx=end_col_idx, target_col_count=target_col_count, scope=scope,
                row_ranges=row_ranges, joiner=joiner,
                drop_empty_overhang_cols=drop_empty_overhang_cols, cancel=cancel, progress=progress,
            ), (0, 0), cancel,
        )
        return out[0], out[1], out[2]
    def preview_merge_next_unfiltered_row(
        self, visual_row: int, col_idx: int
    ) -> jagged_repair.MergeRowPreview:
        return self._pin_read(lambda s, ov: jagged_repair.inspect_merge_next_unfiltered_row(
            s, visual_row, col_idx, ov, self._temp_store
        ))
    def merge_next_unfiltered_row(
        self, visual_row: int, col_idx: int, *, allow_overwrite: bool = False,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> tuple[TableSnapshot, jagged_repair.MergeRowPreview | None]:
        out = self._run_jagged_op(lambda s, ov, cf: jagged_repair.merge_next_unfiltered_row_op(
            s, visual_row, col_idx, ov, cf, self._temp_store,
            allow_overwrite=allow_overwrite, cancel=cancel, progress=progress,
        ), (None,), cancel)
        return out[0], out[1]
