"""Central backend facade for out-of-core CSV viewing, editing, filtering, and formulas.

NOTE:
Keep all public method signatures intact across phases (see AGENTS.md & IMPLEMENTATION_PLAN.md).
No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

import csv
import sys
import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from csv_editor.engine import (
    _arrow_utils,
    _autofill,
    _columns,
    _editing,
    dates,
    exporter,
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
    INSERTED_ROW_BIT,
    MAX_UNDO_STEPS,
    OVERLAY_PROMOTION_THRESHOLD,
    CancelToken,
    CsvExportConfig,
    CsvImportConfig,
    ImportDiagnostics,
    MemoryMode,
    MemoryStatus,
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
        self,
        temp_root: Path | None = None,
        memory_mode: MemoryMode = "eco",
        custom_budget_mb: int | None = None,
    ) -> None:
        self._temp_root = temp_root
        self._temp_store = TempStore(
            temp_root=temp_root, memory_mode=memory_mode, custom_budget_mb=custom_budget_mb
        )
        self._lock = threading.RLock()
        self._current_snapshot: TableSnapshot | None = None
        self._undo_stack: list[TableSnapshot] = []
        self._redo_stack: list[TableSnapshot] = []
        self._pinned_snapshots: list[TableSnapshot] = []
        self._overlays: dict[int, EditOverlay] = {0: EditOverlay()}
        self._formulas: dict[int, dict[str, dict[int, str]]] = {0: {}}
        self._next_overlay_version: int = 1
        self._next_inserted_row_idx: int = 0
        self._recipe_source_name: str = t("engine.recipe.untitled")
        self._recipe_import_config: dict[str, Any] = {}
        self._recipe_export_config: dict[str, Any] = {}
        self._recipe_steps_by_snap: dict[int, tuple[RecipeStep, ...]] = {}
        self._last_import_diagnostics: ImportDiagnostics = ImportDiagnostics()
        self._last_import_config: CsvImportConfig | None = None
        self._last_repair_summary: jagged_repair.JaggedRepairSummary | None = None

    # ------------------------------------------------------------------
    # Internal Snapshot, Pinning, Commit & TempStore GC Helpers
    # ------------------------------------------------------------------

    def _iter_live_snapshots(self) -> list[TableSnapshot]:
        snaps: list[TableSnapshot] = []
        if self._current_snapshot is not None:
            snaps.append(self._current_snapshot)
        snaps.extend(self._undo_stack)
        snaps.extend(self._redo_stack)
        snaps.extend(self._pinned_snapshots)
        return snaps

    def _collect_referenced_paths(self) -> set[Path]:
        """Collect Arrow IPC paths referenced by current, undo, redo, and pinned snapshots."""
        return _arrow_utils.collect_referenced_paths(self._iter_live_snapshots())

    def _gc_temp_store(self) -> list[Path]:
        """Release all unreferenced Arrow IPC files and obsolete overlay versions."""
        live = self._iter_live_snapshots()
        removed = self._temp_store.release_unreferenced(_arrow_utils.collect_referenced_paths(live))
        active_vers = {0, *(s.overlay_version for s in live)}
        self._overlays = {k: v for k, v in self._overlays.items() if k in active_vers}
        self._formulas = {k: v for k, v in self._formulas.items() if k in active_vers}
        active_sids = {id(s) for s in live}
        self._recipe_steps_by_snap = {
            k: v for k, v in self._recipe_steps_by_snap.items() if k in active_sids
        }
        return removed

    @contextmanager
    def _try_pin_snapshot_with_formulas(
        self,
    ) -> Iterator[tuple[TableSnapshot, EditOverlay, dict[str, dict[int, str]]] | None]:
        """Pin the active snapshot if loaded, or yield `None` when no document is open."""
        with self._lock:
            snapshot = self._current_snapshot
            if snapshot is None:
                yield None
                return
            overlay = self._get_overlay_for(snapshot)
            cur_formulas = self._get_formulas_for(snapshot)
            self._pinned_snapshots.append(snapshot)
        try:
            yield snapshot, overlay, cur_formulas
        finally:
            with self._lock:
                try:
                    self._pinned_snapshots.remove(snapshot)
                except ValueError:
                    pass

    @contextmanager
    def _pin_snapshot(self) -> Iterator[tuple[TableSnapshot, EditOverlay]]:
        """Pin the active snapshot so concurrent Undo/GC cannot delete its IPC files."""
        with self._pin_snapshot_with_formulas() as (snapshot, overlay, _formulas):
            yield snapshot, overlay

    @contextmanager
    def _pin_snapshot_with_formulas(
        self,
    ) -> Iterator[tuple[TableSnapshot, EditOverlay, dict[str, dict[int, str]]]]:
        """Pin the active snapshot along with its immutable overlay and formula references."""
        with self._try_pin_snapshot_with_formulas() as pinned:
            if pinned is None:
                raise RuntimeError("No CSV document is currently loaded.")
            yield pinned

    def _reserve_inserted_row_ids(self, count: int) -> np.ndarray:
        """Atomically allocate `count` synthetic `INSERTED_ROW_BIT` UInt32 row IDs."""
        with self._lock:
            start_idx = self._next_inserted_row_idx
            self._next_inserted_row_idx = start_idx + count
        return np.arange(start_idx, start_idx + count, dtype=np.uint32) | np.uint32(
            INSERTED_ROW_BIT
        )

    def _alloc_overlay_version(self) -> int:
        ver = self._next_overlay_version
        self._next_overlay_version += 1
        return ver

    def _reset_document_state_locked(
        self, snapshot: TableSnapshot, overlay: EditOverlay, source_name: str,
        import_config: dict[str, Any], *,
        diagnostics: ImportDiagnostics | None = None,
        import_cfg_obj: CsvImportConfig | None = None,
        repair_summary: jagged_repair.JaggedRepairSummary | None = None,
    ) -> TableSnapshot:
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._overlays = {0: overlay}
        self._formulas = {0: {}}
        self._next_overlay_version = 1
        self._next_inserted_row_idx = 0
        self._current_snapshot = snapshot
        self._recipe_source_name = source_name
        self._recipe_import_config = import_config
        self._recipe_export_config = {}
        self._recipe_steps_by_snap = {id(snapshot): ()}
        self._last_import_diagnostics = diagnostics or ImportDiagnostics()
        self._last_import_config = import_cfg_obj
        self._last_repair_summary = repair_summary
        self._gc_temp_store()
        return snapshot

    def _push_snapshot(
        self, snapshot: TableSnapshot,
        overlay: EditOverlay | Mapping[str, Mapping[int, Any]] | None = None,
        formulas: dict[str, dict[int, str]] | None = None,
        recipe_steps: tuple[RecipeStep, ...] | list[RecipeStep] | None = None,
    ) -> TableSnapshot:
        """Commit a new immutable snapshot, enforce MAX_UNDO_STEPS, and run TempStore GC."""
        with self._lock:
            cur = self._current_snapshot
            prev_steps = self._recipe_steps_by_snap.get(id(cur), ()) if cur is not None else ()
            if overlay is not None:
                self._overlays[snapshot.overlay_version] = (
                    overlay if isinstance(overlay, EditOverlay) else EditOverlay(overlay)
                )
            if formulas is not None:
                self._formulas[snapshot.overlay_version] = formulas
            elif snapshot.overlay_version not in self._formulas:
                prev_ver = cur.overlay_version if cur is not None else 0
                self._formulas[snapshot.overlay_version] = self._formulas.get(prev_ver, {})
            if snapshot.overlay_version >= self._next_overlay_version:
                self._next_overlay_version = snapshot.overlay_version + 1
            if cur is not None:
                self._undo_stack.append(cur)
                while len(self._undo_stack) > MAX_UNDO_STEPS:
                    self._undo_stack.pop(0)
            self._redo_stack.clear()
            self._current_snapshot = snapshot
            extra = tuple(recipe_steps) if recipe_steps else ()
            self._recipe_steps_by_snap[id(snapshot)] = prev_steps + extra
            self._gc_temp_store()
            return snapshot

    def _commit_with_overlay(
        self, snapshot_tpl: TableSnapshot, *, source_snapshot: TableSnapshot,
        description: str | None = None, columns: tuple[Any, ...] | None = None,
        overlay: EditOverlay | None = None, formulas: dict[str, dict[int, str]] | None = None,
        drop_formula_cols: Iterable[str] | None = None,
        recipe_steps: list[RecipeStep] | None = None, alloc_version: bool = True,
    ) -> TableSnapshot:
        """Atomically allocate an overlay version, drop stale formulas if requested, and commit."""
        with self._lock:
            final_formulas = formulas
            if final_formulas is None and drop_formula_cols is not None:
                cur_f = self._get_formulas_for(source_snapshot)
                cleaned = _arrow_utils.drop_formulas_for_columns(cur_f, drop_formula_cols)
                final_formulas = cleaned if cleaned is not None else cur_f
            new_ver = (
                self._alloc_overlay_version() if alloc_version else source_snapshot.overlay_version
            )
            updates: dict[str, Any] = {"overlay_version": new_ver}
            if description is not None:
                updates["description"] = description
            if columns is not None:
                updates["columns"] = columns
            return self._push_snapshot(
                replace(snapshot_tpl, **updates),
                overlay=overlay, formulas=final_formulas, recipe_steps=recipe_steps,
            )

    def _commit_materialized_result(
        self, snapshot: TableSnapshot,
        res: tuple[
            TableSnapshot, EditOverlay | None, dict[str, dict[int, str]], list[RecipeStep], bool
        ] | None,
    ) -> TableSnapshot:
        if res is None:
            return snapshot
        tpl, new_ov, new_f, steps, needs_ver = res
        return self._commit_with_overlay(
            tpl, source_snapshot=snapshot, overlay=new_ov,
            formulas=new_f, recipe_steps=steps, alloc_version=needs_ver,
        )

    def _get_overlay_for(self, snapshot: TableSnapshot) -> EditOverlay:
        return self._overlays.get(snapshot.overlay_version, EditOverlay())

    def _get_formulas_for(self, snapshot: TableSnapshot) -> dict[str, dict[int, str]]:
        return self._formulas.get(snapshot.overlay_version, {})

    def _active_row_ids_path(self, snapshot: TableSnapshot) -> Path | None:
        return _arrow_utils.active_row_ids_path(snapshot)

    def _resolve_visual_rows(
        self, snapshot: TableSnapshot, visual_rows: Sequence[int]
    ) -> list[int]:
        return _arrow_utils.resolve_visual_rows(snapshot, visual_rows, self._temp_store)

    def __enter__(self) -> CsvEngine:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Lifecycle & CSV I/O (Phase 1 & Phase 2)
    # ------------------------------------------------------------------

    def sniff(self, path: Path, override: CsvImportConfig | None = None) -> eng_types.SniffResult:
        """Auto-detect encoding, delimiter, quote char, and EOL on 256 KB + 100-row preview."""
        return sniffer.sniff_csv(path, override=override)

    def load_csv(
        self, cfg: CsvImportConfig, cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Stream-import a CSV file into 65,536-row uncompressed Arrow IPC batches."""
        unparsable_overrides: dict[str, dict[int, str]] = {}
        diagnostics: list[ImportDiagnostics] = []
        snapshot = importers.import_to_ipc(
            cfg, self._temp_store, cancel=cancel, progress=progress,
            memory_mode=self._temp_store.memory_mode,
            unparsable_overrides_out=unparsable_overrides,
            diagnostics_out=diagnostics,
        )
        overlay = EditOverlay(unparsable_overrides) if unparsable_overrides else EditOverlay()
        with self._lock:
            return self._reset_document_state_locked(
                snapshot, overlay, t("engine.recipe.named", stem=Path(cfg.path).stem),
                _columns.serialize_import_config(cfg),
                diagnostics=diagnostics[0] if diagnostics else ImportDiagnostics(),
                import_cfg_obj=cfg,
            )

    @property
    def last_import_diagnostics(self) -> ImportDiagnostics:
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
        """Stream-repair and import a jagged CSV file via Weg 2 structural solver."""
        unparsable: dict[str, dict[int, str]] = {}
        diags: list[ImportDiagnostics] = []
        summaries: list[jagged_repair.JaggedRepairSummary] = []
        snap = jagged_repair.import_repaired_csv_to_ipc(
            cfg, repair_cfg, self._temp_store, cancel=cancel, progress=progress,
            unparsable_overrides_out=unparsable, diagnostics_out=diags, summary_out=summaries,
        )
        summary = summaries[0] if summaries else jagged_repair.JaggedRepairSummary()
        with self._lock:
            return (
                self._reset_document_state_locked(
                    snap, EditOverlay(unparsable) if unparsable else EditOverlay(),
                    t("engine.recipe.named", stem=Path(cfg.path).stem),
                    _columns.serialize_import_config(cfg),
                    diagnostics=diags[0] if diags else ImportDiagnostics(),
                    import_cfg_obj=cfg, repair_summary=summary,
                ),
                summary,
            )

    def new_document(
        self, columns: list[str] | None = None, initial_rows: int = 0
    ) -> TableSnapshot:
        """Create a fresh writable empty TableSnapshot and release all previous document state."""
        snapshot = _columns.build_new_document_snapshot(columns, initial_rows)
        with self._lock:
            return self._reset_document_state_locked(
                snapshot, EditOverlay(), t("engine.recipe.untitled"), {}
            )

    def export_csv(
        self, cfg: CsvExportConfig, only_visible: bool = False,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> None:
        """Stream current document state (including overlays & row masks) out to a CSV file."""
        with self._pin_snapshot() as (snapshot, overlay):
            exporter.export_snapshot_to_csv(
                snapshot=snapshot, cfg=cfg, temp_store=self._temp_store,
                only_visible=only_visible, overlay=overlay, cancel=cancel, progress=progress,
            )
        with self._lock:
            self._recipe_export_config = _columns.serialize_export_config(cfg, only_visible)

    def close(self) -> None:
        """Deterministically close all file handles and remove the session temporary directory."""
        with self._lock:
            self._current_snapshot = None
            self._undo_stack.clear()
            self._redo_stack.clear()
            self._pinned_snapshots.clear()
            self._overlays.clear()
            self._formulas.clear()
            self._last_import_diagnostics = ImportDiagnostics()
            self._last_import_config = None
            self._last_repair_summary = None
            self._temp_store.close_all()

    # ------------------------------------------------------------------
    # Viewport Access & Undo/Redo (Phase 2)
    # ------------------------------------------------------------------

    @property
    def current_snapshot(self) -> TableSnapshot:
        """Return the active immutable TableSnapshot (raises RuntimeError if no file is loaded)."""
        with self._lock:
            if self._current_snapshot is None:
                raise RuntimeError("No CSV document is currently loaded.")
            return self._current_snapshot

    def fetch_page(
        self, start_visual_row: int, count: int, col_ids: list[str] | None = None
    ) -> dict[str, list[Any]]:
        """Fetch a slice of visual rows as plain Python lists (never expose live Arrow buffers)."""
        with self._pin_snapshot() as (snapshot, overlay):
            return _arrow_utils.fetch_page_from_snapshot(
                snapshot, overlay, self._temp_store, start_visual_row, count, col_ids
            )

    def fetch_page_formulas(
        self, start_visual_row: int, count: int, col_ids: list[str] | None = None
    ) -> dict[tuple[int, str], str]:
        """Fetch session-cached Calc formulas for a visual row slice (background-thread safe)."""
        with self._try_pin_snapshot_with_formulas() as pinned:
            if pinned is None:
                return {}
            snapshot, _overlay, cur_formulas = pinned
            return _arrow_utils.fetch_page_formulas_from_snapshot(
                snapshot, cur_formulas, self._temp_store, start_visual_row, count, col_ids
            )

    def fetch_page_with_formulas(
        self, start_visual_row: int, count: int, col_ids: list[str] | None = None
    ) -> tuple[dict[str, list[Any]], dict[tuple[int, str], str]]:
        """Atomically fetch visual-row values and cached Calc formulas under one snapshot pin."""
        with self._pin_snapshot_with_formulas() as (snap, ov, forms):
            return _arrow_utils.fetch_page_with_formulas_from_snapshot(
                snap, ov, forms, self._temp_store, start_visual_row, count, col_ids
            )

    def get_cell_formula(self, visual_row: int, col_id: str) -> str | None:
        """Return the session-cached formula string (e.g. '=B2*1.19') if entered in this session."""
        with self._try_pin_snapshot_with_formulas() as pinned:
            if pinned is None:
                return None
            snapshot, _overlay, cur_formulas = pinned
            return _arrow_utils.get_cell_formula_from_snapshot(
                snapshot, cur_formulas, self._temp_store, visual_row, col_id
            )

    def get_cell_formula_error(self, visual_row: int, col_id: str) -> str | None:
        """Return a localized diagnostic message if the cell's cached Calc formula fails."""
        with self._try_pin_snapshot_with_formulas() as pinned:
            if pinned is None:
                return None
            snapshot, overlay, cur_formulas = pinned
            formula = _arrow_utils.get_cell_formula_from_snapshot(
                snapshot, cur_formulas, self._temp_store, visual_row, col_id
            )
            if not formula:
                return None
            _val, err_detail = formulas.diagnose_calc_formula(
                formula, snapshot, overlay, self._temp_store
            )
            return err_detail

    def can_undo(self) -> bool:
        with self._lock:
            return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        with self._lock:
            return len(self._redo_stack) > 0

    @property
    def undo_description(self) -> str | None:
        with self._lock:
            if not self._undo_stack or self._current_snapshot is None:
                return None
            return self._current_snapshot.description or None

    @property
    def redo_description(self) -> str | None:
        with self._lock:
            return self._redo_stack[-1].description or None if self._redo_stack else None

    def undo(self) -> TableSnapshot:
        """Revert to the previous TableSnapshot in O(1)."""
        with self._lock:
            if not self._undo_stack or self._current_snapshot is None:
                raise RuntimeError("Nothing to undo.")
            self._redo_stack.append(self._current_snapshot)
            self._current_snapshot = self._undo_stack.pop()
            return self._current_snapshot

    def redo(self) -> TableSnapshot:
        """Re-apply the next TableSnapshot on the Redo stack in O(1)."""
        with self._lock:
            if not self._redo_stack or self._current_snapshot is None:
                raise RuntimeError("Nothing to redo.")
            self._undo_stack.append(self._current_snapshot)
            self._current_snapshot = self._redo_stack.pop()
            return self._current_snapshot

    # ------------------------------------------------------------------
    # Interactive Grid Editing, Auto-Fill, Clipboard & Rows (Phase 3 & 6)
    # ------------------------------------------------------------------

    def set_cells(
        self, edits: list[tuple[int, str, Any]], description: str = "Zellen bearbeiten"
    ) -> TableSnapshot:
        """Apply cell edits given as (visual_row, col_id, value_or_formula) tuples."""
        with self._pin_snapshot_with_formulas() as (snap, ov, cur_f):
            res = _editing.set_cells_op(snap, edits, ov, cur_f, self._temp_store, description)
            if res is None:
                return snap
            cols, new_ov, new_f, desc = res
            return self._commit_with_overlay(
                snap, source_snapshot=snap, description=desc, columns=cols,
                overlay=new_ov, formulas=new_f,
            )

    def materialize_and_set_cells(
        self, edits: Sequence[tuple[int, int, Any]], *,
        target_min_rows: int | None = None, target_min_cols: int | None = None,
        description: str = "Zellen bearbeiten", cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Atomically materialize phantom columns/rows and write `(row, col_idx, value)` edits."""
        with self._pin_snapshot_with_formulas() as (snap, ov, cur_f):
            return self._commit_materialized_result(
                snap,
                _editing.materialize_and_set_cells_op(
                    snap, edits, ov, cur_f, self._temp_store, self._reserve_inserted_row_ids,
                    target_min_rows=target_min_rows, target_min_cols=target_min_cols,
                    description=description, cancel=cancel, progress=progress,
                ),
            )

    def materialize_and_fill_selection(
        self, row_slice: slice, col_indices: Sequence[int], value_or_formula: str,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Atomically materialize phantom columns/rows and fill a rectangular selection."""
        with self._pin_snapshot_with_formulas() as (snap, ov, cur_f):
            return self._commit_materialized_result(
                snap,
                _editing.materialize_and_fill_selection_op(
                    snap, row_slice, col_indices, value_or_formula, ov, cur_f, self._temp_store,
                    self._reserve_inserted_row_ids, cancel=cancel, progress=progress,
                ),
            )

    def fill_selection(
        self, row_slice: slice, col_ids: list[str], value_or_formula: str,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Overwrite a rectangular multi-cell selection with a value or formula."""
        with self._pin_snapshot_with_formulas() as (snap, ov, cur_f):
            res = _autofill.fill_selection_on_snapshot(
                snap, row_slice, col_ids, value_or_formula, ov, cur_f, self._temp_store,
                cancel=cancel, progress=progress,
            )
            if res is None:
                return snap
            cols, new_ov, new_f = res
            return self._commit_with_overlay(
                snap, source_snapshot=snap, description=t("engine.csv_engine.fill_selection"),
                columns=cols, overlay=new_ov, formulas=new_f,
            )

    def auto_fill(
        self, source_rows: slice, target_rows: slice, col_ids: list[str],
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
        copy_only: bool = False,
    ) -> TableSnapshot:
        """Calc-style fill handle operation (constants, number/date series, or formulas)."""
        with self._pin_snapshot_with_formulas() as (snap, ov, cur_f):
            res = _autofill.auto_fill_op(
                snap, source_rows, target_rows, col_ids, ov, cur_f, self._temp_store,
                self._reserve_inserted_row_ids, cancel=cancel, progress=progress,
                copy_only=copy_only,
            )
            if res is None:
                return snap
            tpl, new_ov, new_f, step = res
            return self._commit_with_overlay(
                tpl, source_snapshot=snap, overlay=new_ov, formulas=new_f, recipe_steps=[step],
            )

    def paste_tsv_block(
        self, start_row: int, start_col_idx: int, tsv_text: str,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Parse RFC-4180 TSV clipboard data (Calc/Excel compatible) and write into the grid."""
        with self._pin_snapshot_with_formulas() as (snap, ov, cur_f):
            res = _editing.paste_tsv_block_op(
                snap, start_row, start_col_idx, tsv_text, ov, cur_f, self._temp_store,
                self._reserve_inserted_row_ids, cancel=cancel, progress=progress,
            )
            if res is None:
                return snap
            tpl, new_ov, new_f, steps = res
            return self._commit_with_overlay(
                tpl, source_snapshot=snap, overlay=new_ov, formulas=new_f, recipe_steps=steps,
            )

    def insert_rows(self, visual_row: int, count: int = 1) -> TableSnapshot:
        """Insert empty rows at visual_row using synthetic row IDs without rewriting IPC files."""
        with self._pin_snapshot() as (snap, _ov):
            new_snap = _editing.insert_rows_op(
                snap, visual_row, count, self._temp_store, self._reserve_inserted_row_ids
            )
            return snap if new_snap is None else self._push_snapshot(new_snap)

    def delete_visual_rows(
        self, row_ranges: list[slice], cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Delete one or more visual row slices by updating base_row_ids."""
        with self._pin_snapshot() as (snap, _ov):
            new_snap = _editing.delete_visual_rows_op(
                snap, row_ranges, self._temp_store, cancel=cancel, progress=progress
            )
            return snap if new_snap is None else self._push_snapshot(new_snap)

    def delete_cells_shift(
        self, row_slice: slice, col_ids: Sequence[str],
        direction: Literal["up", "down", "left", "right"],
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Delete cells in `(row_slice, col_ids)` and shift neighboring cells in `direction`."""
        if direction not in ("up", "down", "left", "right"):
            raise ValueError(f"Unsupported shift direction: {direction!r}")
        with self._pin_snapshot_with_formulas() as (snap, ov, cur_f):
            res = _editing.delete_cells_shift_op(
                snap, ov, cur_f, row_slice, col_ids, direction, self._temp_store,
                cancel=cancel, progress=progress,
            )
            if res is None:
                return snap
            cols, new_ov, new_f, desc = res
            return self._commit_with_overlay(
                snap, source_snapshot=snap, description=desc, columns=cols,
                overlay=new_ov, formulas=new_f,
            )

    def _fill_right_columns(
        self, src_col_id: str, dst_col_ids: list[str], row_slice: slice,
        col_deltas: list[int] | None = None, cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Copy/shift values and Calc formulas from `src_col_id` into `dst_col_ids`."""
        with self._pin_snapshot_with_formulas() as (snap, ov, cur_f):
            res = _autofill.fill_right_columns_op(
                snap, src_col_id, dst_col_ids, row_slice, ov, cur_f, self._temp_store,
                col_deltas=col_deltas, cancel=cancel, progress=progress,
            )
            if res is None:
                return snap
            cols, new_ov, new_f = res
            return self._commit_with_overlay(
                snap, source_snapshot=snap, description=t("engine.csv_engine.fill_right_desc"),
                columns=cols, overlay=new_ov, formulas=new_f,
            )

    # ------------------------------------------------------------------
    # Column Structure Operations (O(1) Metadata / CoW)
    # ------------------------------------------------------------------

    def rename_column(self, col_id: str, new_name: str) -> TableSnapshot:
        with self._lock:
            new_snap, step = _columns.rename_column_op(self.current_snapshot, col_id, new_name)
            return self._push_snapshot(new_snap, recipe_steps=[step])

    def insert_column(self, at_idx: int, name: str) -> TableSnapshot:
        with self._lock:
            new_snap, step = _columns.insert_column_op(self.current_snapshot, at_idx, name)
            return self._push_snapshot(new_snap, recipe_steps=[step])

    def delete_columns(self, col_ids: list[str]) -> TableSnapshot:
        with self._pin_snapshot_with_formulas() as (snap, cur_ov, cur_f):
            res = _columns.delete_columns_op(snap, col_ids, cur_ov, cur_f, self._temp_store)
            if res is None:
                return snap
            tpl, new_ov, new_f, step, needs_ver = res
            return self._commit_with_overlay(
                tpl, source_snapshot=snap, overlay=new_ov, formulas=new_f,
                recipe_steps=[step], alloc_version=needs_ver,
            )

    def reorder_columns(self, col_ids: list[str]) -> TableSnapshot:
        with self._lock:
            snap = self.current_snapshot
            res = _columns.reorder_columns_op(snap, col_ids)
            return snap if res is None else self._push_snapshot(res[0], recipe_steps=[res[1]])

    def duplicate_column(
        self, col_id: str, target_idx: int | None = None, new_name: str | None = None
    ) -> TableSnapshot:
        with self._lock:
            snap = self.current_snapshot
            new_snap, new_ov, new_f, step = _columns.duplicate_column_op(
                snap, col_id, self._get_overlay_for(snap), self._get_formulas_for(snap),
                self._alloc_overlay_version, target_idx=target_idx, new_name=new_name,
            )
            return self._push_snapshot(
                new_snap, overlay=new_ov, formulas=new_f, recipe_steps=[step]
            )

    # ------------------------------------------------------------------
    # Filtering, Multi-Column Sorting, Search/Replace & Stats (Phase 4)
    # ------------------------------------------------------------------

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
        """Compute filtered and/or sorted UInt32 view_row_ids using column projection pushdown."""
        with self._pin_snapshot() as (snapshot, overlay):
            new_snap = operations.apply_filters_and_sort_op(
                snapshot, filters, sorts, overlay, self._temp_store,
                cancel=cancel, progress=progress,
            )
        rec_steps = _columns.build_filter_sort_recipe_steps(snapshot, filters, sorts)
        return self._push_snapshot(new_snap, recipe_steps=rec_steps)

    def distinct_column_sample(
        self, col_id: str, limit: int = 1_000, cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress, cascade: bool = True,
    ) -> tuple[list[str], bool]:
        """Return up to `limit` distinct display values for Autofilter plus `has_more`."""
        with self._pin_snapshot() as (snapshot, overlay):
            return operations.distinct_column_sample_op(
                snapshot, col_id, limit, overlay, self._temp_store,
                cancel=cancel, progress=progress, cascade=cascade,
            )

    def find_next(
        self, query: str, start_row: int, start_col: int,
        col_ids: list[str] | None = None, regex: bool = False, case_sensitive: bool = False,
        cancel: CancelToken | None = None,
        selection_blocks: list[tuple[slice, list[str]]] | None = None,
    ) -> tuple[int, str] | None:
        """Find next matching (visual_row, col_id) starting at (start_row, start_col)."""
        with self._pin_snapshot() as (snapshot, overlay):
            return operations.find_next_op(
                snapshot, query, start_row, start_col, col_ids, regex, case_sensitive,
                overlay, self._temp_store, cancel=cancel, selection_blocks=selection_blocks,
            )

    def replace_all(
        self, query: str, replacement: str, col_ids: list[str] | None = None,
        regex: bool = False, case_sensitive: bool = False,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
        selection_blocks: list[tuple[slice, list[str]]] | None = None,
    ) -> tuple[TableSnapshot, int]:
        """Replace all occurrences across target columns into new sidecar IPC files."""
        if selection_blocks is not None:
            return self._replace_in_selection(
                query, replacement, regex, case_sensitive, cancel, progress, selection_blocks
            )
        with self._pin_snapshot() as (snapshot, overlay):
            new_cols, new_overlay, total_matches = operations.replace_all_op(
                snapshot, query, replacement, col_ids, regex, case_sensitive,
                overlay, self._temp_store, cancel=cancel, progress=progress,
            )
        if total_matches == 0:
            return snapshot, 0
        affected = col_ids if col_ids is not None else [c.col_id for c in snapshot.columns]
        step = _columns.build_replace_all_recipe_step(
            snapshot, query, replacement, col_ids, regex, case_sensitive
        )
        new_snap = self._commit_with_overlay(
            snapshot, source_snapshot=snapshot,
            description=t("engine.csv_engine.replace_all_desc", count=total_matches),
            columns=new_cols, overlay=new_overlay, drop_formula_cols=affected, recipe_steps=[step],
        )
        return new_snap, total_matches

    def _replace_in_selection(
        self, query: str, replacement: str, regex: bool, case_sensitive: bool,
        cancel: CancelToken | None, progress: ProgressCallback,
        selection_blocks: list[tuple[slice, list[str]]],
    ) -> tuple[TableSnapshot, int]:
        with self._pin_snapshot_with_formulas() as (snapshot, overlay, cur_f0):
            tracked_f_pids = {cid: set(fmap) for cid, fmap in cur_f0.items() if fmap}
            new_cols, new_overlay, total, cleared = operations.replace_in_selection_op(
                snapshot, query, replacement, selection_blocks, regex, case_sensitive,
                overlay, self._temp_store, cancel=cancel, progress=progress,
                tracked_formula_pids=tracked_f_pids,
                promotion_threshold=OVERLAY_PROMOTION_THRESHOLD,
            )
        if total == 0:
            return snapshot, 0
        with self._lock:
            cur_formulas = self._get_formulas_for(snapshot)
            new_formulas = _columns.drop_cleared_formulas(cur_formulas, cleared)
            new_snap = self._commit_with_overlay(
                snapshot, source_snapshot=snapshot,
                description=t("engine.csv_engine.replace_selection_desc", count=total),
                columns=new_cols, overlay=new_overlay,
                formulas=new_formulas if new_formulas is not None else cur_formulas,
            )
            return new_snap, total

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

    def delete_filtered_rows(
        self, keep_instead_of_delete: bool = False,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Delete visible filtered rows (or keep only visible rows) via UInt32 row masks."""
        with self._pin_snapshot() as (snapshot, _overlay):
            new_snap = operations.delete_filtered_rows_op(
                snapshot, keep_instead_of_delete, self._temp_store,
                cancel=cancel, progress=progress,
            )
        if new_snap is snapshot:
            return snapshot
        step = _columns.build_delete_filtered_recipe_step(keep_instead_of_delete)
        return self._push_snapshot(new_snap, recipe_steps=[step])

    def delete_every_nth_row(
        self, n: int, offset: int = 0, on_visible_only: bool = True,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Delete every n-th row (n >= 2) starting at 0-based `offset`."""
        with self._pin_snapshot() as (snapshot, _overlay):
            new_snap = operations.delete_every_nth_row_op(
                snapshot, n, offset, on_visible_only, self._temp_store,
                cancel=cancel, progress=progress,
            )
        if new_snap is snapshot:
            return snapshot
        step = _columns.build_delete_nth_recipe_step(n, offset, on_visible_only)
        return self._push_snapshot(new_snap, recipe_steps=[step])

    def deduplicate(
        self, subset_col_ids: list[str], keep: Literal["first", "last"] = "first",
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> tuple[TableSnapshot, int]:
        """Remove duplicate rows by `subset_col_ids` and return (new_snapshot, removed_count)."""
        with self._pin_snapshot() as (snapshot, overlay):
            new_snap, removed_count = operations.deduplicate_op(
                snapshot, subset_col_ids, keep, overlay, self._temp_store,
                cancel=cancel, progress=progress,
            )
        if removed_count == 0 or new_snap is snapshot:
            return snapshot, 0
        step = _columns.build_deduplicate_recipe_step(snapshot, subset_col_ids, keep)
        return self._push_snapshot(new_snap, recipe_steps=[step]), removed_count

    def transform_text(
        self, col_ids: list[str], mode: eng_types.TextTransformMode,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Apply trim / upper / lower / title case across target columns into sidecar IPC files."""
        with self._pin_snapshot() as (snapshot, overlay):
            new_cols, new_overlay = operations.transform_text_op(
                snapshot, col_ids, mode, overlay, self._temp_store,
                cancel=cancel, progress=progress,
            )
        if new_cols == snapshot.columns and new_overlay is overlay:
            return snapshot
        step = _columns.build_transform_text_recipe_step(snapshot, col_ids, mode)
        return self._commit_with_overlay(
            snapshot, source_snapshot=snapshot,
            description=t("engine.csv_engine.text_transform_desc", mode=mode), columns=new_cols,
            overlay=new_overlay, drop_formula_cols=col_ids, recipe_steps=[step],
        )

    def split_text_to_columns(
        self, col_id: str, delimiter: str, max_splits: int = 0,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
        trim_whitespace: bool = False,
    ) -> TableSnapshot:
        """Split a column by `delimiter` into sidecar columns inserted right of `col_id`."""
        with self._pin_snapshot() as (snapshot, overlay):
            new_cols, new_overlay = operations.split_text_to_columns_op(
                snapshot, col_id, delimiter, max_splits, overlay, self._temp_store,
                cancel=cancel, progress=progress, trim_whitespace=trim_whitespace,
            )
        step = _columns.build_split_text_recipe_step(
            snapshot, col_id, delimiter, max_splits, trim_whitespace
        )
        return self._commit_with_overlay(
            snapshot, source_snapshot=snapshot, description=t("engine.csv_engine.split_desc"),
            columns=new_cols, overlay=new_overlay, recipe_steps=[step],
        )

    def preview_expression(
        self, expr_text: str, mode: eng_types.ExpressionMode,
        source_col_id: str | None = None, sample_rows: int = 20,
    ) -> list[tuple[Any, Any]]:
        """Evaluate an expression on the first `sample_rows` rows -> list of (before, after)."""
        with self._pin_snapshot() as (snapshot, overlay):
            return formulas.preview_expression_op(
                snapshot, expr_text, mode, source_col_id, sample_rows, overlay, self._temp_store
            )

    def apply_expression_column(
        self, target_col_name: str, overwrite_col_id: str | None, expr_text: str,
        mode: eng_types.ExpressionMode, only_visible: bool = False,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Compute a new or overwritten column via Calc formula, Polars Expr, or Python snippet."""
        with self._pin_snapshot() as (snapshot, overlay):
            new_cols, new_overlay = formulas.apply_expression_column_op(
                snapshot, target_col_name, overwrite_col_id, expr_text, mode, only_visible,
                overlay, self._temp_store, cancel=cancel, progress=progress,
            )
        step = _columns.build_expression_column_recipe_step(
            snapshot, target_col_name, overwrite_col_id, expr_text, mode, only_visible
        )
        return self._commit_with_overlay(
            snapshot, source_snapshot=snapshot,
            description=t("engine.csv_engine.calc_col_desc", name=target_col_name),
            columns=new_cols, overlay=new_overlay,
            drop_formula_cols=[overwrite_col_id] if overwrite_col_id is not None else None,
            recipe_steps=[step],
        )

    # ------------------------------------------------------------------
    # Anti-Mojibaker (Encoding Repair), Date & Type Conversions
    # ------------------------------------------------------------------

    def sample_non_ascii_values(
        self, col_id: str, max_samples: int = 200, max_scan_batches: int = 20,
        cancel_token: CancelToken | None = None,
    ) -> list[str]:
        """Collect up to `max_samples` unique non-ASCII cell values from one column."""
        with self._pin_snapshot() as (snapshot, overlay):
            col_ref = next((c for c in snapshot.columns if c.col_id == col_id), None)
            if col_ref is None:
                raise KeyError(f"Unknown column id: {col_id!r}")
            return mojibake.collect_non_ascii_sample_from_snapshot(
                snapshot=snapshot, col_ref=col_ref, overlay=overlay,
                temp_store=self._temp_store, max_samples=max_samples,
                max_scan_batches=max_scan_batches, cancel=cancel_token,
            )

    def sample_non_ascii_values_multi(
        self, col_ids: list[str], max_samples: int = 200, max_scan_batches: int = 20,
        cancel_token: CancelToken | None = None,
    ) -> list[str]:
        """Collect a balanced global sample of non-ASCII values across multiple columns."""
        if not col_ids:
            return []
        with self._pin_snapshot() as (snapshot, overlay):
            return _columns.sample_non_ascii_values_multi_op(
                snapshot, col_ids, overlay, self._temp_store,
                max_samples=max_samples, max_scan_batches=max_scan_batches,
                cancel_token=cancel_token,
            )

    def analyze_mojibake(
        self, col_id: str, expected_chars: str = CHARSET_PRESETS["de"],
        max_samples: int = 200, max_scan_batches: int = 20,
        cancel_token: CancelToken | None = None,
    ) -> list[MojibakeCandidate]:
        """Detect and rank encoding-repair hypotheses for a column."""
        samples = self.sample_non_ascii_values(
            col_id=col_id, max_samples=max_samples,
            max_scan_batches=max_scan_batches, cancel_token=cancel_token,
        )
        return mojibake.detect_mojibake_candidates(samples, expected_chars=expected_chars)

    def apply_mojibake_repair(
        self, config: MojibakeRepairConfig,
        progress_cb: ProgressCallback | None = None, cancel_token: CancelToken | None = None,
    ) -> TableSnapshot:
        """Stream-repair mojibake in target columns into new sidecar Arrow files (with Undo)."""
        eff_prog = progress_cb if progress_cb is not None else noop_progress
        with self._pin_snapshot() as (snapshot, overlay):
            new_cols, new_overlay, changed = mojibake.repair_column_mojibake_op(
                snapshot=snapshot, config=config, overlay=overlay,
                temp_store=self._temp_store, cancel=cancel_token, progress=eff_prog,
            )
        if new_cols == snapshot.columns and new_overlay is overlay:
            return snapshot
        step = _columns.build_mojibake_repair_recipe_step(snapshot, config)
        desc = t(
            "engine.csv_engine.mojibake_desc",
            enc=config.encode_as, dec=config.decode_as, changed=changed,
        )
        return self._commit_with_overlay(
            snapshot, source_snapshot=snapshot, description=desc, columns=new_cols,
            overlay=new_overlay, drop_formula_cols=config.col_ids if config.in_place else None,
            recipe_steps=[step],
        )

    def preview_date_conversion(
        self, config: eng_types.DateConversionConfig, max_samples: int = 20
    ) -> list[tuple[Any, Any]]:
        """Return up to `max_samples` `(original, formatted)` pairs for live dialog preview."""
        with self._pin_snapshot() as (snapshot, overlay):
            return dates.preview_date_conversion_from_snapshot(
                snapshot=snapshot, temp_store=self._temp_store, overlay=overlay,
                config=config, max_samples=max_samples,
            )

    def convert_date_format(
        self, config: eng_types.DateConversionConfig,
        progress_cb: ProgressCallback | None = None, cancel_token: CancelToken | None = None,
    ) -> TableSnapshot:
        """Stream-convert date strings in target columns into new sidecar Arrow files."""
        eff_prog = progress_cb if progress_cb is not None else noop_progress
        with self._pin_snapshot() as (snapshot, overlay):
            new_snap, new_overlay, _changed = dates.apply_date_conversion_op(
                snapshot=snapshot, temp_store=self._temp_store, overlay=overlay,
                config=config, progress=eff_prog, cancel=cancel_token,
            )
        if new_snap is snapshot:
            return snapshot
        step = _columns.build_date_conversion_recipe_step(snapshot, config)
        return self._commit_with_overlay(
            new_snap, source_snapshot=snapshot, overlay=new_overlay,
            drop_formula_cols=config.col_ids if config.in_place else None, recipe_steps=[step],
        )

    def preview_column_type_conversion(
        self, config: eng_types.ColumnTypeConversionConfig, max_samples: int = 20
    ) -> list[tuple[Any, Any]]:
        """Return up to `max_samples` `(original, converted)` pairs for live dialog preview."""
        with self._pin_snapshot() as (snapshot, overlay):
            return numbers.preview_column_type_conversion_from_snapshot(
                snapshot=snapshot, temp_store=self._temp_store, overlay=overlay,
                config=config, max_samples=max_samples,
            )

    def convert_column_type(
        self, config: eng_types.ColumnTypeConversionConfig,
        progress_cb: ProgressCallback | None = None, cancel_token: CancelToken | None = None,
    ) -> TableSnapshot:
        """Stream-convert column data types (`Text` <-> `Number`) in 65k batches (with Undo)."""
        eff_prog = progress_cb if progress_cb is not None else noop_progress
        with self._pin_snapshot() as (snapshot, overlay):
            new_snap, new_overlay, _unparsable = numbers.apply_column_type_conversion_op(
                snapshot=snapshot, temp_store=self._temp_store, overlay=overlay,
                config=config, progress=eff_prog, cancel=cancel_token,
            )
        if new_snap is snapshot:
            return snapshot
        step = _columns.build_column_type_recipe_step(snapshot, config)
        return self._commit_with_overlay(
            new_snap, source_snapshot=snapshot, overlay=new_overlay,
            drop_formula_cols=config.col_ids if config.in_place else None, recipe_steps=[step],
        )

    def get_active_recipe(self, name: str | None = None) -> Recipe:
        """Return the current Undo/Redo-synchronized `Recipe` for the active document."""
        with self._lock:
            cur = self._current_snapshot
            steps = self._recipe_steps_by_snap.get(id(cur), ()) if cur is not None else ()
            return Recipe(
                name=name or self._recipe_source_name,
                import_config=dict(self._recipe_import_config),
                steps=steps, export_config=dict(self._recipe_export_config),
            )

    def get_memory_status(self) -> MemoryStatus:
        return self._temp_store.get_memory_status()

    def set_memory_mode(
        self, mode: MemoryMode, custom_budget_mb: int | None = None
    ) -> MemoryStatus:
        return self._temp_store.set_memory_mode(mode, custom_budget_mb=custom_budget_mb)

    # ------------------------------------------------------------------
    # Jagged-Row Grid Repair (Weg 1A & Weg 1B, Phase 34)
    # ------------------------------------------------------------------

    def collapse_cells_and_shift_left(
        self, *, mode: jagged_repair.CollapseMode, start_col_idx: int,
        end_col_idx: int | None = None, target_col_count: int | None = None,
        scope: jagged_repair.CollapseScope = "selected", row_ranges: Sequence[slice] = (),
        joiner: str = ";", drop_empty_overhang_cols: bool = False,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> tuple[TableSnapshot, int, int]:
        """Weg 1A: Collapse cells or trim overlong rows to target width and shift right left."""
        with self._pin_snapshot_with_formulas() as (snap, ov, cur_f):
            res = jagged_repair.collapse_cells_and_shift_left_op(
                snap, ov, cur_f, self._temp_store, mode=mode, start_col_idx=start_col_idx,
                end_col_idx=end_col_idx, target_col_count=target_col_count, scope=scope,
                row_ranges=row_ranges, joiner=joiner,
                drop_empty_overhang_cols=drop_empty_overhang_cols,
                cancel=cancel, progress=progress,
            )
            if res is None:
                return snap, 0, 0
            tpl, new_ov, new_f, modified, dropped = res
            return (
                self._commit_with_overlay(
                    tpl, source_snapshot=snap, overlay=new_ov, formulas=new_f,
                ),
                modified, dropped,
            )

    def preview_merge_next_unfiltered_row(
        self, visual_row: int, col_idx: int
    ) -> jagged_repair.MergeRowPreview:
        """Inspect Weg 1B merge with the next unfiltered `base_row_ids` successor row."""
        with self._pin_snapshot() as (snap, ov):
            return jagged_repair.inspect_merge_next_unfiltered_row(
                snap, visual_row, col_idx, ov, self._temp_store
            )

    def merge_next_unfiltered_row(
        self, visual_row: int, col_idx: int, *, allow_overwrite: bool = False,
        cancel: CancelToken | None = None, progress: ProgressCallback = noop_progress,
    ) -> tuple[TableSnapshot, jagged_repair.MergeRowPreview | None]:
        """Weg 1B: Merge `(visual_row, col_idx)` with the next unfiltered row and delete it."""
        with self._pin_snapshot_with_formulas() as (snap, ov, cur_f):
            res = jagged_repair.merge_next_unfiltered_row_op(
                snap, visual_row, col_idx, ov, cur_f, self._temp_store,
                allow_overwrite=allow_overwrite, cancel=cancel, progress=progress,
            )
            if res is None:
                return snap, None
            tpl, new_ov, new_f, preview = res
            committed = self._commit_with_overlay(
                tpl, source_snapshot=snap, overlay=new_ov, formulas=new_f
            )
            return committed, preview
