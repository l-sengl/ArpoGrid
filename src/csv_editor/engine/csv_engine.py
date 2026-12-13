"""Central backend facade for out-of-core CSV viewing, editing, filtering, and formulas.

NOTE:
Keep all public method signatures intact across phases (see AGENTS.md & IMPLEMENTATION_PLAN.md).
No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

import csv
import io
import math
import sys
import threading
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import pyarrow as pa

from csv_editor.engine.dates import (
    apply_date_conversion_op,
    build_date_series_fn,
    preview_date_conversion_from_snapshot,
)
from csv_editor.engine.exporter import (
    export_snapshot_to_csv,
    read_columns_as_polars_frame,
    read_columns_for_physical_ids,
    read_row_ids_slice,
)
from csv_editor.engine.formulas import (
    FormulaCompiler,
    _arrow_to_polars,
    _eval_batch_polars_expr,
    _infer_arrow_type_from_sample,
    apply_expression_column_op,
    collect_referenced_col_ids,
    diagnose_calc_formula,
    eval_batch_polars_series,
    evaluate_calc_formula,
    preview_expression_op,
    shift_calc_formula,
)
from csv_editor.engine.importer import import_csv_to_ipc
from csv_editor.engine.mojibake import (
    CHARSET_PRESETS,
    MojibakeCandidate,
    MojibakeRepairConfig,
    collect_non_ascii_sample_from_snapshot,
    detect_mojibake_candidates,
    repair_column_mojibake_op,
)
from csv_editor.engine.numbers import (
    apply_column_type_conversion_op,
    coerce_value_for_column_dtype,
    infer_arrow_type_from_series,
    preview_column_type_conversion_from_snapshot,
    safe_series_to_sidecar_batch,
    safe_values_to_sidecar_batch,
)
from csv_editor.engine.operations import (
    _try_parse_float,
    apply_filters_and_sort_op,
    compute_selection_stats_op,
    deduplicate_op,
    delete_every_nth_row_op,
    delete_filtered_rows_op,
    distinct_column_sample_op,
    find_next_op,
    get_regex_fallback_warning,
    replace_all_op,
    replace_in_selection_op,
    split_text_to_columns_op,
    transform_text_op,
    validate_regex_pattern,
)
from csv_editor.engine.overlay import (
    EditOverlay,
    _arrow_to_polars_type,
    _coerce_for_arrow,
    _polars_to_arrow_type,
    _resolve_target_arrow_type,
    promote_oversized_columns,
)
from csv_editor.engine.recipe import Recipe, RecipeStep
from csv_editor.engine.sniffer import sniff_csv
from csv_editor.engine.temp_store import ManagedIpcWriter, TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    INSERTED_ROW_BIT,
    MAX_UNDO_STEPS,
    OVERLAY_PROMOTION_THRESHOLD,
    CancelToken,
    ColumnRef,
    ColumnTypeConversionConfig,
    CsvExportConfig,
    CsvImportConfig,
    DateConversionConfig,
    ExpressionMode,
    FilterCondition,
    MemoryMode,
    MemoryStatus,
    ProgressCallback,
    SelectionStats,
    SniffResult,
    SortSpec,
    TableSnapshot,
    TextTransformMode,
    noop_progress,
)
from csv_editor.i18n import t

# Windows-safe CSV field size limit (C long is 32-bit on 64-bit Windows).
csv.field_size_limit(min(sys.maxsize, 2_147_483_647))

_ROW_ID_SCHEMA = pa.schema([pa.field("row_id", pa.uint32())])


def _build_number_series_fn(src_vals: list[Any]) -> Any:
    """`fn(k)` continuing a numeric series (single value: +1; 2+: constant linear step).

    Strings with leading zeros (`"00123"`) keep their width (`"00124"`).
    """
    if not src_vals:
        return None
    parsed = [_try_parse_float(v) for v in src_vals]
    if any(x is None for x in parsed):
        return None
    nums = [float(x) for x in parsed if x is not None]
    if len(nums) == 1:
        step_val = 1.0
    else:
        step_val = nums[1] - nums[0]
        for i in range(2, len(nums)):
            if not math.isclose(nums[i] - nums[i - 1], step_val, rel_tol=1e-9, abs_tol=1e-9):
                return None
    all_ints = all(x.is_integer() for x in nums) and step_val.is_integer()
    width = 0
    if (
        all_ints
        and all(
            isinstance(v, str) and len(v.strip()) >= 2 and v.strip().isdigit()
            and v.strip().startswith("0")
            for v in src_vals
        )
    ):
        width = len(src_vals[0].strip())
    base = nums[0]

    def _fn(k: int) -> Any:
        val = base + k * step_val
        if all_ints:
            iv = int(round(val))
            return str(iv).zfill(width) if width and iv >= 0 else (
                str(iv) if width else iv
            )
        return round(val, 10)

    return _fn


def _build_series_fn(src_vals: list[Any]) -> Any:
    """Detect a date or number series in the fill source values (None = plain copy)."""
    fn = build_date_series_fn(src_vals)
    if fn is not None:
        return fn
    return _build_number_series_fn(src_vals)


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
            temp_root=temp_root,
            memory_mode=memory_mode,
            custom_budget_mb=custom_budget_mb,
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

    # ------------------------------------------------------------------
    # Internal Snapshot & TempStore GC Helpers
    # ------------------------------------------------------------------

    def _collect_referenced_paths(self) -> set[Path]:
        """Collect Arrow IPC paths referenced by current, undo, redo, and pinned snapshots."""
        refs: set[Path] = set()
        snapshots: list[TableSnapshot] = []
        if self._current_snapshot is not None:
            snapshots.append(self._current_snapshot)
        snapshots.extend(self._undo_stack)
        snapshots.extend(self._redo_stack)
        snapshots.extend(self._pinned_snapshots)

        for snap in snapshots:
            if snap.base_row_ids_path is not None:
                refs.add(snap.base_row_ids_path)
            if snap.view_row_ids_path is not None:
                refs.add(snap.view_row_ids_path)
            for col in snap.columns:
                if col.ipc_path is not None:
                    refs.add(col.ipc_path)
        return refs

    def _gc_temp_store(self) -> list[Path]:
        """Release all unreferenced Arrow IPC files and obsolete overlay versions."""
        removed = self._temp_store.release_unreferenced(self._collect_referenced_paths())
        active_versions: set[int] = {0}
        if self._current_snapshot is not None:
            active_versions.add(self._current_snapshot.overlay_version)
        for snap in self._undo_stack:
            active_versions.add(snap.overlay_version)
        for snap in self._redo_stack:
            active_versions.add(snap.overlay_version)
        for snap in self._pinned_snapshots:
            active_versions.add(snap.overlay_version)

        for ver in list(self._overlays.keys()):
            if ver not in active_versions:
                self._overlays.pop(ver, None)
        for ver in list(self._formulas.keys()):
            if ver not in active_versions:
                self._formulas.pop(ver, None)

        active_snap_ids: set[int] = set()
        if self._current_snapshot is not None:
            active_snap_ids.add(id(self._current_snapshot))
        for snap in self._undo_stack:
            active_snap_ids.add(id(snap))
        for snap in self._redo_stack:
            active_snap_ids.add(id(snap))
        for snap in self._pinned_snapshots:
            active_snap_ids.add(id(snap))
        for sid in list(self._recipe_steps_by_snap.keys()):
            if sid not in active_snap_ids:
                self._recipe_steps_by_snap.pop(sid, None)
        return removed

    @contextmanager
    def _pin_snapshot(self) -> Iterator[tuple[TableSnapshot, EditOverlay]]:
        """Pin the active snapshot so concurrent Undo/GC cannot delete its IPC files."""
        with self._lock:
            snapshot = self.current_snapshot
            overlay = self._get_overlay_for(snapshot)
            self._pinned_snapshots.append(snapshot)
        try:
            yield snapshot, overlay
        finally:
            with self._lock:
                try:
                    self._pinned_snapshots.remove(snapshot)
                except ValueError:
                    pass

    @contextmanager
    def _pin_snapshot_with_formulas(
        self,
    ) -> Iterator[tuple[TableSnapshot, EditOverlay, dict[str, dict[int, str]]]]:
        """Pin the active snapshot along with its immutable overlay and formula references."""
        with self._lock:
            snapshot = self.current_snapshot
            overlay = self._get_overlay_for(snapshot)
            formulas = self._get_formulas_for(snapshot)
            self._pinned_snapshots.append(snapshot)
        try:
            yield snapshot, overlay, formulas
        finally:
            with self._lock:
                try:
                    self._pinned_snapshots.remove(snapshot)
                except ValueError:
                    pass

    def _reserve_inserted_row_ids(self, count: int) -> np.ndarray:
        """Atomically allocate `count` synthetic `INSERTED_ROW_BIT` UInt32 row IDs."""
        with self._lock:
            start_idx = self._next_inserted_row_idx
            self._next_inserted_row_idx = start_idx + count
        return np.arange(start_idx, start_idx + count, dtype=np.uint32) | np.uint32(
            INSERTED_ROW_BIT
        )

    @staticmethod
    def _drop_formulas_for_columns(
        cur_formulas: dict[str, dict[int, str]],
        col_ids: Iterable[str],
    ) -> dict[str, dict[int, str]] | None:
        """Return a new formulas map with `col_ids` removed, or `None` if unchanged."""
        remove_set = set(col_ids)
        if not any(cid in cur_formulas for cid in remove_set):
            return None
        return {cid: dict(fmap) for cid, fmap in cur_formulas.items() if cid not in remove_set}

    @staticmethod
    def _drop_formulas_for_edits(
        cur_formulas: dict[str, dict[int, str]],
        edits_by_col: Mapping[str, Iterable[int]],
    ) -> dict[str, dict[int, str]] | None:
        """Return a new formulas map with overwritten `(col_id, pid)` entries removed."""
        if not cur_formulas:
            return None
        changed = False
        out = {cid: dict(fmap) for cid, fmap in cur_formulas.items()}
        for cid, pids in edits_by_col.items():
            fmap = out.get(cid)
            if not fmap:
                continue
            for pid in pids:
                if pid in fmap:
                    fmap.pop(pid, None)
                    changed = True
            if not fmap:
                out.pop(cid, None)
        return out if changed else None

    def _alloc_overlay_version(self) -> int:
        ver = self._next_overlay_version
        self._next_overlay_version += 1
        return ver

    def _push_snapshot(
        self,
        snapshot: TableSnapshot,
        overlay: EditOverlay | Mapping[str, Mapping[int, Any]] | None = None,
        formulas: dict[str, dict[int, str]] | None = None,
        recipe_steps: tuple[RecipeStep, ...] | list[RecipeStep] | None = None,
    ) -> TableSnapshot:
        """Commit a new immutable snapshot, enforce MAX_UNDO_STEPS, and run TempStore GC."""
        with self._lock:
            prev_steps: tuple[RecipeStep, ...] = (
                self._recipe_steps_by_snap.get(id(self._current_snapshot), ())
                if self._current_snapshot is not None
                else ()
            )
            if overlay is not None:
                self._overlays[snapshot.overlay_version] = (
                    overlay if isinstance(overlay, EditOverlay) else EditOverlay(overlay)
                )
            if formulas is not None:
                self._formulas[snapshot.overlay_version] = formulas
            elif snapshot.overlay_version not in self._formulas:
                prev_ver = (
                    self._current_snapshot.overlay_version
                    if self._current_snapshot is not None
                    else 0
                )
                self._formulas[snapshot.overlay_version] = self._formulas.get(prev_ver, {})
            if snapshot.overlay_version >= self._next_overlay_version:
                self._next_overlay_version = snapshot.overlay_version + 1
            if self._current_snapshot is not None:
                self._undo_stack.append(self._current_snapshot)
                while len(self._undo_stack) > MAX_UNDO_STEPS:
                    self._undo_stack.pop(0)
            self._redo_stack.clear()
            self._current_snapshot = snapshot
            extra = tuple(recipe_steps) if recipe_steps else ()
            self._recipe_steps_by_snap[id(snapshot)] = prev_steps + extra
            self._gc_temp_store()
            return snapshot

    def _get_overlay_for(self, snapshot: TableSnapshot) -> EditOverlay:
        return self._overlays.get(snapshot.overlay_version, EditOverlay())

    def _get_formulas_for(self, snapshot: TableSnapshot) -> dict[str, dict[int, str]]:
        return self._formulas.get(snapshot.overlay_version, {})

    def __enter__(self) -> CsvEngine:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Lifecycle & CSV I/O (Phase 1 & Phase 2)
    # ------------------------------------------------------------------

    def sniff(self, path: Path, override: CsvImportConfig | None = None) -> SniffResult:
        """Auto-detect encoding, delimiter, quote char, and EOL on 256 KB + 100-row preview."""
        return sniff_csv(path, override=override)

    def load_csv(
        self,
        cfg: CsvImportConfig,
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Stream-import a CSV file into 65,536-row uncompressed Arrow IPC batches."""
        unparsable_overrides: dict[str, dict[int, str]] = {}
        snapshot = import_csv_to_ipc(
            cfg,
            self._temp_store,
            cancel=cancel,
            progress=progress,
            memory_mode=self._temp_store.memory_mode,
            unparsable_overrides_out=unparsable_overrides,
        )
        with self._lock:
            self._undo_stack.clear()
            self._redo_stack.clear()
            self._overlays = {
                0: EditOverlay(unparsable_overrides) if unparsable_overrides else EditOverlay()
            }
            self._formulas = {0: {}}
            self._next_overlay_version = 1
            self._next_inserted_row_idx = 0
            self._current_snapshot = snapshot
            self._recipe_source_name = t("engine.recipe.named", stem=Path(cfg.path).stem)
            self._recipe_import_config = {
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
            self._recipe_export_config = {}
            self._recipe_steps_by_snap = {id(snapshot): ()}
            self._gc_temp_store()
            return snapshot

    def new_document(
        self,
        columns: list[str] | None = None,
        initial_rows: int = 0,
    ) -> TableSnapshot:
        """Create a fresh writable empty TableSnapshot and release all previous document state."""
        if initial_rows < 0:
            raise ValueError(f"initial_rows must be >= 0, got {initial_rows}")

        with self._lock:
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

            snapshot = TableSnapshot(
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

            self._undo_stack.clear()
            self._redo_stack.clear()
            self._overlays = {0: EditOverlay()}
            self._formulas = {0: {}}
            self._next_overlay_version = 1
            self._next_inserted_row_idx = 0
            self._current_snapshot = snapshot
            self._recipe_source_name = t("engine.recipe.untitled")
            self._recipe_import_config = {}
            self._recipe_export_config = {}
            self._recipe_steps_by_snap = {id(snapshot): ()}
            self._gc_temp_store()
            return snapshot

    def export_csv(
        self,
        cfg: CsvExportConfig,
        only_visible: bool = False,
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> None:
        """Stream current document state (including overlays & row masks) out to a CSV file."""
        with self._pin_snapshot() as (snapshot, overlay):
            export_snapshot_to_csv(
                snapshot=snapshot,
                cfg=cfg,
                temp_store=self._temp_store,
                only_visible=only_visible,
                overlay=overlay,
                cancel=cancel,
                progress=progress,
            )
        with self._lock:
            self._recipe_export_config = {
                "encoding": cfg.encoding,
                "delimiter": cfg.delimiter,
                "quote_char": cfg.quote_char,
                "line_terminator": cfg.line_terminator,
                "include_header": cfg.include_header,
                "only_visible": only_visible,
            }

    def close(self) -> None:
        """Deterministically close all file handles and remove the session temporary directory."""
        with self._lock:
            self._current_snapshot = None
            self._undo_stack.clear()
            self._redo_stack.clear()
            self._pinned_snapshots.clear()
            self._overlays.clear()
            self._formulas.clear()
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
        self,
        start_visual_row: int,
        count: int,
        col_ids: list[str] | None = None,
    ) -> dict[str, list[Any]]:
        """Fetch a slice of visual rows as plain Python lists (never expose live Arrow buffers)."""
        with self._pin_snapshot() as (snapshot, overlay):
            if col_ids is None:
                target_cols = snapshot.columns
            else:
                col_map = {c.col_id: c for c in snapshot.columns}
                target_cols = tuple(col_map[cid] for cid in col_ids if cid in col_map)

            if count <= 0 or snapshot.visible_rows <= 0:
                return {c.col_id: [] for c in target_cols}

            start = max(0, start_visual_row)
            if start >= snapshot.visible_rows:
                return {c.col_id: [] for c in target_cols}

            actual_count = min(count, snapshot.visible_rows - start)
            row_ids_path = (
                snapshot.view_row_ids_path
                if snapshot.view_row_ids_path is not None
                else snapshot.base_row_ids_path
            )
            if row_ids_path is not None:
                phys_ids: Sequence[int] = read_row_ids_slice(
                    row_ids_path,
                    start,
                    actual_count,
                    self._temp_store,
                )
            else:
                phys_ids = range(start, start + actual_count)

            return read_columns_for_physical_ids(
                target_cols,
                phys_ids,
                self._temp_store,
                overlay=overlay,
            )

    def fetch_page_formulas(
        self,
        start_visual_row: int,
        count: int,
        col_ids: list[str] | None = None,
    ) -> dict[tuple[int, str], str]:
        """Fetch session-cached Calc formulas for a visual row slice (background-thread safe)."""
        with self._lock:
            if self._current_snapshot is None:
                return {}
            snapshot = self._current_snapshot
            formulas = self._get_formulas_for(snapshot)
            if not formulas or count <= 0 or snapshot.visible_rows <= 0:
                return {}
            start = max(0, start_visual_row)
            if start >= snapshot.visible_rows:
                return {}
            self._pinned_snapshots.append(snapshot)

        try:
            allowed_cols = (
                [c.col_id for c in snapshot.columns if c.col_id in formulas]
                if col_ids is None
                else [cid for cid in col_ids if cid in formulas]
            )
            if not allowed_cols:
                return {}

            actual_count = min(count, snapshot.visible_rows - start)
            row_ids_path = (
                snapshot.view_row_ids_path
                if snapshot.view_row_ids_path is not None
                else snapshot.base_row_ids_path
            )
            if row_ids_path is not None:
                phys_ids: Sequence[int] = read_row_ids_slice(
                    row_ids_path,
                    start,
                    actual_count,
                    self._temp_store,
                )
            else:
                phys_ids = range(start, start + actual_count)

            out: dict[tuple[int, str], str] = {}
            for cid in allowed_cols:
                col_fmap = formulas.get(cid)
                if not col_fmap:
                    continue
                for off, pid in enumerate(phys_ids):
                    f_str = col_fmap.get(pid)
                    if f_str is not None:
                        out[(start + off, cid)] = f_str
            return out
        finally:
            with self._lock:
                try:
                    self._pinned_snapshots.remove(snapshot)
                except ValueError:
                    pass

    def get_cell_formula(self, visual_row: int, col_id: str) -> str | None:
        """Return the session-cached formula string (e.g. '=B2*1.19') if entered in this session."""
        with self._lock:
            if self._current_snapshot is None:
                return None
            snapshot = self._current_snapshot
            if visual_row < 0 or visual_row >= snapshot.visible_rows:
                return None
            col_formulas = self._get_formulas_for(snapshot).get(col_id)
            if not col_formulas:
                return None
            self._pinned_snapshots.append(snapshot)
        try:
            pid = self._resolve_visual_rows(snapshot, [visual_row])[0]
            return col_formulas.get(pid)
        finally:
            with self._lock:
                try:
                    self._pinned_snapshots.remove(snapshot)
                except ValueError:
                    pass

    def get_cell_formula_error(self, visual_row: int, col_id: str) -> str | None:
        """Return a localized diagnostic message if the cell's cached Calc formula fails."""
        with self._lock:
            if self._current_snapshot is None:
                return None
            snapshot = self._current_snapshot
            if visual_row < 0 or visual_row >= snapshot.visible_rows:
                return None
            col_formulas = self._get_formulas_for(snapshot).get(col_id)
            if not col_formulas:
                return None
            overlay = self._get_overlay_for(snapshot)
            self._pinned_snapshots.append(snapshot)
        try:
            pid = self._resolve_visual_rows(snapshot, [visual_row])[0]
            formula = col_formulas.get(pid)
            if not formula:
                return None
            _val, err_detail = diagnose_calc_formula(
                formula, snapshot, overlay, self._temp_store
            )
            return err_detail
        finally:
            with self._lock:
                try:
                    self._pinned_snapshots.remove(snapshot)
                except ValueError:
                    pass

    def can_undo(self) -> bool:
        """Return True if at least one previous TableSnapshot is available."""
        with self._lock:
            return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        """Return True if at least one undone TableSnapshot can be restored."""
        with self._lock:
            return len(self._redo_stack) > 0

    @property
    def undo_description(self) -> str | None:
        """Return the description of the last action that `undo()` would revert, if any."""
        with self._lock:
            if not self._undo_stack or self._current_snapshot is None:
                return None
            return self._current_snapshot.description or None

    @property
    def redo_description(self) -> str | None:
        """Return the description of the next action that `redo()` would re-apply, if any."""
        with self._lock:
            if not self._redo_stack:
                return None
            return self._redo_stack[-1].description or None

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
    # Internal Row-ID & Sidecar Streaming Helpers (Phase 3)
    # ------------------------------------------------------------------

    def _active_row_ids_path(self, snapshot: TableSnapshot) -> Path | None:
        return (
            snapshot.view_row_ids_path
            if snapshot.view_row_ids_path is not None
            else snapshot.base_row_ids_path
        )

    def _iter_row_id_chunks(
        self,
        row_ids_path: Path | None,
        total_rows: int,
    ) -> Iterator[np.ndarray]:
        """Yield `UInt32` numpy chunks of row IDs without loading the entire vector at once."""
        if total_rows <= 0:
            return
        if row_ids_path is None:
            pos = 0
            while pos < total_rows:
                end = min(total_rows, pos + BATCH_SIZE)
                yield np.arange(pos, end, dtype=np.uint32)
                pos = end
            return

        reader = self._temp_store.open_reader(row_ids_path)
        for b_idx in range(reader.num_record_batches):
            col = reader.get_batch(b_idx).column(0)
            arr = col.to_numpy(zero_copy_only=False)
            if arr.dtype != np.uint32:
                arr = arr.astype(np.uint32, copy=False)
            yield arr

    def _write_row_id_chunks(
        self,
        chunks: Iterable[np.ndarray],
        cancel: CancelToken | None = None,
    ) -> Path:
        """Stream `UInt32` row-ID chunks into a new `rows_XXXX.arrow` (`BATCH_SIZE` batches)."""
        out_path = self._temp_store.next_path(prefix="rows", suffix=".arrow")
        with self._temp_store.create_writer(out_path, _ROW_ID_SCHEMA) as writer:
            pending: list[np.ndarray] = []
            pending_len = 0

            for chunk in chunks:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                if chunk.size == 0:
                    continue
                arr = chunk if chunk.dtype == np.uint32 else chunk.astype(np.uint32, copy=False)
                offset = 0
                while offset < arr.size:
                    need = BATCH_SIZE - pending_len
                    take = min(need, arr.size - offset)
                    pending.append(arr[offset : offset + take])
                    pending_len += take
                    offset += take
                    if pending_len == BATCH_SIZE:
                        merged = pending[0] if len(pending) == 1 else np.concatenate(pending)
                        batch = pa.RecordBatch.from_arrays(
                            [pa.array(merged, type=pa.uint32())],
                            schema=_ROW_ID_SCHEMA,
                        )
                        writer.write_batch(batch)
                        pending.clear()
                        pending_len = 0

            if pending_len > 0:
                merged = pending[0] if len(pending) == 1 else np.concatenate(pending)
                batch = pa.RecordBatch.from_arrays(
                    [pa.array(merged, type=pa.uint32())],
                    schema=_ROW_ID_SCHEMA,
                )
                writer.write_batch(batch)
        return out_path

    def _insert_into_row_ids(
        self,
        row_ids_path: Path | None,
        total_rows: int,
        insert_pos: int,
        new_ids: np.ndarray,
        cancel: CancelToken | None = None,
        progress: ProgressCallback | None = None,
    ) -> Path:
        """Return a new `rows_XXXX.arrow` with `new_ids` inserted at `insert_pos`."""
        expected_total = max(1, total_rows + int(new_ids.size))

        def _gen() -> Iterator[np.ndarray]:
            pos = 0
            inserted = False
            for chunk in self._iter_row_id_chunks(row_ids_path, total_rows):
                n = int(chunk.size)
                if not inserted and pos <= insert_pos <= pos + n:
                    local = insert_pos - pos
                    if local > 0:
                        yield chunk[:local]
                    yield new_ids
                    inserted = True
                    if local < n:
                        yield chunk[local:]
                else:
                    yield chunk
                pos += n
                if progress is not None and total_rows > BATCH_SIZE:
                    pct = min(95, int((pos * 95) // expected_total))
                    progress(pct, t("engine.csv_engine.extending_row_index", pct=pct))
            if not inserted:
                yield new_ids

        return self._write_row_id_chunks(_gen(), cancel=cancel)

    @staticmethod
    def _next_default_column_name(existing_names: set[str], target_1based_idx: int) -> str:
        """Return a collision-free default column name like `Spalte_4` / `Column_4`."""
        prefix = t("common.column_prefix")
        n = max(1, target_1based_idx)
        candidate = f"{prefix}_{n}"
        while candidate in existing_names:
            n += 1
            candidate = f"{prefix}_{n}"
        return candidate

    def _materialize_extra_columns(
        self,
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
            col_name = self._next_default_column_name(existing_names, col_idx + 1)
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

    def _materialize_extra_rows(
        self,
        snapshot: TableSnapshot,
        extra_rows: int,
        cancel: CancelToken | None = None,
        progress: ProgressCallback | None = None,
    ) -> tuple[Path | None, Path | None, list[int]]:
        """Append `extra_rows` synthetic (`INSERTED_ROW_BIT`) rows to base/view row indices."""
        if extra_rows <= 0:
            return snapshot.base_row_ids_path, snapshot.view_row_ids_path, []

        new_ids = self._reserve_inserted_row_ids(extra_rows)
        appended_pids = [int(x) for x in new_ids.tolist()]

        created_paths: list[Path] = []
        try:
            if snapshot.view_row_ids_path is None:
                new_base_path = self._insert_into_row_ids(
                    snapshot.base_row_ids_path,
                    snapshot.total_rows,
                    snapshot.total_rows,
                    new_ids,
                    cancel=cancel,
                    progress=progress,
                )
                created_paths.append(new_base_path)
                new_view_path: Path | None = None
            else:
                new_view_path = self._insert_into_row_ids(
                    snapshot.view_row_ids_path,
                    snapshot.visible_rows,
                    snapshot.visible_rows,
                    new_ids,
                    cancel=cancel,
                    progress=progress,
                )
                created_paths.append(new_view_path)
                new_base_path = self._insert_into_row_ids(
                    snapshot.base_row_ids_path,
                    snapshot.total_rows,
                    snapshot.total_rows,
                    new_ids,
                    cancel=cancel,
                    progress=progress,
                )
                created_paths.append(new_base_path)
        except BaseException:
            for p in created_paths:
                self._temp_store.remove_file(p)
            raise

        return new_base_path, new_view_path, appended_pids

    def _resolve_visual_rows(
        self,
        snapshot: TableSnapshot,
        visual_rows: Sequence[int],
    ) -> list[int]:
        """Map visual row indices to physical row IDs in bulk using O(1) batch seeks."""
        if not visual_rows:
            return []
        row_ids_path = self._active_row_ids_path(snapshot)
        if row_ids_path is None:
            return list(visual_rows)

        reader = self._temp_store.open_reader(row_ids_path)
        num_batches = reader.num_record_batches
        batch0_rows = reader.get_batch(0).num_rows if num_batches > 0 else 0
        uniform = num_batches <= 1 or batch0_rows == BATCH_SIZE

        if not uniform:
            return [
                read_row_ids_slice(row_ids_path, vrow, 1, self._temp_store)[0]
                for vrow in visual_rows
            ]

        by_batch: dict[int, list[tuple[int, int]]] = {}
        for out_pos, vrow in enumerate(visual_rows):
            b_idx = vrow // BATCH_SIZE
            b_off = vrow % BATCH_SIZE
            bucket = by_batch.get(b_idx)
            if bucket is None:
                by_batch[b_idx] = [(out_pos, b_off)]
            else:
                bucket.append((out_pos, b_off))

        phys_ids = [0] * len(visual_rows)
        for b_idx, items in by_batch.items():
            col = reader.get_batch(b_idx).column(0)
            for out_pos, b_off in items:
                phys_ids[out_pos] = int(col[b_off].as_py())
        return phys_ids

    def _stream_fill_column_to_sidecar(
        self,
        col_ref: ColumnRef,
        physical_row_count: int,
        overlay: EditOverlay,
        fill_value: Any,
        contiguous_range: tuple[int, int] | None,
        phys_mask: np.ndarray | None,
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
        series_fn: Any = None,
    ) -> tuple[ColumnRef, EditOverlay]:
        """Stream-write a filled column directly into a new sidecar `.arrow` file.

        With `series_fn(row) -> value` (identity row mapping only: physical id == visual
        row) the contiguous target range is filled with a number/date series instead of
        the constant `fill_value`, batch by batch (bounded RAM).
        """
        if series_fn is not None and contiguous_range is not None:
            fill_value = series_fn(contiguous_range[0])
        col_edits = overlay.get(col_ref.col_id) or {}
        edits_by_batch: dict[int, list[tuple[int, Any]]] = {}
        for pid, val in col_edits.items():
            if 0 <= pid < physical_row_count:
                b_idx = pid // BATCH_SIZE
                b_off = pid % BATCH_SIZE
                bucket = edits_by_batch.get(b_idx)
                if bucket is None:
                    edits_by_batch[b_idx] = [(b_off, val)]
                else:
                    bucket.append((b_off, val))

        base_arrow_type = _polars_to_arrow_type(col_ref.dtype)
        sample_vals: list[Any] = [fill_value]
        if series_fn is not None and contiguous_range is not None:
            sample_vals.append(series_fn(max(contiguous_range[0], contiguous_range[1] - 1)))
        for bucket in edits_by_batch.values():
            for _, v in bucket:
                sample_vals.append(v)
        target_arrow_type = _resolve_target_arrow_type(base_arrow_type, sample_vals)
        coerced_fill = _coerce_for_arrow(fill_value, target_arrow_type)

        physical_name = col_ref.physical_name or col_ref.col_id
        schema = pa.schema([pa.field(physical_name, target_arrow_type)])
        sidecar_path = self._temp_store.next_path(prefix="sidecar", suffix=".arrow")

        src_reader = (
            self._temp_store.open_reader(col_ref.ipc_path)
            if col_ref.ipc_path is not None
            else None
        )
        src_col_idx = (
            src_reader.schema.get_field_index(col_ref.physical_name)
            if src_reader is not None
            else -1
        )
        num_batches = (physical_row_count + BATCH_SIZE - 1) // BATCH_SIZE

        with self._temp_store.create_writer(sidecar_path, schema) as writer:
            for b_idx in range(num_batches):
                if cancel is not None:
                    cancel.raise_if_cancelled()

                b_start = b_idx * BATCH_SIZE
                expected_rows = min(BATCH_SIZE, physical_row_count - b_start)
                b_end = b_start + expected_rows

                # Fast path: entire batch overwritten with the same fill_value
                if (
                    contiguous_range is not None
                    and contiguous_range[0] <= b_start
                    and contiguous_range[1] >= b_end
                ):
                    if series_fn is not None:
                        fast_vals = [
                            _coerce_for_arrow(series_fn(p), target_arrow_type)
                            for p in range(b_start, b_end)
                        ]
                    else:
                        fast_vals = [coerced_fill] * expected_rows
                    arr = pa.array(fast_vals, type=target_arrow_type)
                    writer.write_batch(pa.RecordBatch.from_arrays([arr], schema=schema))
                    pct = min(99, int(((b_idx + 1) * 100) // max(num_batches, 1)))
                    progress(
                        pct,
                        t("engine.csv_engine.fill_col_progress", col=col_ref.name, pct=pct),
                    )
                    continue

                if (
                    src_reader is not None
                    and col_ref.ipc_path is not None
                    and src_col_idx >= 0
                    and b_idx < src_reader.num_record_batches
                ):
                    src_col = self._temp_store.get_column_batch(
                        col_ref.ipc_path, b_idx, col_ref.physical_name
                    )
                    if len(src_col) > expected_rows:
                        src_col = src_col.slice(0, expected_rows)
                    values = src_col.to_pylist()
                    if len(values) < expected_rows:
                        values.extend([None] * (expected_rows - len(values)))
                    if src_col.type != target_arrow_type:
                        values = [_coerce_for_arrow(v, target_arrow_type) for v in values]
                else:
                    values = [None] * expected_rows

                batch_edits = edits_by_batch.get(b_idx)
                if batch_edits:
                    for off, val in batch_edits:
                        if 0 <= off < expected_rows:
                            values[off] = _coerce_for_arrow(val, target_arrow_type)

                if contiguous_range is not None:
                    ov_start = max(b_start, contiguous_range[0])
                    ov_end = min(b_end, contiguous_range[1])
                    if ov_start < ov_end:
                        for off in range(ov_start - b_start, ov_end - b_start):
                            values[off] = (
                                _coerce_for_arrow(series_fn(b_start + off), target_arrow_type)
                                if series_fn is not None
                                else coerced_fill
                            )
                elif phys_mask is not None:
                    sub_mask = phys_mask[b_start:b_end]
                    if np.any(sub_mask):
                        for off in np.flatnonzero(sub_mask):
                            values[int(off)] = coerced_fill

                arr = pa.array(values, type=target_arrow_type)
                writer.write_batch(pa.RecordBatch.from_arrays([arr], schema=schema))
                pct = min(99, int(((b_idx + 1) * 100) // max(num_batches, 1)))
                progress(pct, t("engine.csv_engine.fill_col_progress", col=col_ref.name, pct=pct))

        new_col_ref = replace(
            col_ref,
            ipc_path=sidecar_path,
            physical_name=physical_name,
            dtype=_arrow_to_polars_type(target_arrow_type),
        )
        new_overlay = overlay.without_physical_edits(col_ref.col_id, physical_row_count)
        return new_col_ref, new_overlay

    # ------------------------------------------------------------------
    # Interactive Grid Editing, Clipboard & Structure (Phase 3 & Phase 6)
    # ------------------------------------------------------------------

    def set_cells(
        self,
        edits: list[tuple[int, str, Any]],
        description: str = "Zellen bearbeiten",
    ) -> TableSnapshot:
        """Apply cell edits given as (visual_row, col_id, value_or_formula) tuples."""
        with self._pin_snapshot_with_formulas() as (snapshot, cur_overlay, cur_formulas):
            if not edits:
                return snapshot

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

            phys_ids = self._resolve_visual_rows(snapshot, visual_rows)
            new_formulas: dict[str, dict[int, str]] | None = None

            edits_by_col: dict[str, dict[int, Any]] = {}
            for (_vrow, col_id, raw_val), pid in zip(edits, phys_ids, strict=True):
                if isinstance(raw_val, str) and raw_val.startswith("="):
                    computed_val = evaluate_calc_formula(
                        raw_val, snapshot, cur_overlay, self._temp_store
                    )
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
                temp_store=self._temp_store,
                threshold=OVERLAY_PROMOTION_THRESHOLD,
            )

            effective_desc = (
                t("engine.csv_engine.edit_cells")
                if description == "Zellen bearbeiten"
                else description
            )
            with self._lock:
                new_ver = self._alloc_overlay_version()
                new_snap = replace(
                    snapshot,
                    description=effective_desc,
                    columns=new_cols,
                    overlay_version=new_ver,
                )
                return self._push_snapshot(
                    new_snap,
                    overlay=new_overlay,
                    formulas=new_formulas if new_formulas is not None else cur_formulas,
                )

    def materialize_and_set_cells(
        self,
        edits: Sequence[tuple[int, int, Any]],
        *,
        target_min_rows: int | None = None,
        target_min_cols: int | None = None,
        description: str = "Zellen bearbeiten",
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Atomically materialize phantom columns/rows and write `(row, col_idx, value)` edits.

        All newly created empty columns (`ColumnRef(ipc_path=None, dtype=pl.String())`),
        synthetic rows (`INSERTED_ROW_BIT`), cell values, Calc formulas (`=...`), and
        `insert_column` recipe steps are committed in a SINGLE Undo snapshot.
        """
        with self._pin_snapshot_with_formulas() as (snapshot, cur_overlay, cur_formulas):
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
                return snapshot

            progress(0, t("engine.csv_engine.materializing_workspace"))
            cols, col_steps = self._materialize_extra_columns(snapshot, needed_cols)

            created_row_paths: list[Path] = []
            new_base_path, new_view_path, appended_pids = self._materialize_extra_rows(
                snapshot,
                extra_rows,
                cancel=cancel,
                progress=progress,
            )
            if new_base_path is not snapshot.base_row_ids_path and new_base_path is not None:
                created_row_paths.append(new_base_path)
            if new_view_path is not snapshot.view_row_ids_path and new_view_path is not None:
                created_row_paths.append(new_view_path)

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

                # Bulk-resolve existing row IDs; new rows come from appended_pids
                existing_vrows = [r for r, _, _ in edits if r < snapshot.visible_rows]
                resolved_existing = (
                    self._resolve_visual_rows(snapshot, existing_vrows) if existing_vrows else []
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
                            raw_val, expanded_snap, cur_overlay, self._temp_store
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
                final_cols, new_overlay = promote_oversized_columns(
                    columns=tuple(cols),
                    physical_row_count=snapshot.physical_row_count,
                    overlay=new_overlay,
                    temp_store=self._temp_store,
                    threshold=OVERLAY_PROMOTION_THRESHOLD,
                    cancel=cancel,
                    progress=progress,
                )

                effective_desc = (
                    t("engine.csv_engine.edit_cells")
                    if description == "Zellen bearbeiten"
                    else description
                )
                progress(100, t("engine.csv_engine.cells_updated"))
                with self._lock:
                    new_ver = (
                        self._alloc_overlay_version()
                        if (edits_by_col or new_formulas is not None)
                        else snapshot.overlay_version
                    )
                    new_snap = replace(
                        expanded_snap,
                        description=effective_desc,
                        columns=final_cols,
                        overlay_version=new_ver,
                    )
                    return self._push_snapshot(
                        new_snap,
                        overlay=new_overlay if new_ver != snapshot.overlay_version else None,
                        formulas=new_formulas if new_formulas is not None else cur_formulas,
                        recipe_steps=col_steps,
                    )
            except BaseException:
                for p in created_row_paths:
                    self._temp_store.remove_file(p)
                raise

    def materialize_and_fill_selection(
        self,
        row_slice: slice,
        col_indices: Sequence[int],
        value_or_formula: str,
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Atomically materialize phantom columns/rows and fill a rectangular selection."""
        with self._pin_snapshot_with_formulas() as (snapshot, cur_overlay, cur_formulas):
            unique_col_indices = sorted({c for c in col_indices if c >= 0})
            if not unique_col_indices:
                return snapshot

            raw_start = 0 if row_slice.start is None else max(0, row_slice.start)
            raw_stop = snapshot.visible_rows if row_slice.stop is None else max(0, row_slice.stop)
            raw_step = 1 if row_slice.step is None else row_slice.step
            if raw_step <= 0 or raw_stop <= raw_start:
                return snapshot

            # Clearing ("") must never materialize unused phantom cells
            if value_or_formula == "":
                real_col_ids = [
                    snapshot.columns[c].col_id
                    for c in unique_col_indices
                    if c < len(snapshot.columns)
                ]
                clipped_stop = min(raw_stop, snapshot.visible_rows)
                if not real_col_ids or clipped_stop <= raw_start:
                    return snapshot
                return self.fill_selection(
                    slice(raw_start, clipped_stop, raw_step),
                    real_col_ids,
                    "",
                    cancel=cancel,
                    progress=progress,
                )

            needed_cols = max(len(snapshot.columns), unique_col_indices[-1] + 1)
            needed_rows = max(snapshot.visible_rows, raw_stop)
            extra_cols = needed_cols - len(snapshot.columns)
            extra_rows = needed_rows - snapshot.visible_rows

            if extra_cols <= 0 and extra_rows <= 0:
                col_ids = [snapshot.columns[c].col_id for c in unique_col_indices]
                return self.fill_selection(
                    slice(raw_start, raw_stop, raw_step),
                    col_ids,
                    value_or_formula,
                    cancel=cancel,
                    progress=progress,
                )

            # Fast atomic path via materialize_and_set_cells for moderate cell counts
            row_count = len(range(raw_start, raw_stop, raw_step))
            if row_count * len(unique_col_indices) <= 50_000 and not (
                isinstance(value_or_formula, str) and value_or_formula.startswith("=")
            ):
                edits = [
                    (r, c, value_or_formula)
                    for r in range(raw_start, raw_stop, raw_step)
                    for c in unique_col_indices
                ]
                return self.materialize_and_set_cells(
                    edits,
                    target_min_rows=needed_rows,
                    target_min_cols=needed_cols,
                    description=t("engine.csv_engine.fill_selection"),
                    cancel=cancel,
                    progress=progress,
                )

            # Large / formula rectangular fill extending into phantom cols/rows in 1 Undo step
            progress(0, t("engine.csv_engine.filling_selection"))
            cols, col_steps = self._materialize_extra_columns(snapshot, needed_cols)
            created_row_paths: list[Path] = []
            new_base_path, new_view_path, _appended_pids = self._materialize_extra_rows(
                snapshot,
                extra_rows,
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
                fill_res = self._fill_selection_on_snapshot(
                    snapshot=expanded_snap,
                    row_slice=slice(raw_start, raw_stop, raw_step),
                    col_ids=col_ids,
                    value_or_formula=value_or_formula,
                    cancel=cancel,
                    progress=progress,
                    cur_overlay=cur_overlay,
                    cur_formulas=cur_formulas,
                )
                if fill_res is None:
                    for p in created_row_paths:
                        self._temp_store.remove_file(p)
                    return snapshot
                new_snap, new_overlay, new_formulas = fill_res
                return self._push_snapshot(
                    new_snap,
                    overlay=new_overlay,
                    formulas=new_formulas,
                    recipe_steps=col_steps,
                )
            except BaseException:
                for p in created_row_paths:
                    self._temp_store.remove_file(p)
                raise

    def fill_selection(
        self,
        row_slice: slice,
        col_ids: list[str],
        value_or_formula: str,
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Overwrite a rectangular multi-cell selection with a value or formula."""
        with self._pin_snapshot_with_formulas() as (snapshot, cur_overlay, cur_formulas):
            result = self._fill_selection_on_snapshot(
                snapshot=snapshot,
                row_slice=row_slice,
                col_ids=col_ids,
                value_or_formula=value_or_formula,
                cancel=cancel,
                progress=progress,
                cur_overlay=cur_overlay,
                cur_formulas=cur_formulas,
            )
            if result is None:
                return snapshot
            new_snap, new_overlay, new_formulas = result
            return self._push_snapshot(new_snap, overlay=new_overlay, formulas=new_formulas)

    def _fill_selection_on_snapshot(
        self,
        snapshot: TableSnapshot,
        row_slice: slice,
        col_ids: list[str],
        value_or_formula: str,
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
        *,
        cur_overlay: EditOverlay | None = None,
        cur_formulas: dict[str, dict[int, str]] | None = None,
    ) -> tuple[TableSnapshot, EditOverlay, dict[str, dict[int, str]]] | None:
        """Core fill_selection implementation returning `(new_snap, overlay, formulas)`."""
        start, stop, step = row_slice.indices(snapshot.visible_rows)
        target_vrows = range(start, stop, step)
        target_count = len(target_vrows)
        if target_count == 0 or not col_ids:
            return None

        col_map = {c.col_id: c for c in snapshot.columns}
        unique_col_ids: list[str] = []
        seen: set[str] = set()
        for cid in col_ids:
            if cid not in col_map:
                raise KeyError(f"Unknown column id: {cid!r}")
            if cid not in seen:
                seen.add(cid)
                unique_col_ids.append(cid)

        progress(0, t("engine.csv_engine.filling_selection"))
        if cur_overlay is None or cur_formulas is None:
            with self._lock:
                if cur_overlay is None:
                    cur_overlay = self._get_overlay_for(snapshot)
                if cur_formulas is None:
                    cur_formulas = self._get_formulas_for(snapshot)
        new_formulas = {k: dict(v) for k, v in cur_formulas.items()}
        row_ids_path = self._active_row_ids_path(snapshot)
        updated_cols = list(snapshot.columns)
        col_idx_map = {c.col_id: idx for idx, c in enumerate(updated_cols)}

        def _selection_mask() -> tuple[
            tuple[int, int] | None, np.ndarray | None, list[int]
        ]:
            if row_ids_path is None and step == 1:
                return (start, stop), None, []
            mask = np.zeros(snapshot.physical_row_count, dtype=np.bool_)
            ins: list[int] = []
            if step == 1:
                pos = start
                while pos < stop:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    take = min(BATCH_SIZE, stop - pos)
                    chunk_pids = (
                        read_row_ids_slice(row_ids_path, pos, take, self._temp_store)
                        if row_ids_path is not None
                        else list(range(pos, pos + take))
                    )
                    for pid in chunk_pids:
                        if pid >= INSERTED_ROW_BIT:
                            ins.append(pid)
                        elif 0 <= pid < snapshot.physical_row_count:
                            mask[pid] = True
                    pos += take
            else:
                vrow_list = list(target_vrows)
                for chunk_start in range(0, len(vrow_list), BATCH_SIZE):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    chunk_pids = self._resolve_visual_rows(
                        snapshot, vrow_list[chunk_start : chunk_start + BATCH_SIZE]
                    )
                    for pid in chunk_pids:
                        if pid >= INSERTED_ROW_BIT:
                            ins.append(pid)
                        elif 0 <= pid < snapshot.physical_row_count:
                            mask[pid] = True
            return None, mask, ins

        if isinstance(value_or_formula, str) and value_or_formula.startswith("="):
            compiler = FormulaCompiler(snapshot, cur_overlay, self._temp_store)
            base_col_idx = col_idx_map[unique_col_ids[0]]
            cached_mask: tuple[tuple[int, int] | None, np.ndarray | None, list[int]] | None = (
                None
            )
            cached_vlist: list[int] | None = None
            cached_pids: Sequence[int] | None = None

            for cid in unique_col_ids:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                c_idx = col_idx_map[cid]
                col_formula = shift_calc_formula(
                    value_or_formula, row_delta=0, col_delta=c_idx - base_col_idx
                )
                compiled = compiler.try_compile(col_formula, source_row=start)
                if (
                    compiled is not None
                    and snapshot.physical_row_count > 0
                    and (
                        target_count + cur_overlay.col_edit_count(cid)
                        > OVERLAY_PROMOTION_THRESHOLD
                        or target_count > 10_000
                    )
                ):
                    if cached_mask is None:
                        cached_mask = _selection_mask()
                    contig, pmask, ins_pids = cached_mask
                    ref_cols = tuple(col_map[rcid] for rcid in compiled.referenced_col_ids)
                    new_ref, cur_overlay = self._stream_compiled_formula_to_sidecar(
                        col_ref=updated_cols[c_idx],
                        snapshot=snapshot,
                        overlay=cur_overlay,
                        expr=compiled.expr,
                        ref_cols=ref_cols,
                        contiguous_range=contig,
                        phys_mask=pmask,
                        cancel=cancel,
                        progress=progress,
                        err_expr=compiled.err_expr,
                        normalize_int=compiled.normalize_int,
                    )
                    updated_cols[c_idx] = new_ref
                    new_formulas.pop(cid, None)
                    if ins_pids:
                        ins_vals = _eval_batch_polars_expr(
                            compiled.expr,
                            ref_cols,
                            ins_pids,
                            cur_overlay,
                            self._temp_store,
                            err_expr=compiled.err_expr,
                            normalize_int=compiled.normalize_int,
                        )
                        cur_overlay = cur_overlay.with_edits(
                            {cid: dict(zip(ins_pids, ins_vals, strict=True))}
                        )
                    continue

                if cached_vlist is None or cached_pids is None:
                    cached_vlist = list(target_vrows)
                    if row_ids_path is None:
                        cached_pids = list(target_vrows)
                    elif step == 1:
                        cached_pids = read_row_ids_slice(
                            row_ids_path, start, target_count, self._temp_store
                        )
                    else:
                        cached_pids = self._resolve_visual_rows(snapshot, cached_vlist)

                col_fmap = new_formulas.setdefault(cid, {})
                if compiled is not None:
                    ref_cols = tuple(col_map[rcid] for rcid in compiled.referenced_col_ids)
                    comp_vals = _eval_batch_polars_expr(
                        compiled.expr,
                        ref_cols,
                        cached_pids,
                        cur_overlay,
                        self._temp_store,
                        err_expr=compiled.err_expr,
                        normalize_int=compiled.normalize_int,
                    )
                    cur_overlay = cur_overlay.with_edits(
                        {cid: dict(zip(cached_pids, comp_vals, strict=True))}
                    )
                    for vrow, pid in zip(cached_vlist, cached_pids, strict=True):
                        col_fmap[pid] = shift_calc_formula(col_formula, vrow - start)
                else:
                    refs_self = cid in collect_referenced_col_ids(col_formula, snapshot)
                    col_updates: dict[int, Any] = {}
                    eval_overlay = cur_overlay
                    for idx_r, (vrow, pid) in enumerate(
                        zip(cached_vlist, cached_pids, strict=True)
                    ):
                        if (idx_r & 1023) == 0 and cancel is not None:
                            cancel.raise_if_cancelled()
                        delta = vrow - start
                        val_r = evaluate_calc_formula(
                            col_formula,
                            snapshot,
                            eval_overlay,
                            self._temp_store,
                            row_shift=delta,
                        )
                        col_updates[pid] = val_r
                        if refs_self:
                            eval_overlay = eval_overlay.with_edits({cid: {pid: val_r}})
                        if target_count <= 10_000:
                            col_fmap[pid] = shift_calc_formula(col_formula, delta)
                    cur_overlay = cur_overlay.with_edits({cid: col_updates})
        else:
            # Determine which columns will exceed OVERLAY_PROMOTION_THRESHOLD
            streaming_col_ids: set[str] = set()
            for cid in unique_col_ids:
                if (
                    snapshot.physical_row_count > 0
                    and target_count + cur_overlay.col_edit_count(cid)
                    > OVERLAY_PROMOTION_THRESHOLD
                ):
                    streaming_col_ids.add(cid)

            # 1. Handle large (> 100k) columns directly via streaming sidecar (bounded RAM)
            if streaming_col_ids:
                contiguous_range, phys_mask, inserted_pids = _selection_mask()
                for cid in unique_col_ids:
                    if cid not in streaming_col_ids:
                        continue
                    c_idx = col_idx_map[cid]
                    coerced_fill = coerce_value_for_column_dtype(
                        value_or_formula, updated_cols[c_idx].dtype
                    )
                    new_col_ref, cur_overlay = self._stream_fill_column_to_sidecar(
                        col_ref=updated_cols[c_idx],
                        physical_row_count=snapshot.physical_row_count,
                        overlay=cur_overlay,
                        fill_value=coerced_fill,
                        contiguous_range=contiguous_range,
                        phys_mask=phys_mask,
                        cancel=cancel,
                        progress=progress,
                    )
                    updated_cols[c_idx] = new_col_ref
                    new_formulas.pop(cid, None)
                    if inserted_pids:
                        cur_overlay = cur_overlay.with_edits(
                            {cid: {pid: coerced_fill for pid in inserted_pids}}
                        )

            # 2. Handle small/medium columns in EditOverlay
            overlay_col_ids = [cid for cid in unique_col_ids if cid not in streaming_col_ids]
            if overlay_col_ids:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                if row_ids_path is None:
                    phys_ids = list(target_vrows)
                elif step == 1:
                    phys_ids = read_row_ids_slice(
                        row_ids_path, start, target_count, self._temp_store
                    )
                else:
                    phys_ids = self._resolve_visual_rows(snapshot, list(target_vrows))

                edits_by_col = {}
                for cid in overlay_col_ids:
                    c_idx = col_idx_map[cid]
                    coerced_fill = coerce_value_for_column_dtype(
                        value_or_formula, updated_cols[c_idx].dtype
                    )
                    edits_by_col[cid] = {pid: coerced_fill for pid in phys_ids}
                    if cid in new_formulas:
                        fmap = new_formulas[cid]
                        for pid in phys_ids:
                            fmap.pop(pid, None)
                        if not fmap:
                            new_formulas.pop(cid, None)
                cur_overlay = cur_overlay.with_edits(edits_by_col)

        final_cols, cur_overlay = promote_oversized_columns(
            columns=tuple(updated_cols),
            physical_row_count=snapshot.physical_row_count,
            overlay=cur_overlay,
            temp_store=self._temp_store,
            threshold=OVERLAY_PROMOTION_THRESHOLD,
            cancel=cancel,
            progress=progress,
        )

        progress(100, t("engine.csv_engine.selection_filled"))
        with self._lock:
            new_ver = self._alloc_overlay_version()
        new_snap = replace(
            snapshot,
            description=t("engine.csv_engine.fill_selection"),
            columns=final_cols,
            overlay_version=new_ver,
        )
        return new_snap, cur_overlay, new_formulas

    def _stream_compiled_formula_to_sidecar(
        self,
        col_ref: ColumnRef,
        snapshot: TableSnapshot,
        overlay: EditOverlay,
        expr: pl.Expr,
        ref_cols: tuple[ColumnRef, ...],
        contiguous_range: tuple[int, int] | None,
        phys_mask: np.ndarray | None,
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
        err_expr: pl.Expr | None = None,
        normalize_int: bool = False,
    ) -> tuple[ColumnRef, EditOverlay]:
        """Stream a compiled Polars formula expr into a new sidecar `.arrow` in 65k batches."""
        phys_count = snapshot.physical_row_count
        num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE if phys_count > 0 else 0
        physical_name = col_ref.physical_name or col_ref.col_id
        sidecar_path = self._temp_store.next_path(prefix="sidecar", suffix=".arrow")

        writer: ManagedIpcWriter | None = None
        schema: pa.Schema | None = None
        target_arrow_type: pa.DataType = pa.string()

        try:
            for b_idx in range(num_batches):
                if cancel is not None:
                    cancel.raise_if_cancelled()

                b_start = b_idx * BATCH_SIZE
                expected = min(BATCH_SIZE, phys_count - b_start)
                b_end = b_start + expected
                pids = range(b_start, b_end)

                full_overwrite = (
                    contiguous_range is not None
                    and contiguous_range[0] <= b_start
                    and contiguous_range[1] >= b_end
                )
                no_overlap = (
                    contiguous_range is not None
                    and (contiguous_range[1] <= b_start or contiguous_range[0] >= b_end)
                )

                use_batch_cache = self._temp_store.memory_mode != "eco"
                batch_series: pl.Series | None = None
                vals: list[Any] | None = None

                if full_overwrite:
                    res = eval_batch_polars_series(
                        expr,
                        ref_cols,
                        pids,
                        overlay,
                        self._temp_store,
                        err_expr=err_expr,
                        normalize_int=normalize_int,
                        use_cache=use_batch_cache,
                    )
                    if isinstance(res, pl.Series):
                        batch_series = res
                    else:
                        vals = res
                elif no_overlap:
                    batch_series = read_columns_as_polars_frame(
                        (col_ref,),
                        pids,
                        self._temp_store,
                        overlay=overlay,
                        use_cache=use_batch_cache,
                    )[col_ref.col_id]
                else:
                    orig_vals = read_columns_for_physical_ids(
                        (col_ref,),
                        pids,
                        self._temp_store,
                        overlay=overlay,
                        use_cache=use_batch_cache,
                    )[col_ref.col_id]
                    comp_vals = _eval_batch_polars_expr(
                        expr,
                        ref_cols,
                        pids,
                        overlay,
                        self._temp_store,
                        err_expr=err_expr,
                        normalize_int=normalize_int,
                        use_cache=use_batch_cache,
                    )
                    vals = orig_vals
                    if contiguous_range is not None:
                        ov_s = max(b_start, contiguous_range[0]) - b_start
                        ov_e = min(b_end, contiguous_range[1]) - b_start
                        for i in range(ov_s, ov_e):
                            vals[i] = comp_vals[i]
                    elif phys_mask is not None:
                        sub_mask = phys_mask[b_start:b_end]
                        for off in np.flatnonzero(sub_mask):
                            vals[int(off)] = comp_vals[int(off)]

                if batch_series is not None:
                    if writer is None:
                        target_arrow_type = infer_arrow_type_from_series(batch_series)
                        schema = pa.schema([pa.field(physical_name, target_arrow_type)])
                        writer = self._temp_store.create_writer(sidecar_path, schema)

                    assert schema is not None
                    sidecar_path, schema, writer, target_arrow_type = (
                        safe_series_to_sidecar_batch(
                            batch_series,
                            physical_name,
                            sidecar_path,
                            schema,
                            writer,
                            target_arrow_type,
                            self._temp_store,
                            cancel=cancel,
                        )
                    )
                else:
                    assert vals is not None
                    if writer is None:
                        target_arrow_type = _infer_arrow_type_from_sample(vals)
                        schema = pa.schema([pa.field(physical_name, target_arrow_type)])
                        writer = self._temp_store.create_writer(sidecar_path, schema)

                    assert schema is not None
                    sidecar_path, schema, writer, target_arrow_type = (
                        safe_values_to_sidecar_batch(
                            vals,
                            physical_name,
                            sidecar_path,
                            schema,
                            writer,
                            target_arrow_type,
                            self._temp_store,
                            cancel=cancel,
                        )
                    )

                pct = min(99, int(((b_idx + 1) * 100) // max(num_batches, 1)))
                progress(
                    pct, t("engine.csv_engine.autofill_col_progress", col=col_ref.name, pct=pct)
                )
        except BaseException:
            if writer is not None:
                writer.abort()
            else:
                self._temp_store.remove_file(sidecar_path)
            raise
        else:
            if writer is not None:
                writer.close()

        new_ref = replace(
            col_ref,
            ipc_path=sidecar_path,
            physical_name=physical_name,
            dtype=_arrow_to_polars(target_arrow_type),
        )
        new_overlay = overlay.without_physical_edits(col_ref.col_id, phys_count)
        return new_ref, new_overlay

    def auto_fill(
        self,
        source_rows: slice,
        target_rows: slice,
        col_ids: list[str],
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
        copy_only: bool = False,
    ) -> TableSnapshot:
        """Calc-style fill handle operation (constants, number/date series, or formulas).

        With `copy_only=True` (Ctrl + drag) number/date series detection is skipped and
        the source values are copied / repeated unchanged.
        """
        with self._pin_snapshot_with_formulas() as (orig_snapshot, cur_overlay, cur_formulas):
            s_start, s_stop, s_step = source_rows.indices(orig_snapshot.visible_rows)
            src_vrows = list(range(s_start, s_stop, s_step))
            if not src_vrows or not col_ids:
                return orig_snapshot

            # Support dragging Auto-Fill past the last data row into phantom rows in 1 Undo step
            extra_rows = 0
            if (
                target_rows.stop is not None
                and target_rows.stop > orig_snapshot.visible_rows
                and target_rows.step in (None, 1)
            ):
                extra_rows = target_rows.stop - orig_snapshot.visible_rows

            created_row_paths: list[Path] = []
            if extra_rows > 0:
                new_base_path, new_view_path, _appended_pids = self._materialize_extra_rows(
                    orig_snapshot,
                    extra_rows,
                    cancel=cancel,
                    progress=progress,
                )
                if (
                    new_base_path is not orig_snapshot.base_row_ids_path
                    and new_base_path is not None
                ):
                    created_row_paths.append(new_base_path)
                if (
                    new_view_path is not orig_snapshot.view_row_ids_path
                    and new_view_path is not None
                ):
                    created_row_paths.append(new_view_path)
                snapshot = replace(
                    orig_snapshot,
                    base_row_ids_path=new_base_path,
                    total_rows=orig_snapshot.total_rows + extra_rows,
                    view_row_ids_path=new_view_path,
                    visible_rows=orig_snapshot.visible_rows + extra_rows,
                )
            else:
                snapshot = orig_snapshot

            try:
                t_start, t_stop, t_step = target_rows.indices(snapshot.visible_rows)
                tgt_vrows_range = range(t_start, t_stop, t_step)
                target_count = len(tgt_vrows_range)
                if target_count == 0:
                    for p in created_row_paths:
                        self._temp_store.remove_file(p)
                    return orig_snapshot

                col_map = {c.col_id: c for c in snapshot.columns}
                unique_col_ids: list[str] = []
                seen: set[str] = set()
                for cid in col_ids:
                    if cid not in col_map:
                        raise KeyError(f"Unknown column id: {cid!r}")
                    if cid not in seen:
                        seen.add(cid)
                        unique_col_ids.append(cid)

                progress(0, t("engine.csv_engine.autofill_running"))
                new_formulas = {k: dict(v) for k, v in cur_formulas.items()}
                updated_cols = list(snapshot.columns)
                col_idx_map = {c.col_id: idx for idx, c in enumerate(updated_cols)}
                row_ids_path = self._active_row_ids_path(snapshot)

                src_pids = self._resolve_visual_rows(snapshot, src_vrows)
                src_col_refs = tuple(col_map[cid] for cid in unique_col_ids)
                src_data = read_columns_for_physical_ids(
                    src_col_refs, src_pids, self._temp_store, overlay=cur_overlay
                )

                # Helper to build contiguous_range or phys_mask for streaming > 10k / > 100k fills
                def _target_selection_mask() -> tuple[
                    tuple[int, int] | None, np.ndarray | None, list[int]
                ]:
                    if row_ids_path is None and t_step == 1:
                        return (t_start, t_stop), None, []
                    mask = np.zeros(snapshot.physical_row_count, dtype=np.bool_)
                    ins: list[int] = []
                    if t_step == 1:
                        pos = t_start
                        while pos < t_stop:
                            if cancel is not None:
                                cancel.raise_if_cancelled()
                            take = min(BATCH_SIZE, t_stop - pos)
                            pids_c = (
                                read_row_ids_slice(row_ids_path, pos, take, self._temp_store)
                                if row_ids_path is not None
                                else list(range(pos, pos + take))
                            )
                            for pid in pids_c:
                                if pid >= INSERTED_ROW_BIT:
                                    ins.append(pid)
                                elif 0 <= pid < snapshot.physical_row_count:
                                    mask[pid] = True
                            pos += take
                    else:
                        vlist = list(tgt_vrows_range)
                        for off in range(0, len(vlist), BATCH_SIZE):
                            if cancel is not None:
                                cancel.raise_if_cancelled()
                            for pid in self._resolve_visual_rows(
                                snapshot, vlist[off : off + BATCH_SIZE]
                            ):
                                if pid >= INSERTED_ROW_BIT:
                                    ins.append(pid)
                                elif 0 <= pid < snapshot.physical_row_count:
                                    mask[pid] = True
                    return None, mask, ins

                compiler = FormulaCompiler(snapshot, cur_overlay, self._temp_store)

                for cid in unique_col_ids:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    c_idx = col_idx_map[cid]
                    col_ref = updated_cols[c_idx]
                    src_vals = src_data[cid]

                    # 1. Check if source cell(s) contain Calc formulas
                    col_src_fmap = cur_formulas.get(cid, {})
                    src_formulas_list = [col_src_fmap.get(spid) for spid in src_pids]
                    src_formula: str | None = (
                        src_formulas_list[0] if len(src_vrows) == 1 else None
                    )
                    all_src_formulas = (
                        len(src_vrows) > 1
                        and all(f is not None for f in src_formulas_list)
                    )

                    if src_formula is not None:
                        compiled = compiler.try_compile(src_formula, source_row=src_vrows[0])
                        if compiled is not None:
                            ref_cols = tuple(
                                col_map[rcid] for rcid in compiled.referenced_col_ids
                            )
                            if (
                                snapshot.physical_row_count > 0
                                and (
                                    target_count + cur_overlay.col_edit_count(cid)
                                    > OVERLAY_PROMOTION_THRESHOLD
                                    or target_count > 10_000
                                )
                            ):
                                contig, pmask, ins_pids = _target_selection_mask()
                                new_ref, cur_overlay = self._stream_compiled_formula_to_sidecar(
                                    col_ref=col_ref,
                                    snapshot=snapshot,
                                    overlay=cur_overlay,
                                    expr=compiled.expr,
                                    ref_cols=ref_cols,
                                    contiguous_range=contig,
                                    phys_mask=pmask,
                                    cancel=cancel,
                                    progress=progress,
                                    err_expr=compiled.err_expr,
                                    normalize_int=compiled.normalize_int,
                                )
                                updated_cols[c_idx] = new_ref
                                new_formulas.pop(cid, None)
                                if ins_pids:
                                    ins_vals = _eval_batch_polars_expr(
                                        compiled.expr,
                                        ref_cols,
                                        ins_pids,
                                        cur_overlay,
                                        self._temp_store,
                                        err_expr=compiled.err_expr,
                                        normalize_int=compiled.normalize_int,
                                    )
                                    cur_overlay = cur_overlay.with_edits(
                                        {cid: dict(zip(ins_pids, ins_vals, strict=True))}
                                    )
                                continue

                            # Small vectorized formula fill -> EditOverlay + cached shifted formulas
                            tgt_vlist = list(tgt_vrows_range)
                            tgt_pids = self._resolve_visual_rows(snapshot, tgt_vlist)
                            comp_vals = _eval_batch_polars_expr(
                                compiled.expr,
                                ref_cols,
                                tgt_pids,
                                cur_overlay,
                                self._temp_store,
                                err_expr=compiled.err_expr,
                                normalize_int=compiled.normalize_int,
                            )
                            cur_overlay = cur_overlay.with_edits(
                                {cid: dict(zip(tgt_pids, comp_vals, strict=True))}
                            )
                            col_fmap = new_formulas.setdefault(cid, {})
                            for vrow, pid in zip(tgt_vlist, tgt_pids, strict=True):
                                col_fmap[pid] = shift_calc_formula(
                                    src_formula, vrow - src_vrows[0]
                                )
                            continue

                        # Non-vectorizable formula fallback: row-by-row batch evaluation
                        # (handles cross-row refs, ranges, upward/downward running totals).
                        tgt_vlist = list(tgt_vrows_range)
                        tgt_pids = self._resolve_visual_rows(snapshot, tgt_vlist)
                        refs_self = cid in collect_referenced_col_ids(src_formula, snapshot)
                        pairs = list(zip(tgt_vlist, tgt_pids, strict=True))
                        if refs_self and t_start < src_vrows[0] and t_stop <= src_vrows[-1] + 1:
                            pairs.reverse()
                        col_updates: dict[int, Any] = {}
                        col_fmap = new_formulas.setdefault(cid, {})
                        eval_overlay = cur_overlay
                        for idx_r, (vrow, pid) in enumerate(pairs):
                            if (idx_r & 1023) == 0 and cancel is not None:
                                cancel.raise_if_cancelled()
                            delta = vrow - src_vrows[0]
                            val_r = evaluate_calc_formula(
                                src_formula,
                                snapshot,
                                eval_overlay,
                                self._temp_store,
                                row_shift=delta,
                            )
                            col_updates[pid] = val_r
                            if refs_self:
                                eval_overlay = eval_overlay.with_edits({cid: {pid: val_r}})
                            if target_count <= 10_000:
                                col_fmap[pid] = shift_calc_formula(src_formula, delta)
                            else:
                                col_fmap.pop(pid, None)
                        cur_overlay = cur_overlay.with_edits({cid: col_updates})
                        continue

                    if all_src_formulas:
                        tgt_vlist = list(tgt_vrows_range)
                        tgt_pids = self._resolve_visual_rows(snapshot, tgt_vlist)
                        pat_len = len(src_vrows)
                        refs_self = any(
                            cid in collect_referenced_col_ids(f, snapshot)
                            for f in src_formulas_list
                            if f is not None
                        )
                        pairs = list(zip(tgt_vlist, tgt_pids, strict=True))
                        if refs_self and t_start < src_vrows[0] and t_stop <= src_vrows[-1] + 1:
                            pairs.reverse()
                        col_updates = {}
                        col_fmap = new_formulas.setdefault(cid, {})
                        eval_overlay = cur_overlay
                        for idx_r, (vrow, pid) in enumerate(pairs):
                            if (idx_r & 1023) == 0 and cancel is not None:
                                cancel.raise_if_cancelled()
                            pat_idx = (vrow - src_vrows[0]) % pat_len
                            base_f = src_formulas_list[pat_idx]
                            assert base_f is not None
                            delta = vrow - src_vrows[pat_idx]
                            val_r = evaluate_calc_formula(
                                base_f,
                                snapshot,
                                eval_overlay,
                                self._temp_store,
                                row_shift=delta,
                            )
                            col_updates[pid] = val_r
                            if refs_self:
                                eval_overlay = eval_overlay.with_edits({cid: {pid: val_r}})
                            if target_count <= 10_000:
                                col_fmap[pid] = shift_calc_formula(base_f, delta)
                            else:
                                col_fmap.pop(pid, None)
                        cur_overlay = cur_overlay.with_edits({cid: col_updates})
                        continue

                    # 2. Number / date series (Phase 23; skipped for Ctrl + drag copy)
                    series_base_fn = None if copy_only else _build_series_fn(src_vals)
                    if series_base_fn is not None:
                        src0 = src_vrows[0]

                        def series_fn(vrow: int, _f=series_base_fn, _s0=src0) -> Any:
                            return _f(vrow - _s0)

                        if (
                            snapshot.physical_row_count > 0
                            and row_ids_path is None
                            and t_step == 1
                            and t_stop <= snapshot.physical_row_count
                            and target_count + cur_overlay.col_edit_count(cid)
                            > OVERLAY_PROMOTION_THRESHOLD
                        ):
                            new_ref, cur_overlay = self._stream_fill_column_to_sidecar(
                                col_ref=col_ref,
                                physical_row_count=snapshot.physical_row_count,
                                overlay=cur_overlay,
                                fill_value=None,
                                contiguous_range=(t_start, t_stop),
                                phys_mask=None,
                                cancel=cancel,
                                progress=progress,
                                series_fn=series_fn,
                            )
                            updated_cols[c_idx] = new_ref
                            new_formulas.pop(cid, None)
                            continue

                        tgt_vlist = list(tgt_vrows_range)
                        tgt_pids = self._resolve_visual_rows(snapshot, tgt_vlist)
                        col_updates = {}
                        fmap_existing = new_formulas.get(cid)
                        for idx_r, (vrow, pid) in enumerate(
                            zip(tgt_vlist, tgt_pids, strict=True)
                        ):
                            if (idx_r & 1023) == 0 and cancel is not None:
                                cancel.raise_if_cancelled()
                            col_updates[pid] = series_fn(vrow)
                            if fmap_existing is not None:
                                fmap_existing.pop(pid, None)
                        if fmap_existing is not None and not fmap_existing:
                            new_formulas.pop(cid, None)
                        cur_overlay = cur_overlay.with_edits({cid: col_updates})
                        continue

                    # 3. Constant or cyclic pattern fill
                    if (
                        len(src_vals) == 1
                        and snapshot.physical_row_count > 0
                        and target_count + cur_overlay.col_edit_count(cid)
                        > OVERLAY_PROMOTION_THRESHOLD
                    ):
                        contig, pmask, ins_pids = _target_selection_mask()
                        new_ref, cur_overlay = self._stream_fill_column_to_sidecar(
                            col_ref=col_ref,
                            physical_row_count=snapshot.physical_row_count,
                            overlay=cur_overlay,
                            fill_value=src_vals[0],
                            contiguous_range=contig,
                            phys_mask=pmask,
                            cancel=cancel,
                            progress=progress,
                        )
                        updated_cols[c_idx] = new_ref
                        new_formulas.pop(cid, None)
                        if ins_pids:
                            cur_overlay = cur_overlay.with_edits(
                                {cid: {pid: src_vals[0] for pid in ins_pids}}
                            )
                        continue

                    tgt_vlist = list(tgt_vrows_range)
                    tgt_pids = self._resolve_visual_rows(snapshot, tgt_vlist)
                    pat_len = len(src_vals)
                    col_updates = {
                        pid: src_vals[(vrow - src_vrows[0]) % pat_len]
                        for vrow, pid in zip(tgt_vlist, tgt_pids, strict=True)
                    }
                    if cid in new_formulas:
                        fmap_existing = new_formulas[cid]
                        for pid in tgt_pids:
                            fmap_existing.pop(pid, None)
                        if not fmap_existing:
                            new_formulas.pop(cid, None)
                    cur_overlay = cur_overlay.with_edits({cid: col_updates})

                final_cols, cur_overlay = promote_oversized_columns(
                    columns=tuple(updated_cols),
                    physical_row_count=snapshot.physical_row_count,
                    overlay=cur_overlay,
                    temp_store=self._temp_store,
                    threshold=OVERLAY_PROMOTION_THRESHOLD,
                    cancel=cancel,
                    progress=progress,
                )

                col_names = [col_map[cid].name for cid in unique_col_ids]
                src_formula_map = (
                    {
                        col_map[cid].name: cur_formulas.get(cid, {}).get(src_pids[0])
                        for cid in unique_col_ids
                        if cur_formulas.get(cid, {}).get(src_pids[0]) is not None
                    }
                    if len(src_vrows) == 1
                    else {}
                )
                step = RecipeStep(
                    kind="auto_fill",
                    params={
                        "cols": col_names,
                        "source_start": s_start,
                        "source_stop": s_stop,
                        "source_step": s_step,
                        "target_start": t_start,
                        "target_stop": t_stop,
                        "target_step": t_step,
                        "fill_to_end": bool(t_stop == snapshot.visible_rows and t_step == 1),
                        "source_formulas": src_formula_map,
                        "copy_only": bool(copy_only),
                    },
                    label=t("engine.csv_engine.autofill_label", cols=", ".join(col_names[:3])),
                )

                progress(100, t("engine.csv_engine.autofill_done"))
                with self._lock:
                    new_ver = self._alloc_overlay_version()
                    new_snap = replace(
                        snapshot,
                        description=t("engine.csv_engine.autofill_desc"),
                        columns=final_cols,
                        overlay_version=new_ver,
                    )
                    return self._push_snapshot(
                        new_snap, overlay=cur_overlay, formulas=new_formulas, recipe_steps=[step]
                    )
            except BaseException:
                for p in created_row_paths:
                    self._temp_store.remove_file(p)
                raise

    def paste_tsv_block(
        self,
        start_row: int,
        start_col_idx: int,
        tsv_text: str,
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Parse RFC-4180 TSV clipboard data (Calc/Excel compatible) and write into the grid."""
        with self._pin_snapshot_with_formulas() as (snapshot, cur_overlay, cur_formulas):
            if not tsv_text:
                return snapshot

            reader = csv.reader(io.StringIO(tsv_text, newline=""), delimiter="\t", quotechar='"')
            parsed_rows: list[list[str]] = []
            for idx, row in enumerate(reader):
                if (idx & 4095) == 0 and cancel is not None:
                    cancel.raise_if_cancelled()
                parsed_rows.append(row)

            if not parsed_rows:
                return snapshot

            max_width = max((len(r) for r in parsed_rows), default=0)
            if max_width <= 0:
                return snapshot

            start_r = max(0, start_row)
            start_c = max(0, start_col_idx)
            needed_cols = max(len(snapshot.columns), start_c + max_width)
            cols, col_steps = self._materialize_extra_columns(snapshot, needed_cols)

            progress(5, t("engine.csv_engine.pasting_start", count=len(parsed_rows)))

            # Auto-grow table if paste extends past the current visible_rows
            needed_end = start_r + len(parsed_rows)
            extra_rows = max(0, needed_end - snapshot.visible_rows)
            created_row_paths: list[Path] = []
            new_base_path, new_view_path, appended_pids = self._materialize_extra_rows(
                snapshot,
                extra_rows,
                cancel=cancel,
                progress=progress,
            )
            if new_base_path is not snapshot.base_row_ids_path and new_base_path is not None:
                created_row_paths.append(new_base_path)
            if new_view_path is not snapshot.view_row_ids_path and new_view_path is not None:
                created_row_paths.append(new_view_path)

            try:
                new_total_rows = snapshot.total_rows + extra_rows
                new_visible_rows = snapshot.visible_rows + extra_rows

                # Resolve physical IDs for the existing portion of the target range
                existing_end = min(needed_end, snapshot.visible_rows)
                existing_count = max(0, existing_end - start_r)
                if existing_count > 0:
                    row_ids_path = self._active_row_ids_path(snapshot)
                    if row_ids_path is None:
                        existing_pids = list(range(start_r, start_r + existing_count))
                    else:
                        existing_pids = read_row_ids_slice(
                            row_ids_path, start_r, existing_count, self._temp_store
                        )
                else:
                    existing_pids = []

                # If start_r > snapshot.visible_rows, the gap rows are also in appended_pids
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
                    max_c = min(len(row_vals), num_cols - start_c)
                    for col_offset in range(max_c):
                        col_obj = cols[start_c + col_offset]
                        cid = col_obj.col_id
                        coerced_v = coerce_value_for_column_dtype(
                            row_vals[col_offset], col_obj.dtype
                        )
                        col_dict = edits_by_col.get(cid)
                        if col_dict is None:
                            edits_by_col[cid] = {pid: coerced_v}
                        else:
                            col_dict[pid] = coerced_v

                cleaned_formulas = self._drop_formulas_for_edits(cur_formulas, edits_by_col)
                new_overlay = cur_overlay.with_edits(edits_by_col)
                new_cols, new_overlay = promote_oversized_columns(
                    columns=tuple(cols),
                    physical_row_count=snapshot.physical_row_count,
                    overlay=new_overlay,
                    temp_store=self._temp_store,
                    threshold=OVERLAY_PROMOTION_THRESHOLD,
                    cancel=cancel,
                    progress=progress,
                )

                progress(100, t("engine.csv_engine.pasting_done", count=total_paste_rows))
                with self._lock:
                    new_ver = self._alloc_overlay_version()
                    new_snap = replace(
                        snapshot,
                        description=t("engine.csv_engine.paste_tsv"),
                        columns=new_cols,
                        base_row_ids_path=new_base_path,
                        total_rows=new_total_rows,
                        view_row_ids_path=new_view_path,
                        visible_rows=new_visible_rows,
                        overlay_version=new_ver,
                    )
                    return self._push_snapshot(
                        new_snap,
                        overlay=new_overlay,
                        formulas=cleaned_formulas if cleaned_formulas is not None else cur_formulas,
                        recipe_steps=col_steps,
                    )
            except BaseException:
                for p in created_row_paths:
                    self._temp_store.remove_file(p)
                raise

    def insert_rows(self, visual_row: int, count: int = 1) -> TableSnapshot:
        """Insert empty rows at visual_row using synthetic row IDs without rewriting IPC files."""
        with self._pin_snapshot() as (snapshot, _overlay):
            if count <= 0:
                return snapshot

            pos = max(0, min(visual_row, snapshot.visible_rows))
            new_ids = self._reserve_inserted_row_ids(count)

            if snapshot.view_row_ids_path is None:
                new_base_path = self._insert_into_row_ids(
                    snapshot.base_row_ids_path,
                    snapshot.total_rows,
                    pos,
                    new_ids,
                )
                new_view_path = None
            else:
                new_view_path = self._insert_into_row_ids(
                    snapshot.view_row_ids_path,
                    snapshot.visible_rows,
                    pos,
                    new_ids,
                )
                try:
                    new_base_path = self._insert_into_row_ids(
                        snapshot.base_row_ids_path,
                        snapshot.total_rows,
                        snapshot.total_rows,
                        new_ids,
                    )
                except BaseException:
                    self._temp_store.remove_file(new_view_path)
                    raise

            new_snap = replace(
                snapshot,
                description=t("engine.csv_engine.insert_rows_desc", count=count),
                base_row_ids_path=new_base_path,
                total_rows=snapshot.total_rows + count,
                view_row_ids_path=new_view_path,
                visible_rows=snapshot.visible_rows + count,
            )
            return self._push_snapshot(new_snap)

    def delete_visual_rows(
        self,
        row_ranges: list[slice],
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Delete one or more visual row slices by updating base_row_ids."""
        with self._pin_snapshot() as (snapshot, _overlay):
            if not row_ranges or snapshot.visible_rows <= 0:
                return snapshot

            n_visible = snapshot.visible_rows
            # Build sorted disjoint intervals for step==1 slices, plus optional step!=1 mask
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
                return snapshot

            # Merge contiguous intervals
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
                    for chunk in self._iter_row_id_chunks(
                        snapshot.base_row_ids_path, snapshot.total_rows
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

                new_base_path = self._write_row_id_chunks(_gen_base(), cancel=cancel)
                if deleted_count == 0:
                    self._temp_store.remove_file(new_base_path)
                    return snapshot
                new_view_path = None
                new_total = snapshot.total_rows - deleted_count
                new_visible = snapshot.visible_rows - deleted_count
            else:
                deleted_phys_ids: set[int] = set()

                def _gen_view() -> Iterator[np.ndarray]:
                    nonlocal deleted_count
                    pos = 0
                    for chunk in self._iter_row_id_chunks(
                        snapshot.view_row_ids_path, snapshot.visible_rows
                    ):
                        if cancel is not None:
                            cancel.raise_if_cancelled()
                        n = int(chunk.size)
                        del_mask = _deleted_mask_for_chunk(pos, n)
                        d_here = int(np.count_nonzero(del_mask))
                        if d_here > 0:
                            deleted_count += d_here
                            deleted_phys_ids.update(int(x) for x in chunk[del_mask].tolist())
                        if d_here == 0:
                            yield chunk
                        elif d_here < n:
                            yield chunk[~del_mask]
                        pos += n
                        pct = min(50, int((pos * 50) // max(n_visible, 1)))
                        progress(pct, t("engine.csv_engine.updating_view_pct", pct=pct))

                new_view_path = self._write_row_id_chunks(_gen_view(), cancel=cancel)
                if deleted_count == 0:
                    self._temp_store.remove_file(new_view_path)
                    return snapshot

                del_arr = np.fromiter(
                    deleted_phys_ids, dtype=np.uint32, count=len(deleted_phys_ids)
                )
                base_removed = 0

                def _gen_filtered_base() -> Iterator[np.ndarray]:
                    nonlocal base_removed
                    pos = 0
                    for chunk in self._iter_row_id_chunks(
                        snapshot.base_row_ids_path, snapshot.total_rows
                    ):
                        if cancel is not None:
                            cancel.raise_if_cancelled()
                        n = int(chunk.size)
                        keep_mask = ~np.isin(chunk, del_arr)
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
                    new_base_path = self._write_row_id_chunks(_gen_filtered_base(), cancel=cancel)
                except Exception:
                    self._temp_store.remove_file(new_view_path)
                    raise
                new_total = snapshot.total_rows - base_removed
                new_visible = snapshot.visible_rows - deleted_count

            progress(100, t("engine.csv_engine.deleted_rows_done", count=deleted_count))
            new_snap = replace(
                snapshot,
                description=t("engine.csv_engine.delete_rows_desc", count=deleted_count),
                base_row_ids_path=new_base_path,
                total_rows=new_total,
                view_row_ids_path=new_view_path,
                visible_rows=new_visible,
            )
            return self._push_snapshot(new_snap)

    def rename_column(self, col_id: str, new_name: str) -> TableSnapshot:
        """Rename a column via pure metadata update in O(1)."""
        with self._lock:
            snapshot = self.current_snapshot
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
            return self._push_snapshot(new_snap, recipe_steps=[step])

    def insert_column(self, at_idx: int, name: str) -> TableSnapshot:
        """Insert an empty logical column at 0-based position at_idx."""
        with self._lock:
            snapshot = self.current_snapshot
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
            return self._push_snapshot(new_snap, recipe_steps=[step])

    def delete_columns(self, col_ids: list[str]) -> TableSnapshot:
        """Remove columns from the snapshot metadata in O(1)."""
        with self._lock:
            snapshot = self.current_snapshot
            remove_set = set(col_ids)
            if not remove_set:
                return snapshot

            removed_names = [c.name for c in snapshot.columns if c.col_id in remove_set]
            remaining = tuple(c for c in snapshot.columns if c.col_id not in remove_set)
            removed_count = len(snapshot.columns) - len(remaining)
            if removed_count == 0:
                return snapshot

            step = RecipeStep(
                kind="drop_column",
                params={"cols": removed_names},
                label=t("engine.csv_engine.delete_cols_label", names=", ".join(removed_names)),
            )
            cur_overlay = self._get_overlay_for(snapshot)
            cur_formulas = self._get_formulas_for(snapshot)
            new_overlay = cur_overlay.without_columns(remove_set)
            cleaned_formulas = self._drop_formulas_for_columns(cur_formulas, remove_set)
            if new_overlay is cur_overlay and cleaned_formulas is None:
                new_snap = replace(
                    snapshot,
                    description=t("engine.csv_engine.delete_cols_desc", count=removed_count),
                    columns=remaining,
                )
                return self._push_snapshot(new_snap, recipe_steps=[step])

            new_ver = self._alloc_overlay_version()
            new_snap = replace(
                snapshot,
                description=t("engine.csv_engine.delete_cols_desc", count=removed_count),
                columns=remaining,
                overlay_version=new_ver,
            )
            return self._push_snapshot(
                new_snap,
                overlay=new_overlay,
                formulas=cleaned_formulas if cleaned_formulas is not None else cur_formulas,
                recipe_steps=[step],
            )

    def reorder_columns(self, col_ids: list[str]) -> TableSnapshot:
        """Reorder columns via O(1) metadata update without rewriting Arrow IPC files."""
        with self._lock:
            snapshot = self.current_snapshot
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
                return snapshot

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
            return self._push_snapshot(new_snap, recipe_steps=[step])

    def duplicate_column(
        self,
        col_id: str,
        target_idx: int | None = None,
        new_name: str | None = None,
    ) -> TableSnapshot:
        """Duplicate a column in O(1) via Copy-on-Write Arrow metadata sharing.

        - `target_idx=None`: inserts immediately to the right of `col_id` (`src_idx + 1`).
        - `target_idx=0`: inserts at the beginning of the table.
        - `target_idx=len(columns)`: inserts at the end of the table.
        """
        with self._lock:
            snapshot = self.current_snapshot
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

            cur_overlay = self._get_overlay_for(snapshot)
            src_edits = cur_overlay.get(col_id)
            cur_formulas = self._get_formulas_for(snapshot)
            src_formulas = cur_formulas.get(col_id)

            new_overlay: EditOverlay | None = None
            new_formulas: dict[str, dict[int, str]] | None = None
            new_ver = snapshot.overlay_version

            if src_edits or src_formulas:
                new_ver = self._alloc_overlay_version()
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
            return self._push_snapshot(
                new_snap,
                overlay=new_overlay,
                formulas=new_formulas,
                recipe_steps=[step],
            )

    def delete_cells_shift(
        self,
        row_slice: slice,
        col_ids: Sequence[str],
        direction: Literal["up", "down", "left", "right"],
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Delete cells in `(row_slice, col_ids)` and shift neighboring cells in `direction`.

        Out-of-core 65k-batch streaming for large shifts; O(k) EditOverlay fast path for
        small selections. Supports full O(1) Undo/Redo and cooperative cancellation.
        """
        if direction not in ("up", "down", "left", "right"):
            raise ValueError(f"Unsupported shift direction: {direction!r}")

        with self._lock:
            snapshot = self.current_snapshot
            cur_overlay = self._get_overlay_for(snapshot)
            cur_formulas = self._get_formulas_for(snapshot)
            self._pinned_snapshots.append(snapshot)

        try:
            return self._delete_cells_shift_impl(
                snapshot=snapshot,
                cur_overlay=cur_overlay,
                cur_formulas=cur_formulas,
                row_slice=row_slice,
                col_ids=col_ids,
                direction=direction,
                cancel=cancel,
                progress=progress,
            )
        finally:
            with self._lock:
                try:
                    self._pinned_snapshots.remove(snapshot)
                except ValueError:
                    pass

    def _delete_cells_shift_impl(
        self,
        snapshot: TableSnapshot,
        cur_overlay: EditOverlay,
        cur_formulas: dict[str, dict[int, str]],
        row_slice: slice,
        col_ids: Sequence[str],
        direction: Literal["up", "down", "left", "right"],
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:

        n_rows = snapshot.visible_rows
        n_cols = len(snapshot.columns)
        if n_rows <= 0 or n_cols <= 0:
            return snapshot

        start_row, stop_row, _ = row_slice.indices(n_rows)
        if start_row >= stop_row:
            return snapshot
        row_span = stop_row - start_row

        col_idx_by_id = {c.col_id: idx for idx, c in enumerate(snapshot.columns)}
        sel_col_indices = sorted(
            {col_idx_by_id[cid] for cid in col_ids if cid in col_idx_by_id}
        )
        if not sel_col_indices:
            return snapshot

        row_ids_path = self._active_row_ids_path(snapshot)
        is_identity_rows = row_ids_path is None and n_rows == snapshot.physical_row_count
        dir_labels = {
            "up": t("engine.csv_engine.delete_cells_dir_up"),
            "down": t("engine.csv_engine.delete_cells_dir_down"),
            "left": t("engine.csv_engine.delete_cells_dir_left"),
            "right": t("engine.csv_engine.delete_cells_dir_right"),
        }
        desc = t("engine.csv_engine.delete_cells_desc", dir=dir_labels[direction])

        # ------------------------------------------------------------------
        # Vertical shift: up / down (affects only selected columns)
        # ------------------------------------------------------------------
        if direction in ("up", "down"):
            target_cols = [snapshot.columns[i] for i in sel_col_indices]
            affected_rows = (n_rows - start_row) if direction == "up" else stop_row
            est_cells = affected_rows * len(target_cols)

            # Fast overlay path for small shifts (e.g. near end for "up" or near top for "down")
            if est_cells <= 20_000:
                edits_by_col: dict[str, dict[int, Any]] = {}
                if direction == "up":
                    dst_vrows = range(start_row, n_rows)
                    src_count = max(0, n_rows - stop_row)
                    src_pids: Sequence[int] = (
                        read_row_ids_slice(row_ids_path, stop_row, src_count, self._temp_store)
                        if (row_ids_path is not None and src_count > 0)
                        else range(stop_row, n_rows)
                    )
                    dst_pids: Sequence[int] = (
                        read_row_ids_slice(
                            row_ids_path, start_row, n_rows - start_row, self._temp_store
                        )
                        if row_ids_path is not None
                        else dst_vrows
                    )
                    src_data = (
                        read_columns_for_physical_ids(
                            target_cols, src_pids, self._temp_store, overlay=cur_overlay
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
                    # direction == "down": rows 0..start_row-1 shift down by row_span;
                    # rows 0..row_span-1 become None.
                    src_count = start_row
                    src_pids = (
                        read_row_ids_slice(row_ids_path, 0, src_count, self._temp_store)
                        if (row_ids_path is not None and src_count > 0)
                        else range(0, src_count)
                    )
                    dst_pids = (
                        read_row_ids_slice(row_ids_path, 0, stop_row, self._temp_store)
                        if row_ids_path is not None
                        else range(0, stop_row)
                    )
                    src_data = (
                        read_columns_for_physical_ids(
                            target_cols, src_pids, self._temp_store, overlay=cur_overlay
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
                ):
                    new_cols, new_overlay = promote_oversized_columns(
                        columns=new_cols,
                        physical_row_count=snapshot.physical_row_count,
                        overlay=new_overlay,
                        temp_store=self._temp_store,
                        cancel=cancel,
                        progress=progress,
                    )
                with self._lock:
                    cleaned_formulas = self._drop_formulas_for_edits(cur_formulas, edits_by_col)
                    new_ver = self._alloc_overlay_version()
                    new_snap = replace(
                        snapshot,
                        description=desc,
                        columns=new_cols,
                        overlay_version=new_ver,
                    )
                    return self._push_snapshot(
                        new_snap,
                        overlay=new_overlay,
                        formulas=cleaned_formulas if cleaned_formulas is not None else cur_formulas,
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
                    base_arrow_type = _polars_to_arrow_type(col_ref.dtype)
                    col_edits = cur_overlay.get(col_ref.col_id) or {}
                    target_arrow_type = _resolve_target_arrow_type(
                        base_arrow_type,
                        col_edits.values() if col_edits else [None],
                    )
                    physical_name = col_ref.physical_name or col_ref.col_id
                    schema = pa.schema([pa.field(physical_name, target_arrow_type)])
                    sidecar_path = self._temp_store.next_path(prefix="sidecar", suffix=".arrow")
                    num_batches = (n_rows + BATCH_SIZE - 1) // BATCH_SIZE

                    with self._temp_store.create_writer(sidecar_path, schema) as writer:
                        for b_idx in range(num_batches):
                            if cancel is not None:
                                cancel.raise_if_cancelled()
                            b_start = b_idx * BATCH_SIZE
                            b_len = min(BATCH_SIZE, n_rows - b_start)
                            b_end = b_start + b_len
                            values: list[Any] = []

                            if direction == "up":
                                # Segment 1: untouched rows before start_row
                                if b_start < start_row:
                                    seg_end = min(b_end, start_row)
                                    seg = read_columns_for_physical_ids(
                                        [col_ref],
                                        range(b_start, seg_end),
                                        self._temp_store,
                                        overlay=cur_overlay,
                                    )[col_ref.col_id]
                                    values.extend(seg)
                                # Segment 2: shifted rows [start_row, n_rows - row_span)
                                sh_s = max(b_start, start_row)
                                sh_e = min(b_end, n_rows - row_span)
                                if sh_s < sh_e:
                                    seg = read_columns_for_physical_ids(
                                        [col_ref],
                                        range(sh_s + row_span, sh_e + row_span),
                                        self._temp_store,
                                        overlay=cur_overlay,
                                    )[col_ref.col_id]
                                    values.extend(seg)
                                # Segment 3: trailing None rows [n_rows - row_span, n_rows)
                                null_s = max(b_start, n_rows - row_span)
                                if null_s < b_end:
                                    values.extend([None] * (b_end - null_s))
                            else:
                                # direction == "down"
                                # Segment 1: leading None rows [0, row_span)
                                if b_start < row_span:
                                    null_end = min(b_end, row_span)
                                    values.extend([None] * (null_end - b_start))
                                # Segment 2: shifted rows [row_span, stop_row)
                                sh_s = max(b_start, row_span)
                                sh_e = min(b_end, stop_row)
                                if sh_s < sh_e:
                                    seg = read_columns_for_physical_ids(
                                        [col_ref],
                                        range(sh_s - row_span, sh_e - row_span),
                                        self._temp_store,
                                        overlay=cur_overlay,
                                    )[col_ref.col_id]
                                    values.extend(seg)
                                # Segment 3: untouched rows [stop_row, n_rows)
                                unt_s = max(b_start, stop_row)
                                if unt_s < b_end:
                                    seg = read_columns_for_physical_ids(
                                        [col_ref],
                                        range(unt_s, b_end),
                                        self._temp_store,
                                        overlay=cur_overlay,
                                    )[col_ref.col_id]
                                    values.extend(seg)

                            coerced = [
                                _coerce_for_arrow(v, target_arrow_type) for v in values
                            ]
                            arr = pa.array(coerced, type=target_arrow_type)
                            writer.write_batch(pa.RecordBatch.from_arrays([arr], schema=schema))
                            done_batches += 1
                            pct = min(99, int((done_batches * 100) // total_batches))
                            progress(
                                pct,
                                t("engine.csv_engine.shifting_col_pct", col=col_ref.name, pct=pct),
                            )

                    new_cols_list[col_i] = replace(
                        col_ref,
                        ipc_path=sidecar_path,
                        physical_name=physical_name,
                        dtype=_arrow_to_polars_type(target_arrow_type),
                    )
                    working_overlay = working_overlay.without_physical_edits(
                        col_ref.col_id, snapshot.physical_row_count
                    )

                with self._lock:
                    cleaned_formulas = self._drop_formulas_for_columns(
                        cur_formulas, (c.col_id for c in target_cols)
                    )
                    new_ver = self._alloc_overlay_version()
                    new_snap = replace(
                        snapshot,
                        description=desc,
                        columns=tuple(new_cols_list),
                        overlay_version=new_ver,
                    )
                    return self._push_snapshot(
                        new_snap,
                        overlay=working_overlay,
                        formulas=cleaned_formulas if cleaned_formulas is not None else cur_formulas,
                    )

            # Filtered/sorted/inserted-row view: chunked overlay update + promotion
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
                dst_pids = read_row_ids_slice(row_ids_path, pos, chunk_len, self._temp_store)
                chunk_edits: dict[str, dict[int, Any]] = {c.col_id: {} for c in target_cols}
                if direction == "up":
                    valid_src = max(0, min(chunk_len, (n_rows - row_span) - pos))
                    if valid_src > 0:
                        src_pids = read_row_ids_slice(
                            row_ids_path, pos + row_span, valid_src, self._temp_store
                        )
                        src_data = read_columns_for_physical_ids(
                            target_cols, src_pids, self._temp_store, overlay=cur_overlay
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
                            self._temp_store,
                        )
                        src_data = read_columns_for_physical_ids(
                            target_cols, src_pids, self._temp_store, overlay=cur_overlay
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
                ):
                    new_cols_tuple, working_overlay = promote_oversized_columns(
                        columns=new_cols_tuple,
                        physical_row_count=snapshot.physical_row_count,
                        overlay=working_overlay,
                        temp_store=self._temp_store,
                        cancel=cancel,
                        progress=progress,
                    )
                pos += chunk_len
                pct = min(99, int(((pos - span_start) * 100) // total_span))
                progress(pct, t("engine.csv_engine.shifting_cells_pct", pct=pct))

            with self._lock:
                cleaned_formulas = self._drop_formulas_for_columns(
                    cur_formulas, (c.col_id for c in target_cols)
                )
                new_ver = self._alloc_overlay_version()
                new_snap = replace(
                    snapshot,
                    description=desc,
                    columns=new_cols_tuple,
                    overlay_version=new_ver,
                )
                return self._push_snapshot(
                    new_snap,
                    overlay=working_overlay,
                    formulas=cleaned_formulas if cleaned_formulas is not None else cur_formulas,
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
            # direction == "right": columns 0..right_idx shift right by col_span;
            # columns 0..col_span-1 become None.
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
                read_row_ids_slice(row_ids_path, pos, chunk_len, self._temp_store)
                if row_ids_path is not None
                else range(pos, pos + chunk_len)
            )
            src_data = (
                read_columns_for_physical_ids(
                    read_cols, chunk_pids, self._temp_store, overlay=cur_overlay
                )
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
                    chunk_edits[dst_cid] = {
                        pid: src_vals[i] for i, pid in enumerate(chunk_pids)
                    }

            working_overlay = working_overlay.with_edits(chunk_edits)
            if working_overlay.columns_exceeding(
                OVERLAY_PROMOTION_THRESHOLD,
                physical_row_count=snapshot.physical_row_count,
            ):
                new_cols_tuple, working_overlay = promote_oversized_columns(
                    columns=new_cols_tuple,
                    physical_row_count=snapshot.physical_row_count,
                    overlay=working_overlay,
                    temp_store=self._temp_store,
                    cancel=cancel,
                    progress=progress,
                )
            pos += chunk_len
            pct = min(99, int(((pos - start_row) * 100) // max(1, row_span)))
            progress(pct, t("engine.csv_engine.shifting_cells_pct", pct=pct))

        with self._lock:
            cleaned_formulas = self._drop_formulas_for_columns(
                cur_formulas, (snapshot.columns[i].col_id for i in affected_col_indices)
            )
            new_ver = self._alloc_overlay_version()
            new_snap = replace(
                snapshot,
                description=desc,
                columns=new_cols_tuple,
                overlay_version=new_ver,
            )
            return self._push_snapshot(
                new_snap,
                overlay=working_overlay,
                formulas=cleaned_formulas if cleaned_formulas is not None else cur_formulas,
            )

    def _fill_right_columns(
        self,
        src_col_id: str,
        dst_col_ids: list[str],
        row_slice: slice,
        col_deltas: list[int] | None = None,
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Copy/shift values and Calc formulas from `src_col_id` into `dst_col_ids`."""
        with self._pin_snapshot_with_formulas() as (snapshot, cur_overlay, cur_formulas):
            start, stop, step = row_slice.indices(snapshot.visible_rows)
            tgt_vrows = range(start, stop, step)
            target_count = len(tgt_vrows)
            if target_count == 0 or not dst_col_ids:
                return snapshot

            col_idx_map = {c.col_id: idx for idx, c in enumerate(snapshot.columns)}
            if src_col_id not in col_idx_map:
                raise KeyError(f"Unknown source column id: {src_col_id!r}")
            for cid in dst_col_ids:
                if cid not in col_idx_map:
                    raise KeyError(f"Unknown target column id: {cid!r}")

            src_idx = col_idx_map[src_col_id]
            deltas = (
                list(col_deltas)
                if col_deltas is not None and len(col_deltas) == len(dst_col_ids)
                else [col_idx_map[cid] - src_idx for cid in dst_col_ids]
            )

            src_fmap = cur_formulas.get(src_col_id) or {}
            new_formulas = {k: dict(v) for k, v in cur_formulas.items()}
            src_col_ref = snapshot.columns[src_idx]

            # Bounded-RAM streaming sidecar path when range exceeds OVERLAY_PROMOTION_THRESHOLD
            if (
                target_count > OVERLAY_PROMOTION_THRESHOLD
                and not src_fmap
                and snapshot.physical_row_count > 0
                and self._active_row_ids_path(snapshot) is None
                and step == 1
            ):
                updated_cols = list(snapshot.columns)
                phys_count = snapshot.physical_row_count
                num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE
                for dst_i, dst_cid in enumerate(dst_col_ids):
                    d_idx = col_idx_map[dst_cid]
                    dst_ref = updated_cols[d_idx]
                    physical_name = dst_ref.physical_name or dst_ref.col_id
                    sidecar_path = self._temp_store.next_path(prefix="sidecar", suffix=".arrow")
                    writer: ManagedIpcWriter | None = None
                    schema: pa.Schema | None = None
                    target_arrow_type: pa.DataType = pa.string()
                    try:
                        for b_idx in range(num_batches):
                            if cancel is not None:
                                cancel.raise_if_cancelled()
                            b_start = b_idx * BATCH_SIZE
                            expected = min(BATCH_SIZE, phys_count - b_start)
                            b_end = b_start + expected
                            pids = range(b_start, b_end)
                            if start <= b_start and stop >= b_end:
                                vals = read_columns_for_physical_ids(
                                    (src_col_ref,), pids, self._temp_store, overlay=cur_overlay
                                )[src_col_id]
                            elif stop <= b_start or start >= b_end:
                                vals = read_columns_for_physical_ids(
                                    (dst_ref,), pids, self._temp_store, overlay=cur_overlay
                                )[dst_cid]
                            else:
                                vals = read_columns_for_physical_ids(
                                    (dst_ref,), pids, self._temp_store, overlay=cur_overlay
                                )[dst_cid]
                                src_vals = read_columns_for_physical_ids(
                                    (src_col_ref,), pids, self._temp_store, overlay=cur_overlay
                                )[src_col_id]
                                ov_s = max(b_start, start) - b_start
                                ov_e = min(b_end, stop) - b_start
                                vals[ov_s:ov_e] = src_vals[ov_s:ov_e]

                            if writer is None:
                                target_arrow_type = _infer_arrow_type_from_sample(vals)
                                schema = pa.schema([pa.field(physical_name, target_arrow_type)])
                                writer = self._temp_store.create_writer(sidecar_path, schema)
                            assert schema is not None
                            sidecar_path, schema, writer, target_arrow_type = (
                                safe_values_to_sidecar_batch(
                                    vals,
                                    physical_name,
                                    sidecar_path,
                                    schema,
                                    writer,
                                    target_arrow_type,
                                    self._temp_store,
                                    cancel=cancel,
                                )
                            )
                            pct = min(
                                99,
                                int(
                                    ((dst_i * num_batches + b_idx + 1) * 100)
                                    // max(len(dst_col_ids) * num_batches, 1)
                                ),
                            )
                            progress(pct, t("engine.csv_engine.fill_right_pct", pct=pct))
                    except BaseException:
                        if writer is not None:
                            writer.abort()
                        else:
                            self._temp_store.remove_file(sidecar_path)
                        raise
                    else:
                        if writer is not None:
                            writer.close()

                    updated_cols[d_idx] = replace(
                        dst_ref,
                        ipc_path=sidecar_path,
                        physical_name=physical_name,
                        dtype=_arrow_to_polars(target_arrow_type),
                    )
                    cur_overlay = cur_overlay.without_physical_edits(dst_cid, phys_count)
                    new_formulas.pop(dst_cid, None)

                with self._lock:
                    new_ver = self._alloc_overlay_version()
                    new_snap = replace(
                        snapshot,
                        description=t("engine.csv_engine.fill_right_desc"),
                        columns=tuple(updated_cols),
                        overlay_version=new_ver,
                    )
                    progress(100, t("engine.csv_engine.fill_right_done"))
                    return self._push_snapshot(new_snap, overlay=cur_overlay, formulas=new_formulas)

            # Standard chunked overlay path (+ automatic sidecar promotion if > 100k)
            edits_by_col: dict[str, dict[int, Any]] = {cid: {} for cid in dst_col_ids}
            vlist = list(tgt_vrows)
            done = 0
            for off in range(0, len(vlist), BATCH_SIZE):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                chunk_vrows = vlist[off : off + BATCH_SIZE]
                chunk_pids = self._resolve_visual_rows(snapshot, chunk_vrows)
                src_vals = read_columns_for_physical_ids(
                    (src_col_ref,), chunk_pids, self._temp_store, overlay=cur_overlay
                )[src_col_id]

                for pid, sval in zip(chunk_pids, src_vals, strict=True):
                    f_str = src_fmap.get(pid)
                    if f_str is not None:
                        eval_overlay = cur_overlay
                        for dst_cid, c_delta in zip(dst_col_ids, deltas, strict=True):
                            shifted_f = shift_calc_formula(f_str, row_delta=0, col_delta=c_delta)
                            c_val = evaluate_calc_formula(
                                shifted_f, snapshot, eval_overlay, self._temp_store
                            )
                            edits_by_col[dst_cid][pid] = c_val
                            eval_overlay = eval_overlay.with_edits({dst_cid: {pid: c_val}})
                            new_formulas.setdefault(dst_cid, {})[pid] = shifted_f
                    else:
                        for dst_cid in dst_col_ids:
                            edits_by_col[dst_cid][pid] = sval
                            if dst_cid in new_formulas:
                                new_formulas[dst_cid].pop(pid, None)
                done += len(chunk_vrows)
                pct = min(90, int((done * 90) // max(target_count, 1)))
                progress(pct, t("engine.csv_engine.fill_right_running"))

            new_overlay = cur_overlay.with_edits(edits_by_col)
            new_cols, new_overlay = promote_oversized_columns(
                columns=snapshot.columns,
                physical_row_count=snapshot.physical_row_count,
                overlay=new_overlay,
                temp_store=self._temp_store,
                threshold=OVERLAY_PROMOTION_THRESHOLD,
                cancel=cancel,
                progress=progress,
            )
            progress(100, t("engine.csv_engine.fill_right_done"))
            with self._lock:
                new_ver = self._alloc_overlay_version()
                new_snap = replace(
                    snapshot,
                    description=t("engine.csv_engine.fill_right_desc"),
                    columns=new_cols,
                    overlay_version=new_ver,
                )
                return self._push_snapshot(new_snap, overlay=new_overlay, formulas=new_formulas)

    # ------------------------------------------------------------------
    # Filtering, Multi-Column Sorting, Search/Replace & Stats (Phase 4)
    # ------------------------------------------------------------------

    @staticmethod
    def validate_regex_pattern(pattern: str, case_sensitive: bool = False) -> str | None:
        """Validate a regex pattern (Polars Rust regex first, Python `re` fallback)."""
        return validate_regex_pattern(pattern, case_sensitive=case_sensitive)

    @staticmethod
    def get_regex_fallback_warning(pattern: str, case_sensitive: bool = False) -> str | None:
        """Return a localized warning if `pattern` uses Python `re` fallback, else None."""
        return get_regex_fallback_warning(pattern, case_sensitive=case_sensitive)

    def apply_filters_and_sort(
        self,
        filters: list[FilterCondition],
        sorts: list[SortSpec],
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Compute filtered and/or sorted UInt32 view_row_ids using column projection pushdown."""
        with self._pin_snapshot() as (snapshot, overlay):
            new_snap = apply_filters_and_sort_op(
                snapshot=snapshot,
                filters=filters,
                sorts=sorts,
                overlay=overlay,
                temp_store=self._temp_store,
                cancel=cancel,
                progress=progress,
            )
        col_name_map = {c.col_id: c.name for c in snapshot.columns}
        rec_steps: list[RecipeStep] = []
        if tuple(filters) != snapshot.active_filters:
            ser_filters = [
                {
                    "col": col_name_map.get(f.col_id, f.col_id),
                    "op": f.op,
                    "value": (
                        sorted(f.value)
                        if isinstance(f.value, (set, frozenset))
                        else (list(f.value) if isinstance(f.value, tuple) else f.value)
                    ),
                    "value2": f.value2,
                    "case_sensitive": f.case_sensitive,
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
                    return f"{sf['col']} {op} {sf['value']!r}"

                summary = ", ".join(_fmt_filter(sf) for sf in ser_filters[:3])
                label = t("engine.csv_engine.filter_label", summary=summary)
            else:
                label = t("engine.csv_engine.reset_filters_label")
            rec_steps.append(
                RecipeStep(kind="filter", params={"filters": ser_filters}, label=label)
            )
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
        return self._push_snapshot(new_snap, recipe_steps=rec_steps)

    def distinct_column_sample(
        self,
        col_id: str,
        limit: int = 1_000,
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
        cascade: bool = True,
    ) -> tuple[list[str], bool]:
        """Return up to `limit` distinct display values for Autofilter plus `has_more`."""
        with self._pin_snapshot() as (snapshot, overlay):
            return distinct_column_sample_op(
                snapshot=snapshot,
                col_id=col_id,
                limit=limit,
                overlay=overlay,
                temp_store=self._temp_store,
                cancel=cancel,
                progress=progress,
                cascade=cascade,
            )

    def find_next(
        self,
        query: str,
        start_row: int,
        start_col: int,
        col_ids: list[str] | None = None,
        regex: bool = False,
        case_sensitive: bool = False,
        cancel: CancelToken | None = None,
        selection_blocks: list[tuple[slice, list[str]]] | None = None,
    ) -> tuple[int, str] | None:
        """Find next matching (visual_row, col_id) starting at (start_row, start_col).

        With `selection_blocks` only the selected cells are searched.
        """
        with self._pin_snapshot() as (snapshot, overlay):
            return find_next_op(
                snapshot=snapshot,
                query=query,
                start_row=start_row,
                start_col=start_col,
                col_ids=col_ids,
                regex=regex,
                case_sensitive=case_sensitive,
                overlay=overlay,
                temp_store=self._temp_store,
                cancel=cancel,
                selection_blocks=selection_blocks,
            )

    def replace_all(
        self,
        query: str,
        replacement: str,
        col_ids: list[str] | None = None,
        regex: bool = False,
        case_sensitive: bool = False,
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
        selection_blocks: list[tuple[slice, list[str]]] | None = None,
    ) -> tuple[TableSnapshot, int]:
        """Replace all occurrences across target columns into new sidecar IPC files.

        With `selection_blocks` only the selected cells are replaced (overlay edits,
        auto-promoted to sidecar IPC files beyond `OVERLAY_PROMOTION_THRESHOLD`).
        """
        if selection_blocks is not None:
            return self._replace_in_selection(
                query, replacement, regex, case_sensitive, cancel, progress, selection_blocks
            )
        with self._pin_snapshot() as (snapshot, overlay):
            new_cols, new_overlay, total_matches = replace_all_op(
                snapshot=snapshot,
                query=query,
                replacement=replacement,
                col_ids=col_ids,
                regex=regex,
                case_sensitive=case_sensitive,
                overlay=overlay,
                temp_store=self._temp_store,
                cancel=cancel,
                progress=progress,
            )
        if total_matches == 0:
            return snapshot, 0

        with self._lock:
            col_name_map = {c.col_id: c.name for c in snapshot.columns}
            col_names = (
                [col_name_map.get(cid, cid) for cid in col_ids] if col_ids is not None else None
            )
            affected_cids = (
                col_ids
                if col_ids is not None
                else [c.col_id for c in snapshot.columns]
            )
            cur_formulas = self._get_formulas_for(snapshot)
            cleaned_formulas = self._drop_formulas_for_columns(cur_formulas, affected_cids)
            step = RecipeStep(
                kind="find_replace",
                params={
                    "query": query,
                    "replacement": replacement,
                    "cols": col_names,
                    "regex": regex,
                    "case_sensitive": case_sensitive,
                },
                label=t(
                    "engine.csv_engine.replace_label", query=query, replacement=replacement
                ),
            )
            new_ver = self._alloc_overlay_version()
            new_snap = replace(
                snapshot,
                description=t("engine.csv_engine.replace_all_desc", count=total_matches),
                columns=new_cols,
                overlay_version=new_ver,
            )
            return (
                self._push_snapshot(
                    new_snap,
                    overlay=new_overlay,
                    formulas=cleaned_formulas if cleaned_formulas is not None else cur_formulas,
                    recipe_steps=[step],
                ),
                total_matches,
            )

    def _replace_in_selection(
        self,
        query: str,
        replacement: str,
        regex: bool,
        case_sensitive: bool,
        cancel: CancelToken | None,
        progress: ProgressCallback,
        selection_blocks: list[tuple[slice, list[str]]],
    ) -> tuple[TableSnapshot, int]:
        with self._pin_snapshot() as (snapshot, overlay):
            with self._lock:
                cur_f0 = self._get_formulas_for(snapshot)
                tracked_f_pids = {
                    cid: set(fmap.keys()) for cid, fmap in cur_f0.items() if fmap
                }
            new_cols, new_overlay, total, cleared_formulas = replace_in_selection_op(
                snapshot=snapshot,
                query=query,
                replacement=replacement,
                selection_blocks=selection_blocks,
                regex=regex,
                case_sensitive=case_sensitive,
                overlay=overlay,
                temp_store=self._temp_store,
                cancel=cancel,
                progress=progress,
                tracked_formula_pids=tracked_f_pids,
                promotion_threshold=OVERLAY_PROMOTION_THRESHOLD,
            )
        if total == 0:
            return snapshot, 0

        with self._lock:
            cur_formulas = self._get_formulas_for(snapshot)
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
            new_ver = self._alloc_overlay_version()
            new_snap = replace(
                snapshot,
                description=t("engine.csv_engine.replace_selection_desc", count=total),
                columns=new_cols,
                overlay_version=new_ver,
            )
            return (
                self._push_snapshot(
                    new_snap,
                    overlay=new_overlay,
                    formulas=new_formulas if new_formulas is not None else cur_formulas,
                ),
                total,
            )

    def compute_selection_stats(
        self,
        row_ranges: list[slice],
        col_ids: list[str],
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> SelectionStats:
        """Compute Count, Non-Empty, Numeric Count, Sum, Avg, Min, Max for selected cells."""
        with self._pin_snapshot() as (snapshot, overlay):
            return compute_selection_stats_op(
                snapshot=snapshot,
                row_ranges=row_ranges,
                col_ids=col_ids,
                overlay=overlay,
                temp_store=self._temp_store,
                cancel=cancel,
                progress=progress,
            )

    # ------------------------------------------------------------------
    # Bulk Operations & Calculated / Python Columns (Phase 5 & Phase 6)
    # ------------------------------------------------------------------

    def delete_filtered_rows(
        self,
        keep_instead_of_delete: bool = False,
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Delete visible filtered rows (or keep only visible rows) via UInt32 row masks."""
        with self._pin_snapshot() as (snapshot, _overlay):
            new_snap = delete_filtered_rows_op(
                snapshot=snapshot,
                keep_instead_of_delete=keep_instead_of_delete,
                temp_store=self._temp_store,
                cancel=cancel,
                progress=progress,
            )
        if new_snap is snapshot:
            return snapshot
        step = RecipeStep(
            kind="delete_filtered_rows",
            params={"keep_instead_of_delete": keep_instead_of_delete},
            label=(
                t("engine.csv_engine.keep_filtered_label")
                if keep_instead_of_delete
                else t("engine.csv_engine.delete_filtered_label")
            ),
        )
        return self._push_snapshot(new_snap, recipe_steps=[step])

    def delete_every_nth_row(
        self,
        n: int,
        offset: int = 0,
        on_visible_only: bool = True,
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Delete every n-th row (n >= 2) starting at 0-based `offset`."""
        with self._pin_snapshot() as (snapshot, _overlay):
            new_snap = delete_every_nth_row_op(
                snapshot=snapshot,
                n=n,
                offset=offset,
                on_visible_only=on_visible_only,
                temp_store=self._temp_store,
                cancel=cancel,
                progress=progress,
            )
        if new_snap is snapshot:
            return snapshot
        step = RecipeStep(
            kind="delete_every_nth_row",
            params={"n": n, "offset": offset, "on_visible_only": on_visible_only},
            label=t("engine.csv_engine.delete_nth_label", n=n, offset=offset),
        )
        return self._push_snapshot(new_snap, recipe_steps=[step])

    def deduplicate(
        self,
        subset_col_ids: list[str],
        keep: Literal["first", "last"] = "first",
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> tuple[TableSnapshot, int]:
        """Remove duplicate rows by `subset_col_ids` and return (new_snapshot, removed_count)."""
        with self._pin_snapshot() as (snapshot, overlay):
            new_snap, removed_count = deduplicate_op(
                snapshot=snapshot,
                subset_col_ids=subset_col_ids,
                keep=keep,
                overlay=overlay,
                temp_store=self._temp_store,
                cancel=cancel,
                progress=progress,
            )
        if removed_count == 0 or new_snap is snapshot:
            return snapshot, 0
        col_name_map = {c.col_id: c.name for c in snapshot.columns}
        col_names = [col_name_map.get(cid, cid) for cid in subset_col_ids]
        step = RecipeStep(
            kind="deduplicate",
            params={"cols": col_names, "keep": keep},
            label=t("engine.csv_engine.dedup_label", cols=", ".join(col_names), keep=keep),
        )
        return self._push_snapshot(new_snap, recipe_steps=[step]), removed_count

    def transform_text(
        self,
        col_ids: list[str],
        mode: TextTransformMode,
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Apply trim / upper / lower / title case across target columns into sidecar IPC files."""
        with self._pin_snapshot() as (snapshot, overlay):
            new_cols, new_overlay = transform_text_op(
                snapshot=snapshot,
                col_ids=col_ids,
                mode=mode,
                overlay=overlay,
                temp_store=self._temp_store,
                cancel=cancel,
                progress=progress,
            )
        if new_cols == snapshot.columns and new_overlay is overlay:
            return snapshot
        with self._lock:
            col_name_map = {c.col_id: c.name for c in snapshot.columns}
            col_names = [col_name_map.get(cid, cid) for cid in col_ids]
            cur_formulas = self._get_formulas_for(snapshot)
            cleaned_formulas = self._drop_formulas_for_columns(cur_formulas, col_ids)
            mode_labels = {
                "trim": t("engine.csv_engine.text_mode_trim"),
                "upper": t("engine.csv_engine.text_mode_upper"),
                "lower": t("engine.csv_engine.text_mode_lower"),
                "title": t("engine.csv_engine.text_mode_title"),
            }
            step = RecipeStep(
                kind="trim",
                params={"cols": col_names, "mode": mode},
                label=f"{mode_labels.get(mode, mode)}: {', '.join(col_names)}",
            )
            new_ver = self._alloc_overlay_version()
            new_snap = replace(
                snapshot,
                description=t("engine.csv_engine.text_transform_desc", mode=mode),
                columns=new_cols,
                overlay_version=new_ver,
            )
            return self._push_snapshot(
                new_snap,
                overlay=new_overlay,
                formulas=cleaned_formulas if cleaned_formulas is not None else cur_formulas,
                recipe_steps=[step],
            )

    def split_text_to_columns(
        self,
        col_id: str,
        delimiter: str,
        max_splits: int = 0,
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
        trim_whitespace: bool = False,
    ) -> TableSnapshot:
        """Split a column by `delimiter` into sidecar columns inserted right of `col_id`."""
        with self._pin_snapshot() as (snapshot, overlay):
            new_cols, new_overlay = split_text_to_columns_op(
                snapshot=snapshot,
                col_id=col_id,
                delimiter=delimiter,
                max_splits=max_splits,
                overlay=overlay,
                temp_store=self._temp_store,
                cancel=cancel,
                progress=progress,
                trim_whitespace=trim_whitespace,
            )
        with self._lock:
            col_name_map = {c.col_id: c.name for c in snapshot.columns}
            src_name = col_name_map.get(col_id, col_id)
            trim_suffix = t("engine.csv_engine.split_trim_suffix") if trim_whitespace else ""
            step = RecipeStep(
                kind="split_text_to_columns",
                params={
                    "col": src_name,
                    "delimiter": delimiter,
                    "max_splits": max_splits,
                    "trim_whitespace": bool(trim_whitespace),
                },
                label=t(
                    "engine.csv_engine.split_label",
                    col=src_name,
                    delim=delimiter,
                    trim=trim_suffix,
                ),
            )
            new_ver = self._alloc_overlay_version()
            new_snap = replace(
                snapshot,
                description=t("engine.csv_engine.split_desc"),
                columns=new_cols,
                overlay_version=new_ver,
            )
            return self._push_snapshot(new_snap, overlay=new_overlay, recipe_steps=[step])

    def preview_expression(
        self,
        expr_text: str,
        mode: ExpressionMode,
        source_col_id: str | None = None,
        sample_rows: int = 20,
    ) -> list[tuple[Any, Any]]:
        """Evaluate an expression on the first `sample_rows` rows -> list of (before, after)."""
        with self._pin_snapshot() as (snapshot, overlay):
            return preview_expression_op(
                snapshot=snapshot,
                expr_text=expr_text,
                mode=mode,
                source_col_id=source_col_id,
                sample_rows=sample_rows,
                overlay=overlay,
                temp_store=self._temp_store,
            )

    def apply_expression_column(
        self,
        target_col_name: str,
        overwrite_col_id: str | None,
        expr_text: str,
        mode: ExpressionMode,
        only_visible: bool = False,
        cancel: CancelToken | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> TableSnapshot:
        """Compute a new or overwritten column via Calc formula, Polars Expr, or Python snippet."""
        with self._pin_snapshot() as (snapshot, overlay):
            new_cols, new_overlay = apply_expression_column_op(
                snapshot=snapshot,
                target_col_name=target_col_name,
                overwrite_col_id=overwrite_col_id,
                expr_text=expr_text,
                mode=mode,
                only_visible=only_visible,
                overlay=overlay,
                temp_store=self._temp_store,
                cancel=cancel,
                progress=progress,
            )
        with self._lock:
            col_name_map = {c.col_id: c.name for c in snapshot.columns}
            overwrite_name = (
                col_name_map.get(overwrite_col_id, overwrite_col_id)
                if overwrite_col_id is not None
                else None
            )
            cur_formulas = self._get_formulas_for(snapshot)
            cleaned_formulas = (
                self._drop_formulas_for_columns(cur_formulas, [overwrite_col_id])
                if overwrite_col_id is not None
                else None
            )
            step_kind = "formula_column" if mode == "calc" else "expression_column"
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
            step = RecipeStep(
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
            new_ver = self._alloc_overlay_version()
            new_snap = replace(
                snapshot,
                description=t("engine.csv_engine.calc_col_desc", name=target_col_name),
                columns=new_cols,
                overlay_version=new_ver,
            )
            return self._push_snapshot(
                new_snap,
                overlay=new_overlay,
                formulas=cleaned_formulas if cleaned_formulas is not None else cur_formulas,
                recipe_steps=[step],
            )

    # ------------------------------------------------------------------
    # Phase 8 (Add-on): Anti-Mojibaker (Encoding Repair)
    # ------------------------------------------------------------------

    def sample_non_ascii_values(
        self,
        col_id: str,
        max_samples: int = 200,
        max_scan_batches: int = 20,
        cancel_token: CancelToken | None = None,
    ) -> list[str]:
        """Collect up to `max_samples` unique non-ASCII cell values from one column."""
        with self._pin_snapshot() as (snapshot, overlay):
            col_ref = next((c for c in snapshot.columns if c.col_id == col_id), None)
            if col_ref is None:
                raise KeyError(f"Unknown column id: {col_id!r}")
            return collect_non_ascii_sample_from_snapshot(
                snapshot=snapshot,
                col_ref=col_ref,
                overlay=overlay,
                temp_store=self._temp_store,
                max_samples=max_samples,
                max_scan_batches=max_scan_batches,
                cancel=cancel_token,
            )

    def sample_non_ascii_values_multi(
        self,
        col_ids: list[str],
        max_samples: int = 200,
        max_scan_batches: int = 20,
        cancel_token: CancelToken | None = None,
    ) -> list[str]:
        """Collect a balanced global sample of non-ASCII values across multiple columns."""
        if not col_ids:
            return []
        with self._pin_snapshot() as (snapshot, overlay):
            col_map = {c.col_id: c for c in snapshot.columns}
            target_refs = [col_map[cid] for cid in col_ids if cid in col_map]
            if not target_refs:
                return []

            per_col_limit = max(20, (max_samples + len(target_refs) - 1) // len(target_refs))
            seen: set[str] = set()
            merged: list[str] = []

            for col_ref in target_refs:
                if cancel_token is not None:
                    cancel_token.raise_if_cancelled()
                # Also include non-ASCII column header names (e.g. broken BOM 'ï»¿id')
                if col_ref.name and not col_ref.name.isascii() and col_ref.name not in seen:
                    seen.add(col_ref.name)
                    merged.append(col_ref.name)
                    if len(merged) >= max_samples:
                        break
                col_samples = collect_non_ascii_sample_from_snapshot(
                    snapshot=snapshot,
                    col_ref=col_ref,
                    overlay=overlay,
                    temp_store=self._temp_store,
                    max_samples=per_col_limit,
                    max_scan_batches=max_scan_batches,
                    cancel=cancel_token,
                )
                for s in col_samples:
                    if s not in seen:
                        seen.add(s)
                        merged.append(s)
                        if len(merged) >= max_samples:
                            return merged
            return merged

    def analyze_mojibake(
        self,
        col_id: str,
        expected_chars: str = CHARSET_PRESETS["de"],
        max_samples: int = 200,
        max_scan_batches: int = 20,
        cancel_token: CancelToken | None = None,
    ) -> list[MojibakeCandidate]:
        """Detect and rank encoding-repair hypotheses for a column."""
        samples = self.sample_non_ascii_values(
            col_id=col_id,
            max_samples=max_samples,
            max_scan_batches=max_scan_batches,
            cancel_token=cancel_token,
        )
        return detect_mojibake_candidates(samples, expected_chars=expected_chars)

    def apply_mojibake_repair(
        self,
        config: MojibakeRepairConfig,
        progress_cb: ProgressCallback | None = None,
        cancel_token: CancelToken | None = None,
    ) -> TableSnapshot:
        """Stream-repair mojibake in target columns into new sidecar Arrow files (with Undo)."""
        effective_progress = progress_cb if progress_cb is not None else noop_progress
        with self._pin_snapshot() as (snapshot, overlay):
            new_cols, new_overlay, changed = repair_column_mojibake_op(
                snapshot=snapshot,
                config=config,
                overlay=overlay,
                temp_store=self._temp_store,
                cancel=cancel_token,
                progress=effective_progress,
            )
        if new_cols == snapshot.columns and new_overlay is overlay:
            return snapshot
        with self._lock:
            col_name_map = {c.col_id: c.name for c in snapshot.columns}
            col_names = [col_name_map.get(cid, cid) for cid in config.col_ids]
            cur_formulas = self._get_formulas_for(snapshot)
            cleaned_formulas = (
                self._drop_formulas_for_columns(cur_formulas, config.col_ids)
                if config.in_place
                else None
            )
            step = RecipeStep(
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
            new_ver = self._alloc_overlay_version()
            desc = t(
                "engine.csv_engine.mojibake_desc",
                enc=config.encode_as,
                dec=config.decode_as,
                changed=changed,
            )
            new_snap = replace(
                snapshot,
                description=desc,
                columns=new_cols,
                overlay_version=new_ver,
            )
            return self._push_snapshot(
                new_snap,
                overlay=new_overlay,
                formulas=cleaned_formulas if cleaned_formulas is not None else cur_formulas,
                recipe_steps=[step],
            )

    # ------------------------------------------------------------------
    # Phase 15 (Add-on): Date Format Conversion
    # ------------------------------------------------------------------

    def preview_date_conversion(
        self,
        config: DateConversionConfig,
        max_samples: int = 20,
    ) -> list[tuple[Any, Any]]:
        """Return up to `max_samples` `(original, formatted)` pairs for live dialog preview."""
        with self._pin_snapshot() as (snapshot, overlay):
            return preview_date_conversion_from_snapshot(
                snapshot=snapshot,
                temp_store=self._temp_store,
                overlay=overlay,
                config=config,
                max_samples=max_samples,
            )

    def convert_date_format(
        self,
        config: DateConversionConfig,
        progress_cb: ProgressCallback | None = None,
        cancel_token: CancelToken | None = None,
    ) -> TableSnapshot:
        """Stream-convert date strings in target columns into new sidecar Arrow files."""
        effective_progress = progress_cb if progress_cb is not None else noop_progress
        with self._pin_snapshot() as (snapshot, overlay):
            new_snap, new_overlay, _changed = apply_date_conversion_op(
                snapshot=snapshot,
                temp_store=self._temp_store,
                overlay=overlay,
                config=config,
                progress=effective_progress,
                cancel=cancel_token,
            )
        if new_snap is snapshot:
            return snapshot

        with self._lock:
            col_name_map = {c.col_id: c.name for c in snapshot.columns}
            col_names = [col_name_map.get(cid, cid) for cid in config.col_ids]
            cur_formulas = self._get_formulas_for(snapshot)
            cleaned_formulas = (
                self._drop_formulas_for_columns(cur_formulas, config.col_ids)
                if config.in_place
                else None
            )
            step = RecipeStep(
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
            new_ver = self._alloc_overlay_version()
            final_snap = replace(new_snap, overlay_version=new_ver)
            return self._push_snapshot(
                final_snap,
                overlay=new_overlay,
                formulas=cleaned_formulas if cleaned_formulas is not None else cur_formulas,
                recipe_steps=[step],
            )

    # ------------------------------------------------------------------
    # Phase 17 (Add-on): Column Data Type Conversion (Text <-> Number)
    # ------------------------------------------------------------------

    def preview_column_type_conversion(
        self,
        config: ColumnTypeConversionConfig,
        max_samples: int = 20,
    ) -> list[tuple[Any, Any]]:
        """Return up to `max_samples` `(original, converted)` pairs for live dialog preview."""
        with self._pin_snapshot() as (snapshot, overlay):
            return preview_column_type_conversion_from_snapshot(
                snapshot=snapshot,
                temp_store=self._temp_store,
                overlay=overlay,
                config=config,
                max_samples=max_samples,
            )

    def convert_column_type(
        self,
        config: ColumnTypeConversionConfig,
        progress_cb: ProgressCallback | None = None,
        cancel_token: CancelToken | None = None,
    ) -> TableSnapshot:
        """Stream-convert column data types (`Text` <-> `Number`) in 65k batches (with Undo)."""
        effective_progress = progress_cb if progress_cb is not None else noop_progress
        with self._pin_snapshot() as (snapshot, overlay):
            new_snap, new_overlay, _unparsable = apply_column_type_conversion_op(
                snapshot=snapshot,
                temp_store=self._temp_store,
                overlay=overlay,
                config=config,
                progress=effective_progress,
                cancel=cancel_token,
            )
        if new_snap is snapshot:
            return snapshot

        with self._lock:
            col_name_map = {c.col_id: c.name for c in snapshot.columns}
            col_names = [col_name_map.get(cid, cid) for cid in config.col_ids]
            cur_formulas = self._get_formulas_for(snapshot)
            cleaned_formulas = (
                self._drop_formulas_for_columns(cur_formulas, config.col_ids)
                if config.in_place
                else None
            )
            type_labels = {
                "text": t("engine.numbers.short_types.text"),
                "number": t("engine.numbers.short_types.number"),
                "float": t("engine.numbers.short_types.float"),
                "integer": t("engine.numbers.short_types.integer"),
            }
            t_lbl = type_labels.get(config.target_type, config.target_type)
            step = RecipeStep(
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
            new_ver = self._alloc_overlay_version()
            final_snap = replace(new_snap, overlay_version=new_ver)
            return self._push_snapshot(
                final_snap,
                overlay=new_overlay,
                formulas=cleaned_formulas if cleaned_formulas is not None else cur_formulas,
                recipe_steps=[step],
            )

    # ------------------------------------------------------------------
    # Phase 9 (Add-on): Background Recipe Recorder
    # ------------------------------------------------------------------

    def get_active_recipe(self, name: str | None = None) -> Recipe:
        """Return the current Undo/Redo-synchronized `Recipe` for the active document."""
        with self._lock:
            steps: tuple[RecipeStep, ...] = (
                self._recipe_steps_by_snap.get(id(self._current_snapshot), ())
                if self._current_snapshot is not None
                else ()
            )
            return Recipe(
                name=name or self._recipe_source_name,
                import_config=dict(self._recipe_import_config),
                steps=steps,
                export_config=dict(self._recipe_export_config),
            )

    # ------------------------------------------------------------------
    # Phase 10 (Add-on): Adaptive RAM Turbo Mode & LRU Block Cache
    # ------------------------------------------------------------------

    def set_memory_mode(
        self,
        mode: MemoryMode,
        custom_budget_mb: int | None = None,
    ) -> MemoryStatus:
        """Configure the adaptive LRU column-block cache and Gang-1 import profile."""
        return self._temp_store.set_memory_mode(mode, custom_budget_mb=custom_budget_mb)

    def get_memory_status(self) -> MemoryStatus:
        """Return live RSS, LRU cache usage/budget, and hit/miss counters."""
        return self._temp_store.get_memory_status()
