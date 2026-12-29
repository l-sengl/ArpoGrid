"""Reactive cell-formula dependency analysis, topological recalculation & cycle detection.

Extracted as a focused internal engine module (Phase 47) to keep `CsvEngine` and
`_editing.py` clean and modular.

Architecture guarantees:
- **Zero-Overhead when `cur_formulas` is empty:** `has_active_formulas()` is an O(1)
  boolean check — no scanning, no AST parsing, no IPC I/O on normal CSV edits.
- **Bounded memory on 10M-row tables:** Physical-to-visual row mapping streams
  `active_row_ids_path` in `BATCH_SIZE = 65_536` chunks via `TempStore` and never
  enumerates large range references (`=SUM(A1:A1000000)` is stored as a single
  `(r1, r2)` interval per column).
- **Cycle safety:** Iterative Tarjan strongly-connected-components detects direct
  (`A1 = =A1+1`), range-self (`A5 = =SUM(A1:A5)`), and indirect (`A1 = =B1`, `B1 = =A1`)
  cycles without recursion limits, marking cycle members deterministically with
  `#CIRC!` (`ERR_CIRC`) and localized error diagnostics while allowing downstream
  formulas (including `IFERROR`) to evaluate cleanly in topological order.
- **No PySide6 / Qt imports permitted.**
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from csv_editor.engine._arrow_utils import active_row_ids_path, iter_row_id_chunks
from csv_editor.engine.calc_parser import ERR_CIRC, FormulaReferences, extract_calc_references
from csv_editor.engine.formulas import diagnose_calc_formula
from csv_editor.engine.overlay import EditOverlay, promote_oversized_columns
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    OVERLAY_PROMOTION_THRESHOLD,
    CancelToken,
    ColumnRef,
    ProgressCallback,
    TableSnapshot,
    noop_progress,
)
from csv_editor.i18n import t

# Synchronous auto-recalculation guard for large auto-fill cascades; users can
# always trigger an unlimited recalculation via `F9` / `CsvEngine.recalculate_formulas()`.
AUTO_RECALC_CELL_LIMIT: int = 2_000

# Upper bound for per-cell UI cache-patch tuples in `RecalcResult.updated_cells`.
# Large recalculations (e.g. `F9` over 10k+ formulas) invalidate the UI `PageCache`
# instead of patching individual cells, so retaining more entries only wastes RAM.
MAX_RECALC_UPDATED_CELLS: int = 2_000

CellCoord = tuple[int, int]  # (col_idx, visual_row) 0-based


@dataclass(frozen=True, slots=True)
class FilteredStaleState:
    """Lightweight per-snapshot tracker of edits performed while a filter hid rows.

    Zero-allocated whenever `cur_formulas` is empty or no filter is active. Tracks either
    modified `col_id`s (`dirty_cols`) or `all_dirty=True` for structural mutations.
    """

    dirty_cols: frozenset[str] = frozenset()
    all_dirty: bool = False

    @property
    def is_empty(self) -> bool:
        return not self.all_dirty and not self.dirty_cols


def merge_stale_state(
    prev: FilteredStaleState | None,
    *,
    dirty_cols: Collection[str] = (),
    all_dirty: bool = False,
) -> FilteredStaleState | None:
    """Merge new dirty columns or structural dirty flag into an existing stale state."""
    if all_dirty or (prev is not None and prev.all_dirty):
        return FilteredStaleState(all_dirty=True)
    if not dirty_cols:
        return prev if (prev is not None and not prev.is_empty) else None
    merged = (
        prev.dirty_cols | frozenset(dirty_cols)
        if prev is not None
        else frozenset(dirty_cols)
    )
    return FilteredStaleState(dirty_cols=merged) if merged else None


def detect_filtered_stale_state(
    prev_snap: TableSnapshot | None,
    new_snap: TableSnapshot,
    prev_overlay: EditOverlay,
    new_overlay: EditOverlay,
    new_formulas: Mapping[str, Mapping[int, str]] | None,
    prev_stale: FilteredStaleState | None,
    *,
    recalc_completed: bool = False,
) -> FilteredStaleState | None:
    """Compute updated `FilteredStaleState` for a data/structure mutation commit.

    O(1) fast path returning `None` whenever no cell formulas are active.
    Tracks stale columns / structural mutations whenever either:
    - a filter was active on `prev_snap` (hidden rows were not recalculated), OR
    - `recalc_completed` is False (bulk/structural op or deferred auto-recalc limit).
    """
    if not has_active_formulas(new_formulas):
        return None
    if prev_snap is None:
        return None
    if recalc_completed and not prev_snap.active_filters:
        return prev_stale if (prev_stale is not None and not prev_stale.is_empty) else None
    if prev_stale is not None and prev_stale.all_dirty:
        return prev_stale

    if (
        new_snap.base_row_ids_path != prev_snap.base_row_ids_path
        or new_snap.total_rows != prev_snap.total_rows
        or len(new_snap.columns) != len(prev_snap.columns)
        or any(
            nc.col_id != pc.col_id
            for nc, pc in zip(new_snap.columns, prev_snap.columns, strict=True)
        )
    ):
        return FilteredStaleState(all_dirty=True)

    dirty_cols: set[str] = set()
    for nc, pc in zip(new_snap.columns, prev_snap.columns, strict=True):
        cid = nc.col_id
        if nc != pc or new_overlay.get(cid) is not prev_overlay.get(cid):
            dirty_cols.add(cid)

    if not dirty_cols:
        return prev_stale if (prev_stale is not None and not prev_stale.is_empty) else None
    return merge_stale_state(prev_stale, dirty_cols=dirty_cols)


@dataclass(frozen=True, slots=True)
class RecalcResult:
    """Outcome of a reactive or full cell-formula recalculation pass."""

    overlay: EditOverlay
    recalculated_count: int
    changed_count: int
    cycle_count: int
    limit_exceeded: bool
    updated_cells: tuple[tuple[str, int, Any], ...]  # (col_id, visual_row, new_value)


def has_active_formulas(formulas: Mapping[str, Mapping[int, str]] | None) -> bool:
    """Return True if at least one cell formula is active (O(1) fast path when empty)."""
    if not formulas:
        return False
    return any(formulas.values())


def count_active_formulas(formulas: Mapping[str, Mapping[int, str]] | None) -> int:
    """Return the total number of stored cell formulas across all columns."""
    if not formulas:
        return 0
    return sum(len(fmap) for fmap in formulas.values())


# ---------------------------------------------------------------------------
# Ephemeral O(1)-Write Overlay Draft (avoids O(N^2) CoW dict copies in loops)
# ---------------------------------------------------------------------------


class _LayeredColMap(Mapping[int, Any]):
    """Read-through mapping checking `_top` before `_base` in O(1)."""

    __slots__ = ("_top", "_base")

    def __init__(self, top: Mapping[int, Any], base: Mapping[int, Any]) -> None:
        self._top = top
        self._base = base

    def __getitem__(self, key: int) -> Any:
        if key in self._top:
            return self._top[key]
        return self._base[key]

    def __contains__(self, key: object) -> bool:
        return key in self._top or key in self._base

    def get(self, key: int, default: Any = None) -> Any:
        if key in self._top:
            return self._top[key]
        return self._base.get(key, default)

    def __iter__(self) -> Iterator[int]:
        seen = set(self._top)
        yield from self._top
        for k in self._base:
            if k not in seen:
                yield k

    def __len__(self) -> int:
        return len(self._base) + sum(1 for k in self._top if k not in self._base)


class _OverlayDraft(EditOverlay):
    """Scoped O(1)-write draft layered over an immutable `EditOverlay`."""

    __slots__ = ("_base", "_pending", "_col_views")

    def __init__(self, base: EditOverlay) -> None:
        self._base = base
        self._pending: dict[str, dict[int, Any]] = {}
        self._col_views: dict[str, Mapping[int, Any]] = {}

    def set_cell(self, col_id: str, pid: int, value: Any) -> None:
        col_pending = self._pending.get(col_id)
        if col_pending is None:
            col_pending = {pid: value}
            self._pending[col_id] = col_pending
            base_col = self._base.get(col_id)
            if base_col is not None:
                self._col_views[col_id] = _LayeredColMap(col_pending, base_col)
            else:
                self._col_views[col_id] = col_pending
        else:
            col_pending[pid] = value

    def __getitem__(self, col_id: str) -> Mapping[int, Any]:
        view = self._col_views.get(col_id)
        if view is not None:
            return view
        return self._base[col_id]

    def __iter__(self) -> Iterator[str]:
        if not self._pending:
            return iter(self._base)
        seen = set(self._base)
        seen.update(self._pending)
        return iter(seen)

    def __len__(self) -> int:
        if not self._pending:
            return len(self._base)
        return len(set(self._base) | set(self._pending))

    def __bool__(self) -> bool:
        return bool(self._pending) or bool(self._base)

    def get_cell(self, col_id: str, physical_row_id: int, default: Any = None) -> Any:
        col_pending = self._pending.get(col_id)
        if col_pending is not None and physical_row_id in col_pending:
            return col_pending[physical_row_id]
        return self._base.get_cell(col_id, physical_row_id, default)

    def has_cell(self, col_id: str, physical_row_id: int) -> bool:
        col_pending = self._pending.get(col_id)
        if col_pending is not None and physical_row_id in col_pending:
            return True
        return self._base.has_cell(col_id, physical_row_id)

    def freeze(self) -> EditOverlay:
        """Materialize all pending cell updates into a single immutable `EditOverlay`."""
        if not self._pending:
            return self._base
        return self._base.with_edits(self._pending)


# ---------------------------------------------------------------------------
# Physical-to-Visual Mapping & Dependency Graph Helpers
# ---------------------------------------------------------------------------


def _values_equal(a: Any, b: Any) -> bool:
    """Strict equality check distinguishing `bool` from `int` and handling `NaN`."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return bool(a == b)


def _map_formula_pids_to_visual_rows(
    snapshot: TableSnapshot,
    cur_formulas: Mapping[str, Mapping[int, str]],
    temp_store: TempStore,
    *,
    cancel: CancelToken | None = None,
) -> dict[int, int]:
    """Map physical row IDs present in `cur_formulas` to 0-based visual rows in `snapshot`."""
    valid_cids = {c.col_id for c in snapshot.columns}
    target_pids: set[int] = set()
    for cid, fmap in cur_formulas.items():
        if cid in valid_cids and fmap:
            target_pids.update(fmap.keys())
    if not target_pids:
        return {}

    vis_rows = snapshot.visible_rows
    if vis_rows <= 0:
        return {}

    row_ids_path = active_row_ids_path(snapshot)
    if row_ids_path is None:
        return {pid: pid for pid in target_pids if 0 <= pid < vis_rows}

    target_arr = np.fromiter(target_pids, dtype=np.uint32, count=len(target_pids))
    remaining = len(target_pids)
    offset = 0
    pid_to_vrow: dict[int, int] = {}

    for arr in iter_row_id_chunks(row_ids_path, vis_rows, temp_store):
        if cancel is not None:
            cancel.raise_if_cancelled()
        hits = np.flatnonzero(np.isin(arr, target_arr))
        for local_idx in hits:
            pid = int(arr[local_idx])
            if pid not in pid_to_vrow:
                pid_to_vrow[pid] = offset + int(local_idx)
                remaining -= 1
        offset += len(arr)
        if remaining <= 0:
            break
    return pid_to_vrow


def _build_formula_nodes(
    snapshot: TableSnapshot,
    cur_formulas: Mapping[str, Mapping[int, str]],
    temp_store: TempStore,
    *,
    cancel: CancelToken | None = None,
) -> dict[CellCoord, tuple[str, int, str]]:
    """Return `{(col_idx, visual_row): (col_id, pid, formula_str)}` for visible formulas."""
    col_idx_map = {c.col_id: idx for idx, c in enumerate(snapshot.columns)}
    pid_to_vrow = _map_formula_pids_to_visual_rows(
        snapshot, cur_formulas, temp_store, cancel=cancel
    )
    if not pid_to_vrow:
        return {}

    nodes: dict[CellCoord, tuple[str, int, str]] = {}
    for cid, fmap in cur_formulas.items():
        c_idx = col_idx_map.get(cid)
        if c_idx is None or not fmap:
            continue
        for pid, fstr in fmap.items():
            vrow = pid_to_vrow.get(pid)
            if vrow is not None:
                nodes[(c_idx, vrow)] = (cid, pid, fstr)
    return nodes


@dataclass(slots=True)
class _DependencyIndex:
    """Reverse dependency index from referenced coordinates/columns/ranges to formula nodes."""

    node_refs: dict[CellCoord, FormulaReferences]
    cell_dependents: dict[CellCoord, list[CellCoord]]
    col_cell_dependents: dict[int, list[tuple[int, CellCoord]]]
    col_whole_dependents: dict[int, list[CellCoord]]
    col_range_dependents: dict[int, list[tuple[int, int, CellCoord]]]


def _build_dependency_index(
    formula_nodes: Mapping[CellCoord, tuple[str, int, str]],
    num_cols: int,
) -> _DependencyIndex:
    node_refs: dict[CellCoord, FormulaReferences] = {}
    cell_dependents: dict[CellCoord, list[CellCoord]] = {}
    col_cell_dependents: dict[int, list[tuple[int, CellCoord]]] = {}
    col_whole_dependents: dict[int, list[CellCoord]] = {}
    col_range_dependents: dict[int, list[tuple[int, int, CellCoord]]] = {}

    for coord, (_cid, _pid, fstr) in formula_nodes.items():
        refs = extract_calc_references(fstr)
        node_refs[coord] = refs
        for ref_cell in refs.cells:
            cell_dependents.setdefault(ref_cell, []).append(coord)
            col_cell_dependents.setdefault(ref_cell[0], []).append((ref_cell[1], coord))
        for col_i in refs.whole_cols:
            if 0 <= col_i < num_cols:
                col_whole_dependents.setdefault(col_i, []).append(coord)
        for c1, c2, r1, r2 in refs.ranges:
            lo_c = max(0, c1)
            hi_c = min(num_cols - 1, c2)
            for col_i in range(lo_c, hi_c + 1):
                col_range_dependents.setdefault(col_i, []).append((r1, r2, coord))

    return _DependencyIndex(
        node_refs=node_refs,
        cell_dependents=cell_dependents,
        col_cell_dependents=col_cell_dependents,
        col_whole_dependents=col_whole_dependents,
        col_range_dependents=col_range_dependents,
    )


def _references_coord(refs: FormulaReferences, coord: CellCoord) -> bool:
    """Return True if `refs` directly references `coord` via cell, range, or whole column."""
    c, r = coord
    if c in refs.whole_cols:
        return True
    if coord in refs.cells:
        return True
    return any(c1 <= c <= c2 and r1 <= r <= r2 for c1, c2, r1, r2 in refs.ranges)


def _tarjan_scc_eval_order(
    nodes: Sequence[CellCoord],
    deps: Mapping[CellCoord, Sequence[CellCoord]],
) -> list[list[CellCoord]]:
    """Iterative Tarjan SCC returning components in dependency-first evaluation order.

    Edges in `deps` point from `node -> dependency` ("node depends on dependency").
    Because Tarjan emits a component only after all vertices reachable from it have
    been emitted, the resulting SCC list is already in valid topological evaluation order.
    """
    index_counter = 0
    indices: dict[CellCoord, int] = {}
    lowlink: dict[CellCoord, int] = {}
    on_stack: set[CellCoord] = set()
    tarjan_stack: list[CellCoord] = []
    sccs: list[list[CellCoord]] = []

    for start in nodes:
        if start in indices:
            continue
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)
        call_stack: list[tuple[CellCoord, Sequence[CellCoord], int]] = [
            (start, deps.get(start, ()), 0)
        ]

        while call_stack:
            v, v_deps, idx = call_stack[-1]
            if idx < len(v_deps):
                call_stack[-1] = (v, v_deps, idx + 1)
                w = v_deps[idx]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, deps.get(w, ()), 0))
                elif w in on_stack and indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    scc: list[CellCoord] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        scc.append(w)
                        if w == v:
                            break
                    sccs.append(scc)

    return sccs


def _evaluate_affected_set(
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    formula_nodes: Mapping[CellCoord, tuple[str, int, str]],
    dep_index: _DependencyIndex,
    affected: set[CellCoord],
    temp_store: TempStore,
    *,
    formula_errors_out: dict[str, dict[int, str | None]] | None = None,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    report_progress: bool = False,
) -> RecalcResult:
    """Topologically sort `affected`, mark cycles as `#CIRC!`, and evaluate remaining formulas."""
    if not affected:
        return RecalcResult(
            overlay=overlay,
            recalculated_count=0,
            changed_count=0,
            cycle_count=0,
            limit_exceeded=False,
            updated_cells=(),
        )

    # Build forward `depends-on` adjacency restricted to `affected` without enumerating ranges.
    deps_sets: dict[CellCoord, set[CellCoord]] = {coord: set() for coord in affected}
    for u in affected:
        uc, ur = u
        for v in dep_index.cell_dependents.get(u, ()):
            if v in affected:
                deps_sets[v].add(u)
        for v in dep_index.col_whole_dependents.get(uc, ()):
            if v in affected:
                deps_sets[v].add(u)
        for r1, r2, v in dep_index.col_range_dependents.get(uc, ()):
            if r1 <= ur <= r2 and v in affected:
                deps_sets[v].add(u)

    ordered_nodes = sorted(affected, key=lambda cr: (cr[1], cr[0]))
    deps_lists: dict[CellCoord, list[CellCoord]] = {
        coord: sorted(dset, key=lambda cr: (cr[1], cr[0])) for coord, dset in deps_sets.items()
    }
    sccs = _tarjan_scc_eval_order(ordered_nodes, deps_lists)

    draft = _OverlayDraft(overlay)
    circ_detail = t("engine.formulas.err_circular_ref")
    total = len(affected)
    done = 0
    changed_count = 0
    cycle_count = 0
    updated_cells: list[tuple[str, int, Any]] = []

    if report_progress:
        progress(0, t("engine.formulas.recalc_start", count=total))

    for scc in sccs:
        if cancel is not None and (done & 63) == 0:
            cancel.raise_if_cancelled()

        is_cycle = len(scc) > 1 or (scc[0] in deps_sets[scc[0]])
        if is_cycle:
            for coord in sorted(scc, key=lambda cr: (cr[1], cr[0])):
                cid, pid, _fstr = formula_nodes[coord]
                had_old = overlay.has_cell(cid, pid)
                old_val = overlay.get_cell(cid, pid) if had_old else None
                draft.set_cell(cid, pid, ERR_CIRC)
                if formula_errors_out is not None:
                    formula_errors_out.setdefault(cid, {})[pid] = circ_detail
                if not had_old or not _values_equal(old_val, ERR_CIRC):
                    changed_count += 1
                if len(updated_cells) < MAX_RECALC_UPDATED_CELLS:
                    updated_cells.append((cid, coord[1], ERR_CIRC))
                cycle_count += 1
                done += 1
        else:
            coord = scc[0]
            cid, pid, fstr = formula_nodes[coord]
            computed_val, err_detail = diagnose_calc_formula(
                fstr, snapshot, draft, temp_store
            )
            had_old = overlay.has_cell(cid, pid)
            old_val = overlay.get_cell(cid, pid) if had_old else None
            draft.set_cell(cid, pid, computed_val)
            if formula_errors_out is not None:
                formula_errors_out.setdefault(cid, {})[pid] = err_detail
            if not had_old or not _values_equal(old_val, computed_val):
                changed_count += 1
            if len(updated_cells) < MAX_RECALC_UPDATED_CELLS:
                updated_cells.append((cid, coord[1], computed_val))
            done += 1

        if report_progress and (done == total or (done & 63) == 0):
            pct = int((done * 100) // max(total, 1))
            progress(pct, t("engine.formulas.recalc_progress", done=done, total=total))

    if report_progress:
        progress(100, t("engine.formulas.recalc_done", count=total))

    return RecalcResult(
        overlay=draft.freeze(),
        recalculated_count=done,
        changed_count=changed_count,
        cycle_count=cycle_count,
        limit_exceeded=False,
        updated_cells=tuple(updated_cells),
    )


def _evaluate_direct_only_on_limit(
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    formula_nodes: Mapping[CellCoord, tuple[str, int, str]],
    dep_index: _DependencyIndex,
    direct_formula_coords: Collection[CellCoord],
    temp_store: TempStore,
    *,
    formula_errors_out: dict[str, dict[int, str | None]] | None = None,
) -> RecalcResult:
    """When cascade exceeds `AUTO_RECALC_CELL_LIMIT`, still evaluate directly edited formulas."""
    valid_direct = [c for c in direct_formula_coords if c in formula_nodes]
    if not valid_direct:
        return RecalcResult(
            overlay=overlay,
            recalculated_count=0,
            changed_count=0,
            cycle_count=0,
            limit_exceeded=True,
            updated_cells=(),
        )

    draft = _OverlayDraft(overlay)
    circ_detail = t("engine.formulas.err_circular_ref")
    cycle_count = 0
    changed_count = 0
    updated_cells: list[tuple[str, int, Any]] = []

    for coord in valid_direct:
        cid, pid, fstr = formula_nodes[coord]
        refs = dep_index.node_refs[coord]
        had_old = overlay.has_cell(cid, pid)
        old_val = overlay.get_cell(cid, pid) if had_old else None
        if _references_coord(refs, coord):
            val: Any = ERR_CIRC
            err_detail: str | None = circ_detail
            cycle_count += 1
        else:
            val, err_detail = diagnose_calc_formula(fstr, snapshot, draft, temp_store)
        draft.set_cell(cid, pid, val)
        if formula_errors_out is not None:
            formula_errors_out.setdefault(cid, {})[pid] = err_detail
        if not had_old or not _values_equal(old_val, val):
            changed_count += 1
        if len(updated_cells) < MAX_RECALC_UPDATED_CELLS:
            updated_cells.append((cid, coord[1], val))

    return RecalcResult(
        overlay=draft.freeze(),
        recalculated_count=len(valid_direct),
        changed_count=changed_count,
        cycle_count=cycle_count,
        limit_exceeded=True,
        updated_cells=tuple(updated_cells),
    )


# ---------------------------------------------------------------------------
# Public Internal Entrypoints (Incremental Reactive & Full F9 Recalc)
# ---------------------------------------------------------------------------


def recalculate_dependent_formulas(
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    cur_formulas: Mapping[str, Mapping[int, str]],
    temp_store: TempStore,
    *,
    changed_cells: Sequence[CellCoord] = (),
    changed_ranges: Sequence[tuple[int, int, int]] = (),  # (col_idx, r_start, r_end_inclusive)
    include_changed_formulas: bool = True,
    auto_limit: int | None = AUTO_RECALC_CELL_LIMIT,
    formula_errors_out: dict[str, dict[int, str | None]] | None = None,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> RecalcResult:
    """Incrementally recalculate all cell formulas transitively affected by edits.

    O(1) no-op when `cur_formulas` is empty.
    """
    if not has_active_formulas(cur_formulas) or (not changed_cells and not changed_ranges):
        return RecalcResult(
            overlay=overlay,
            recalculated_count=0,
            changed_count=0,
            cycle_count=0,
            limit_exceeded=False,
            updated_cells=(),
        )

    formula_nodes = _build_formula_nodes(snapshot, cur_formulas, temp_store, cancel=cancel)
    if not formula_nodes:
        return RecalcResult(
            overlay=overlay,
            recalculated_count=0,
            changed_count=0,
            cycle_count=0,
            limit_exceeded=False,
            updated_cells=(),
        )

    dep_index = _build_dependency_index(formula_nodes, len(snapshot.columns))

    affected: set[CellCoord] = set()
    visited_triggers: set[CellCoord] = set()
    queue: deque[CellCoord] = deque()
    # Pre-collect all directly edited formula cells (deduplicated) so that if `auto_limit` is
    # exceeded (e.g. > 2,000 changed formula cells), cells 2001..N are still evaluated directly.
    direct_formula_coords: list[CellCoord] = []
    if include_changed_formulas:
        seen_direct: set[CellCoord] = set()
        for coord in changed_cells:
            if coord in formula_nodes and coord not in seen_direct:
                seen_direct.add(coord)
                direct_formula_coords.append(coord)

    def _enqueue_affected(dep: CellCoord) -> bool:
        """Add `dep` to `affected` + BFS queue; return True if `auto_limit` exceeded."""
        if dep not in affected:
            affected.add(dep)
            if auto_limit is not None and len(affected) > auto_limit:
                return True
            if dep not in visited_triggers:
                visited_triggers.add(dep)
                queue.append(dep)
        return False

    # Seed from individual changed cells
    for coord in changed_cells:
        if include_changed_formulas and coord in formula_nodes:
            if _enqueue_affected(coord):
                return _evaluate_direct_only_on_limit(
                    snapshot,
                    overlay,
                    formula_nodes,
                    dep_index,
                    direct_formula_coords,
                    temp_store,
                    formula_errors_out=formula_errors_out,
                )
        elif coord not in visited_triggers:
            visited_triggers.add(coord)
            queue.append(coord)

    # Seed from rectangular / whole-column changed ranges (O(1) memory even for 10M rows)
    for col_i, r_start, r_end in changed_ranges:
        if r_end < r_start:
            continue
        for dep in dep_index.col_whole_dependents.get(col_i, ()):
            if not include_changed_formulas and dep[0] == col_i and r_start <= dep[1] <= r_end:
                continue
            if _enqueue_affected(dep):
                return _evaluate_direct_only_on_limit(
                    snapshot,
                    overlay,
                    formula_nodes,
                    dep_index,
                    direct_formula_coords,
                    temp_store,
                    formula_errors_out=formula_errors_out,
                )
        for ref_row, dep in dep_index.col_cell_dependents.get(col_i, ()):
            if r_start <= ref_row <= r_end:
                if not include_changed_formulas and dep[0] == col_i and r_start <= dep[1] <= r_end:
                    continue
                if _enqueue_affected(dep):
                    return _evaluate_direct_only_on_limit(
                        snapshot,
                        overlay,
                        formula_nodes,
                        dep_index,
                        direct_formula_coords,
                        temp_store,
                        formula_errors_out=formula_errors_out,
                    )
        for r1, r2, dep in dep_index.col_range_dependents.get(col_i, ()):
            if r1 <= r_end and r2 >= r_start:
                if not include_changed_formulas and dep[0] == col_i and r_start <= dep[1] <= r_end:
                    continue
                if _enqueue_affected(dep):
                    return _evaluate_direct_only_on_limit(
                        snapshot,
                        overlay,
                        formula_nodes,
                        dep_index,
                        direct_formula_coords,
                        temp_store,
                        formula_errors_out=formula_errors_out,
                    )

    # Transitive BFS through dependent formulas
    while queue:
        if cancel is not None:
            cancel.raise_if_cancelled()
        sc, sr = queue.popleft()
        for dep in dep_index.cell_dependents.get((sc, sr), ()):
            if _enqueue_affected(dep):
                return _evaluate_direct_only_on_limit(
                    snapshot,
                    overlay,
                    formula_nodes,
                    dep_index,
                    direct_formula_coords,
                    temp_store,
                    formula_errors_out=formula_errors_out,
                )
        for dep in dep_index.col_whole_dependents.get(sc, ()):
            if _enqueue_affected(dep):
                return _evaluate_direct_only_on_limit(
                    snapshot,
                    overlay,
                    formula_nodes,
                    dep_index,
                    direct_formula_coords,
                    temp_store,
                    formula_errors_out=formula_errors_out,
                )
        for r1, r2, dep in dep_index.col_range_dependents.get(sc, ()):
            if r1 <= sr <= r2 and _enqueue_affected(dep):
                return _evaluate_direct_only_on_limit(
                    snapshot,
                    overlay,
                    formula_nodes,
                    dep_index,
                    direct_formula_coords,
                    temp_store,
                    formula_errors_out=formula_errors_out,
                )

    return _evaluate_affected_set(
        snapshot=snapshot,
        overlay=overlay,
        formula_nodes=formula_nodes,
        dep_index=dep_index,
        affected=affected,
        temp_store=temp_store,
        formula_errors_out=formula_errors_out,
        cancel=cancel,
        progress=progress,
        report_progress=False,
    )


def recalculate_all_formulas(
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    cur_formulas: Mapping[str, Mapping[int, str]],
    temp_store: TempStore,
    *,
    formula_errors_out: dict[str, dict[int, str | None]] | None = None,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> RecalcResult:
    """Recalculate all visible cell formulas in topological order (unlimited, for `F9`)."""
    if cancel is not None:
        cancel.raise_if_cancelled()

    if not has_active_formulas(cur_formulas):
        progress(100, t("engine.formulas.recalc_none"))
        return RecalcResult(
            overlay=overlay,
            recalculated_count=0,
            changed_count=0,
            cycle_count=0,
            limit_exceeded=False,
            updated_cells=(),
        )

    formula_nodes = _build_formula_nodes(snapshot, cur_formulas, temp_store, cancel=cancel)
    if not formula_nodes:
        progress(100, t("engine.formulas.recalc_none"))
        return RecalcResult(
            overlay=overlay,
            recalculated_count=0,
            changed_count=0,
            cycle_count=0,
            limit_exceeded=False,
            updated_cells=(),
        )

    dep_index = _build_dependency_index(formula_nodes, len(snapshot.columns))
    return _evaluate_affected_set(
        snapshot=snapshot,
        overlay=overlay,
        formula_nodes=formula_nodes,
        dep_index=dep_index,
        affected=set(formula_nodes.keys()),
        temp_store=temp_store,
        formula_errors_out=formula_errors_out,
        cancel=cancel,
        progress=progress,
        report_progress=True,
    )


def recalculate_formulas_op(
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    cur_formulas: Mapping[str, Mapping[int, str]],
    temp_store: TempStore,
    *,
    formula_errors_out: dict[str, dict[int, str | None]] | None = None,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> tuple[RecalcResult, tuple[ColumnRef, ...] | None, EditOverlay | None]:
    """Run full `F9` recalculation and promote oversized overlay columns when values changed."""
    recalc = recalculate_all_formulas(
        snapshot=snapshot,
        overlay=overlay,
        cur_formulas=cur_formulas,
        temp_store=temp_store,
        formula_errors_out=formula_errors_out,
        cancel=cancel,
        progress=progress,
    )
    if recalc.changed_count <= 0:
        return recalc, None, None
    final_cols, final_ov = promote_oversized_columns(
        columns=snapshot.columns,
        physical_row_count=snapshot.physical_row_count,
        overlay=recalc.overlay,
        temp_store=temp_store,
        threshold=OVERLAY_PROMOTION_THRESHOLD,
        cancel=cancel,
        progress=progress,
    )
    return recalc, final_cols, final_ov


def recalculate_stale_after_filter_change(
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    cur_formulas: Mapping[str, Mapping[int, str]],
    stale_state: FilteredStaleState | None,
    temp_store: TempStore,
    *,
    auto_limit: int | None = AUTO_RECALC_CELL_LIMIT,
    formula_errors_out: dict[str, dict[int, str | None]] | None = None,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> tuple[RecalcResult | None, tuple[ColumnRef, ...] | None, EditOverlay | None]:
    """Recalculate visible formulas invalidated by edits made while a filter was active.

    Respects `auto_limit` (`AUTO_RECALC_CELL_LIMIT`) so removing a filter on a huge sheet
    never blocks synchronously; when exceeded, `RecalcResult.limit_exceeded=True` signals
    the caller/UI to defer full recalculation to `F9`.
    """
    if (
        stale_state is None
        or stale_state.is_empty
        or not has_active_formulas(cur_formulas)
        or snapshot.visible_rows <= 0
    ):
        return None, None, None

    if stale_state.all_dirty:
        formula_nodes = _build_formula_nodes(snapshot, cur_formulas, temp_store, cancel=cancel)
        if not formula_nodes:
            return None, None, None
        if auto_limit is not None and len(formula_nodes) > auto_limit:
            return (
                RecalcResult(
                    overlay=overlay,
                    recalculated_count=0,
                    changed_count=0,
                    cycle_count=0,
                    limit_exceeded=True,
                    updated_cells=(),
                ),
                None,
                None,
            )
        dep_index = _build_dependency_index(formula_nodes, len(snapshot.columns))
        recalc = _evaluate_affected_set(
            snapshot=snapshot,
            overlay=overlay,
            formula_nodes=formula_nodes,
            dep_index=dep_index,
            affected=set(formula_nodes.keys()),
            temp_store=temp_store,
            formula_errors_out=formula_errors_out,
            cancel=cancel,
            progress=progress,
            report_progress=False,
        )
    else:
        col_idx_map = {c.col_id: idx for idx, c in enumerate(snapshot.columns)}
        last_row = snapshot.visible_rows - 1
        changed_ranges = [
            (col_idx_map[cid], 0, last_row)
            for cid in stale_state.dirty_cols
            if cid in col_idx_map
        ]
        if not changed_ranges:
            return None, None, None
        recalc = recalculate_dependent_formulas(
            snapshot=snapshot,
            overlay=overlay,
            cur_formulas=cur_formulas,
            temp_store=temp_store,
            changed_ranges=changed_ranges,
            include_changed_formulas=True,
            auto_limit=auto_limit,
            formula_errors_out=formula_errors_out,
            cancel=cancel,
            progress=progress,
        )

    if recalc.changed_count <= 0:
        return recalc, None, None

    final_cols, final_ov = promote_oversized_columns(
        columns=snapshot.columns,
        physical_row_count=snapshot.physical_row_count,
        overlay=recalc.overlay,
        temp_store=temp_store,
        threshold=OVERLAY_PROMOTION_THRESHOLD,
        cancel=cancel,
        progress=progress,
    )
    return recalc, final_cols, final_ov


def run_stale_recalc_on_filter_change(
    prev_snap: TableSnapshot,
    new_snap: TableSnapshot,
    overlay: EditOverlay,
    cur_formulas: Mapping[str, Mapping[int, str]],
    prev_stale: FilteredStaleState | None,
    temp_store: TempStore,
    *,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> tuple[
    RecalcResult | None,
    tuple[ColumnRef, ...] | None,
    EditOverlay | None,
    dict[str, dict[int, str | None]],
    FilteredStaleState | None,
]:
    """Coordinate stale-formula recalculation and next stale state on filter transitions."""
    errs: dict[str, dict[int, str | None]] = {}
    recalc: RecalcResult | None = None
    final_cols: tuple[ColumnRef, ...] | None = None
    final_ov: EditOverlay | None = None
    if (
        new_snap.active_filters != prev_snap.active_filters
        and prev_stale is not None
        and not prev_stale.is_empty
        and has_active_formulas(cur_formulas)
    ):
        recalc, final_cols, final_ov = recalculate_stale_after_filter_change(
            new_snap,
            overlay,
            cur_formulas,
            prev_stale,
            temp_store,
            auto_limit=AUTO_RECALC_CELL_LIMIT,
            formula_errors_out=errs,
            cancel=cancel,
            progress=progress,
        )
    next_stale = (
        prev_stale
        if (new_snap.active_filters or (recalc is not None and recalc.limit_exceeded))
        else None
    )
    return recalc, final_cols, final_ov, errs, next_stale


def merge_formula_errors_for_version(
    formula_errors_by_ver: dict[int, dict[str, dict[int, str | None]]],
    version: int,
    new_errors: Mapping[str, Mapping[int, str | None]],
) -> None:
    """Merge newly diagnosed formula errors into a fresh copy for `version`."""
    if not new_errors:
        return
    merged = {
        cid: dict(pmap) for cid, pmap in formula_errors_by_ver.get(version, {}).items()
    }
    for cid, pmap in new_errors.items():
        merged.setdefault(cid, {}).update(pmap)
    formula_errors_by_ver[version] = merged


def update_stale_map_after_push(
    stale_by_snap: dict[int, FilteredStaleState],
    *,
    prev_snap: TableSnapshot | None,
    new_snap: TableSnapshot,
    prev_overlay: EditOverlay,
    new_overlay: EditOverlay,
    new_formulas: Mapping[str, Mapping[int, str]] | None,
    prev_stale: FilteredStaleState | None,
    stale_override: tuple[FilteredStaleState | None] | None,
    recalc_completed: bool = False,
) -> None:
    """Update `stale_by_snap` for `new_snap` after an atomic snapshot push."""
    next_stale = (
        stale_override[0]
        if stale_override is not None
        else detect_filtered_stale_state(
            prev_snap=prev_snap,
            new_snap=new_snap,
            prev_overlay=prev_overlay,
            new_overlay=new_overlay,
            new_formulas=new_formulas,
            prev_stale=prev_stale,
            recalc_completed=recalc_completed,
        )
    )
    if next_stale is not None and not next_stale.is_empty:
        stale_by_snap[id(new_snap)] = next_stale
    else:
        stale_by_snap.pop(id(new_snap), None)


def recalc_summary_tuple(info: tuple[int, RecalcResult] | None) -> tuple[int, int, int, bool]:
    """Return `(recalculated_count, changed_count, cycle_count, limit_exceeded)` summary."""
    if info is None:
        return (0, 0, 0, False)
    r = info[1]
    return (r.recalculated_count, r.changed_count, r.cycle_count, r.limit_exceeded)


def recalc_updates_for_version(
    info: tuple[int, RecalcResult] | None, overlay_version: int
) -> tuple[tuple[str, int, Any], ...]:
    """Return cached `(col_id, visual_row, value)` updates if `overlay_version` matches."""
    return info[1].updated_cells if info is not None and info[0] == overlay_version else ()
