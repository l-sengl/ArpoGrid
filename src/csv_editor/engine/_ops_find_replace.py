"""Out-of-core find-next and batch replace table operations.

Internal domain module re-exported by `csv_editor.engine.operations`.
No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa

from csv_editor.engine._arrow_utils import (
    arrow_to_string_series_with_batch_edits,
    build_pid_membership,
    polars_series_to_display_str,
)
from csv_editor.engine._ops_filter_sort import (
    is_polars_regex_supported,
    validate_regex_pattern,
)
from csv_editor.engine.exporter import (
    read_columns_as_polars_frame,
    read_columns_for_physical_ids,
    read_row_ids_slice,
    read_row_ids_slice_numpy,
)
from csv_editor.engine.numbers import (
    coerce_value_for_column_dtype,
)
from csv_editor.engine.overlay import EditOverlay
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

SelectionBlocks = list[tuple[slice, list[str]]]


def _normalize_selection_blocks(
    snapshot: TableSnapshot,
    selection_blocks: SelectionBlocks,
) -> list[tuple[int, int, list[tuple[int, ColumnRef]]]]:
    """Merge (row-slice, col_ids) blocks into disjoint row segments with their column union.

    Returns `(row_start, row_stop, [(col_idx, ColumnRef), ...])` segments sorted by row;
    cells outside the explicitly selected blocks are never part of any segment.
    """
    col_index = {c.col_id: (i, c) for i, c in enumerate(snapshot.columns)}
    n_vis = snapshot.visible_rows
    events: list[tuple[int, int, set[int]]] = []
    for sl, cids in selection_blocks:
        idxs = {col_index[cid][0] for cid in cids if cid in col_index}
        if not idxs or n_vis <= 0:
            continue
        start, stop, step = sl.indices(n_vis)
        if step == 1:
            if start < stop:
                events.append((start, 1, idxs))
                events.append((stop, -1, idxs))
        else:
            for r in range(start, stop, step):
                events.append((r, 1, idxs))
                events.append((r + 1, -1, idxs))
    if not events:
        return []
    events.sort(key=lambda e: e[0])
    active_counts: dict[int, int] = {}
    segments: list[tuple[int, int, list[tuple[int, ColumnRef]]]] = []
    idx = 0
    total_events = len(events)
    prev_pos = events[0][0]
    while idx < total_events:
        pos = events[idx][0]
        if pos > prev_pos and active_counts:
            ordered = [(i, snapshot.columns[i]) for i in sorted(active_counts)]
            if segments and segments[-1][1] == prev_pos and [i for i, _ in segments[-1][2]] == [
                i for i, _ in ordered
            ]:
                segments[-1] = (segments[-1][0], pos, ordered)
            else:
                segments.append((prev_pos, pos, ordered))
        while idx < total_events and events[idx][0] == pos:
            _, delta, col_idxs = events[idx]
            for c_i in col_idxs:
                new_cnt = active_counts.get(c_i, 0) + delta
                if new_cnt <= 0:
                    active_counts.pop(c_i, None)
                else:
                    active_counts[c_i] = new_cnt
            idx += 1
        prev_pos = pos
    return segments


def _expand_polars_replacement(match: re.Match[str], template: str) -> str:
    """Expand `$1` / `${1}` / `${name}` / `$$` like Polars/Rust regex replacement templates."""

    def _sub(m: re.Match[str]) -> str:
        tok = m.group(1) or m.group(2) or m.group(3)
        if m.group(0) == "$$":
            return "$"
        try:
            return match.group(int(tok) if (tok.isascii() and tok.isdigit()) else tok) or ""
        except (IndexError, re.error):
            return ""

    return re.sub(r"\$\$|\$\{(\w+)\}|\$(\w+)()", _sub, template)


def find_next_op(
    snapshot: TableSnapshot,
    query: str,
    start_row: int,
    start_col: int,
    col_ids: list[str] | None,
    regex: bool,
    case_sensitive: bool,
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    selection_blocks: SelectionBlocks | None = None,
) -> tuple[int, str] | None:
    """Batch-based search starting at `(start_row, start_col)` with wrap-around.

    With `selection_blocks`, only the explicitly selected `(visual_row, col_id)` cells are
    searched (reading order, wrap-around inside the selection).
    """
    if not query or snapshot.visible_rows <= 0 or not snapshot.columns:
        return None

    if selection_blocks is not None:
        segments = _normalize_selection_blocks(snapshot, selection_blocks)
        if not segments:
            return None
        target_cols = []
    else:
        segments = []
        if col_ids is None:
            target_cols = [(idx, c) for idx, c in enumerate(snapshot.columns)]
        else:
            wanted = set(col_ids)
            target_cols = [
                (idx, c) for idx, c in enumerate(snapshot.columns) if c.col_id in wanted
            ]
        if not target_cols:
            return None

    if regex:
        err = validate_regex_pattern(query, case_sensitive=case_sensitive)
        if err is not None:
            raise ValueError(err)
        pattern = re.compile(query, 0 if case_sensitive else re.IGNORECASE)
        use_polars_match = is_polars_regex_supported(query, case_sensitive=case_sensitive)
        polars_pattern = query if case_sensitive else f"(?i){query}"
    else:
        pattern = None
        use_polars_match = True
        polars_pattern = query
    needle = query if case_sensitive else query.lower()

    def _matches(val: Any) -> bool:
        if val is None:
            return False
        text = val if isinstance(val, str) else str(val)
        if pattern is not None:
            return pattern.search(text) is not None
        return (needle in text) if case_sensitive else (needle in text.lower())

    def _find_first_in_frame(
        df: pl.DataFrame,
        cols_with_idx: Sequence[tuple[int, ColumnRef]],
        base_vis_row: int,
        first_row: int,
        first_min_col: int,
        max_col: int | None,
    ) -> tuple[int, str] | None:
        n_batch = df.height
        if n_batch == 0:
            return None
        best_r: int | None = None
        best_c: int = -1
        best_cid: str = ""

        for col_idx, col_ref in cols_with_idx:
            skip_first_row = (
                base_vis_row == first_row
                and (
                    col_idx < first_min_col
                    or (max_col is not None and col_idx >= max_col)
                )
            )
            row_offset = 1 if skip_first_row else 0
            # Subsequent columns (higher col_idx) can only beat best_r at rows strictly < best_r
            row_limit = best_r if best_r is not None else n_batch
            if row_offset >= row_limit:
                continue

            s = df.get_column(col_ref.col_id)
            if row_offset > 0 or row_limit < n_batch:
                s = s.slice(row_offset, row_limit - row_offset)
            if s.null_count() == len(s):
                continue
            as_str = polars_series_to_display_str(s)

            if regex:
                matched = as_str.str.contains(polars_pattern, literal=False).fill_null(False)
            elif case_sensitive:
                matched = as_str.str.contains(needle, literal=True).fill_null(False)
            else:
                matched = (
                    as_str.str.to_lowercase().str.contains(needle, literal=True).fill_null(False)
                )

            if not matched.any():
                continue

            local_r = row_offset + int(matched.arg_true()[0])
            if best_r is None or local_r < best_r or (local_r == best_r and col_idx < best_c):
                best_r = local_r
                best_c = col_idx
                best_cid = col_ref.col_id
                if best_r == 0:
                    break

        if best_r is None:
            return None
        return (base_vis_row + best_r, best_cid)

    n_vis = snapshot.visible_rows
    s_row = max(0, min(start_row, n_vis - 1))
    s_col = max(0, start_col)

    row_ids_path = (
        snapshot.view_row_ids_path
        if snapshot.view_row_ids_path is not None
        else snapshot.base_row_ids_path
    )
    col_refs = tuple(c for _, c in target_cols)
    use_batch_cache = temp_store.memory_mode != "eco"

    if selection_blocks is not None:
        return _find_in_segments(
            segments,
            s_row,
            s_col,
            row_ids_path,
            snapshot,
            overlay,
            temp_store,
            cancel,
            _matches,
            _find_first_in_frame if use_polars_match else None,
        )

    def _scan_range(r_start: int, r_end: int, first_row_min_col: int) -> tuple[int, str] | None:
        pos = r_start
        while pos < r_end:
            if cancel is not None:
                cancel.raise_if_cancelled()
            take = min(BATCH_SIZE, r_end - pos)
            if row_ids_path is not None:
                phys_ids: Sequence[int] | np.ndarray = read_row_ids_slice_numpy(
                    row_ids_path, pos, take, temp_store, use_cache=use_batch_cache
                )
            else:
                phys_ids = range(pos, pos + take)

            if use_polars_match:
                df = read_columns_as_polars_frame(
                    col_refs, phys_ids, temp_store, overlay=overlay, use_cache=use_batch_cache
                )
                hit = _find_first_in_frame(df, target_cols, pos, r_start, first_row_min_col, None)
                if hit is not None:
                    return hit
            else:
                phys_seq: Sequence[int] = (
                    phys_ids.tolist() if isinstance(phys_ids, np.ndarray) else phys_ids
                )
                col_data = read_columns_for_physical_ids(
                    col_refs, phys_seq, temp_store, overlay=overlay, use_cache=use_batch_cache
                )
                actual = len(phys_seq)
                for local_r in range(actual):
                    vis_r = pos + local_r
                    min_c = first_row_min_col if vis_r == r_start else 0
                    for col_idx, col_ref in target_cols:
                        if col_idx < min_c:
                            continue
                        if _matches(col_data[col_ref.col_id][local_r]):
                            return (vis_r, col_ref.col_id)
            pos += take
        return None

    # Pass 1: from (s_row, s_col) to EOF
    hit = _scan_range(s_row, n_vis, s_col)
    if hit is not None:
        return hit

    # Pass 2 (wrap-around): from row 0 up to s_row (inclusive, up to s_col)
    if s_row > 0:
        hit = _scan_range(0, s_row, 0)
        if hit is not None:
            return hit

    # Check earlier columns on s_row itself
    if s_col > 0:
        if row_ids_path is not None:
            phys_ids = read_row_ids_slice(row_ids_path, s_row, 1, temp_store)
        else:
            phys_ids = [s_row]
        col_data = read_columns_for_physical_ids(col_refs, phys_ids, temp_store, overlay=overlay)
        for col_idx, col_ref in target_cols:
            if col_idx >= s_col:
                break
            if _matches(col_data[col_ref.col_id][0]):
                return (s_row, col_ref.col_id)

    return None


def _find_in_segments(
    segments: list[tuple[int, int, list[tuple[int, ColumnRef]]]],
    s_row: int,
    s_col: int,
    row_ids_path: Path | None,
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None,
    matches: Any,
    polars_finder: Any = None,
) -> tuple[int, str] | None:
    """Reading-order search over selection segments from (s_row, s_col) with wrap-around."""

    use_batch_cache = temp_store.memory_mode != "eco"

    def _scan(lo: int, hi: int, first_row: int, first_min_col: int, max_col: int | None):
        for seg_start, seg_stop, cols in segments:
            r_start = max(seg_start, lo)
            r_end = min(seg_stop, hi)
            pos = r_start
            while pos < r_end:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                take = min(BATCH_SIZE, r_end - pos)
                if row_ids_path is not None:
                    phys_ids: Sequence[int] | np.ndarray = read_row_ids_slice_numpy(
                        row_ids_path, pos, take, temp_store, use_cache=use_batch_cache
                    )
                else:
                    phys_ids = range(pos, pos + take)
                refs = tuple(c for _, c in cols)
                if polars_finder is not None:
                    df = read_columns_as_polars_frame(
                        refs, phys_ids, temp_store, overlay=overlay, use_cache=use_batch_cache
                    )
                    hit = polars_finder(df, cols, pos, first_row, first_min_col, max_col)
                    if hit is not None:
                        return hit
                else:
                    phys_seq: Sequence[int] = (
                        phys_ids.tolist() if isinstance(phys_ids, np.ndarray) else phys_ids
                    )
                    data = read_columns_for_physical_ids(
                        refs, phys_seq, temp_store, overlay=overlay, use_cache=use_batch_cache
                    )
                    for local_r in range(len(phys_seq)):
                        vis_r = pos + local_r
                        min_c = first_min_col if vis_r == first_row else 0
                        for col_idx, ref in cols:
                            if col_idx < min_c:
                                continue
                            if max_col is not None and vis_r == first_row and col_idx >= max_col:
                                continue
                            if matches(data[ref.col_id][local_r]):
                                return (vis_r, ref.col_id)
                pos += take
        return None

    n_vis = snapshot.visible_rows
    hit = _scan(s_row, n_vis, s_row, s_col, None)
    if hit is not None:
        return hit
    if s_row > 0:
        hit = _scan(0, s_row, -1, 0, None)
        if hit is not None:
            return hit
    if s_col > 0:
        hit = _scan(s_row, s_row + 1, s_row, 0, s_col)
        if hit is not None:
            return hit
    return None


def _backfill_lazy_string_sidecar(
    col: ColumnRef,
    physical_name: str,
    schema: pa.Schema,
    up_to_batch: int,
    phys_count: int,
    edits_by_batch: dict[int, list[tuple[int, Any]]],
    temp_store: TempStore,
    use_batch_cache: bool,
    cancel: CancelToken | None,
) -> tuple[Path, ManagedIpcWriter]:
    """Create a sidecar writer on first match and copy untouched batches `0..up_to_batch-1`."""
    sidecar_path = temp_store.next_path(prefix="sidecar", suffix=".arrow")
    writer = temp_store.create_writer(sidecar_path, schema)
    try:
        src_reader = temp_store.open_reader(col.ipc_path) if col.ipc_path is not None else None
        src_col_idx = (
            src_reader.schema.get_field_index(col.physical_name) if src_reader is not None else -1
        )
        for prev_b in range(up_to_batch):
            if cancel is not None:
                cancel.raise_if_cancelled()
            prev_expected = min(BATCH_SIZE, phys_count - prev_b * BATCH_SIZE)
            prev_arr: pa.Array | None = None
            if (
                src_reader is not None
                and col.ipc_path is not None
                and src_col_idx >= 0
                and prev_b < src_reader.num_record_batches
            ):
                prev_arr = temp_store.get_column_batch(
                    col.ipc_path, prev_b, col.physical_name, use_cache=use_batch_cache
                )
            prev_s = arrow_to_string_series_with_batch_edits(
                prev_arr, prev_expected, physical_name, edits_by_batch.get(prev_b)
            )
            out_arr = prev_s.to_arrow().cast(schema.field(0).type)
            writer.write_batch(pa.RecordBatch.from_arrays([out_arr], schema=schema))
    except BaseException:
        try:
            writer.abort()
        except Exception:
            pass
        raise
    return sidecar_path, writer


def replace_all_op(
    snapshot: TableSnapshot,
    query: str,
    replacement: str,
    col_ids: list[str] | None,
    regex: bool,
    case_sensitive: bool,
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> tuple[tuple[ColumnRef, ...], EditOverlay, int]:
    """Vectorized `str.replace_all` into lazy Arrow sidecars (batch-outer grouped by IPC file)."""
    if not query or not snapshot.columns:
        return snapshot.columns, overlay, 0

    if col_ids is None:
        target_col_ids = {c.col_id for c in snapshot.columns}
    else:
        col_map = {c.col_id: c for c in snapshot.columns}
        for cid in col_ids:
            if cid not in col_map:
                raise KeyError(f"Unknown column id: {cid!r}")
        target_col_ids = set(col_ids)

    if not target_col_ids:
        return snapshot.columns, overlay, 0

    # Prepare Polars pattern & Python regex (with Python `re` fallback for lookarounds/backrefs)
    use_py_regex = False
    if regex:
        err = validate_regex_pattern(query, case_sensitive=case_sensitive)
        if err is not None:
            raise ValueError(err)
        polars_pattern = query if case_sensitive else f"(?i){query}"
        polars_literal = False
        py_regex = re.compile(query, 0 if case_sensitive else re.IGNORECASE)
        use_py_regex = not is_polars_regex_supported(query, case_sensitive=case_sensitive)
    elif case_sensitive:
        polars_pattern = query
        polars_literal = True
        py_regex = None
    else:
        polars_pattern = f"(?i){re.escape(query)}"
        polars_literal = False
        py_regex = re.compile(re.escape(query), re.IGNORECASE)

    eff_polars_replacement = (
        replacement.replace("$", "$$") if (not regex and not polars_literal) else replacement
    )

    phys_count = snapshot.physical_row_count
    num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE if phys_count > 0 else 0
    use_batch_cache = temp_store.memory_mode != "eco"

    live_phys_mask: np.ndarray | None = None
    live_inserted_set: set[int] | None = None
    if snapshot.base_row_ids_path is not None:
        live_phys_mask, live_inserted_set = build_pid_membership(
            snapshot.base_row_ids_path,
            snapshot.total_rows,
            phys_count,
            temp_store,
            cancel=cancel,
        )

    updated_cols = list(snapshot.columns)
    cur_overlay = overlay
    total_matches = 0

    target_entries: list[tuple[int, ColumnRef]] = [
        (idx, c) for idx, c in enumerate(snapshot.columns) if c.col_id in target_col_ids
    ]
    total_target_cols = len(target_entries)
    progress(0, t("engine.operations.replace_start"))

    # Pre-bucket physical edits & process inserted-row edits per target column
    edits_by_col_batch: dict[str, dict[int, list[tuple[int, Any]]]] = {}
    inserted_updates_by_col: dict[str, dict[int, Any]] = {}
    for _idx, col in target_entries:
        col_edits = cur_overlay.get(col.col_id) or {}
        eb: dict[int, list[tuple[int, Any]]] = {}
        ins_upd: dict[int, Any] = {}
        for pid, val in col_edits.items():
            if 0 <= pid < phys_count:
                eb.setdefault(pid // BATCH_SIZE, []).append((pid % BATCH_SIZE, val))
            elif pid >= INSERTED_ROW_BIT and val is not None:
                if live_inserted_set is not None and pid not in live_inserted_set:
                    continue
                text = val if isinstance(val, str) else str(val)
                if py_regex is not None:
                    if regex:
                        new_text, cnt = py_regex.subn(
                            lambda m: _expand_polars_replacement(m, replacement), text
                        )
                    else:
                        new_text, cnt = py_regex.subn(lambda _m: replacement, text)
                else:
                    cnt = text.count(query)
                    new_text = text.replace(query, replacement) if cnt > 0 else text
                if cnt > 0 and new_text != text:
                    total_matches += cnt
                    ins_upd[pid] = new_text
        edits_by_col_batch[col.col_id] = eb
        if ins_upd:
            inserted_updates_by_col[col.col_id] = ins_upd

    created_sidecars: list[Path] = []
    open_writers: list[ManagedIpcWriter] = []
    done_col_batches = 0
    total_col_batches = max(total_target_cols * max(num_batches, 1), 1)

    try:
        if phys_count > 0:
            # Group target columns by ipc_path for batch-outer 1x reads per file
            groups: dict[Path | None, list[tuple[int, ColumnRef]]] = {}
            for entry in target_entries:
                groups.setdefault(entry[1].ipc_path, []).append(entry)

            for g_path, g_entries in groups.items():
                src_reader = temp_store.open_reader(g_path) if g_path is not None else None
                src_num_batches = src_reader.num_record_batches if src_reader is not None else 0
                field_ok = [
                    (
                        src_reader is not None
                        and src_reader.schema.get_field_index(col.physical_name) >= 0
                    )
                    for _idx, col in g_entries
                ]
                n_g = len(g_entries)
                phys_names = [col.physical_name or col.col_id for _idx, col in g_entries]
                schemas = [pa.schema([pa.field(pn, pa.large_string())]) for pn in phys_names]
                writers: list[ManagedIpcWriter | None] = [None] * n_g
                sidecar_paths: list[Path | None] = [None] * n_g
                col_phys_matches = [0] * n_g

                for b_idx in range(num_batches):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    b_start = b_idx * BATCH_SIZE
                    expected_rows = min(BATCH_SIZE, phys_count - b_start)
                    sub_live = (
                        live_phys_mask[b_start : b_start + expected_rows]
                        if live_phys_mask is not None
                        else None
                    )
                    sub_live_s = pl.Series("_m", sub_live) if sub_live is not None else None

                    # Single multi-column batch read for the entire ipc_path group
                    batch_arrs: list[pa.Array | None] = [None] * n_g
                    if g_path is not None and b_idx < src_num_batches:
                        req_names: list[str] = []
                        req_pos: list[int] = []
                        for g_i, (_col_idx, col) in enumerate(g_entries):
                            if field_ok[g_i]:
                                req_names.append(col.physical_name)
                                req_pos.append(g_i)
                        if req_names:
                            fetched = temp_store.get_columns_batch(
                                g_path, b_idx, req_names, use_cache=use_batch_cache
                            )
                            for g_i, arr in zip(req_pos, fetched, strict=True):
                                batch_arrs[g_i] = arr

                    for g_i, (_col_idx, col) in enumerate(g_entries):
                        pn = phys_names[g_i]
                        eb = edits_by_col_batch[col.col_id]
                        str_series = arrow_to_string_series_with_batch_edits(
                            batch_arrs[g_i], expected_rows, pn, eb.get(b_idx)
                        )

                        cnt_here = 0
                        if use_py_regex and py_regex is not None:
                            vals_list = str_series.to_list()
                            out_vals: list[str | None] = []
                            changed_any = False
                            for row_off, cell_val in enumerate(vals_list):
                                if cell_val is None:
                                    out_vals.append(None)
                                    continue
                                new_val, cnt = py_regex.subn(
                                    lambda m: _expand_polars_replacement(m, replacement),
                                    cell_val,
                                )
                                if cnt > 0 and new_val != cell_val:
                                    changed_any = True
                                    if sub_live is None or bool(sub_live[row_off]):
                                        cnt_here += cnt
                                    out_vals.append(new_val)
                                else:
                                    out_vals.append(cell_val)
                            replaced = (
                                pl.Series(pn, out_vals, dtype=pl.String)
                                if changed_any
                                else str_series
                            )
                        else:
                            counts_s = str_series.str.count_matches(
                                polars_pattern, literal=polars_literal
                            )
                            raw_cnt = int(counts_s.sum() or 0)
                            if raw_cnt > 0:
                                replaced_cand = str_series.str.replace_all(
                                    polars_pattern,
                                    eff_polars_replacement,
                                    literal=polars_literal,
                                )
                                changed_mask = (replaced_cand != str_series).fill_null(False)
                                if sub_live_s is not None:
                                    eff_mask = sub_live_s & changed_mask
                                else:
                                    eff_mask = changed_mask
                                cnt_here = int(counts_s.filter(eff_mask).sum() or 0)
                                replaced = (
                                    replaced_cand
                                    if (cnt_here > 0 or writers[g_i] is not None)
                                    else str_series
                                )
                            else:
                                replaced = str_series

                        if cnt_here > 0:
                            col_phys_matches[g_i] += cnt_here
                            if writers[g_i] is None:
                                sc_p, sc_w = _backfill_lazy_string_sidecar(
                                    col,
                                    pn,
                                    schemas[g_i],
                                    b_idx,
                                    phys_count,
                                    eb,
                                    temp_store,
                                    use_batch_cache,
                                    cancel,
                                )
                                sidecar_paths[g_i] = sc_p
                                writers[g_i] = sc_w
                                created_sidecars.append(sc_p)
                                open_writers.append(sc_w)

                        w = writers[g_i]
                        if w is not None:
                            out_arr = replaced.to_arrow().cast(pa.large_string())
                            w.write_batch(
                                pa.RecordBatch.from_arrays([out_arr], schema=schemas[g_i])
                            )

                        done_col_batches += 1

                    overall_pct = min(99, int((done_col_batches * 100) // total_col_batches))
                    last_col_name = g_entries[-1][1].name
                    progress(
                        overall_pct,
                        t("engine.operations.replace_in_col", col=last_col_name, pct=overall_pct),
                    )

                for g_i, (col_idx, col) in enumerate(g_entries):
                    w = writers[g_i]
                    sc_path_opt = sidecar_paths[g_i]
                    if w is not None:
                        w.close()
                        open_writers.remove(w)
                    if col_phys_matches[g_i] > 0 and sc_path_opt is not None:
                        total_matches += col_phys_matches[g_i]
                        updated_cols[col_idx] = replace(
                            col,
                            ipc_path=sc_path_opt,
                            physical_name=phys_names[g_i],
                            dtype=pl.String(),
                        )
                        cur_overlay = cur_overlay.without_physical_edits(col.col_id, phys_count)
                    elif sc_path_opt is not None:
                        temp_store.remove_file(sc_path_opt)

        if inserted_updates_by_col:
            updated_col_map = {c.col_id: c for c in updated_cols}
            coerced_inserted: dict[str, dict[int, Any]] = {}
            for cid, upd in inserted_updates_by_col.items():
                target_dt = updated_col_map[cid].dtype
                if target_dt in (pl.Int64, pl.Float64):
                    coerced_inserted[cid] = {
                        pid: coerce_value_for_column_dtype(val, target_dt)
                        for pid, val in upd.items()
                    }
                else:
                    coerced_inserted[cid] = upd
            cur_overlay = cur_overlay.with_edits(coerced_inserted)
    except BaseException:
        for w in open_writers:
            try:
                w.abort()
            except Exception:
                pass
        for p in created_sidecars:
            temp_store.remove_file(p)
        raise

    progress(100, t("engine.operations.replace_done", count=total_matches))
    return tuple(updated_cols), cur_overlay, total_matches


def replace_in_selection_op(
    snapshot: TableSnapshot,
    query: str,
    replacement: str,
    selection_blocks: SelectionBlocks,
    regex: bool,
    case_sensitive: bool,
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    tracked_formula_pids: dict[str, set[int]] | None = None,
    promotion_threshold: int = OVERLAY_PROMOTION_THRESHOLD,
) -> tuple[tuple[ColumnRef, ...], EditOverlay, int, dict[str, set[int]]]:
    """Replace matches only inside selected cells with dual-path RAM protection.

    - Small selections (`<= promotion_threshold` selected rows per column): fast in-memory
      `EditOverlay` updates (0 bytes TempStore disk I/O).
    - Large selections (`> promotion_threshold`): streams `BATCH_SIZE = 65_536`-row batches
      directly through `TempStore` into a new sidecar IPC file using a compact boolean
      physical-row mask (leaving unselected rows untouched and staying well within the
      eco-mode RAM budget).
    - No-op replacements (`new_text == text`) are neither counted as changes nor materialized,
      preventing empty Undo snapshots.

    Returns `(updated_columns, new_overlay, total_changed_matches, cleared_formula_pids)`.
    """
    segments = _normalize_selection_blocks(snapshot, selection_blocks)
    if not query or not segments:
        return snapshot.columns, overlay, 0, {}

    flags = 0 if case_sensitive else re.IGNORECASE
    use_py_regex = False
    if regex:
        err = validate_regex_pattern(query, case_sensitive=case_sensitive)
        if err is not None:
            raise ValueError(err)
        py_regex = re.compile(query, flags)
        polars_pattern = query if case_sensitive else f"(?i){query}"
        polars_literal = False
        polars_replacement = replacement
        use_py_regex = not is_polars_regex_supported(query, case_sensitive=case_sensitive)

        def _do(text: str) -> tuple[str, int]:
            return py_regex.subn(lambda m: _expand_polars_replacement(m, replacement), text)

    else:
        py_regex = re.compile(re.escape(query), flags)
        if case_sensitive:
            polars_pattern = query
            polars_literal = True
            polars_replacement = replacement
        else:
            polars_pattern = f"(?i){re.escape(query)}"
            polars_literal = False
            polars_replacement = replacement.replace("$", "$$")

        def _do(text: str) -> tuple[str, int]:
            return py_regex.subn(lambda _m: replacement, text)

    row_ranges_by_col: dict[str, list[tuple[int, int]]] = {}
    selected_rows_by_col: dict[str, int] = {}
    for seg_start, seg_stop, cols in segments:
        span = seg_stop - seg_start
        for _idx, ref in cols:
            cid = ref.col_id
            selected_rows_by_col[cid] = selected_rows_by_col.get(cid, 0) + span
            ranges = row_ranges_by_col.setdefault(cid, [])
            if ranges and ranges[-1][1] == seg_start:
                ranges[-1] = (ranges[-1][0], seg_stop)
            else:
                ranges.append((seg_start, seg_stop))

    row_ids_path = (
        snapshot.view_row_ids_path
        if snapshot.view_row_ids_path is not None
        else snapshot.base_row_ids_path
    )
    phys_count = snapshot.physical_row_count
    num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE if phys_count > 0 else 0

    stream_cids: set[str] = {
        cid
        for cid, sel_count in selected_rows_by_col.items()
        if phys_count > 0 and (sel_count + overlay.col_edit_count(cid)) > promotion_threshold
    }
    small_cids: set[str] = set(selected_rows_by_col) - stream_cids

    updated_cols = list(snapshot.columns)
    cur_overlay = overlay
    cleared_formulas: dict[str, set[int]] = {}
    total_matches = 0

    work_units = (
        sum(selected_rows_by_col[cid] for cid in small_cids)
        + len(stream_cids) * max(phys_count, 1)
    )
    done_units = 0
    progress(0, t("engine.operations.replace_sel_start"))

    # 1. Small columns: fast in-memory EditOverlay path (projection pushdown in 65k batches)
    if small_cids:
        small_edits: dict[str, dict[int, Any]] = {}
        for seg_start, seg_stop, cols in segments:
            refs = tuple(c for _, c in cols if c.col_id in small_cids)
            if not refs:
                continue
            pos = seg_start
            while pos < seg_stop:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                take = min(BATCH_SIZE, seg_stop - pos)
                if row_ids_path is not None:
                    phys_ids: Sequence[int] = read_row_ids_slice(
                        row_ids_path, pos, take, temp_store
                    )
                else:
                    phys_ids = range(pos, pos + take)
                data = read_columns_for_physical_ids(
                    refs, phys_ids, temp_store, overlay=cur_overlay
                )
                for ref in refs:
                    cid = ref.col_id
                    f_pids = tracked_formula_pids.get(cid) if tracked_formula_pids else None
                    values = data[cid]
                    for local_r, val in enumerate(values):
                        if val is None:
                            continue
                        text = val if isinstance(val, str) else str(val)
                        new_text, cnt = _do(text)
                        if cnt > 0 and new_text != text:
                            pid = int(phys_ids[local_r])
                            small_edits.setdefault(cid, {})[pid] = (
                                coerce_value_for_column_dtype(new_text, ref.dtype)
                            )
                            total_matches += cnt
                            if f_pids and pid in f_pids:
                                cleared_formulas.setdefault(cid, set()).add(pid)
                pos += take
                done_units += take * len(refs)
                pct = min(99, int(done_units * 100 // max(work_units, 1)))
                progress(pct, t("engine.operations.replace_sel_progress", pct=pct))
        if small_edits:
            cur_overlay = cur_overlay.with_edits(small_edits)

    # 2. Large columns: batch-outer 65k-row lazy sidecar IPC streaming grouped by ipc_path
    if stream_cids:
        use_batch_cache = temp_store.memory_mode != "eco"
        ins_bit = np.uint32(INSERTED_ROW_BIT)
        phys_lim = np.uint32(phys_count)

        # Cache `sel_phys_mask` + `sel_inserted_pids` by row-range signature across columns
        mask_cache: dict[tuple[tuple[int, int], ...], tuple[np.ndarray, set[int]]] = {}

        def _get_sel_mask(ranges: list[tuple[int, int]]) -> tuple[np.ndarray, set[int]]:
            key = tuple(ranges)
            cached = mask_cache.get(key)
            if cached is not None:
                return cached
            m = np.zeros(phys_count, dtype=np.bool_)
            ins_s: set[int] = set()
            for r_lo, r_hi in ranges:
                if row_ids_path is None:
                    hi_clamped = min(r_hi, phys_count)
                    if r_lo < hi_clamped:
                        m[r_lo:hi_clamped] = True
                else:
                    pos = r_lo
                    while pos < r_hi:
                        if cancel is not None:
                            cancel.raise_if_cancelled()
                        take = min(BATCH_SIZE, r_hi - pos)
                        arr_ids = read_row_ids_slice_numpy(
                            row_ids_path, pos, take, temp_store, use_cache=use_batch_cache
                        )
                        ins_sel = arr_ids >= ins_bit
                        if np.any(ins_sel):
                            ins_s.update(int(x) for x in arr_ids[ins_sel].tolist())
                            p_arr = arr_ids[~ins_sel]
                        else:
                            p_arr = arr_ids
                        if p_arr.size > 0:
                            valid = p_arr[p_arr < phys_lim]
                            if valid.size > 0:
                                m[valid] = True
                        pos += take
            mask_cache[key] = (m, ins_s)
            return m, ins_s

        stream_entries: list[tuple[int, ColumnRef]] = [
            (col_idx, col)
            for col_idx, col in enumerate(snapshot.columns)
            if col.col_id in stream_cids
        ]
        sel_mask_by_cid: dict[str, np.ndarray] = {}
        edits_by_cid_batch: dict[str, dict[int, list[tuple[int, Any]]]] = {}
        inserted_updates_by_cid: dict[str, dict[int, Any]] = {}
        for _col_idx, col in stream_entries:
            cid = col.col_id
            sel_m, sel_ins = _get_sel_mask(row_ranges_by_col[cid])
            sel_mask_by_cid[cid] = sel_m
            col_edits = cur_overlay.get(cid) or {}
            eb: dict[int, list[tuple[int, Any]]] = {}
            ins_upd: dict[int, Any] = {}
            f_pids = tracked_formula_pids.get(cid) if tracked_formula_pids else None
            for pid, val in col_edits.items():
                if 0 <= pid < phys_count:
                    eb.setdefault(pid // BATCH_SIZE, []).append((pid % BATCH_SIZE, val))
                elif pid in sel_ins and val is not None:
                    text = val if isinstance(val, str) else str(val)
                    new_text, cnt = _do(text)
                    if cnt > 0 and new_text != text:
                        total_matches += cnt
                        ins_upd[pid] = new_text
                        if f_pids and pid in f_pids:
                            cleared_formulas.setdefault(cid, set()).add(pid)
            edits_by_cid_batch[cid] = eb
            if ins_upd:
                inserted_updates_by_cid[cid] = ins_upd

        created_sidecars: list[Path] = []
        open_writers: list[ManagedIpcWriter] = []
        try:
            groups: dict[Path | None, list[tuple[int, ColumnRef]]] = {}
            for entry in stream_entries:
                groups.setdefault(entry[1].ipc_path, []).append(entry)

            for g_path, g_entries in groups.items():
                src_reader = temp_store.open_reader(g_path) if g_path is not None else None
                src_num_batches = src_reader.num_record_batches if src_reader is not None else 0
                field_ok = [
                    (
                        src_reader is not None
                        and src_reader.schema.get_field_index(col.physical_name) >= 0
                    )
                    for _idx, col in g_entries
                ]
                n_g = len(g_entries)
                phys_names = [col.physical_name or col.col_id for _idx, col in g_entries]
                schemas = [pa.schema([pa.field(pn, pa.large_string())]) for pn in phys_names]
                writers: list[ManagedIpcWriter | None] = [None] * n_g
                sidecar_paths: list[Path | None] = [None] * n_g
                col_phys_matches = [0] * n_g

                for b_idx in range(num_batches):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    b_start = b_idx * BATCH_SIZE
                    expected_rows = min(BATCH_SIZE, phys_count - b_start)

                    batch_arrs: list[pa.Array | None] = [None] * n_g
                    if g_path is not None and b_idx < src_num_batches:
                        req_names: list[str] = []
                        req_pos: list[int] = []
                        for g_i, (_col_idx, col) in enumerate(g_entries):
                            if field_ok[g_i]:
                                req_names.append(col.physical_name)
                                req_pos.append(g_i)
                        if req_names:
                            fetched = temp_store.get_columns_batch(
                                g_path, b_idx, req_names, use_cache=use_batch_cache
                            )
                            for g_i, arr in zip(req_pos, fetched, strict=True):
                                batch_arrs[g_i] = arr

                    for g_i, (_col_idx, col) in enumerate(g_entries):
                        cid = col.col_id
                        pn = phys_names[g_i]
                        eb = edits_by_cid_batch[cid]
                        f_pids = tracked_formula_pids.get(cid) if tracked_formula_pids else None
                        sub_mask = sel_mask_by_cid[cid][b_start : b_start + expected_rows]
                        has_sel = bool(sub_mask.any())

                        # Skip decoding completely if no selection hits and writer not yet opened
                        if not has_sel and writers[g_i] is None:
                            done_units += expected_rows
                            continue

                        str_series = arrow_to_string_series_with_batch_edits(
                            batch_arrs[g_i], expected_rows, pn, eb.get(b_idx)
                        )

                        changed_here = 0
                        if has_sel:
                            if use_py_regex:
                                vals_list = str_series.to_list()
                                out_vals = list(vals_list)
                                for row_off in np.flatnonzero(sub_mask).tolist():
                                    cell_val = vals_list[row_off]
                                    if cell_val is None:
                                        continue
                                    new_val, cnt = _do(cell_val)
                                    if cnt > 0 and new_val != cell_val:
                                        out_vals[row_off] = new_val
                                        changed_here += cnt
                                        if f_pids and (b_start + row_off) in f_pids:
                                            cleared_formulas.setdefault(cid, set()).add(
                                                b_start + row_off
                                            )
                                out_series = (
                                    pl.Series(pn, out_vals, dtype=pl.String)
                                    if changed_here > 0
                                    else str_series
                                )
                            else:
                                mask_s = pl.Series("_m", sub_mask)
                                counts_s = str_series.str.count_matches(
                                    polars_pattern, literal=polars_literal
                                )
                                raw_sel_cnt = int(counts_s.filter(mask_s).sum() or 0)
                                if raw_sel_cnt > 0:
                                    replaced_all = str_series.str.replace_all(
                                        polars_pattern,
                                        polars_replacement,
                                        literal=polars_literal,
                                    )
                                    changed_mask = mask_s & (replaced_all != str_series).fill_null(
                                        False
                                    )
                                    changed_here = int(counts_s.filter(changed_mask).sum() or 0)
                                    if changed_here > 0:
                                        out_series = pl.select(
                                            pl.when(changed_mask)
                                            .then(replaced_all)
                                            .otherwise(str_series)
                                        ).to_series()
                                        if f_pids:
                                            changed_np = changed_mask.to_numpy()
                                            for pid in f_pids:
                                                off = pid - b_start
                                                if 0 <= off < expected_rows and changed_np[off]:
                                                    cleared_formulas.setdefault(cid, set()).add(pid)
                                    else:
                                        out_series = str_series
                                else:
                                    out_series = str_series
                        else:
                            out_series = str_series

                        if changed_here > 0:
                            col_phys_matches[g_i] += changed_here
                            if writers[g_i] is None:
                                sc_p, sc_w = _backfill_lazy_string_sidecar(
                                    col,
                                    pn,
                                    schemas[g_i],
                                    b_idx,
                                    phys_count,
                                    eb,
                                    temp_store,
                                    use_batch_cache,
                                    cancel,
                                )
                                sidecar_paths[g_i] = sc_p
                                writers[g_i] = sc_w
                                created_sidecars.append(sc_p)
                                open_writers.append(sc_w)

                        w = writers[g_i]
                        if w is not None:
                            out_arr = out_series.to_arrow().cast(pa.large_string())
                            w.write_batch(
                                pa.RecordBatch.from_arrays([out_arr], schema=schemas[g_i])
                            )

                        done_units += expected_rows

                    pct = min(99, int(done_units * 100 // max(work_units, 1)))
                    progress(
                        pct,
                        t("engine.operations.replace_in_col", col=g_entries[-1][1].name, pct=pct),
                    )

                for g_i, (col_idx, col) in enumerate(g_entries):
                    w = writers[g_i]
                    sc_path_opt = sidecar_paths[g_i]
                    if w is not None:
                        w.close()
                        open_writers.remove(w)
                    if col_phys_matches[g_i] > 0 and sc_path_opt is not None:
                        total_matches += col_phys_matches[g_i]
                        updated_cols[col_idx] = replace(
                            col,
                            ipc_path=sc_path_opt,
                            physical_name=phys_names[g_i],
                            dtype=pl.String(),
                        )
                        cur_overlay = cur_overlay.without_physical_edits(col.col_id, phys_count)
                    elif sc_path_opt is not None:
                        temp_store.remove_file(sc_path_opt)

            if inserted_updates_by_cid:
                updated_col_map = {c.col_id: c for c in updated_cols}
                coerced_sel_ins: dict[str, dict[int, Any]] = {}
                for cid, upd in inserted_updates_by_cid.items():
                    target_dt = updated_col_map[cid].dtype
                    if target_dt in (pl.Int64, pl.Float64):
                        coerced_sel_ins[cid] = {
                            pid: coerce_value_for_column_dtype(val, target_dt)
                            for pid, val in upd.items()
                        }
                    else:
                        coerced_sel_ins[cid] = upd
                cur_overlay = cur_overlay.with_edits(coerced_sel_ins)
        except BaseException:
            for w in open_writers:
                try:
                    w.abort()
                except Exception:
                    pass
            for p in created_sidecars:
                temp_store.remove_file(p)
            raise

    progress(100, t("engine.operations.replace_done", count=total_matches))
    return tuple(updated_cols), cur_overlay, total_matches, cleared_formulas
