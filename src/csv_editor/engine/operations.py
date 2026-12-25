"""Out-of-core streaming table operations: filtering, sorting, search/replace, and stats.

All operations adhere strictly to the 8 GB RAM budget:
- Projection pushdown: only referenced columns are read from Arrow IPC files.
- Streaming in fixed `BATCH_SIZE = 65_536` row chunks with cooperative cancellation.
- No PySide6 / Qt imports permitted in this module.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc

from csv_editor.engine._arrow_utils import (
    ROW_ID_SCHEMA,
    build_pid_membership,
    is_filtered_unsorted,
    iter_row_id_chunks,
    iter_view_row_id_and_base_idx_chunks,
    resolve_visual_rows,
    try_parse_float,
    write_row_id_chunks,
    write_view_row_id_chunks_with_base_idx,
)
from csv_editor.engine._out_of_core import (
    deduplicate_key_batches_hybrid,
    filter_unique_key_batches_hybrid,
    sort_key_batches_hybrid,
)
from csv_editor.engine.exporter import (
    read_columns_as_polars_frame,
    read_columns_for_physical_ids,
    read_row_ids_slice,
    read_row_ids_slice_numpy,
)
from csv_editor.engine.numbers import (
    build_parse_float_expr,
    coerce_value_for_column_dtype,
    parse_int_scalar,
)
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import ManagedIpcWriter, TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    INSERTED_ROW_BIT,
    OVERLAY_PROMOTION_THRESHOLD,
    CancelToken,
    ColumnRef,
    FilterCondition,
    ProgressCallback,
    SelectionStats,
    SortSpec,
    TableSnapshot,
    TextTransformMode,
    noop_progress,
)
from csv_editor.i18n import t

_ROW_ID_SCHEMA = ROW_ID_SCHEMA
_REGEX_PROBE_SERIES = pl.Series("", [""], dtype=pl.String)
MAX_REGEX_PATTERN_LEN: int = 10_000


def is_polars_regex_supported(pattern: str, case_sensitive: bool = False) -> bool:
    """Return True if Polars' Rust regex engine accepts `pattern` natively."""
    if len(pattern) > MAX_REGEX_PATTERN_LEN:
        return False
    effective = pattern if case_sensitive else f"(?i){pattern}"
    try:
        _REGEX_PROBE_SERIES.str.contains(effective, literal=False)
    except (pl.exceptions.PolarsError, ValueError):
        return False
    return True


def validate_regex_pattern(pattern: str, case_sensitive: bool = False) -> str | None:
    """Validate a regex pattern (Polars Rust regex first, Python `re` fallback).

    Returns ``None`` if valid in either engine, or a localized error message otherwise.
    """
    if len(pattern) > MAX_REGEX_PATTERN_LEN:
        return t("engine.operations.invalid_regex")
    if is_polars_regex_supported(pattern, case_sensitive=case_sensitive):
        return None
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        re.compile(pattern, flags)
    except re.error as exc:
        detail = str(exc).strip()
        return (
            t("engine.operations.invalid_regex_detail", detail=detail)
            if detail
            else t("engine.operations.invalid_regex")
        )
    return None


def get_regex_fallback_warning(pattern: str, case_sensitive: bool = False) -> str | None:
    """Return a localized warning when `pattern` needs Python's `re` fallback.

    Returns ``None`` when Polars handles the pattern natively, when `pattern` is empty,
    or when the pattern is also invalid in Python `re`.
    """
    if not pattern or is_polars_regex_supported(pattern, case_sensitive=case_sensitive):
        return None
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        re.compile(pattern, flags)
    except re.error:
        return None
    return t("engine.operations.regex_python_fallback_warning")


# ---------------------------------------------------------------------------
# Internal Helpers: Row-ID Streaming, Polars Series & Numeric Parsing
# ---------------------------------------------------------------------------


# Canonical shared helpers live in `_arrow_utils.py`.
_iter_row_id_chunks = iter_row_id_chunks
_write_row_id_chunks = write_row_id_chunks
_try_parse_float = try_parse_float
_build_pid_membership = build_pid_membership


def _make_polars_series(name: str, values: list[Any], dtype: pl.DataType) -> pl.Series:
    """Build a Polars Series safely even if `EditOverlay` introduced mixed Python types."""
    if not values:
        return pl.Series(name=name, values=[], dtype=dtype)
    try:
        return pl.Series(name=name, values=values, dtype=dtype, strict=True)
    except (pl.exceptions.PolarsError, TypeError, ValueError, OverflowError):
        # Mixed types (e.g. string edited into an Int64 column): fall back losslessly to pl.String
        str_vals = [
            None if v is None else (v if isinstance(v, str) else str(v))
            for v in values
        ]
        return pl.Series(name=name, values=str_vals, dtype=pl.String)


def _numeric_expr(col_name: str, dtype: pl.DataType) -> pl.Expr:
    """Produce a Float64 Polars expression for numeric comparisons, tolerating German decimals."""
    col = pl.col(col_name)
    if dtype in (pl.Int64, pl.Float64):
        return col.cast(pl.Float64, strict=False)
    return build_parse_float_expr(col)


def _build_filter_expr(cond: FilterCondition, dtype: pl.DataType) -> pl.Expr:
    """Translate a `FilterCondition` into a vectorized Polars boolean expression."""
    col = pl.col(cond.col_id)
    as_str = col.cast(pl.String, strict=False)
    op = cond.op

    if op == "is_empty":
        return col.is_null() | (as_str.str.strip_chars() == "")
    if op == "not_empty":
        return col.is_not_null() & (as_str.str.strip_chars() != "")

    if op in ("in_set", "not_in_set"):
        raw_vals = (
            cond.value
            if isinstance(cond.value, (list, tuple, set, frozenset))
            else [cond.value]
        )
        allowed: list[str] = []
        include_empty = False
        for v in raw_vals:
            if v is None or v == "":
                include_empty = True
            else:
                allowed.append(str(v))
        expr = pl.lit(False)
        if allowed:
            if cond.case_sensitive:
                expr = expr | as_str.is_in(allowed).fill_null(False)
            else:
                lower_allowed = [s.lower() for s in allowed]
                expr = expr | as_str.str.to_lowercase().is_in(lower_allowed).fill_null(False)
        if include_empty:
            expr = expr | col.is_null() | (as_str == "")
        return (~expr) if op == "not_in_set" else expr

    if op in ("gt", "gte", "lt", "lte", "between"):
        num_col = _numeric_expr(cond.col_id, dtype)
        v1 = _try_parse_float(cond.value)
        if v1 is None:
            return pl.lit(False)
        if op == "gt":
            return (num_col > v1).fill_null(False)
        if op == "gte":
            return (num_col >= v1).fill_null(False)
        if op == "lt":
            return (num_col < v1).fill_null(False)
        if op == "lte":
            return (num_col <= v1).fill_null(False)
        v2 = _try_parse_float(cond.value2)
        if v2 is None:
            return pl.lit(False)
        lo, hi = (v1, v2) if v1 <= v2 else (v2, v1)
        return ((num_col >= lo) & (num_col <= hi)).fill_null(False)

    needle = "" if cond.value is None else str(cond.value)
    if op in ("regex", "not_regex"):
        err = validate_regex_pattern(needle, case_sensitive=cond.case_sensitive)
        if err is not None:
            raise ValueError(err)
        pattern = needle if cond.case_sensitive else f"(?i){needle}"
        matched = as_str.fill_null("").str.contains(pattern, literal=False)
        return (~matched) if op == "not_regex" else matched

    if cond.case_sensitive:
        haystack = as_str.fill_null("")
        cmp_needle = needle
    else:
        haystack = as_str.fill_null("").str.to_lowercase()
        cmp_needle = needle.lower()

    if op == "contains":
        return haystack.str.contains(cmp_needle, literal=True)
    if op == "not_contains":
        return ~haystack.str.contains(cmp_needle, literal=True)
    if op == "equals":
        # If numeric column and needle parses as number, compare without Float64 precision loss
        if dtype == pl.Int64:
            iv = parse_int_scalar(cond.value)
            if iv is not None:
                return (col == iv).fill_null(False)
        if dtype in (pl.Int64, pl.Float64):
            num_val = _try_parse_float(cond.value)
            if num_val is not None:
                return (col.cast(pl.Float64, strict=False) == num_val).fill_null(False)
        return haystack == cmp_needle
    if op == "not_equals":
        if dtype == pl.Int64:
            iv = parse_int_scalar(cond.value)
            if iv is not None:
                return (col != iv).fill_null(True)
        if dtype in (pl.Int64, pl.Float64):
            num_val = _try_parse_float(cond.value)
            if num_val is not None:
                return (col.cast(pl.Float64, strict=False) != num_val).fill_null(True)
        return haystack != cmp_needle
    if op == "starts_with":
        return haystack.str.starts_with(cmp_needle)
    if op == "ends_with":
        return haystack.str.ends_with(cmp_needle)

    raise ValueError(f"Unsupported filter operator: {op!r}")


@dataclass(frozen=True, slots=True)
class _CompiledCondition:
    cond: FilterCondition
    py_regex: tuple[re.Pattern[str], bool] | None = None


@dataclass(frozen=True, slots=True)
class _CompiledLocalStage:
    conditions: tuple[_CompiledCondition, ...]
    has_or: bool
    has_py_regex: bool


@dataclass(frozen=True, slots=True)
class _CompiledFilterPlan:
    stages: tuple[_CompiledLocalStage, ...]
    all_polars_native: bool


def _group_filters_by_stage(
    filters: Sequence[FilterCondition],
) -> list[list[FilterCondition]]:
    """Group filters by ascending `stage`, preserving within-stage order."""
    by_stage: dict[int, list[FilterCondition]] = {}
    for cond in filters:
        by_stage.setdefault(cond.stage, []).append(cond)
    return [by_stage[s] for s in sorted(by_stage)]


def _compile_single_condition(cond: FilterCondition) -> _CompiledCondition:
    if cond.op in ("regex", "not_regex"):
        needle = "" if cond.value is None else str(cond.value)
        err = validate_regex_pattern(needle, case_sensitive=cond.case_sensitive)
        if err is not None:
            raise ValueError(err)
        if is_polars_regex_supported(needle, case_sensitive=cond.case_sensitive):
            return _CompiledCondition(cond=cond, py_regex=None)
        flags = 0 if cond.case_sensitive else re.IGNORECASE
        return _CompiledCondition(
            cond=cond,
            py_regex=(re.compile(needle, flags), cond.op == "not_regex"),
        )
    return _CompiledCondition(cond=cond, py_regex=None)


def _compile_filter_plan(filters: Sequence[FilterCondition]) -> _CompiledFilterPlan:
    """Compile row-local filters grouped by stage into a vectorized/fallback filter plan."""
    compiled_stages: list[_CompiledLocalStage] = []
    all_native = True
    for stage_conds in _group_filters_by_stage(filters):
        compiled = tuple(_compile_single_condition(c) for c in stage_conds)
        has_or = any(cc.cond.combinator == "or" for cc in compiled[1:])
        has_py = any(cc.py_regex is not None for cc in compiled)
        if has_py:
            all_native = False
        compiled_stages.append(
            _CompiledLocalStage(
                conditions=compiled,
                has_or=has_or,
                has_py_regex=has_py,
            )
        )
    return _CompiledFilterPlan(
        stages=tuple(compiled_stages),
        all_polars_native=all_native,
    )


def _eval_py_regex_mask(
    df: pl.DataFrame,
    col_id: str,
    compiled_re: re.Pattern[str],
    negate: bool,
    cancel: CancelToken | None = None,
) -> pl.Series:
    vals = df.get_column(col_id).cast(pl.String, strict=False).fill_null("").to_list()
    search = compiled_re.search
    mask: list[bool] = []
    for idx, v in enumerate(vals):
        if cancel is not None and (idx & 1023) == 0:
            cancel.raise_if_cancelled()
        matched = search(v) is not None
        mask.append((not matched) if negate else matched)
    return pl.Series("_py_re_mask", mask, dtype=pl.Boolean)


def _build_stage_polars_expr(
    stage: _CompiledLocalStage, schema: Mapping[str, pl.DataType]
) -> pl.Expr:
    first = stage.conditions[0].cond
    stage_expr = _build_filter_expr(first, schema[first.col_id])
    for cc in stage.conditions[1:]:
        expr_i = _build_filter_expr(cc.cond, schema[cc.cond.col_id])
        if cc.cond.combinator == "or":
            stage_expr = stage_expr | expr_i
        else:
            stage_expr = stage_expr & expr_i
    return stage_expr


def _apply_filter_plan(
    df: pl.DataFrame,
    plan: _CompiledFilterPlan,
    cancel: CancelToken | None = None,
) -> pl.DataFrame:
    """Apply compiled multi-stage filters (Polars-native fast path + OR-safe Python-re fallback)."""
    if not plan.stages or df.height == 0:
        return df

    # Fast-path: all stages are pure Polars expressions -> single combined filter pass
    if plan.all_polars_native:
        total_expr: pl.Expr | None = None
        for st in plan.stages:
            stage_expr = _build_stage_polars_expr(st, df.schema)
            total_expr = stage_expr if total_expr is None else (total_expr & stage_expr)
        assert total_expr is not None
        return df.filter(total_expr)

    # General path with Python-re fallback: evaluate stage-by-stage; within OR stages never
    # prematurely filter `df` before combining all sibling boolean masks.
    for st in plan.stages:
        if df.height == 0:
            break
        if not st.has_py_regex:
            df = df.filter(_build_stage_polars_expr(st, df.schema))
        elif not st.has_or:
            native = [cc.cond for cc in st.conditions if cc.py_regex is None]
            if native:
                mask_expr = _build_filter_expr(native[0], df.schema[native[0].col_id])
                for cond in native[1:]:
                    mask_expr = mask_expr & _build_filter_expr(cond, df.schema[cond.col_id])
                df = df.filter(mask_expr)
            for cc in st.conditions:
                if cc.py_regex is None or df.height == 0:
                    continue
                df = df.filter(
                    _eval_py_regex_mask(df, cc.cond.col_id, cc.py_regex[0], cc.py_regex[1], cancel)
                )
        else:
            stage_mask: pl.Series | None = None
            for cc in st.conditions:
                if cc.py_regex is None:
                    m = df.select(
                        _build_filter_expr(cc.cond, df.schema[cc.cond.col_id]).alias("_m")
                    ).get_column("_m")
                else:
                    m = _eval_py_regex_mask(
                        df, cc.cond.col_id, cc.py_regex[0], cc.py_regex[1], cancel
                    )
                if stage_mask is None:
                    stage_mask = m
                elif cc.cond.combinator == "or":
                    stage_mask = stage_mask | m
                else:
                    stage_mask = stage_mask & m
            assert stage_mask is not None
            df = df.filter(stage_mask)
    return df


# ---------------------------------------------------------------------------
# 1. apply_filters_and_sort
# ---------------------------------------------------------------------------

_AGGREGATE_FILTER_OPS: frozenset[str] = frozenset(("non_unique", "is_unique"))


def _has_aggregate_filters(filters: Sequence[FilterCondition]) -> bool:
    return any(f.op in _AGGREGATE_FILTER_OPS for f in filters)


def _segment_filter_stages(
    filters: Sequence[FilterCondition],
) -> list[tuple[Literal["local", "aggregate", "aggregate_mixed"], list[FilterCondition]]]:
    """Segment filters by ascending `stage` into local, single-aggregate, and mixed-OR stages.

    Consecutive pure-local stages are coalesced so they run in a single 65k-batch pass.
    Pure-AND stages containing aggregates are split sequentially (Phase 45 set-order semantics).
    Stages mixing aggregates with `OR` run as an `aggregate_mixed` stage over the same input stream.
    """
    segments: list[
        tuple[Literal["local", "aggregate", "aggregate_mixed"], list[FilterCondition]]
    ] = []
    local_buf: list[FilterCondition] = []

    def _flush_local() -> None:
        nonlocal local_buf
        if local_buf:
            segments.append(("local", local_buf))
            local_buf = []

    for stage_conds in _group_filters_by_stage(filters):
        has_agg = any(c.op in _AGGREGATE_FILTER_OPS for c in stage_conds)
        if not has_agg:
            local_buf.extend(stage_conds)
            continue

        has_or = any(c.combinator == "or" for c in stage_conds[1:])
        if has_or:
            _flush_local()
            segments.append(("aggregate_mixed", list(stage_conds)))
        else:
            # Pure-AND stage: evaluate sequentially in exact order (Phase 45 backward compatible)
            for cond in stage_conds:
                if cond.op in _AGGREGATE_FILTER_OPS:
                    _flush_local()
                    segments.append(("aggregate", [cond]))
                else:
                    local_buf.append(cond)

    _flush_local()
    return segments


class _MonotonePosCursor:
    """Streaming cursor converting a sorted UInt32 position IPC file into per-batch bool masks."""

    def __init__(self, path: Path, total_count: int, temp_store: TempStore) -> None:
        self._it: Iterator[np.ndarray] = (
            _iter_row_id_chunks(path, total_count, temp_store)
            if total_count > 0
            else iter(())
        )
        self._buf: np.ndarray = np.empty(0, dtype=np.uint32)
        self._pos: int = 0

    def mask_for_range(self, batch_start: int, batch_len: int) -> pl.Series:
        mask_arr = np.zeros(batch_len, dtype=np.bool_)
        if batch_len <= 0:
            return pl.Series("_agg_m", mask_arr)
        batch_end = batch_start + batch_len
        while True:
            if self._pos >= int(self._buf.size):
                nxt = next(self._it, None)
                if nxt is None:
                    break
                self._buf = nxt
                self._pos = 0
            rem = self._buf[self._pos :]
            if rem.size == 0:
                self._pos = int(self._buf.size)
                continue
            if int(rem[0]) >= batch_end:
                break
            cut = int(np.searchsorted(rem, np.uint64(batch_end), side="left"))
            if cut > 0:
                local_idx = rem[:cut].astype(np.int64, copy=False) - batch_start
                valid = local_idx[(local_idx >= 0) & (local_idx < batch_len)]
                if valid.size > 0:
                    mask_arr[valid] = True
                self._pos += cut
            else:
                break
        return pl.Series("_agg_m", mask_arr)


def _evaluate_staged_filters_to_row_ids(
    snapshot: TableSnapshot,
    filters: Sequence[FilterCondition],
    col_map: Mapping[str, ColumnRef],
    overlay: EditOverlay,
    temp_store: TempStore,
    *,
    track_base_idx: bool,
    final_prefix: str = "view_row_ids",
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    progress_start: int = 0,
    progress_end: int = 99,
    ooc_threshold_bytes: int | None = None,
) -> tuple[Path, int]:
    """Evaluate ordered filter stages (mixing row-local, `OR`, and `non_unique`/`is_unique`).

    Each stage consumes the surviving `UInt32` row-ID stream of the preceding stage,
    guaranteeing exact stage-order semantics with projection pushdown and bounded RAM.
    """
    stages = _segment_filter_stages(filters)
    # Fail-fast validation of all regex patterns before scanning data
    _compile_filter_plan([f for f in filters if f.op not in _AGGREGATE_FILTER_OPS])

    use_batch_cache = temp_store.memory_mode != "eco"
    num_stages = len(stages)
    cur_path: Path | None = snapshot.base_row_ids_path
    cur_rows: int = snapshot.total_rows
    cur_is_temp = False
    cur_has_base_idx = False

    def _iter_candidates(
        path: Path | None,
        n_rows: int,
        has_base_idx: bool,
    ) -> Iterator[tuple[np.ndarray, np.ndarray | None]]:
        if has_base_idx:
            assert path is not None
            for ids_chunk, base_chunk in iter_view_row_id_and_base_idx_chunks(path, temp_store):
                yield ids_chunk, base_chunk
        else:
            processed = 0
            for ids_chunk in _iter_row_id_chunks(path, n_rows, temp_store):
                n = int(ids_chunk.size)
                if track_base_idx:
                    yield ids_chunk, np.arange(processed, processed + n, dtype=np.uint32)
                else:
                    yield ids_chunk, None
                processed += n

    try:
        for s_idx, (stage_kind, stage_conds) in enumerate(stages):
            if cancel is not None:
                cancel.raise_if_cancelled()
            is_last = s_idx == num_stages - 1
            stage_prefix = final_prefix if is_last else "filter_stage"
            span = max(1, progress_end - progress_start)
            stage_lo = progress_start + (s_idx * span) // num_stages
            stage_hi = progress_start + ((s_idx + 1) * span) // num_stages

            if stage_kind == "local":
                stage_plan = _compile_filter_plan(stage_conds)
                stage_col_ids: list[str] = []
                seen_sc: set[str] = set()
                for c in stage_conds:
                    if c.col_id not in seen_sc:
                        seen_sc.add(c.col_id)
                        stage_col_ids.append(c.col_id)
                stage_cols = tuple(col_map[cid] for cid in stage_col_ids)

                if track_base_idx:
                    def _local_pair_chunks(
                        _path: Path | None = cur_path,
                        _rows: int = cur_rows,
                        _has_base: bool = cur_has_base_idx,
                        _cols: tuple[ColumnRef, ...] = stage_cols,
                        _plan: _CompiledFilterPlan = stage_plan,
                        _lo: int = stage_lo,
                        _hi: int = stage_hi,
                    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
                        processed = 0
                        for ids_chunk, base_chunk in _iter_candidates(_path, _rows, _has_base):
                            if cancel is not None:
                                cancel.raise_if_cancelled()
                            assert base_chunk is not None
                            n = int(ids_chunk.size)
                            df = read_columns_as_polars_frame(
                                _cols,
                                ids_chunk,
                                temp_store,
                                overlay=overlay,
                                use_cache=use_batch_cache,
                                row_id_col="__row_id__",
                            ).with_columns(pl.Series("__base_row_idx__", base_chunk))
                            filtered_df = _apply_filter_plan(df, _plan, cancel=cancel)
                            if filtered_df.height > 0:
                                yield (
                                    filtered_df["__row_id__"]
                                    .to_numpy()
                                    .astype(np.uint32, copy=False),
                                    filtered_df["__base_row_idx__"]
                                    .to_numpy()
                                    .astype(np.uint32, copy=False),
                                )
                            processed += n
                            pct = min(
                                _hi,
                                _lo + int((processed * max(1, _hi - _lo)) // max(_rows, 1)),
                            )
                            progress(
                                pct,
                                t(
                                    "engine.operations.filtering_progress",
                                    processed=processed,
                                    total=_rows,
                                ),
                            )

                    next_path, next_rows = write_view_row_id_chunks_with_base_idx(
                        _local_pair_chunks(),
                        temp_store=temp_store,
                        prefix=stage_prefix,
                        cancel=cancel,
                    )
                else:
                    def _local_id_chunks(
                        _path: Path | None = cur_path,
                        _rows: int = cur_rows,
                        _has_base: bool = cur_has_base_idx,
                        _cols: tuple[ColumnRef, ...] = stage_cols,
                        _plan: _CompiledFilterPlan = stage_plan,
                        _lo: int = stage_lo,
                        _hi: int = stage_hi,
                    ) -> Iterator[np.ndarray]:
                        processed = 0
                        for ids_chunk, _base_chunk in _iter_candidates(_path, _rows, _has_base):
                            if cancel is not None:
                                cancel.raise_if_cancelled()
                            n = int(ids_chunk.size)
                            df = read_columns_as_polars_frame(
                                _cols,
                                ids_chunk,
                                temp_store,
                                overlay=overlay,
                                use_cache=use_batch_cache,
                                row_id_col="__row_id__",
                            )
                            filtered_ids = _apply_filter_plan(
                                df, _plan, cancel=cancel
                            )["__row_id__"].to_numpy()
                            if filtered_ids.size > 0:
                                yield filtered_ids.astype(np.uint32, copy=False)
                            processed += n
                            pct = min(
                                _hi,
                                _lo + int((processed * max(1, _hi - _lo)) // max(_rows, 1)),
                            )
                            progress(
                                pct,
                                t(
                                    "engine.operations.filtering_progress",
                                    processed=processed,
                                    total=_rows,
                                ),
                            )

                    next_path, next_rows = _write_row_id_chunks(
                        _local_id_chunks(),
                        temp_store=temp_store,
                        prefix=stage_prefix,
                        cancel=cancel,
                    )
            elif stage_kind == "aggregate":
                cond = stage_conds[0]
                assert cond.op in ("non_unique", "is_unique")
                mode: Literal["non_unique", "is_unique"] = (
                    "non_unique" if cond.op == "non_unique" else "is_unique"
                )
                agg_col = col_map[cond.col_id]
                read_hi = stage_lo + max(1, (stage_hi - stage_lo) // 2)

                def _agg_key_batches(
                    _path: Path | None = cur_path,
                    _rows: int = cur_rows,
                    _has_base: bool = cur_has_base_idx,
                    _col: ColumnRef = agg_col,
                    _lo: int = stage_lo,
                    _rhi: int = read_hi,
                ) -> Iterator[pl.DataFrame]:
                    processed = 0
                    for ids_chunk, base_chunk in _iter_candidates(_path, _rows, _has_base):
                        if cancel is not None:
                            cancel.raise_if_cancelled()
                        n = int(ids_chunk.size)
                        df = read_columns_as_polars_frame(
                            (_col,),
                            ids_chunk,
                            temp_store,
                            overlay=overlay,
                            use_cache=use_batch_cache,
                            row_id_col="__row_id__",
                        )
                        if track_base_idx:
                            assert base_chunk is not None
                            df = df.with_columns(pl.Series("__base_row_idx__", base_chunk))
                        yield df
                        processed += n
                        pct = min(
                            _rhi,
                            _lo + int((processed * max(1, _rhi - _lo)) // max(_rows, 1)),
                        )
                        progress(
                            pct,
                            t(
                                "engine.operations.filtering_progress",
                                processed=processed,
                                total=_rows,
                            ),
                        )

                next_path, next_rows, _used_ooc = filter_unique_key_batches_hybrid(
                    _agg_key_batches(),
                    col_id=cond.col_id,
                    mode=mode,
                    case_sensitive=cond.case_sensitive,
                    col_map=col_map,
                    overlay=overlay,
                    temp_store=temp_store,
                    track_base_idx=track_base_idx,
                    output_prefix=stage_prefix,
                    cancel=cancel,
                    progress=progress,
                    progress_start=read_hi,
                    progress_end=stage_hi,
                    ooc_threshold_bytes=ooc_threshold_bytes,
                )
            else:
                # stage_kind == "aggregate_mixed": OR/AND combining aggregate + sibling conditions
                compiled_entries: list[_CompiledCondition | None] = [
                    None
                    if c.op in _AGGREGATE_FILTER_OPS
                    else _compile_single_condition(c)
                    for c in stage_conds
                ]
                agg_indices = [
                    i for i, c in enumerate(stage_conds) if c.op in _AGGREGATE_FILTER_OPS
                ]
                local_col_ids: list[str] = []
                seen_lc: set[str] = set()
                for c in stage_conds:
                    if c.op not in _AGGREGATE_FILTER_OPS and c.col_id not in seen_lc:
                        seen_lc.add(c.col_id)
                        local_col_ids.append(c.col_id)
                local_cols = tuple(col_map[cid] for cid in local_col_ids)

                agg_pos_files: dict[int, tuple[Path, int]] = {}
                agg_span = max(1, (stage_hi - stage_lo) * 2 // 3)
                combine_lo = stage_lo + agg_span
                try:
                    for a_ord, c_idx in enumerate(agg_indices):
                        a_cond = stage_conds[c_idx]
                        a_mode: Literal["non_unique", "is_unique"] = (
                            "non_unique" if a_cond.op == "non_unique" else "is_unique"
                        )
                        a_col = col_map[a_cond.col_id]
                        a_lo = stage_lo + (a_ord * agg_span) // max(1, len(agg_indices))
                        a_hi = stage_lo + ((a_ord + 1) * agg_span) // max(1, len(agg_indices))

                        def _pos_key_batches(
                            _path: Path | None = cur_path,
                            _rows: int = cur_rows,
                            _has_base: bool = cur_has_base_idx,
                            _col: ColumnRef = a_col,
                        ) -> Iterator[pl.DataFrame]:
                            pos_offset = 0
                            for ids_chunk, _base_chunk in _iter_candidates(
                                _path, _rows, _has_base
                            ):
                                if cancel is not None:
                                    cancel.raise_if_cancelled()
                                n = int(ids_chunk.size)
                                df = read_columns_as_polars_frame(
                                    (_col,),
                                    ids_chunk,
                                    temp_store,
                                    overlay=overlay,
                                    use_cache=use_batch_cache,
                                )
                                pos_arr = np.arange(
                                    pos_offset, pos_offset + n, dtype=np.uint32
                                )
                                yield df.with_columns(pl.Series("__row_id__", pos_arr))
                                pos_offset += n

                        pos_path, pos_count, _used_ooc = filter_unique_key_batches_hybrid(
                            _pos_key_batches(),
                            col_id=a_cond.col_id,
                            mode=a_mode,
                            case_sensitive=a_cond.case_sensitive,
                            col_map=col_map,
                            overlay=overlay,
                            temp_store=temp_store,
                            track_base_idx=False,
                            output_prefix="agg_mask_pos",
                            cancel=cancel,
                            progress=progress,
                            progress_start=a_lo,
                            progress_end=a_hi,
                            ooc_threshold_bytes=ooc_threshold_bytes,
                        )
                        agg_pos_files[c_idx] = (pos_path, pos_count)

                    cursors = {
                        c_idx: _MonotonePosCursor(p_path, p_cnt, temp_store)
                        for c_idx, (p_path, p_cnt) in agg_pos_files.items()
                    }

                    def _eval_mixed_batch_mask(
                        ids_chunk: np.ndarray,
                        batch_start: int,
                        _local_cols: tuple[ColumnRef, ...] = local_cols,
                        _stage_conds: list[FilterCondition] = stage_conds,
                        _cursors: dict[int, _MonotonePosCursor] = cursors,
                        _compiled: list[_CompiledCondition | None] = compiled_entries,
                    ) -> np.ndarray:
                        n = int(ids_chunk.size)
                        df_local = (
                            read_columns_as_polars_frame(
                                _local_cols,
                                ids_chunk,
                                temp_store,
                                overlay=overlay,
                                use_cache=use_batch_cache,
                            )
                            if _local_cols
                            else None
                        )
                        stage_mask: pl.Series | None = None
                        for c_idx, cond in enumerate(_stage_conds):
                            if c_idx in _cursors:
                                m = _cursors[c_idx].mask_for_range(batch_start, n)
                            else:
                                assert df_local is not None
                                cc = _compiled[c_idx]
                                assert cc is not None
                                if cc.py_regex is None:
                                    m = df_local.select(
                                        _build_filter_expr(
                                            cond, df_local.schema[cond.col_id]
                                        ).alias("_m")
                                    ).get_column("_m")
                                else:
                                    m = _eval_py_regex_mask(
                                        df_local,
                                        cond.col_id,
                                        cc.py_regex[0],
                                        cc.py_regex[1],
                                        cancel,
                                    )
                            if stage_mask is None:
                                stage_mask = m
                            elif cond.combinator == "or":
                                stage_mask = stage_mask | m
                            else:
                                stage_mask = stage_mask & m
                        assert stage_mask is not None
                        return stage_mask.to_numpy().astype(np.bool_, copy=False)

                    if track_base_idx:
                        def _mixed_pair_chunks(
                            _path: Path | None = cur_path,
                            _rows: int = cur_rows,
                            _has_base: bool = cur_has_base_idx,
                            _lo: int = combine_lo,
                            _hi: int = stage_hi,
                        ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
                            processed = 0
                            for ids_chunk, base_chunk in _iter_candidates(
                                _path, _rows, _has_base
                            ):
                                if cancel is not None:
                                    cancel.raise_if_cancelled()
                                assert base_chunk is not None
                                n = int(ids_chunk.size)
                                mask_np = _eval_mixed_batch_mask(ids_chunk, processed)
                                if np.any(mask_np):
                                    yield (
                                        ids_chunk[mask_np].astype(np.uint32, copy=False),
                                        base_chunk[mask_np].astype(np.uint32, copy=False),
                                    )
                                processed += n
                                pct = min(
                                    _hi,
                                    _lo
                                    + int((processed * max(1, _hi - _lo)) // max(_rows, 1)),
                                )
                                progress(
                                    pct,
                                    t(
                                        "engine.operations.filtering_progress",
                                        processed=processed,
                                        total=_rows,
                                    ),
                                )

                        next_path, next_rows = write_view_row_id_chunks_with_base_idx(
                            _mixed_pair_chunks(),
                            temp_store=temp_store,
                            prefix=stage_prefix,
                            cancel=cancel,
                        )
                    else:
                        def _mixed_id_chunks(
                            _path: Path | None = cur_path,
                            _rows: int = cur_rows,
                            _has_base: bool = cur_has_base_idx,
                            _lo: int = combine_lo,
                            _hi: int = stage_hi,
                        ) -> Iterator[np.ndarray]:
                            processed = 0
                            for ids_chunk, _base_chunk in _iter_candidates(
                                _path, _rows, _has_base
                            ):
                                if cancel is not None:
                                    cancel.raise_if_cancelled()
                                n = int(ids_chunk.size)
                                mask_np = _eval_mixed_batch_mask(ids_chunk, processed)
                                if np.any(mask_np):
                                    yield ids_chunk[mask_np].astype(np.uint32, copy=False)
                                processed += n
                                pct = min(
                                    _hi,
                                    _lo
                                    + int((processed * max(1, _hi - _lo)) // max(_rows, 1)),
                                )
                                progress(
                                    pct,
                                    t(
                                        "engine.operations.filtering_progress",
                                        processed=processed,
                                        total=_rows,
                                    ),
                                )

                        next_path, next_rows = _write_row_id_chunks(
                            _mixed_id_chunks(),
                            temp_store=temp_store,
                            prefix=stage_prefix,
                            cancel=cancel,
                        )
                finally:
                    for p_path, _p_cnt in agg_pos_files.values():
                        temp_store.remove_file(p_path)

            if cur_is_temp and cur_path is not None:
                temp_store.remove_file(cur_path)
            cur_path = next_path
            cur_rows = next_rows
            cur_is_temp = True
            cur_has_base_idx = track_base_idx

            if cur_rows == 0 and not is_last:
                # Short-circuit remaining stages on empty intermediate result
                old_scratch = cur_path
                if track_base_idx:
                    cur_path, cur_rows = write_view_row_id_chunks_with_base_idx(
                        (), temp_store=temp_store, prefix=final_prefix, cancel=cancel
                    )
                else:
                    cur_path, cur_rows = _write_row_id_chunks(
                        (), temp_store=temp_store, prefix=final_prefix, cancel=cancel
                    )
                if old_scratch is not None:
                    temp_store.remove_file(old_scratch)
                break

        assert cur_path is not None
        return cur_path, cur_rows
    except BaseException:
        if cur_is_temp and cur_path is not None:
            temp_store.remove_file(cur_path)
        raise


def apply_filters_and_sort_op(
    snapshot: TableSnapshot,
    filters: list[FilterCondition],
    sorts: list[SortSpec],
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    *,
    ooc_threshold_bytes: int | None = None,
    ooc_strategy: Literal["auto", "polars_ooc", "run_merge"] = "auto",
) -> TableSnapshot:
    """Filter and/or sort `snapshot` into a compact `UInt32` `view_row_ids_XXXX.arrow`."""
    col_map = {c.col_id: c for c in snapshot.columns}
    for f in filters:
        if f.col_id not in col_map:
            raise KeyError(f"Unknown filter column id: {f.col_id!r}")
    has_agg_filters = _has_aggregate_filters(filters)
    if has_agg_filters:
        _compile_filter_plan([f for f in filters if f.op not in _AGGREGATE_FILTER_OPS])
        filter_plan = _CompiledFilterPlan(stages=(), all_polars_native=True)
    else:
        filter_plan = _compile_filter_plan(filters)
    for s in sorts:
        if s.col_id not in col_map:
            raise KeyError(f"Unknown sort column id: {s.col_id!r}")

    if not filters and not sorts:
        progress(100, t("engine.operations.filter_sort_reset_done"))
        return replace(
            snapshot,
            description=t("engine.operations.filter_sort_reset_desc"),
            view_row_ids_path=None,
            visible_rows=snapshot.total_rows,
            active_filters=(),
            active_sorts=(),
        )

    # Strict projection pushdown: only read columns referenced by filters or sorts
    ref_col_ids: list[str] = []
    seen_cols: set[str] = set()
    for cid in [f.col_id for f in filters] + [s.col_id for s in sorts]:
        if cid not in seen_cols:
            seen_cols.add(cid)
            ref_col_ids.append(cid)
    ref_cols = tuple(col_map[cid] for cid in ref_col_ids)

    sort_col_ids: list[str] = []
    seen_sort: set[str] = set()
    for s in sorts:
        if s.col_id not in seen_sort:
            seen_sort.add(s.col_id)
            sort_col_ids.append(s.col_id)

    total_rows = snapshot.total_rows
    use_batch_cache = temp_store.memory_mode != "eco"
    progress(0, t("engine.operations.filter_sort_start"))

    if has_agg_filters:
        if not sorts:
            view_path, visible_count = _evaluate_staged_filters_to_row_ids(
                snapshot,
                filters,
                col_map,
                overlay,
                temp_store,
                track_base_idx=(snapshot.base_row_ids_path is not None),
                final_prefix="view_row_ids",
                cancel=cancel,
                progress=progress,
                progress_start=0,
                progress_end=99,
                ooc_threshold_bytes=ooc_threshold_bytes,
            )
        else:
            filtered_path, filtered_count = _evaluate_staged_filters_to_row_ids(
                snapshot,
                filters,
                col_map,
                overlay,
                temp_store,
                track_base_idx=False,
                final_prefix="filter_stage",
                cancel=cancel,
                progress=progress,
                progress_start=0,
                progress_end=55,
                ooc_threshold_bytes=ooc_threshold_bytes,
            )
            try:
                if filtered_count == 0:
                    view_path, visible_count = _write_row_id_chunks(
                        (),
                        temp_store=temp_store,
                        prefix="view_row_ids",
                        cancel=cancel,
                    )
                else:
                    sort_cols = tuple(col_map[cid] for cid in sort_col_ids)

                    def _stream_staged_sort_key_batches() -> Iterator[pl.DataFrame]:
                        processed = 0
                        for chunk in _iter_row_id_chunks(
                            filtered_path, filtered_count, temp_store
                        ):
                            if cancel is not None:
                                cancel.raise_if_cancelled()
                            n = int(chunk.size)
                            df = read_columns_as_polars_frame(
                                sort_cols,
                                chunk,
                                temp_store,
                                overlay=overlay,
                                use_cache=use_batch_cache,
                                row_id_col="__row_id__",
                            )
                            if df.height > 0:
                                yield df.select(["__row_id__", *sort_col_ids])
                            processed += n
                            pct = min(
                                70, 55 + int((processed * 15) // max(filtered_count, 1))
                            )
                            progress(
                                pct,
                                t(
                                    "engine.operations.reading_sort_keys",
                                    processed=processed,
                                    total=filtered_count,
                                ),
                            )

                    view_path, visible_count, _used_ooc = sort_key_batches_hybrid(
                        key_batches=_stream_staged_sort_key_batches(),
                        sorts=sorts,
                        sort_col_ids=sort_col_ids,
                        col_map=col_map,
                        overlay=overlay,
                        temp_store=temp_store,
                        write_row_ids_fn=lambda chunks: _write_row_id_chunks(
                            chunks,
                            temp_store=temp_store,
                            prefix="view_row_ids",
                            cancel=cancel,
                        ),
                        cancel=cancel,
                        progress=progress,
                        ooc_threshold_bytes=ooc_threshold_bytes,
                        ooc_strategy=ooc_strategy,
                    )
            finally:
                temp_store.remove_file(filtered_path)
    elif not sorts:
        # Pure filter path: zero-copy Arrow -> Polars batches, stream surviving UInt32 IDs.
        # When `base_row_ids_path` is set (deleted/inserted rows), also record the exact 0-based
        # unfiltered `base_row_idx` alongside `row_id` so headers & Ctrl+G stay 100% accurate.
        if snapshot.base_row_ids_path is None:
            def _filtered_id_chunks() -> Iterator[np.ndarray]:
                processed = 0
                for chunk in _iter_row_id_chunks(
                    snapshot.base_row_ids_path, total_rows, temp_store
                ):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    n = int(chunk.size)
                    df = read_columns_as_polars_frame(
                        ref_cols,
                        chunk,
                        temp_store,
                        overlay=overlay,
                        use_cache=use_batch_cache,
                        row_id_col="__row_id__",
                    )
                    filtered_ids = _apply_filter_plan(
                        df, filter_plan, cancel=cancel
                    )["__row_id__"].to_numpy()
                    if filtered_ids.size > 0:
                        yield filtered_ids.astype(np.uint32, copy=False)

                    processed += n
                    pct = min(99, int((processed * 100) // max(total_rows, 1)))
                    progress(
                        pct,
                        t(
                            "engine.operations.filtering_progress",
                            processed=processed,
                            total=total_rows,
                        ),
                    )

            view_path, visible_count = _write_row_id_chunks(
                _filtered_id_chunks(),
                temp_store=temp_store,
                prefix="view_row_ids",
                cancel=cancel,
            )
        else:
            def _filtered_id_and_base_idx_chunks() -> Iterator[tuple[np.ndarray, np.ndarray]]:
                processed = 0
                for chunk in _iter_row_id_chunks(
                    snapshot.base_row_ids_path, total_rows, temp_store
                ):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    n = int(chunk.size)
                    df = read_columns_as_polars_frame(
                        ref_cols,
                        chunk,
                        temp_store,
                        overlay=overlay,
                        use_cache=use_batch_cache,
                        row_id_col="__row_id__",
                    ).with_columns(
                        pl.Series(
                            "__base_row_idx__",
                            np.arange(processed, processed + n, dtype=np.uint32),
                        )
                    )
                    filtered_df = _apply_filter_plan(
                        df, filter_plan, cancel=cancel
                    )
                    if filtered_df.height > 0:
                        f_ids = filtered_df["__row_id__"].to_numpy().astype(np.uint32, copy=False)
                        f_base = (
                            filtered_df["__base_row_idx__"]
                            .to_numpy()
                            .astype(np.uint32, copy=False)
                        )
                        yield f_ids, f_base

                    processed += n
                    pct = min(99, int((processed * 100) // max(total_rows, 1)))
                    progress(
                        pct,
                        t(
                            "engine.operations.filtering_progress",
                            processed=processed,
                            total=total_rows,
                        ),
                    )

            view_path, visible_count = write_view_row_id_chunks_with_base_idx(
                _filtered_id_and_base_idx_chunks(),
                temp_store=temp_store,
                prefix="view_row_ids",
                cancel=cancel,
            )
    else:
        # Hybrid RAM-First / Polars-2.2-Out-of-Core Sort (with optional filter)
        def _stream_sort_key_batches() -> Iterator[pl.DataFrame]:
            processed = 0
            for chunk in _iter_row_id_chunks(snapshot.base_row_ids_path, total_rows, temp_store):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                n = int(chunk.size)
                df = read_columns_as_polars_frame(
                    ref_cols,
                    chunk,
                    temp_store,
                    overlay=overlay,
                    use_cache=use_batch_cache,
                    row_id_col="__row_id__",
                )
                if filters:
                    df = _apply_filter_plan(df, filter_plan, cancel=cancel)

                if df.height > 0:
                    yield df.select(["__row_id__", *sort_col_ids])

                processed += n
                pct = min(70, int((processed * 70) // max(total_rows, 1)))
                progress(
                    pct,
                    t("engine.operations.reading_sort_keys", processed=processed, total=total_rows),
                )

        view_path, visible_count, _used_ooc = sort_key_batches_hybrid(
            key_batches=_stream_sort_key_batches(),
            sorts=sorts,
            sort_col_ids=sort_col_ids,
            col_map=col_map,
            overlay=overlay,
            temp_store=temp_store,
            write_row_ids_fn=lambda chunks: _write_row_id_chunks(
                chunks,
                temp_store=temp_store,
                prefix="view_row_ids",
                cancel=cancel,
            ),
            cancel=cancel,
            progress=progress,
            ooc_threshold_bytes=ooc_threshold_bytes,
            ooc_strategy=ooc_strategy,
        )

    parts: list[str] = []
    if filters:
        parts.append(t("engine.operations.desc_filter", count=len(filters)))
    if sorts:
        parts.append(t("engine.operations.desc_sort", count=len(sorts)))
    desc = " & ".join(parts) if parts else t("engine.operations.desc_refresh_view")
    progress(100, t("engine.operations.filter_sort_done", desc=desc, visible=visible_count))

    return replace(
        snapshot,
        description=desc,
        view_row_ids_path=view_path,
        visible_rows=visible_count,
        active_filters=tuple(filters),
        active_sorts=tuple(sorts),
    )


def reconcile_view_after_column_drop(
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> TableSnapshot:
    """Prune `active_filters`/`active_sorts` referencing removed columns and sync view state.

    - If every active filter and sort still references an existing column, returns `snapshot`
      unchanged in O(1).
    - If pruning leaves zero filters and zero sorts, resets `view_row_ids_path=None` and
      `visible_rows=snapshot.total_rows` in O(1) (0 ms I/O).
    - If valid filters or sorts remain on other columns, recomputes `view_row_ids_path` and
      `visible_rows` cleanly while preserving `snapshot.description`.
    """
    valid_ids = {c.col_id for c in snapshot.columns}
    kept_filters = tuple(f for f in snapshot.active_filters if f.col_id in valid_ids)
    kept_sorts = tuple(s for s in snapshot.active_sorts if s.col_id in valid_ids)
    if kept_filters == snapshot.active_filters and kept_sorts == snapshot.active_sorts:
        return snapshot

    if not kept_filters and not kept_sorts:
        return replace(
            snapshot,
            view_row_ids_path=None,
            visible_rows=snapshot.total_rows,
            active_filters=(),
            active_sorts=(),
        )

    rebuilt = apply_filters_and_sort_op(
        snapshot,
        list(kept_filters),
        list(kept_sorts),
        overlay,
        temp_store,
        cancel=cancel,
        progress=progress,
    )
    return replace(rebuilt, description=snapshot.description)


# ---------------------------------------------------------------------------
# 2. distinct_column_sample
# ---------------------------------------------------------------------------


def distinct_column_sample_op(
    snapshot: TableSnapshot,
    col_id: str,
    limit: int,
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    cascade: bool = True,
) -> tuple[list[str], bool]:
    """Collect up to `limit` distinct display strings for `col_id`.

    When `cascade=True` and active filters exist on *other* columns, only rows
    matching those other-column filters are sampled (excluding any filter on
    `col_id` itself so users can re-enable unchecked values in the same column).
    """
    col_map = {c.col_id: c for c in snapshot.columns}
    if col_id not in col_map:
        raise KeyError(f"Unknown column id: {col_id!r}")
    col_ref = col_map[col_id]
    if limit <= 0 or snapshot.total_rows <= 0:
        progress(100, t("engine.common.done"))
        return [], False

    distinct_vals: set[str] = set()
    has_more = False

    def _add_val(val: Any) -> bool:
        nonlocal has_more
        s = "" if val is None else (val if isinstance(val, str) else str(val))
        if s not in distinct_vals:
            if len(distinct_vals) >= limit:
                has_more = True
                return True
            distinct_vals.add(s)
        return False

    other_filters = (
        [f for f in snapshot.active_filters if f.col_id != col_id and f.col_id in col_map]
        if cascade
        else []
    )
    has_self_filter = any(f.col_id == col_id for f in snapshot.active_filters)

    progress(0, t("engine.operations.distinct_start", col=col_ref.name))

    # Case 1: Cascading without a filter on `col_id` itself -> view_row_ids already has exact rows!
    if other_filters and not has_self_filter:
        vis_rows = snapshot.visible_rows
        if vis_rows > 0:
            row_ids_path = (
                snapshot.view_row_ids_path
                if snapshot.view_row_ids_path is not None
                else snapshot.base_row_ids_path
            )
            use_batch_cache = temp_store.memory_mode != "eco"
            # Sorted multi-batch view: physical batch scan via bool mask (avoids O(B^2))
            if (
                snapshot.active_sorts
                and row_ids_path is not None
                and snapshot.physical_row_count > 0
                and vis_rows > BATCH_SIZE
            ):
                phys_count = snapshot.physical_row_count
                vis_phys_mask, vis_ins_set = build_pid_membership(
                    row_ids_path, vis_rows, phys_count, temp_store, cancel=cancel
                )
                num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE
                for b_idx in range(num_batches):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    b_start = b_idx * BATCH_SIZE
                    b_len = min(BATCH_SIZE, phys_count - b_start)
                    sub_mask = vis_phys_mask[b_start : b_start + b_len]
                    if not np.any(sub_mask):
                        continue
                    df = read_columns_as_polars_frame(
                        (col_ref,),
                        range(b_start, b_start + b_len),
                        temp_store,
                        overlay=overlay,
                        use_cache=use_batch_cache,
                    )
                    s_col = df.get_column(col_id)
                    if not np.all(sub_mask):
                        s_col = s_col.filter(pl.Series("_m", sub_mask))
                    for val in s_col.unique().head(limit + 1).to_list():
                        if _add_val(val):
                            break
                    if has_more:
                        break
                    pct = min(99, int(((b_idx + 1) * 100) // max(num_batches, 1)))
                    progress(
                        pct, t("engine.operations.distinct_progress", col=col_ref.name, pct=pct)
                    )
                if not has_more and vis_ins_set:
                    ins_list = sorted(vis_ins_set)
                    for off in range(0, len(ins_list), BATCH_SIZE):
                        if cancel is not None:
                            cancel.raise_if_cancelled()
                        df_i = read_columns_as_polars_frame(
                            (col_ref,),
                            ins_list[off : off + BATCH_SIZE],
                            temp_store,
                            overlay=overlay,
                            use_cache=use_batch_cache,
                        )
                        for val in df_i.get_column(col_id).unique().head(limit + 1).to_list():
                            if _add_val(val):
                                break
                        if has_more:
                            break
            else:
                processed = 0
                for chunk in _iter_row_id_chunks(row_ids_path, vis_rows, temp_store):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    df = read_columns_as_polars_frame(
                        (col_ref,),
                        chunk,
                        temp_store,
                        overlay=overlay,
                        use_cache=use_batch_cache,
                    )
                    for val in df.get_column(col_id).unique().head(limit + 1).to_list():
                        if _add_val(val):
                            break
                    if has_more:
                        break
                    processed += int(chunk.size)
                    pct = min(99, int((processed * 100) // max(vis_rows, 1)))
                    progress(
                        pct, t("engine.operations.distinct_progress", col=col_ref.name, pct=pct)
                    )

    # Case 2: Cascading WITH an active filter on `col_id` -> evaluate `other_filters` in 65k batches
    elif other_filters and has_self_filter:
        if _has_aggregate_filters(other_filters):
            stage_path, stage_rows = _evaluate_staged_filters_to_row_ids(
                snapshot,
                other_filters,
                col_map,
                overlay,
                temp_store,
                track_base_idx=False,
                final_prefix="distinct_stage",
                cancel=cancel,
                progress=progress,
                progress_start=0,
                progress_end=60,
            )
            try:
                processed = 0
                for chunk in _iter_row_id_chunks(stage_path, stage_rows, temp_store):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    df = read_columns_as_polars_frame(
                        (col_ref,),
                        chunk,
                        temp_store,
                        overlay=overlay,
                        use_cache=(temp_store.memory_mode != "eco"),
                    )
                    for val in df.get_column(col_id).unique().head(limit + 1).to_list():
                        if _add_val(val):
                            break
                    if has_more:
                        break
                    processed += int(chunk.size)
                    pct = min(99, 60 + int((processed * 39) // max(stage_rows, 1)))
                    progress(
                        pct, t("engine.operations.distinct_progress", col=col_ref.name, pct=pct)
                    )
            finally:
                temp_store.remove_file(stage_path)
        else:
            other_plan = _compile_filter_plan(other_filters)
            needed_ids: list[str] = [col_id]
            for cond in other_filters:
                if cond.col_id not in needed_ids:
                    needed_ids.append(cond.col_id)
            ref_cols = tuple(col_map[cid] for cid in needed_ids)
            total_rows = snapshot.total_rows
            processed = 0
            for chunk in _iter_row_id_chunks(snapshot.base_row_ids_path, total_rows, temp_store):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                df = read_columns_as_polars_frame(
                    ref_cols,
                    chunk,
                    temp_store,
                    overlay=overlay,
                    use_cache=(temp_store.memory_mode != "eco"),
                )
                matched_series = _apply_filter_plan(
                    df, other_plan, cancel=cancel
                )[col_id]
                for val in matched_series.unique().head(limit + 1).to_list():
                    if _add_val(val):
                        break
                if has_more:
                    break
                processed += int(chunk.size)
                pct = min(99, int((processed * 100) // max(total_rows, 1)))
                progress(pct, t("engine.operations.distinct_progress", col=col_ref.name, pct=pct))

    # Case 3: No other-column filters -> fast vectorized C++ path when base_row_ids is implicit
    elif (
        snapshot.base_row_ids_path is None
        and col_ref.ipc_path is not None
        and not overlay.get(col_id)
    ):
        reader = temp_store.open_reader(col_ref.ipc_path)
        arrow_idx = reader.schema.get_field_index(col_ref.physical_name)
        num_batches = reader.num_record_batches
        if arrow_idx >= 0:
            for b_idx in range(num_batches):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                arr = temp_store.get_column_batch(
                    col_ref.ipc_path,
                    b_idx,
                    col_ref.physical_name,
                    use_cache=(temp_store.memory_mode != "eco"),
                )
                if arr.null_count > 0 and _add_val(None):
                    break
                uniq_arr = pc.unique(arr)
                if len(uniq_arr) > limit + 1:
                    uniq_arr = uniq_arr.slice(0, limit + 1)
                for val in uniq_arr.to_pylist():
                    if _add_val(val):
                        break
                if has_more:
                    break
                pct = min(99, int(((b_idx + 1) * 100) // max(num_batches, 1)))
                progress(pct, t("engine.operations.distinct_progress", col=col_ref.name, pct=pct))
        else:
            _add_val(None)
    else:
        total_rows = snapshot.total_rows
        processed = 0
        for chunk in _iter_row_id_chunks(snapshot.base_row_ids_path, total_rows, temp_store):
            if cancel is not None:
                cancel.raise_if_cancelled()
            df = read_columns_as_polars_frame(
                (col_ref,),
                chunk,
                temp_store,
                overlay=overlay,
                use_cache=(temp_store.memory_mode != "eco"),
            )
            for val in df.get_column(col_id).unique().head(limit + 1).to_list():
                if _add_val(val):
                    break
            if has_more:
                break
            processed += int(chunk.size)
            pct = min(99, int((processed * 100) // max(total_rows, 1)))
            progress(pct, t("engine.operations.distinct_progress", col=col_ref.name, pct=pct))

    progress(100, t("engine.operations.distinct_done", count=len(distinct_vals)))
    return sorted(distinct_vals), has_more


# ---------------------------------------------------------------------------
# 3. find_next & replace_all
# ---------------------------------------------------------------------------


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
    clipped: list[tuple[int, int, set[int]]] = []
    for sl, cids in selection_blocks:
        start = max(0, 0 if sl.start is None else int(sl.start))
        stop = min(n_vis, n_vis if sl.stop is None else int(sl.stop))
        idxs = {col_index[cid][0] for cid in cids if cid in col_index}
        if start < stop and idxs:
            clipped.append((start, stop, idxs))
    if not clipped:
        return []
    bounds = sorted({b for s, e, _ in clipped for b in (s, e)})
    segments: list[tuple[int, int, list[tuple[int, ColumnRef]]]] = []
    for lo, hi in zip(bounds, bounds[1:], strict=False):
        cols: set[int] = set()
        for s, e, idxs in clipped:
            if s <= lo and hi <= e:
                cols |= idxs
        if not cols:
            continue
        ordered = [(i, snapshot.columns[i]) for i in sorted(cols)]
        if segments and segments[-1][1] == lo and [i for i, _ in segments[-1][2]] == [
            i for i, _ in ordered
        ]:
            segments[-1] = (segments[-1][0], hi, ordered)
        else:
            segments.append((lo, hi, ordered))
    return segments


def _expand_polars_replacement(match: re.Match[str], template: str) -> str:
    """Expand `$1` / `${1}` / `${name}` / `$$` like Polars/Rust regex replacement templates."""

    def _sub(m: re.Match[str]) -> str:
        tok = m.group(1) or m.group(2) or m.group(3)
        if m.group(0) == "$$":
            return "$"
        try:
            return match.group(int(tok) if tok.isdigit() else tok) or ""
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
            if s.dtype == pl.Boolean and case_sensitive:
                as_str = (
                    pl.DataFrame({"_v": s})
                    .select(
                        pl.when(pl.col("_v"))
                        .then(pl.lit("True"))
                        .when(~pl.col("_v"))
                        .then(pl.lit("False"))
                        .otherwise(None)
                        .alias("_v")
                    )
                    .to_series()
                )
            elif s.dtype == pl.String:
                as_str = s
            else:
                as_str = s.cast(pl.String, strict=False)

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


def _arrow_to_string_series_with_batch_edits(
    arr: pa.Array | None,
    expected_rows: int,
    physical_name: str,
    batch_edits: list[tuple[int, Any]] | None,
) -> pl.Series:
    """Convert an Arrow column batch to `pl.String` and scatter pre-bucketed batch edits."""
    if arr is None:
        str_series = pl.repeat(None, expected_rows, dtype=pl.String, eager=True).alias(
            physical_name
        )
    else:
        if len(arr) > expected_rows:
            arr = arr.slice(0, expected_rows)
        s = pl.from_arrow(arr)
        if not isinstance(s, pl.Series):
            s = pl.Series(physical_name, arr.to_pylist())
        str_series = s.cast(pl.String, strict=False).alias(physical_name)
        if len(str_series) < expected_rows:
            pad = pl.repeat(None, expected_rows - len(str_series), dtype=pl.String, eager=True)
            str_series = pl.concat([str_series, pad], rechunk=False).alias(physical_name)

    if batch_edits:
        offs: list[int] = []
        vals: list[str | None] = []
        for off, val in batch_edits:
            if 0 <= off < expected_rows:
                offs.append(off)
                vals.append(None if val is None else (val if isinstance(val, str) else str(val)))
        if offs:
            str_series = str_series.clone().scatter(
                offs, pl.Series(physical_name, vals, dtype=pl.String)
            )
    return str_series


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
            prev_s = _arrow_to_string_series_with_batch_edits(
                prev_arr, prev_expected, physical_name, edits_by_batch.get(prev_b)
            )
            out_arr = prev_s.to_arrow().cast(pa.string())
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
        live_phys_mask, live_inserted_set = _build_pid_membership(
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
                if cnt > 0:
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
                schemas = [pa.schema([pa.field(pn, pa.string())]) for pn in phys_names]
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
                        str_series = _arrow_to_string_series_with_batch_edits(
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
                                if cnt > 0:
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
                                cnt_here = (
                                    int(counts_s.filter(sub_live_s).sum() or 0)
                                    if sub_live_s is not None
                                    else raw_cnt
                                )
                                replaced = (
                                    str_series.str.replace_all(
                                        polars_pattern,
                                        eff_polars_replacement,
                                        literal=polars_literal,
                                    )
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
                            out_arr = replaced.to_arrow().cast(pa.string())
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
            cur_overlay = cur_overlay.with_edits(inserted_updates_by_col)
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
                schemas = [pa.schema([pa.field(pn, pa.string())]) for pn in phys_names]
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

                        str_series = _arrow_to_string_series_with_batch_edits(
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
                            out_arr = out_series.to_arrow().cast(pa.string())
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
                cur_overlay = cur_overlay.with_edits(inserted_updates_by_cid)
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


# ---------------------------------------------------------------------------
# 4. compute_selection_stats
# ---------------------------------------------------------------------------


def _polars_accumulate_series(
    s: pl.Series,
) -> tuple[int, int, int, float, float | None, float | None]:
    """Vectorized GIL-free Polars stats over a single 65k Series.

    Returns `(cell_count, non_empty_count, numeric_count, sum_val, min_val, max_val)`.
    Matches `_try_parse_float` semantics (including German decimal commas and thousands dots).
    """
    n = s.len()
    if n == 0:
        return (0, 0, 0, 0.0, None, None)

    if s.dtype == pl.Null:
        return (n, 0, 0, 0.0, None, None)

    if s.dtype == pl.Boolean:
        return (n, n - s.null_count(), 0, 0.0, None, None)

    if s.dtype.is_numeric():
        non_empty = n - s.null_count()
        f = s.cast(pl.Float64, strict=False)
        finite = f.filter(f.is_finite())
        cnt = finite.len()
        if cnt == 0:
            return (n, non_empty, 0, 0.0, None, None)
        return (
            n,
            non_empty,
            cnt,
            float(finite.sum()),
            float(finite.min()),  # type: ignore[arg-type]
            float(finite.max()),  # type: ignore[arg-type]
        )

    str_s = s if s.dtype == pl.String else s.cast(pl.String)
    stripped = str_s.str.strip_chars()
    ne_mask = stripped.is_not_null() & (stripped != "")
    non_empty = int(ne_mask.sum())
    if non_empty == 0:
        return (n, 0, 0, 0.0, None, None)

    ne = stripped.filter(ne_mask)
    f_direct = ne.cast(pl.Float64, strict=False)

    # Fast check: only run German decimal normalization on values that failed direct float cast
    # and actually contain a comma.
    comma_mask = f_direct.is_null() & ne.str.contains(",", literal=True)
    if comma_mask.any():
        cand = ne.filter(comma_mask)
        has_dot = cand.str.contains(".", literal=True)
        de_single = (
            (~has_dot)
            & (cand.str.count_matches(",", literal=True) == 1)
        )
        de_thousands = has_dot & cand.str.contains(r"\.[^,]*,[^.]*$", literal=False)
        de_df = pl.DataFrame({"c": cand, "s": de_single, "t": de_thousands})
        de_nums = (
            de_df.select(
                pl.when(pl.col("t"))
                .then(
                    pl.col("c")
                    .str.replace_all(".", "", literal=True)
                    .str.replace(",", ".", literal=True)
                )
                .when(pl.col("s"))
                .then(pl.col("c").str.replace(",", ".", literal=True))
                .otherwise(None)
                .cast(pl.Float64, strict=False)
                .alias("v")
            )
            .get_column("v")
        )
        direct_finite = f_direct.filter(f_direct.is_finite())
        de_finite = de_nums.filter(de_nums.is_finite())
        cnt = direct_finite.len() + de_finite.len()
        if cnt == 0:
            return (n, non_empty, 0, 0.0, None, None)
        sum_val = 0.0
        min_val: float | None = None
        max_val: float | None = None
        if direct_finite.len() > 0:
            sum_val += float(direct_finite.sum())
            min_val = float(direct_finite.min())  # type: ignore[arg-type]
            max_val = float(direct_finite.max())  # type: ignore[arg-type]
        if de_finite.len() > 0:
            sum_val += float(de_finite.sum())
            d_min = float(de_finite.min())  # type: ignore[arg-type]
            d_max = float(de_finite.max())  # type: ignore[arg-type]
            min_val = d_min if min_val is None else min(min_val, d_min)
            max_val = d_max if max_val is None else max(max_val, d_max)
        return (n, non_empty, cnt, sum_val, min_val, max_val)

    finite = f_direct.filter(f_direct.is_finite())
    cnt = finite.len()
    if cnt == 0:
        return (n, non_empty, 0, 0.0, None, None)
    return (
        n,
        non_empty,
        cnt,
        float(finite.sum()),
        float(finite.min()),  # type: ignore[arg-type]
        float(finite.max()),  # type: ignore[arg-type]
    )


def _polars_accumulate_arrow_array(
    arr: pa.Array,
) -> tuple[int, int, int, float, float | None, float | None]:
    """Zero-copy Arrow -> Polars stats aggregation for a single 65k batch."""
    n = len(arr)
    if n == 0:
        return (0, 0, 0, 0.0, None, None)
    s = pl.from_arrow(arr)
    if not isinstance(s, pl.Series):
        return (n, 0, 0, 0.0, None, None)
    return _polars_accumulate_series(s)


def compute_selection_stats_op(
    snapshot: TableSnapshot,
    row_ranges: list[slice],
    col_ids: list[str],
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> SelectionStats:
    """Compute Count, Non-Empty, Numeric Count, Sum, Avg, Min, Max across selected ranges.

    Uses zero-copy GIL-free Polars aggregation per 65k Arrow batch on contiguous ranges.
    """
    if not row_ranges or not col_ids or snapshot.visible_rows <= 0:
        return SelectionStats(cell_count=0, non_empty_count=0, numeric_count=0)

    col_map = {c.col_id: c for c in snapshot.columns}
    target_cols = tuple(col_map[cid] for cid in col_ids if cid in col_map)
    if not target_cols:
        return SelectionStats(cell_count=0, non_empty_count=0, numeric_count=0)

    # Normalize & merge slices
    intervals: list[tuple[int, int]] = []
    extra_indices: list[int] = []
    for sl in row_ranges:
        start, stop, step = sl.indices(snapshot.visible_rows)
        if step == 1:
            if start < stop:
                intervals.append((start, stop))
        else:
            extra_indices.extend(range(start, stop, step))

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

    row_ids_path = (
        snapshot.view_row_ids_path
        if snapshot.view_row_ids_path is not None
        else snapshot.base_row_ids_path
    )

    total_rows_work = sum(e - s for s, e in merged_intervals) + len(extra_indices)
    total_cell_work = max(1, total_rows_work * len(target_cols))
    done_cells = 0

    cell_count = 0
    non_empty_count = 0
    numeric_count = 0
    sum_val = 0.0
    min_val: float | None = None
    max_val: float | None = None

    def _merge_partial(
        c_cnt: int, ne_cnt: int, n_cnt: int, s_val: float, mn: float | None, mx: float | None
    ) -> None:
        nonlocal cell_count, non_empty_count, numeric_count, sum_val, min_val, max_val
        cell_count += c_cnt
        non_empty_count += ne_cnt
        if n_cnt > 0:
            numeric_count += n_cnt
            sum_val += s_val
            if mn is not None:
                min_val = mn if min_val is None else min(min_val, mn)
            if mx is not None:
                max_val = mx if max_val is None else max(max_val, mx)

    def _accumulate_frame(cols: Sequence[ColumnRef], phys_ids: Sequence[int] | np.ndarray) -> None:
        df = read_columns_as_polars_frame(
            cols,
            phys_ids,
            temp_store,
            overlay=overlay,
            use_cache=(temp_store.memory_mode != "eco"),
        )
        for col in cols:
            s = df.get_column(col.col_id)
            if len(s) == 0:
                continue
            _merge_partial(*_polars_accumulate_series(s))

    # Pre-index overlay physical row IDs per column for O(1) batch-dirty checks
    dirty_batches_by_col: dict[str, set[int]] = {}
    for col in target_cols:
        col_ov = overlay.get(col.col_id)
        if col_ov:
            dirty_batches_by_col[col.col_id] = {pid // BATCH_SIZE for pid in col_ov}

    # Fast vectorized Polars path when rows are identity-mapped (no active filter/sort/deletes)
    if row_ids_path is None:
        use_batch_cache = temp_store.memory_mode != "eco"
        null_cols: list[ColumnRef] = []
        by_ipc_path: dict[Path, list[ColumnRef]] = {}
        for col in target_cols:
            if col.ipc_path is None:
                null_cols.append(col)
            else:
                by_ipc_path.setdefault(col.ipc_path, []).append(col)

        if null_cols:
            for start, stop in merged_intervals:
                span = stop - start
                for col in null_cols:
                    if dirty_batches_by_col.get(col.col_id):
                        pos = start
                        while pos < stop:
                            if cancel is not None:
                                cancel.raise_if_cancelled()
                            take = min(BATCH_SIZE, stop - pos)
                            _accumulate_frame([col], range(pos, pos + take))
                            pos += take
                            done_cells += take
                            pct = min(99, int((done_cells * 100) // total_cell_work))
                            progress(pct, t("engine.operations.stats_progress", pct=pct))
                    else:
                        cell_count += span
                        done_cells += span
                        pct = min(99, int((done_cells * 100) // total_cell_work))
                        progress(pct, t("engine.operations.stats_progress", pct=pct))

        for ipc_path, file_cols in by_ipc_path.items():
            reader = temp_store.open_reader(ipc_path)
            num_batches = reader.num_record_batches
            schema = reader.schema
            col_meta = [
                (
                    col,
                    schema.get_field_index(col.physical_name),
                    dirty_batches_by_col.get(col.col_id),
                )
                for col in file_cols
            ]

            for start, stop in merged_intervals:
                pos = start
                while pos < stop:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    b_idx = pos // BATCH_SIZE
                    b_off = pos % BATCH_SIZE
                    take = min(BATCH_SIZE - b_off, stop - pos)

                    clean_cols: list[ColumnRef] = []
                    fallback_cols: list[ColumnRef] = []
                    for col, arrow_idx, dirty_batches in col_meta:
                        if (
                            arrow_idx >= 0
                            and b_idx < num_batches
                            and (dirty_batches is None or b_idx not in dirty_batches)
                        ):
                            clean_cols.append(col)
                        else:
                            fallback_cols.append(col)

                    if clean_cols:
                        batch_arrays = temp_store.get_columns_batch(
                            ipc_path,
                            b_idx,
                            [c.physical_name for c in clean_cols],
                            use_cache=use_batch_cache,
                        )
                        for arr in batch_arrays:
                            if b_off > 0 or take < len(arr):
                                arr = arr.slice(b_off, min(take, max(0, len(arr) - b_off)))
                            _merge_partial(*_polars_accumulate_arrow_array(arr))
                            if len(arr) < take:
                                cell_count += take - len(arr)

                    if fallback_cols:
                        _accumulate_frame(fallback_cols, range(pos, pos + take))

                    pos += take
                    done_cells += take * len(file_cols)
                    pct = min(99, int((done_cells * 100) // total_cell_work))
                    progress(pct, t("engine.operations.stats_progress", pct=pct))
    else:
        use_batch_cache = temp_store.memory_mode != "eco"
        phys_count = snapshot.physical_row_count
        # Sorted or multi-batch non-identity views: scan in physical batch order via bool mask
        if phys_count > 0 and (bool(snapshot.active_sorts) or total_rows_work > BATCH_SIZE):
            sel_phys_mask = np.zeros(phys_count, dtype=np.bool_)
            sel_ins_pids: list[int] = []
            ins_bit = np.uint32(INSERTED_ROW_BIT)
            phys_lim = np.uint32(phys_count)

            for start, stop in merged_intervals:
                pos = start
                while pos < stop:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    take = min(BATCH_SIZE, stop - pos)
                    pids_arr = read_row_ids_slice_numpy(
                        row_ids_path, pos, take, temp_store, use_cache=use_batch_cache
                    )
                    ins_sel = pids_arr >= ins_bit
                    if np.any(ins_sel):
                        sel_ins_pids.extend(int(x) for x in pids_arr[ins_sel].tolist())
                        p_arr = pids_arr[~ins_sel]
                    else:
                        p_arr = pids_arr
                    if p_arr.size > 0:
                        valid = p_arr[p_arr < phys_lim]
                        if valid.size > 0:
                            sel_phys_mask[valid] = True
                    pos += take

            if extra_indices:
                for off in range(0, len(extra_indices), BATCH_SIZE):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    chunk_vrows = extra_indices[off : off + BATCH_SIZE]
                    pids_arr = np.asarray(
                        resolve_visual_rows(snapshot, chunk_vrows, temp_store), dtype=np.uint32
                    )
                    ins_sel = pids_arr >= ins_bit
                    if np.any(ins_sel):
                        sel_ins_pids.extend(int(x) for x in pids_arr[ins_sel].tolist())
                        p_arr = pids_arr[~ins_sel]
                    else:
                        p_arr = pids_arr
                    if p_arr.size > 0:
                        valid = p_arr[p_arr < phys_lim]
                        if valid.size > 0:
                            sel_phys_mask[valid] = True
                extra_indices = []  # already absorbed into sel_phys_mask / sel_ins_pids

            null_cols = [c for c in target_cols if c.ipc_path is None]
            by_ipc_path_s: dict[Path, list[ColumnRef]] = {}
            for col in target_cols:
                if col.ipc_path is not None:
                    by_ipc_path_s.setdefault(col.ipc_path, []).append(col)

            num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE
            if null_cols:
                total_phys_hits = int(np.count_nonzero(sel_phys_mask))
                for col in null_cols:
                    if dirty_batches_by_col.get(col.col_id):
                        for b_idx in range(num_batches):
                            if cancel is not None:
                                cancel.raise_if_cancelled()
                            b_start = b_idx * BATCH_SIZE
                            b_len = min(BATCH_SIZE, phys_count - b_start)
                            sub_m = sel_phys_mask[b_start : b_start + b_len]
                            hit_offs = np.flatnonzero(sub_m)
                            if hit_offs.size == 0:
                                continue
                            _accumulate_frame([col], b_start + hit_offs)
                            done_cells += int(hit_offs.size)
                            pct = min(99, int((done_cells * 100) // total_cell_work))
                            progress(pct, t("engine.operations.stats_progress", pct=pct))
                    else:
                        cell_count += total_phys_hits
                        done_cells += total_phys_hits
                        pct = min(99, int((done_cells * 100) // total_cell_work))
                        progress(pct, t("engine.operations.stats_progress", pct=pct))

            for ipc_path, file_cols in by_ipc_path_s.items():
                reader = temp_store.open_reader(ipc_path)
                file_batches = reader.num_record_batches
                schema = reader.schema
                col_meta = [
                    (
                        col,
                        schema.get_field_index(col.physical_name),
                        dirty_batches_by_col.get(col.col_id),
                    )
                    for col in file_cols
                ]
                for b_idx in range(num_batches):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    b_start = b_idx * BATCH_SIZE
                    b_len = min(BATCH_SIZE, phys_count - b_start)
                    sub_m = sel_phys_mask[b_start : b_start + b_len]
                    hits = int(np.count_nonzero(sub_m))
                    if hits == 0:
                        continue
                    full_b = hits == b_len
                    clean_cols_s: list[ColumnRef] = []
                    fallback_cols_s: list[ColumnRef] = []
                    for col, arrow_idx, dirty_batches in col_meta:
                        if (
                            arrow_idx >= 0
                            and b_idx < file_batches
                            and (dirty_batches is None or b_idx not in dirty_batches)
                        ):
                            clean_cols_s.append(col)
                        else:
                            fallback_cols_s.append(col)

                    if clean_cols_s:
                        batch_arrays = temp_store.get_columns_batch(
                            ipc_path,
                            b_idx,
                            [c.physical_name for c in clean_cols_s],
                            use_cache=use_batch_cache,
                        )
                        pa_mask = None if full_b else pa.array(sub_m)
                        for col_c, arr in zip(clean_cols_s, batch_arrays, strict=True):
                            if len(arr) > b_len:
                                arr = arr.slice(0, b_len)
                            if len(arr) == b_len:
                                target_arr = arr if full_b else pc.filter(arr, pa_mask)
                                _merge_partial(*_polars_accumulate_arrow_array(target_arr))
                            else:
                                hit_pids = b_start + np.flatnonzero(sub_m)
                                _accumulate_frame([col_c], hit_pids)
                    if fallback_cols_s:
                        fb_pids: Sequence[int] | np.ndarray = (
                            range(b_start, b_start + b_len)
                            if full_b
                            else (b_start + np.flatnonzero(sub_m))
                        )
                        _accumulate_frame(fallback_cols_s, fb_pids)

                    done_cells += hits * len(file_cols)
                    pct = min(99, int((done_cells * 100) // total_cell_work))
                    progress(pct, t("engine.operations.stats_progress", pct=pct))

            if sel_ins_pids:
                for off in range(0, len(sel_ins_pids), BATCH_SIZE):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    chunk_ins = sel_ins_pids[off : off + BATCH_SIZE]
                    _accumulate_frame(target_cols, chunk_ins)
                    done_cells += len(chunk_ins) * len(target_cols)
                    pct = min(99, int((done_cells * 100) // total_cell_work))
                    progress(pct, t("engine.operations.stats_progress", pct=pct))
        else:
            for start, stop in merged_intervals:
                pos = start
                while pos < stop:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    take = min(BATCH_SIZE, stop - pos)
                    pids_arr = read_row_ids_slice_numpy(
                        row_ids_path, pos, take, temp_store, use_cache=use_batch_cache
                    )
                    _accumulate_frame(target_cols, pids_arr)
                    pos += take
                    done_cells += take * len(target_cols)
                    pct = min(99, int((done_cells * 100) // total_cell_work))
                    progress(pct, t("engine.operations.stats_progress", pct=pct))

    if extra_indices:
        for off in range(0, len(extra_indices), BATCH_SIZE):
            if cancel is not None:
                cancel.raise_if_cancelled()
            chunk_vrows = extra_indices[off : off + BATCH_SIZE]
            if row_ids_path is not None:
                pids: Sequence[int] = resolve_visual_rows(snapshot, chunk_vrows, temp_store)
            else:
                pids = chunk_vrows
            _accumulate_frame(target_cols, pids)
            done_cells += len(chunk_vrows) * len(target_cols)
            pct = min(99, int((done_cells * 100) // total_cell_work))
            progress(pct, t("engine.operations.stats_progress", pct=pct))

    if numeric_count == 0:
        return SelectionStats(
            cell_count=cell_count,
            non_empty_count=non_empty_count,
            numeric_count=0,
        )

    return SelectionStats(
        cell_count=cell_count,
        non_empty_count=non_empty_count,
        numeric_count=numeric_count,
        sum_val=sum_val,
        avg_val=sum_val / numeric_count,
        min_val=min_val,
        max_val=max_val,
    )


# ---------------------------------------------------------------------------
# Phase 5: Mass Operations (Delete Filtered, Every N-th, Dedup, Text, Split)
# ---------------------------------------------------------------------------


def _filter_chunk_by_membership(
    chunk: np.ndarray,
    phys_mask: np.ndarray,
    inserted_set: set[int],
    keep_matches: bool,
) -> np.ndarray:
    """Keep or exclude entries in `chunk` based on `(phys_mask, inserted_set)`."""
    n = int(chunk.size)
    if n == 0:
        return chunk
    in_set = np.zeros(n, dtype=np.bool_)
    base_mask = chunk < INSERTED_ROW_BIT
    if np.any(base_mask) and phys_mask.size > 0:
        base_positions = np.flatnonzero(base_mask)
        base_ids = chunk[base_positions]
        valid = base_ids < phys_mask.size
        if np.any(valid):
            in_set[base_positions[valid]] = phys_mask[base_ids[valid]]
    if inserted_set and not np.all(base_mask):
        ins_positions = np.flatnonzero(~base_mask)
        for pos in ins_positions:
            if int(chunk[pos]) in inserted_set:
                in_set[pos] = True
    keep = in_set if keep_matches else ~in_set
    if np.all(keep):
        return chunk
    return chunk[keep]


def delete_filtered_rows_op(
    snapshot: TableSnapshot,
    keep_instead_of_delete: bool,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> TableSnapshot:
    """Delete visible filtered rows (or keep only visible rows) via pure UInt32 row masks."""
    if not snapshot.active_filters or snapshot.view_row_ids_path is None:
        return snapshot

    progress(0, t("engine.operations.row_index_start"))
    view_mask, view_inserted = _build_pid_membership(
        snapshot.view_row_ids_path,
        snapshot.visible_rows,
        snapshot.physical_row_count,
        temp_store,
        cancel=cancel,
    )

    total_base = snapshot.total_rows

    def _surviving_chunks() -> Iterator[np.ndarray]:
        processed = 0
        for chunk in _iter_row_id_chunks(snapshot.base_row_ids_path, total_base, temp_store):
            if cancel is not None:
                cancel.raise_if_cancelled()
            filtered = _filter_chunk_by_membership(
                chunk,
                view_mask,
                view_inserted,
                keep_matches=keep_instead_of_delete,
            )
            if filtered.size > 0:
                yield filtered
            processed += int(chunk.size)
            pct = min(99, int((processed * 100) // max(total_base, 1)))
            progress(pct, t("engine.operations.row_index_progress", pct=pct))

    new_base_path, surviving_count = _write_row_id_chunks(
        _surviving_chunks(),
        temp_store=temp_store,
        prefix="rows",
        cancel=cancel,
    )
    removed = total_base - surviving_count
    desc = (
        t("engine.operations.keep_filtered_desc", removed=removed)
        if keep_instead_of_delete
        else t("engine.operations.delete_filtered_desc", removed=removed)
    )
    progress(100, t("engine.operations.rows_removed_done", count=removed))
    return replace(
        snapshot,
        description=desc,
        base_row_ids_path=new_base_path,
        total_rows=surviving_count,
        view_row_ids_path=None,
        visible_rows=surviving_count,
        active_filters=(),
        active_sorts=(),
    )


def delete_every_nth_row_op(
    snapshot: TableSnapshot,
    n: int,
    offset: int,
    on_visible_only: bool,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> TableSnapshot:
    """Delete every n-th row (`n >= 2`) starting at 0-based `offset` via UInt32 masking."""
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    if offset < 0:
        raise ValueError(f"offset must be >= 0, got {offset}")

    progress(0, t("engine.operations.delete_nth_start", n=n))

    def _keep_mask_for_range(start_idx: int, length: int) -> np.ndarray:
        indices = np.arange(start_idx, start_idx + length, dtype=np.int64)
        delete_mask = (indices >= offset) & (((indices - offset) % n) == 0)
        return ~delete_mask

    if on_visible_only and snapshot.view_row_ids_path is not None:
        del_phys_mask = np.zeros(max(snapshot.physical_row_count, 0), dtype=np.bool_)
        del_inserted: set[int] = set()
        n_vis = snapshot.visible_rows
        track_base_idx = is_filtered_unsorted(snapshot)

        if track_base_idx:
            view_src_path = snapshot.view_row_ids_path

            def _new_view_chunks_with_base() -> Iterator[tuple[np.ndarray, np.ndarray]]:
                pos = 0
                deleted_so_far = 0
                for chunk, base_chunk in iter_view_row_id_and_base_idx_chunks(
                    view_src_path, temp_store
                ):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    sz = int(chunk.size)
                    keep = _keep_mask_for_range(pos, sz)
                    del_m = ~keep
                    d_here = int(np.count_nonzero(del_m))
                    if d_here > 0:
                        removed_ids = chunk[del_m]
                        base_m = removed_ids < INSERTED_ROW_BIT
                        if np.any(base_m) and del_phys_mask.size > 0:
                            b_ids = removed_ids[base_m]
                            del_phys_mask[b_ids[b_ids < del_phys_mask.size]] = True
                        if not np.all(base_m):
                            del_inserted.update(int(x) for x in removed_ids[~base_m].tolist())
                    if np.any(keep):
                        del_prefix = np.cumsum(del_m, dtype=np.uint32) + np.uint32(deleted_so_far)
                        kept_b = base_chunk[keep]
                        shift = del_prefix[keep]
                        adj_b = np.where(kept_b >= shift, kept_b - shift, np.uint32(0)).astype(
                            np.uint32, copy=False
                        )
                        yield chunk[keep], adj_b
                    deleted_so_far += d_here
                    pos += sz
                    pct = min(50, int((pos * 50) // max(n_vis, 1)))
                    progress(pct, t("engine.operations.update_view_progress", pct=pct))

            new_view_path, new_visible = write_view_row_id_chunks_with_base_idx(
                _new_view_chunks_with_base(),
                temp_store=temp_store,
                prefix="view_row_ids",
                cancel=cancel,
            )
        else:
            def _new_view_chunks() -> Iterator[np.ndarray]:
                pos = 0
                for chunk in _iter_row_id_chunks(snapshot.view_row_ids_path, n_vis, temp_store):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    sz = int(chunk.size)
                    keep = _keep_mask_for_range(pos, sz)
                    if not np.all(keep):
                        removed_ids = chunk[~keep]
                        base_m = removed_ids < INSERTED_ROW_BIT
                        if np.any(base_m) and del_phys_mask.size > 0:
                            b_ids = removed_ids[base_m]
                            del_phys_mask[b_ids[b_ids < del_phys_mask.size]] = True
                        if not np.all(base_m):
                            del_inserted.update(int(x) for x in removed_ids[~base_m].tolist())
                    if np.any(keep):
                        yield chunk[keep]
                    pos += sz
                    pct = min(50, int((pos * 50) // max(n_vis, 1)))
                    progress(pct, t("engine.operations.update_view_progress", pct=pct))

            new_view_path, new_visible = _write_row_id_chunks(
                _new_view_chunks(),
                temp_store=temp_store,
                prefix="view_row_ids",
                cancel=cancel,
            )
        if new_visible == n_vis:
            temp_store.remove_file(new_view_path)
            return snapshot

        total_base = snapshot.total_rows

        def _filtered_base_chunks() -> Iterator[np.ndarray]:
            pos = 0
            for chunk in _iter_row_id_chunks(snapshot.base_row_ids_path, total_base, temp_store):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                kept = _filter_chunk_by_membership(
                    chunk, del_phys_mask, del_inserted, keep_matches=False
                )
                if kept.size > 0:
                    yield kept
                pos += int(chunk.size)
                pct = 50 + min(49, int((pos * 49) // max(total_base, 1)))
                progress(pct, t("engine.operations.update_row_index_progress", pct=pct))

        try:
            new_base_path, new_total = _write_row_id_chunks(
                _filtered_base_chunks(),
                temp_store=temp_store,
                prefix="rows",
                cancel=cancel,
            )
        except BaseException:
            temp_store.remove_file(new_view_path)
            raise

        removed_cnt = total_base - new_total
        progress(100, t("engine.operations.rows_deleted_done", count=removed_cnt))
        return replace(
            snapshot,
            description=t("engine.operations.delete_nth_desc", n=n, removed=removed_cnt),
            base_row_ids_path=new_base_path,
            total_rows=new_total,
            view_row_ids_path=new_view_path,
            visible_rows=new_visible,
        )

    # Apply directly to base_row_ids
    total_base = snapshot.total_rows
    del_phys_mask = np.zeros(max(snapshot.physical_row_count, 0), dtype=np.bool_)
    del_inserted = set()
    has_view = snapshot.view_row_ids_path is not None

    def _new_base_chunks() -> Iterator[np.ndarray]:
        pos = 0
        for chunk in _iter_row_id_chunks(snapshot.base_row_ids_path, total_base, temp_store):
            if cancel is not None:
                cancel.raise_if_cancelled()
            sz = int(chunk.size)
            keep = _keep_mask_for_range(pos, sz)
            if has_view and not np.all(keep):
                removed_ids = chunk[~keep]
                base_m = removed_ids < INSERTED_ROW_BIT
                if np.any(base_m) and del_phys_mask.size > 0:
                    b_ids = removed_ids[base_m]
                    del_phys_mask[b_ids[b_ids < del_phys_mask.size]] = True
                if not np.all(base_m):
                    del_inserted.update(int(x) for x in removed_ids[~base_m].tolist())
            if np.any(keep):
                yield chunk[keep]
            pos += sz
            scale = 80 if has_view else 100
            cap = 80 if has_view else 99
            pct = min(cap, int((pos * scale) // max(total_base, 1)))
            progress(pct, t("engine.operations.delete_nth_progress", n=n, pct=pct))

    new_base_path, new_total = _write_row_id_chunks(
        _new_base_chunks(),
        temp_store=temp_store,
        prefix="rows",
        cancel=cancel,
    )
    if new_total == total_base:
        temp_store.remove_file(new_base_path)
        return snapshot

    synced_view_path: Path | None = None
    new_visible = new_total
    if has_view and snapshot.view_row_ids_path is not None:
        if is_filtered_unsorted(snapshot):
            view_src_path_all = snapshot.view_row_ids_path

            def _sync_view_chunks_with_base() -> Iterator[tuple[np.ndarray, np.ndarray]]:
                for chunk, base_chunk in iter_view_row_id_and_base_idx_chunks(
                    view_src_path_all, temp_store
                ):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    # Membership check for deleted rows
                    keep_m = np.ones(chunk.size, dtype=np.bool_)
                    base_ids_m = chunk < INSERTED_ROW_BIT
                    if np.any(base_ids_m) and del_phys_mask.size > 0:
                        b_vals = chunk[base_ids_m]
                        in_b = b_vals < del_phys_mask.size
                        del_hits = np.zeros(b_vals.size, dtype=np.bool_)
                        if np.any(in_b):
                            del_hits[in_b] = del_phys_mask[b_vals[in_b]]
                        keep_m[base_ids_m] = ~del_hits
                    if del_inserted and not np.all(base_ids_m):
                        ins_vals = chunk[~base_ids_m]
                        ins_arr = np.fromiter(
                            del_inserted, dtype=np.uint32, count=len(del_inserted)
                        )
                        keep_m[~base_ids_m] = ~np.isin(ins_vals, ins_arr)
                    if np.any(keep_m):
                        kept_ids = chunk[keep_m]
                        kept_b = base_chunk[keep_m].astype(np.int64, copy=False)
                        deleted_before = np.where(
                            kept_b >= offset, ((kept_b - offset) // n) + 1, 0
                        )
                        new_b = np.maximum(0, kept_b - deleted_before).astype(np.uint32)
                        yield kept_ids, new_b

            try:
                synced_view_path, new_visible = write_view_row_id_chunks_with_base_idx(
                    _sync_view_chunks_with_base(),
                    temp_store=temp_store,
                    prefix="view_row_ids",
                    cancel=cancel,
                )
            except BaseException:
                temp_store.remove_file(new_base_path)
                raise
        else:
            def _sync_view_chunks() -> Iterator[np.ndarray]:
                for chunk in _iter_row_id_chunks(
                    snapshot.view_row_ids_path, snapshot.visible_rows, temp_store
                ):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    kept = _filter_chunk_by_membership(
                        chunk, del_phys_mask, del_inserted, keep_matches=False
                    )
                    if kept.size > 0:
                        yield kept

            try:
                synced_view_path, new_visible = _write_row_id_chunks(
                    _sync_view_chunks(),
                    temp_store=temp_store,
                    prefix="view_row_ids",
                    cancel=cancel,
                )
            except BaseException:
                temp_store.remove_file(new_base_path)
                raise

    removed_cnt = total_base - new_total
    progress(100, t("engine.operations.rows_deleted_done", count=removed_cnt))
    return replace(
        snapshot,
        description=t("engine.operations.delete_nth_desc", n=n, removed=removed_cnt),
        base_row_ids_path=new_base_path,
        total_rows=new_total,
        view_row_ids_path=synced_view_path,
        visible_rows=new_visible,
    )


def deduplicate_op(
    snapshot: TableSnapshot,
    subset_col_ids: list[str],
    keep: Literal["first", "last"],
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    *,
    ooc_threshold_bytes: int | None = None,
) -> tuple[TableSnapshot, int]:
    """Remove duplicate rows by `subset_col_ids` via hybrid RAM-First / Polars 2.2 OOC."""
    col_map = {c.col_id: c for c in snapshot.columns}
    target_ids = subset_col_ids if subset_col_ids else [c.col_id for c in snapshot.columns]
    for cid in target_ids:
        if cid not in col_map:
            raise KeyError(f"Unknown column id: {cid!r}")
    if not target_ids or snapshot.total_rows <= 1:
        return snapshot, 0

    dedup_cols = tuple(col_map[cid] for cid in target_ids)
    total_base = snapshot.total_rows
    use_batch_cache = temp_store.memory_mode != "eco"
    progress(0, t("engine.operations.dedup_start"))

    def _stream_dedup_key_batches() -> Iterator[pl.DataFrame]:
        processed = 0
        for chunk in _iter_row_id_chunks(snapshot.base_row_ids_path, total_base, temp_store):
            if cancel is not None:
                cancel.raise_if_cancelled()
            yield read_columns_as_polars_frame(
                dedup_cols,
                chunk,
                temp_store,
                overlay=overlay,
                use_cache=use_batch_cache,
                row_id_col="__row_id__",
            )
            processed += int(chunk.size)
            pct = min(70, int((processed * 70) // max(total_base, 1)))
            progress(
                pct,
                t("engine.operations.dedup_read_keys", processed=processed, total=total_base),
            )

    new_base_path, written_base, _used_ooc = deduplicate_key_batches_hybrid(
        key_batches=_stream_dedup_key_batches(),
        target_ids=target_ids,
        keep=keep,
        total_base=total_base,
        col_map=col_map,
        overlay=overlay,
        temp_store=temp_store,
        write_row_ids_fn=lambda chunks: _write_row_id_chunks(
            chunks,
            temp_store=temp_store,
            prefix="rows",
            cancel=cancel,
        ),
        cancel=cancel,
        progress=progress,
        ooc_threshold_bytes=ooc_threshold_bytes,
    )

    removed_count = total_base - written_base
    if new_base_path is None or removed_count == 0:
        progress(100, t("engine.operations.dedup_none"))
        return snapshot, 0

    new_view_path: Path | None = None
    new_visible = written_base
    if snapshot.view_row_ids_path is not None:
        if is_filtered_unsorted(snapshot):
            view_mask, view_inserted = _build_pid_membership(
                snapshot.view_row_ids_path,
                snapshot.visible_rows,
                snapshot.physical_row_count,
                temp_store,
                cancel=cancel,
            )

            def _sync_view_with_base() -> Iterator[tuple[np.ndarray, np.ndarray]]:
                base_pos = 0
                for chunk in _iter_row_id_chunks(new_base_path, written_base, temp_store):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    sz = int(chunk.size)
                    keep_m = np.zeros(sz, dtype=np.bool_)
                    base_ids_m = chunk < INSERTED_ROW_BIT
                    if np.any(base_ids_m) and view_mask.size > 0:
                        b_vals = chunk[base_ids_m]
                        in_b = b_vals < view_mask.size
                        hits = np.zeros(b_vals.size, dtype=np.bool_)
                        if np.any(in_b):
                            hits[in_b] = view_mask[b_vals[in_b]]
                        keep_m[base_ids_m] = hits
                    if view_inserted and not np.all(base_ids_m):
                        ins_vals = chunk[~base_ids_m]
                        ins_arr = np.fromiter(
                            view_inserted, dtype=np.uint32, count=len(view_inserted)
                        )
                        keep_m[~base_ids_m] = np.isin(ins_vals, ins_arr)
                    if np.any(keep_m):
                        b_indices = np.arange(base_pos, base_pos + sz, dtype=np.uint32)[keep_m]
                        yield chunk[keep_m], b_indices
                    base_pos += sz

            try:
                new_view_path, new_visible = write_view_row_id_chunks_with_base_idx(
                    _sync_view_with_base(),
                    temp_store=temp_store,
                    prefix="view_row_ids",
                    cancel=cancel,
                )
            except BaseException:
                temp_store.remove_file(new_base_path)
                raise
        else:
            surv_mask, surv_inserted = _build_pid_membership(
                new_base_path, written_base, snapshot.physical_row_count, temp_store, cancel=cancel
            )

            def _sync_view() -> Iterator[np.ndarray]:
                for chunk in _iter_row_id_chunks(
                    snapshot.view_row_ids_path, snapshot.visible_rows, temp_store
                ):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    kept = _filter_chunk_by_membership(
                        chunk, surv_mask, surv_inserted, keep_matches=True
                    )
                    if kept.size > 0:
                        yield kept

            try:
                new_view_path, new_visible = _write_row_id_chunks(
                    _sync_view(),
                    temp_store=temp_store,
                    prefix="view_row_ids",
                    cancel=cancel,
                )
            except BaseException:
                temp_store.remove_file(new_base_path)
                raise

    progress(100, t("engine.operations.dedup_done", count=removed_count))
    new_snap = replace(
        snapshot,
        description=t("engine.operations.dedup_desc", removed=removed_count),
        base_row_ids_path=new_base_path,
        total_rows=written_base,
        view_row_ids_path=new_view_path,
        visible_rows=new_visible,
    )
    return new_snap, removed_count


def _apply_polars_text_transform(series: pl.Series, mode: TextTransformMode) -> pl.Series:
    if mode == "trim":
        return series.str.strip_chars()
    if mode == "upper":
        return series.str.to_uppercase()
    if mode == "lower":
        return series.str.to_lowercase()
    if mode == "title":
        return series.str.to_titlecase()
    raise ValueError(f"Unsupported text transform mode: {mode!r}")


def _apply_python_text_transform(text: str, mode: TextTransformMode) -> str:
    if mode == "trim":
        return text.strip()
    if mode == "upper":
        return text.upper()
    if mode == "lower":
        return text.lower()
    if mode == "title":
        return text.title()
    raise ValueError(f"Unsupported text transform mode: {mode!r}")


def transform_text_op(
    snapshot: TableSnapshot,
    col_ids: list[str],
    mode: TextTransformMode,
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> tuple[tuple[ColumnRef, ...], EditOverlay]:
    """Stream target columns through Polars string transforms (batch-outer grouped by IPC file)."""
    if mode not in ("trim", "upper", "lower", "title"):
        raise ValueError(f"Unsupported text transform mode: {mode!r}")
    col_map = {c.col_id: c for c in snapshot.columns}
    for cid in col_ids:
        if cid not in col_map:
            raise KeyError(f"Unknown column id: {cid!r}")
    target_set = set(col_ids)
    if not target_set:
        return snapshot.columns, overlay

    phys_count = snapshot.physical_row_count
    num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE if phys_count > 0 else 0
    use_batch_cache = temp_store.memory_mode != "eco"

    updated_cols = list(snapshot.columns)
    cur_overlay = overlay
    target_entries: list[tuple[int, ColumnRef]] = [
        (idx, c) for idx, c in enumerate(snapshot.columns) if c.col_id in target_set
    ]
    total_col_batches = max(len(target_entries) * max(num_batches, 1), 1)
    done_col_batches = 0

    progress(0, t("engine.operations.text_transform_start", mode=mode))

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
                text = val if isinstance(val, str) else str(val)
                ins_upd[pid] = _apply_python_text_transform(text, mode)
        edits_by_col_batch[col.col_id] = eb
        if ins_upd:
            inserted_updates_by_col[col.col_id] = ins_upd

    created_sidecars: list[Path] = []
    open_writers: list[ManagedIpcWriter] = []
    try:
        if phys_count > 0:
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
                schemas = [pa.schema([pa.field(pn, pa.string())]) for pn in phys_names]
                sidecar_paths = [
                    temp_store.next_path(prefix="sidecar", suffix=".arrow") for _ in range(n_g)
                ]
                writers: list[ManagedIpcWriter] = []
                for sc_p, sc_schema in zip(sidecar_paths, schemas, strict=True):
                    w = temp_store.create_writer(sc_p, sc_schema)
                    writers.append(w)
                    open_writers.append(w)
                    created_sidecars.append(sc_p)

                for b_idx in range(num_batches):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    expected_rows = min(BATCH_SIZE, phys_count - b_idx * BATCH_SIZE)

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
                        b_edits = edits_by_col_batch[col.col_id].get(b_idx)
                        if batch_arrs[g_i] is None and not b_edits:
                            out_arr: pa.Array = pa.nulls(expected_rows, type=pa.string())
                        else:
                            str_series = _arrow_to_string_series_with_batch_edits(
                                batch_arrs[g_i], expected_rows, pn, b_edits
                            )
                            transformed = _apply_polars_text_transform(str_series, mode)
                            out_arr = transformed.to_arrow().cast(pa.string())
                        writers[g_i].write_batch(
                            pa.RecordBatch.from_arrays([out_arr], schema=schemas[g_i])
                        )
                        done_col_batches += 1

                    overall_pct = min(99, int((done_col_batches * 100) // total_col_batches))
                    progress(
                        overall_pct,
                        t(
                            "engine.operations.text_transform_col",
                            col=g_entries[-1][1].name,
                            pct=overall_pct,
                        ),
                    )

                for g_i, (col_idx, col) in enumerate(g_entries):
                    w = writers[g_i]
                    w.close()
                    open_writers.remove(w)
                    updated_cols[col_idx] = replace(
                        col,
                        ipc_path=sidecar_paths[g_i],
                        physical_name=phys_names[g_i],
                        dtype=pl.String(),
                    )
                    cur_overlay = cur_overlay.without_physical_edits(col.col_id, phys_count)

        if inserted_updates_by_col:
            cur_overlay = cur_overlay.with_edits(inserted_updates_by_col)
    except BaseException:
        for w in open_writers:
            try:
                w.abort()
            except Exception:
                pass
        for p in created_sidecars:
            temp_store.remove_file(p)
        raise

    progress(100, t("engine.operations.text_transform_done"))
    return tuple(updated_cols), cur_overlay


def split_text_to_columns_op(
    snapshot: TableSnapshot,
    col_id: str,
    delimiter: str,
    max_splits: int,
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    trim_whitespace: bool = False,
) -> tuple[tuple[ColumnRef, ...], EditOverlay]:
    """Split `col_id` by `delimiter` into sidecar columns inserted right of `col_id`."""
    if not delimiter:
        raise ValueError("Delimiter must not be empty.")
    col_idx = next((i for i, c in enumerate(snapshot.columns) if c.col_id == col_id), -1)
    if col_idx < 0:
        raise KeyError(f"Unknown column id: {col_id!r}")

    src_col_ref = snapshot.columns[col_idx]
    phys_count = snapshot.physical_row_count
    num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE if phys_count > 0 else 0

    col_edits = overlay.get(col_id) or {}
    edits_by_batch: dict[int, list[tuple[int, Any]]] = {}
    inserted_vals: dict[int, str] = {}
    for pid, val in col_edits.items():
        if 0 <= pid < phys_count:
            b_idx = pid // BATCH_SIZE
            b_off = pid % BATCH_SIZE
            bucket = edits_by_batch.get(b_idx)
            if bucket is None:
                edits_by_batch[b_idx] = [(b_off, val)]
            else:
                bucket.append((b_off, val))
        elif pid >= INSERTED_ROW_BIT and val is not None:
            inserted_vals[pid] = val if isinstance(val, str) else str(val)

    src_reader = (
        temp_store.open_reader(src_col_ref.ipc_path)
        if src_col_ref.ipc_path is not None
        else None
    )
    src_arrow_idx = (
        src_reader.schema.get_field_index(src_col_ref.physical_name)
        if src_reader is not None
        else -1
    )

    def _read_str_batch(b_idx: int) -> pl.Series:
        expected_rows = min(BATCH_SIZE, phys_count - b_idx * BATCH_SIZE)
        batch_edits = edits_by_batch.get(b_idx)
        use_batch_cache = temp_store.memory_mode != "eco"
        if (
            src_reader is not None
            and src_col_ref.ipc_path is not None
            and src_arrow_idx >= 0
            and b_idx < src_reader.num_record_batches
            and not batch_edits
        ):
            src_col = temp_store.get_column_batch(
                src_col_ref.ipc_path,
                b_idx,
                src_col_ref.physical_name,
                use_cache=use_batch_cache,
            )
            if len(src_col) > expected_rows:
                src_col = src_col.slice(0, expected_rows)
            if len(src_col) == expected_rows:
                s = pl.from_arrow(src_col)
                if not isinstance(s, pl.Series):
                    s = pl.Series("src", src_col.to_pylist())
                return s.cast(pl.String, strict=False)
        return read_columns_as_polars_frame(
            (src_col_ref,),
            range(b_idx * BATCH_SIZE, b_idx * BATCH_SIZE + expected_rows),
            temp_store,
            overlay=overlay,
            use_cache=use_batch_cache,
        )[src_col_ref.col_id].cast(pl.String, strict=False)

    progress(0, t("engine.operations.split_analyze", col=src_col_ref.name))

    # Determine number of output columns
    if max_splits > 0:
        num_parts = max_splits + 1
    else:
        max_delims = 0
        for b_idx in range(num_batches):
            if cancel is not None:
                cancel.raise_if_cancelled()
            s = _read_str_batch(b_idx)
            batch_max = s.str.count_matches(delimiter, literal=True).max()
            if isinstance(batch_max, (int, float)) and int(batch_max) > max_delims:
                max_delims = int(batch_max)
            pct = min(30, int(((b_idx + 1) * 30) // max(num_batches, 1)))
            progress(pct, t("engine.operations.split_count_cols", pct=pct))
        for txt in inserted_vals.values():
            cnt = txt.count(delimiter)
            if cnt > max_delims:
                max_delims = cnt
        num_parts = max(1, min(max_delims + 1, 256))

    new_col_ids = [f"col_{uuid.uuid4().hex[:12]}" for _ in range(num_parts)]
    field_names = [f"split_{i}" for i in range(num_parts)]
    sidecar_path: Path | None = None

    if phys_count > 0:
        schema = pa.schema([pa.field(fname, pa.string()) for fname in field_names])
        sidecar_path = temp_store.next_path(prefix="sidecar", suffix=".arrow")
        with temp_store.create_writer(sidecar_path, schema) as writer:
            for b_idx in range(num_batches):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                s = _read_str_batch(b_idx)
                split_struct = s.str.splitn(delimiter, num_parts)
                struct_df = split_struct.struct.unnest()
                arrays: list[pa.Array] = []
                for part_i in range(num_parts):
                    field_col = f"field_{part_i}"
                    if field_col in struct_df.columns:
                        part_s = struct_df[field_col].cast(pl.String)
                        if trim_whitespace:
                            part_s = part_s.str.strip_chars()
                        arr = part_s.to_arrow().cast(pa.string())
                    else:
                        arr = pa.array([None] * len(s), type=pa.string())
                    arrays.append(arr)
                writer.write_batch(pa.RecordBatch.from_arrays(arrays, schema=schema))
                pct = 30 + min(69, int(((b_idx + 1) * 69) // max(num_batches, 1)))
                progress(
                    pct, t("engine.operations.split_col_progress", col=src_col_ref.name, pct=pct)
                )

    # Also split any synthetic inserted rows into the new columns' overlay
    cur_overlay = overlay
    if inserted_vals:
        new_ov_edits: dict[str, dict[int, Any]] = {cid: {} for cid in new_col_ids}
        for pid, txt in inserted_vals.items():
            parts = txt.split(delimiter, num_parts - 1)
            for i, part in enumerate(parts):
                new_ov_edits[new_col_ids[i]][pid] = part.strip() if trim_whitespace else part
        cur_overlay = cur_overlay.with_edits(new_ov_edits)

    new_col_refs = [
        ColumnRef(
            col_id=new_col_ids[i],
            name=f"{src_col_ref.name}_{i + 1}",
            ipc_path=sidecar_path,
            physical_name=field_names[i],
            dtype=pl.String(),
        )
        for i in range(num_parts)
    ]

    cols = list(snapshot.columns)
    cols[col_idx + 1 : col_idx + 1] = new_col_refs
    progress(100, t("engine.operations.split_done", count=num_parts))
    return tuple(cols), cur_overlay
