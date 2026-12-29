"""Out-of-core filtering, sorting, and distinct-sample table operations.

Internal domain module re-exported by `csv_editor.engine.operations`.
No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import pyarrow.compute as pc

from csv_editor.engine._arrow_utils import (
    INT64_MAX,
    INT64_MIN,
    MAX_SAFE_FLOAT_INT,
    build_pid_membership,
    iter_row_id_chunks,
    iter_view_row_id_and_base_idx_chunks,
    polars_col_to_display_str_expr,
    try_parse_float,
    write_row_id_chunks,
    write_view_row_id_chunks_with_base_idx,
)
from csv_editor.engine._out_of_core import (
    filter_unique_key_batches_hybrid,
    sort_key_batches_hybrid,
)
from csv_editor.engine.exporter import (
    read_columns_as_polars_frame,
)
from csv_editor.engine.numbers import (
    build_parse_float_expr,
    parse_int_scalar,
)
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    CancelToken,
    ColumnRef,
    FilterCondition,
    ProgressCallback,
    SortSpec,
    TableSnapshot,
    noop_progress,
)
from csv_editor.i18n import t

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


def _numeric_expr(col_name: str, dtype: pl.DataType) -> pl.Expr:
    """Produce a Float64 Polars expression for numeric comparisons, tolerating German decimals."""
    col = pl.col(col_name)
    if dtype in (pl.Int64, pl.Float64):
        return col.cast(pl.Float64, strict=False)
    return build_parse_float_expr(col)


def _parse_int64_bound(raw: Any) -> tuple[int, bool] | None:
    """Parse a numeric filter threshold into `(int_floor, has_positive_frac)` without >2^53 loss.

    Returns `(n, False)` when `raw` represents exact integer `n`, or `(floor(f), True)`
    when `raw` represents a finite non-integral float `f` (so `n < f < n + 1`).
    """
    iv = parse_int_scalar(raw)
    if iv is not None:
        return (iv, False)
    if isinstance(raw, (str, Decimal)):
        s = str(raw).strip().replace("\u00a0", "").replace("\u202f", "")
        if s:
            from csv_editor.engine.numbers import normalize_numeric_string

            cand = s if isinstance(raw, Decimal) else normalize_numeric_string(s, "auto")
            if cand is not None:
                try:
                    d = Decimal(cand)
                    if d.is_finite():
                        if d.adjusted() > 20:
                            return (
                                (INT64_MIN - 1, False) if d < 0 else (INT64_MAX + 1, False)
                            )
                        if d > Decimal(INT64_MAX) + 1:
                            return (INT64_MAX + 1, False)
                        if d < Decimal(INT64_MIN) - 1:
                            return (INT64_MIN - 1, False)
                        fl_d = int(d.to_integral_value(rounding="ROUND_FLOOR"))
                        return (fl_d, d > fl_d)
                except (InvalidOperation, ValueError, OverflowError):
                    pass
    fv = try_parse_float(raw)
    if fv is None or not math.isfinite(fv):
        return None
    if abs(fv) >= float(MAX_SAFE_FLOAT_INT):
        return (int(fv), False)
    fl = math.floor(fv)
    return (fl, fv > float(fl))


def _int64_cmp_expr(col: pl.Expr, op: str, raw_v1: Any, raw_v2: Any = None) -> pl.Expr:
    """Build an exact `Int64` comparison expression preserving full 64-bit precision (> 2^53)."""
    b1 = _parse_int64_bound(raw_v1)
    if b1 is None:
        return pl.lit(False)
    n1, frac1 = b1

    def _ge_expr(lo: int) -> pl.Expr:
        if lo <= INT64_MIN:
            return col.is_not_null()
        if lo > INT64_MAX:
            return pl.lit(False)
        return (col >= lo).fill_null(False)

    def _le_expr(hi: int) -> pl.Expr:
        if hi >= INT64_MAX:
            return col.is_not_null()
        if hi < INT64_MIN:
            return pl.lit(False)
        return (col <= hi).fill_null(False)

    if op == "gt":
        # col > n1 + frac1  <=>  col >= n1 + 1
        return _ge_expr(n1 + 1)
    if op == "gte":
        # col >= n1 + frac1  <=>  col >= (n1 + 1 if frac1 else n1)
        return _ge_expr(n1 + 1 if frac1 else n1)
    if op == "lt":
        # col < n1 + frac1  <=>  col <= (n1 if frac1 else n1 - 1)
        return _le_expr(n1 if frac1 else n1 - 1)
    if op == "lte":
        # col <= n1 + frac1  <=>  col <= n1
        return _le_expr(n1)

    # op == "between"
    b2 = _parse_int64_bound(raw_v2)
    if b2 is None:
        return pl.lit(False)
    n2, frac2 = b2
    if (n1, 1 if frac1 else 0) <= (n2, 1 if frac2 else 0):
        lo_n, lo_frac = n1, frac1
        hi_n = n2
    else:
        lo_n, lo_frac = n2, frac2
        hi_n = n1
    eff_lo = lo_n + 1 if lo_frac else lo_n
    if eff_lo > hi_n:
        return pl.lit(False)
    return _ge_expr(eff_lo) & _le_expr(hi_n)


def _build_filter_expr(cond: FilterCondition, dtype: pl.DataType) -> pl.Expr:
    """Translate a `FilterCondition` into a vectorized Polars boolean expression."""
    col = pl.col(cond.col_id)
    as_str = polars_col_to_display_str_expr(col, dtype)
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
        if dtype == pl.Int64:
            return _int64_cmp_expr(col, op, cond.value, cond.value2)
        num_col = _numeric_expr(cond.col_id, dtype)
        v1 = try_parse_float(cond.value)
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
        v2 = try_parse_float(cond.value2)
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
            num_val = try_parse_float(cond.value)
            if num_val is not None:
                return (col.cast(pl.Float64, strict=False) == num_val).fill_null(False)
        return haystack == cmp_needle
    if op == "not_equals":
        if dtype == pl.Int64:
            iv = parse_int_scalar(cond.value)
            if iv is not None:
                return (col != iv).fill_null(True)
        if dtype in (pl.Int64, pl.Float64):
            num_val = try_parse_float(cond.value)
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
            iter_row_id_chunks(path, total_count, temp_store)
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
            for ids_chunk in iter_row_id_chunks(path, n_rows, temp_store):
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

                    next_path, next_rows = write_row_id_chunks(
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

                        next_path, next_rows = write_row_id_chunks(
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
                    cur_path, cur_rows = write_row_id_chunks(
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
    sort_fn: Callable[..., tuple[Path, int, bool]] | None = None,
) -> TableSnapshot:
    """Filter and/or sort `snapshot` into a compact `UInt32` `view_row_ids_XXXX.arrow`."""
    effective_sort_fn = sort_fn if sort_fn is not None else sort_key_batches_hybrid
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
                    view_path, visible_count = write_row_id_chunks(
                        (),
                        temp_store=temp_store,
                        prefix="view_row_ids",
                        cancel=cancel,
                    )
                else:
                    sort_cols = tuple(col_map[cid] for cid in sort_col_ids)

                    def _stream_staged_sort_key_batches() -> Iterator[pl.DataFrame]:
                        processed = 0
                        for chunk in iter_row_id_chunks(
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

                    view_path, visible_count, _used_ooc = effective_sort_fn(
                        key_batches=_stream_staged_sort_key_batches(),
                        sorts=sorts,
                        sort_col_ids=sort_col_ids,
                        col_map=col_map,
                        overlay=overlay,
                        temp_store=temp_store,
                        write_row_ids_fn=lambda chunks: write_row_id_chunks(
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
                for chunk in iter_row_id_chunks(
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

            view_path, visible_count = write_row_id_chunks(
                _filtered_id_chunks(),
                temp_store=temp_store,
                prefix="view_row_ids",
                cancel=cancel,
            )
        else:
            def _filtered_id_and_base_idx_chunks() -> Iterator[tuple[np.ndarray, np.ndarray]]:
                processed = 0
                for chunk in iter_row_id_chunks(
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
            for chunk in iter_row_id_chunks(snapshot.base_row_ids_path, total_rows, temp_store):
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

        view_path, visible_count, _used_ooc = effective_sort_fn(
            key_batches=_stream_sort_key_batches(),
            sorts=sorts,
            sort_col_ids=sort_col_ids,
            col_map=col_map,
            overlay=overlay,
            temp_store=temp_store,
            write_row_ids_fn=lambda chunks: write_row_id_chunks(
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
                for chunk in iter_row_id_chunks(row_ids_path, vis_rows, temp_store):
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
                for chunk in iter_row_id_chunks(stage_path, stage_rows, temp_store):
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
            for chunk in iter_row_id_chunks(snapshot.base_row_ids_path, total_rows, temp_store):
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
        for chunk in iter_row_id_chunks(snapshot.base_row_ids_path, total_rows, temp_store):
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
