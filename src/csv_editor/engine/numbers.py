"""Vectorized out-of-core numeric parsing, coercion, and column type conversion.

100% Qt-free engine module operating strictly on 65,536-row batches via `TempStore`.
Supports switching columns between `Text` (`pl.String` — alphabetical sort) and
`Number` (`pl.Int64` / `pl.Float64` — numeric sort), handling both international dot
decimals (`1234.56`, `1,234.56`) and German comma decimals (`12,50`, `1.234,56`).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc

from csv_editor.engine._arrow_utils import MAX_SAFE_FLOAT_INT, build_pid_membership
from csv_editor.engine.exporter import read_columns_for_physical_ids, read_row_ids_slice
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import ManagedIpcWriter, TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    INSERTED_ROW_BIT,
    CancelToken,
    ColumnRef,
    ColumnTargetType,
    ColumnTypeConversionConfig,
    DecimalSeparatorMode,
    ProgressCallback,
    TableSnapshot,
    UnparsableNumberPolicy,
    noop_progress,
)
from csv_editor.i18n import t

INT64_MIN: int = -(1 << 63)
INT64_MAX: int = (1 << 63) - 1
_INT_STR_RE = re.compile(r"^[+-]?\d+$")
_INTEGRAL_DEC_RE = re.compile(r"^([+-]?\d+)\.0+$")
_DE_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3})+(?:,\d+)?$")
_US_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_DE_DEC_ONLY_RE = re.compile(r"^[+-]?\d+,(?:\d{1,2}|\d{4,})$")
_US_DEC_ONLY_RE = re.compile(r"^[+-]?\d+\.(?:\d{1,2}|\d{4,})$")
_DE_MULTI_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3}){2,}$")
_US_MULTI_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3}){2,}$")
_AMBIG_COMMA_3_RE = re.compile(r"^[+-]?[1-9]\d{0,2},\d{3}$")
_AMBIG_DOT_3_RE = re.compile(r"^[+-]?[1-9]\d{0,2}\.\d{3}$")


def detect_column_decimal_separator(
    samples: Sequence[Any],
    requested: DecimalSeparatorMode = "auto",
) -> DecimalSeparatorMode:
    """Resolve column-wide decimal vs. thousands separator to prevent factor-1,000 corruption."""
    if requested != "auto":
        return requested

    de_votes = 0
    us_votes = 0
    ambig_comma = 0
    ambig_dot = 0
    zero_comma = 0
    zero_dot = 0

    for val in samples:
        if val is None or isinstance(val, (bool, int, float)):
            continue
        s = str(val).strip().replace("\u00a0", "").replace("\u202f", "")
        if not s or "_" in s:
            continue
        if "," in s and "." in s:
            if s.rfind(",") > s.rfind(".") and _DE_THOUSANDS_RE.match(s):
                de_votes += 3
            elif s.rfind(".") > s.rfind(",") and _US_THOUSANDS_RE.match(s):
                us_votes += 3
        elif "," in s:
            if _US_MULTI_THOUSANDS_RE.match(s):
                us_votes += 3
            elif _DE_DEC_ONLY_RE.match(s):
                de_votes += 2
            elif _AMBIG_COMMA_3_RE.match(s):
                ambig_comma += 1
            elif s.startswith(("0,", "+0,", "-0,")):
                zero_comma += 2
        elif "." in s:
            if _DE_MULTI_THOUSANDS_RE.match(s):
                de_votes += 3
            elif _US_DEC_ONLY_RE.match(s):
                us_votes += 2
            elif _AMBIG_DOT_3_RE.match(s):
                ambig_dot += 1
            elif s.startswith(("0.", "+0.", "-0.")):
                zero_dot += 2

    de_score = de_votes + zero_comma
    us_score = us_votes + zero_dot
    if de_score > 0 and us_score > 0:
        # When ambiguous 3-digit thousands tokens (e.g. "1.234") are present alongside an isolated
        # opposite-locale outlier (e.g. "0.5"), lock to the dominant locale to prevent factor-1,000
        # corruption; when no ambiguous 3-digit tokens exist, stay in "auto" so mixed columns parse.
        if ambig_dot > 0 and (de_score + ambig_dot) >= 2 * us_score:
            return "comma"
        if ambig_comma > 0 and (us_score + ambig_comma) >= 2 * de_score:
            return "dot"
        return "auto"
    if de_score > 0:
        return "comma"
    if us_score > 0:
        return "dot"
    if ambig_comma > 0 and de_score == 0 and ambig_dot == 0:
        return "dot"
    return "auto"

COLUMN_TARGET_TYPE_OPTIONS: tuple[tuple[str, ColumnTargetType], ...] = (
    ("Zahl — Automatisch (Ganz- oder Dezimalzahl)", "number"),
    ("Dezimalzahl (Float64 — Punkt & Komma)", "float"),
    ("Ganzzahl (Int64)", "integer"),
    ("Text (String — alphabetische Sortierung)", "text"),
)


def get_column_target_type_options() -> tuple[tuple[str, ColumnTargetType], ...]:
    """Return localized `(label, ColumnTargetType)` choices for column type conversion."""
    return (
        (t("engine.numbers.target_types.number"), "number"),
        (t("engine.numbers.target_types.float"), "float"),
        (t("engine.numbers.target_types.integer"), "integer"),
        (t("engine.numbers.target_types.text"), "text"),
    )


DECIMAL_SEPARATOR_OPTIONS: tuple[tuple[str, DecimalSeparatorMode], ...] = (
    ("Automatisch (12.50 & 12,50 / 1.234,56)", "auto"),
    ("Komma — Deutsch (1.234,56)", "comma"),
    ("Punkt — International (1,234.56)", "dot"),
)


def get_decimal_separator_options() -> tuple[tuple[str, DecimalSeparatorMode], ...]:
    """Return localized `(label, DecimalSeparatorMode)` choices for numeric parsing."""
    return (
        (t("engine.numbers.decimal_separators.auto"), "auto"),
        (t("engine.numbers.decimal_separators.comma"), "comma"),
        (t("engine.numbers.decimal_separators.dot"), "dot"),
    )


# ---------------------------------------------------------------------------
# Scalar Numeric Parsing & EditOverlay Type Coercion
# ---------------------------------------------------------------------------


def _normalize_numeric_string(
    s: str,
    decimal_separator: DecimalSeparatorMode = "auto",
) -> str | None:
    """Normalize a cleaned numeric string to canonical ASCII dot-decimal form, or None."""
    if not s or "_" in s:
        return None
    if _INT_STR_RE.match(s):
        return s

    if decimal_separator == "comma":
        if "." in s and not _DE_THOUSANDS_RE.match(s):
            return None
        return s.replace(".", "").replace(",", ".")

    if decimal_separator == "dot":
        if "," in s and not _US_THOUSANDS_RE.match(s):
            return None
        return s.replace(",", "")

    # "auto": accept dot decimals, single comma decimals, and unambiguous thousands separators
    if "," not in s:
        return s

    if "." in s:
        if s.rfind(",") > s.rfind(".") and _DE_THOUSANDS_RE.match(s):
            return s.replace(".", "").replace(",", ".")
        if s.rfind(".") > s.rfind(",") and _US_THOUSANDS_RE.match(s):
            return s.replace(",", "")
        return None
    if s.count(",") == 1:
        return s.replace(",", ".")
    if _US_THOUSANDS_RE.match(s):
        return s.replace(",", "")
    return None


normalize_numeric_string = _normalize_numeric_string


def parse_number_scalar(
    value: Any,
    decimal_separator: DecimalSeparatorMode = "auto",
    *,
    allow_large_int_as_float: bool = False,
) -> int | float | None:
    """Parse a Python scalar or numeric string into `int` or `float`, or `None`."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        if INT64_MIN <= value <= INT64_MAX:
            return value
        if not allow_large_int_as_float:
            return None
        try:
            fv = float(value)
        except OverflowError:
            return None
        return fv if math.isfinite(fv) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if not isinstance(value, str):
        return None

    s = value.strip().replace("\u00a0", "").replace("\u202f", "")
    cand = _normalize_numeric_string(s, decimal_separator)
    if cand is None:
        return None

    if _INT_STR_RE.match(cand):
        try:
            iv = int(cand)
        except (ValueError, OverflowError):
            return None
        if INT64_MIN <= iv <= INT64_MAX:
            return iv
        if not allow_large_int_as_float:
            return None
        try:
            fv = float(iv)
        except OverflowError:
            return None
        return fv if math.isfinite(fv) else None

    m_dec = _INTEGRAL_DEC_RE.match(cand)
    if m_dec is not None:
        try:
            iv = int(m_dec.group(1))
        except (ValueError, OverflowError):
            return None
        if abs(iv) > MAX_SAFE_FLOAT_INT:
            if not allow_large_int_as_float:
                if INT64_MIN <= iv <= INT64_MAX:
                    return iv
                return None
            try:
                fv = float(cand)
            except (ValueError, OverflowError):
                return None
            return fv if math.isfinite(fv) else None

    try:
        fv = float(cand)
    except (ValueError, OverflowError):
        return None
    if not math.isfinite(fv):
        return None
    return fv


def parse_int_scalar(
    value: Any,
    decimal_separator: DecimalSeparatorMode = "auto",
) -> int | None:
    """Parse `value` as a 64-bit integer (accepting exact integral floats like `'12.0'`)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if INT64_MIN <= value <= INT64_MAX else None
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            iv = int(value)
            return iv if INT64_MIN <= iv <= INT64_MAX else None
        return None
    if not isinstance(value, str):
        return None

    s = value.strip().replace("\u00a0", "").replace("\u202f", "")
    cand = _normalize_numeric_string(s, decimal_separator)
    if cand is None:
        return None
    if _INT_STR_RE.match(cand):
        try:
            iv = int(cand)
        except (ValueError, OverflowError):
            return None
        return iv if INT64_MIN <= iv <= INT64_MAX else None
    m_dec = _INTEGRAL_DEC_RE.match(cand)
    if m_dec is not None:
        try:
            iv = int(m_dec.group(1))
        except (ValueError, OverflowError):
            return None
        return iv if INT64_MIN <= iv <= INT64_MAX else None
    if "." in cand and "e" not in cand.lower():
        # Non-zero fractional digits (even when |v| > 2^52 where float() rounds to integral)
        return None
    if "e" in cand.lower():
        try:
            d = Decimal(cand)
            if not d.is_finite():
                return None
            if d.adjusted() > 20:
                return None
            if d != d.to_integral_value():
                return None
            iv = int(d)
            return iv if INT64_MIN <= iv <= INT64_MAX else None
        except (InvalidOperation, ValueError, OverflowError):
            return None
    try:
        fv = float(cand)
    except (ValueError, OverflowError):
        return None
    if math.isfinite(fv) and abs(fv) <= MAX_SAFE_FLOAT_INT and fv.is_integer():
        iv = int(fv)
        return iv if INT64_MIN <= iv <= INT64_MAX else None
    return None


def coerce_value_for_column_dtype(value: Any, dtype: pl.DataType) -> Any:
    """Coerce edited/pasted cell inputs to match `Int64`/`Float64` columns when numeric.

    Empty strings on numeric columns become `None`. Non-numeric strings (e.g. `'N/A'`)
    are preserved as strings so user input is never silently lost.
    """
    if dtype not in (pl.Int64, pl.Float64):
        return value
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and not value.strip():
        return None
    if dtype == pl.Int64:
        iv = parse_int_scalar(value)
        if iv is not None:
            return iv
        fv = parse_number_scalar(value)
        if fv is not None:
            return float(fv)
        return value
    # pl.Float64
    fv = parse_number_scalar(value)
    if fv is not None:
        return float(fv)
    return value


# ---------------------------------------------------------------------------
# Vectorized Polars Expressions for Batch Numeric Parsing
# ---------------------------------------------------------------------------


def _build_canonical_num_str_expr(
    col_expr: pl.Expr,
    decimal_separator: DecimalSeparatorMode = "auto",
    *,
    stage_fn: Callable[[pl.Expr], pl.Expr] | None = None,
) -> pl.Expr:
    """Normalize numeric strings (thousands/decimal separators) to canonical dot-decimal form."""

    def _s(e: pl.Expr) -> pl.Expr:
        return stage_fn(e) if stage_fn is not None else e

    cleaned = _s(
        col_expr.cast(pl.String, strict=False)
        .str.replace_all("\u00a0", "", literal=True)
        .str.replace_all("\u202f", "", literal=True)
        .str.strip_chars()
    )
    non_empty = _s(
        pl.when((cleaned.str.len_chars() > 0) & (~cleaned.str.contains("_", literal=True)))
        .then(cleaned)
        .otherwise(None)
    )

    if decimal_separator == "comma":
        valid_dots = ~non_empty.str.contains(".", literal=True) | non_empty.str.contains(
            r"^[+-]?\d{1,3}(?:\.\d{3})+(?:,\d+)?$", literal=False
        )
        return (
            pl.when(valid_dots)
            .then(
                non_empty.str.replace_all(".", "", literal=True).str.replace(
                    ",", ".", literal=True
                )
            )
            .otherwise(None)
        )

    if decimal_separator == "dot":
        valid_commas = ~non_empty.str.contains(",", literal=True) | non_empty.str.contains(
            r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$", literal=False
        )
        return (
            pl.when(valid_commas)
            .then(non_empty.str.replace_all(",", "", literal=True))
            .otherwise(None)
        )

    has_comma = _s(non_empty.str.contains(",", literal=True))
    has_dot = _s(non_empty.str.contains(".", literal=True))
    single_comma = (~has_dot) & (non_empty.str.count_matches(",", literal=True) == 1)
    de_thousands = has_dot & non_empty.str.contains(
        r"^[+-]?\d{1,3}(?:\.\d{3})+,\d+$", literal=False
    )
    us_thousands = non_empty.str.contains(
        r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$", literal=False
    )
    comma_canon = (
        pl.when(de_thousands)
        .then(
            non_empty.str.replace_all(".", "", literal=True).str.replace(",", ".", literal=True)
        )
        .when(single_comma)
        .then(non_empty.str.replace(",", ".", literal=True))
        .when(us_thousands)
        .then(non_empty.str.replace_all(",", "", literal=True))
        .otherwise(None)
    )
    return pl.when(has_comma).then(comma_canon).otherwise(non_empty)


def build_parse_float_expr(
    col_expr: pl.Expr,
    decimal_separator: DecimalSeparatorMode = "auto",
    *,
    allow_large_int_as_float: bool = False,
    stage_fn: Callable[[pl.Expr], pl.Expr] | None = None,
) -> pl.Expr:
    """Build a vectorized Polars `Float64` parser handling dot and comma decimals."""

    def _s(e: pl.Expr) -> pl.Expr:
        return stage_fn(e) if stage_fn is not None else e

    canon = _s(
        _build_canonical_num_str_expr(
            col_expr, decimal_separator=decimal_separator, stage_fn=stage_fn
        )
    )
    raw_f = _s(canon.cast(pl.Float64, strict=False))

    if not allow_large_int_as_float:
        is_int_like = canon.str.contains(r"^[+-]?\d+(?:\.0+)?$", literal=False)
        int_part_str = canon.str.replace(r"\.0+$", "")
        oversize_int = (
            (raw_f.abs() >= 9.223372036854774e18)
            & is_int_like
            & int_part_str.cast(pl.Int64, strict=False).is_null()
        )
        raw_f = _s(pl.when(oversize_int).then(None).otherwise(raw_f))

    return pl.when(raw_f.is_finite()).then(raw_f).otherwise(None)


def _build_parse_int_from_float_expr(
    col_expr: pl.Expr,
    f_col: pl.Expr,
    decimal_separator: DecimalSeparatorMode = "auto",
) -> pl.Expr:
    """Build `Int64` parse expression reusing an already-staged `Float64` column `f_col`."""
    canon = _build_canonical_num_str_expr(col_expr, decimal_separator=decimal_separator)
    is_int_like = canon.str.contains(r"^[+-]?\d+(?:\.0+)?$", literal=False)
    direct_int = (
        pl.when(is_int_like)
        .then(canon.str.replace(r"\.0+$", "").cast(pl.Int64, strict=False))
        .otherwise(None)
    )
    # Only scientific notation (e.g. "1e3") falls back to `f_col`; plain/decimal integers were
    # already parsed losslessly by `direct_int`, and non-zero fractional or > 2^53 mantissa
    # values must never be rounded to Int64 via Float64.
    is_sci = canon.str.contains(r"[eE]", literal=False)
    is_long_mantissa = (
        canon.str.extract(r"^[+-]?0*(\d+(?:\.\d+)?)[eE]", 1)
        .str.replace(".", "", literal=True)
        .str.len_chars()
        > 15
    ).fill_null(False)
    integral_float = (
        pl.when(
            is_sci
            & (~is_long_mantissa)
            & f_col.is_not_null()
            & (f_col == f_col.floor())
            & (f_col.abs() <= float(MAX_SAFE_FLOAT_INT))
        )
        .then(f_col.cast(pl.Int64, strict=False))
        .otherwise(None)
    )
    return pl.coalesce([direct_int, integral_float])


def build_parse_int_expr(
    col_expr: pl.Expr,
    decimal_separator: DecimalSeparatorMode = "auto",
) -> pl.Expr:
    """Build a vectorized Polars `Int64` parser preserving exact 64-bit precision."""
    as_float = build_parse_float_expr(col_expr, decimal_separator=decimal_separator)
    return _build_parse_int_from_float_expr(
        col_expr, as_float, decimal_separator=decimal_separator
    )


# ---------------------------------------------------------------------------
# Lossless Sidecar Schema Widening Helper (for 65k Batch Streaming)
# ---------------------------------------------------------------------------


def widen_single_col_sidecar(
    old_path: Path,
    old_writer: ManagedIpcWriter,
    physical_name: str,
    new_arrow_type: pa.DataType,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
) -> tuple[Path, pa.Schema, ManagedIpcWriter]:
    """Close `old_writer`, cast existing batches to `new_arrow_type`, and return new writer."""
    old_writer.close()
    new_schema = pa.schema([pa.field(physical_name, new_arrow_type)])
    new_path = temp_store.next_path(prefix="sidecar", suffix=".arrow")
    new_writer = temp_store.create_writer(new_path, new_schema)
    try:
        reader = temp_store.open_reader(old_path)
        for b_idx in range(reader.num_record_batches):
            if cancel is not None:
                cancel.raise_if_cancelled()
            arr = reader.get_batch(b_idx).column(0)
            if arr.type != new_arrow_type:
                if pa.types.is_string(new_arrow_type) or pa.types.is_large_string(new_arrow_type):
                    if pa.types.is_boolean(arr.type):
                        arr = pc.if_else(
                            arr,
                            pa.scalar("True", type=new_arrow_type),
                            pa.scalar("False", type=new_arrow_type),
                        )
                    else:
                        arr = pc.cast(arr, new_arrow_type)
                elif pa.types.is_float64(new_arrow_type):
                    arr = pc.cast(arr, pa.float64())
                else:
                    arr = pc.cast(arr, new_arrow_type)
            new_writer.write_batch(pa.RecordBatch.from_arrays([arr], schema=new_schema))
    except BaseException:
        new_writer.abort()
        raise
    temp_store.remove_file(old_path)
    return new_path, new_schema, new_writer


def _sidecar_int64_has_over_53bit(
    path: Path,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
) -> bool:
    """Return True if an existing Int64 sidecar contains any `|v| > 2^53`."""
    reader = temp_store.open_reader(path)
    for b_idx in range(reader.num_record_batches):
        if cancel is not None:
            cancel.raise_if_cancelled()
        arr = reader.get_batch(b_idx).column(0)
        if not pa.types.is_int64(arr.type) or len(arr) == 0:
            continue
        mm = pc.min_max(arr).as_py()
        if mm is not None:
            lo = mm.get("min")
            hi = mm.get("max")
            if (lo is not None and abs(int(lo)) > MAX_SAFE_FLOAT_INT) or (
                hi is not None and abs(int(hi)) > MAX_SAFE_FLOAT_INT
            ):
                return True
    return False


def safe_values_to_sidecar_batch(
    values: Sequence[Any],
    physical_name: str,
    cur_path: Path,
    cur_schema: pa.Schema,
    cur_writer: ManagedIpcWriter,
    cur_arrow_type: pa.DataType,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
) -> tuple[Path, pa.Schema, ManagedIpcWriter, pa.DataType]:
    """Write `values` into `cur_writer`, widening `int64 -> float64 -> string` losslessly."""
    needed_type = cur_arrow_type
    saw_large_int = False
    if not (pa.types.is_string(needed_type) or pa.types.is_large_string(needed_type)):
        for v in values:
            if v is None:
                continue
            if pa.types.is_int64(needed_type):
                if isinstance(v, bool):
                    needed_type = pa.large_string()
                    break
                if isinstance(v, int) and INT64_MIN <= v <= INT64_MAX:
                    if abs(v) > MAX_SAFE_FLOAT_INT:
                        saw_large_int = True
                    continue
                if isinstance(v, float) and math.isfinite(v):
                    needed_type = pa.large_string() if saw_large_int else pa.float64()
                    if pa.types.is_large_string(needed_type):
                        break
                    continue
                needed_type = pa.large_string()
                break
            elif pa.types.is_float64(needed_type):
                if isinstance(v, bool):
                    needed_type = pa.large_string()
                    break
                if isinstance(v, int) and abs(v) > MAX_SAFE_FLOAT_INT:
                    needed_type = pa.large_string()
                    break
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    continue
                needed_type = pa.large_string()
                break
            elif pa.types.is_boolean(needed_type):
                if isinstance(v, bool):
                    continue
                needed_type = pa.large_string()
                break

    if needed_type != cur_arrow_type:
        if pa.types.is_int64(cur_arrow_type) and pa.types.is_float64(needed_type):
            cur_writer.close()
            if saw_large_int or _sidecar_int64_has_over_53bit(cur_path, temp_store, cancel):
                needed_type = pa.large_string()
        cur_path, cur_schema, cur_writer = widen_single_col_sidecar(
            old_path=cur_path,
            old_writer=cur_writer,
            physical_name=physical_name,
            new_arrow_type=needed_type,
            temp_store=temp_store,
            cancel=cancel,
        )
        cur_arrow_type = needed_type

    if pa.types.is_string(cur_arrow_type) or pa.types.is_large_string(cur_arrow_type):
        coerced: list[Any] = [
            None if v is None else (v if isinstance(v, str) else str(v)) for v in values
        ]
        arr = pa.array(coerced, type=cur_arrow_type)
    elif pa.types.is_float64(cur_arrow_type):
        coerced = [None if v is None else float(v) for v in values]
        arr = pa.array(coerced, type=pa.float64())
    elif pa.types.is_int64(cur_arrow_type):
        coerced = [None if v is None else int(v) for v in values]
        arr = pa.array(coerced, type=pa.int64())
    elif pa.types.is_boolean(cur_arrow_type):
        coerced = [None if v is None else bool(v) for v in values]
        arr = pa.array(coerced, type=pa.bool_())
    else:
        arr = pa.array(values, type=cur_arrow_type)

    cur_writer.write_batch(pa.RecordBatch.from_arrays([arr], schema=cur_schema))
    return cur_path, cur_schema, cur_writer, cur_arrow_type


def infer_arrow_type_from_series(series: pl.Series) -> pa.DataType:
    """Infer target sidecar Arrow type from a Polars Series without Python-list conversion."""
    if len(series) == 0 or series.null_count() == len(series):
        if series.dtype == pl.Boolean:
            return pa.bool_()
        if series.dtype in (pl.Float32, pl.Float64):
            return pa.float64()
        if series.dtype in (
            pl.Int8,
            pl.Int16,
            pl.Int32,
            pl.Int64,
            pl.UInt8,
            pl.UInt16,
            pl.UInt32,
        ):
            return pa.int64()
        return pa.large_string()
    if series.dtype == pl.Boolean:
        return pa.bool_()
    if series.dtype in (
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
    ):
        return pa.int64()
    if series.dtype in (pl.Float32, pl.Float64):
        non_null = series.drop_nulls()
        if len(non_null) == 0 or bool(non_null.is_finite().all()):
            return pa.float64()
        return pa.large_string()
    return pa.large_string()


def safe_series_to_sidecar_batch(
    series: pl.Series,
    physical_name: str,
    cur_path: Path,
    cur_schema: pa.Schema,
    cur_writer: ManagedIpcWriter,
    cur_arrow_type: pa.DataType,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    *,
    known_over53: bool | None = None,
) -> tuple[Path, pa.Schema, ManagedIpcWriter, pa.DataType]:
    """Write a Polars Series directly to `cur_writer` via Arrow, widening type if needed."""
    n = len(series)
    if n == 0 or series.null_count() == n:
        arr = pa.nulls(n, type=cur_arrow_type)
        cur_writer.write_batch(pa.RecordBatch.from_arrays([arr], schema=cur_schema))
        return cur_path, cur_schema, cur_writer, cur_arrow_type

    batch_type = infer_arrow_type_from_series(series)
    if (
        pa.types.is_string(cur_arrow_type)
        or pa.types.is_large_string(cur_arrow_type)
        or batch_type == cur_arrow_type
    ):
        needed_type = cur_arrow_type
    elif (pa.types.is_int64(cur_arrow_type) and pa.types.is_float64(batch_type)) or (
        pa.types.is_float64(cur_arrow_type) and pa.types.is_int64(batch_type)
    ):
        over_53 = False
        if pa.types.is_int64(batch_type):
            if known_over53 is not None:
                over_53 = known_over53
            else:
                non_null = series.drop_nulls()
                if len(non_null) > 0:
                    s64 = non_null.cast(pl.Int64)
                    over_53 = bool(
                        ((s64 > MAX_SAFE_FLOAT_INT) | (s64 < -MAX_SAFE_FLOAT_INT)).any()
                    )
        elif pa.types.is_int64(cur_arrow_type):
            if known_over53 is not None:
                over_53 = known_over53
            else:
                cur_writer.close()
                over_53 = _sidecar_int64_has_over_53bit(cur_path, temp_store, cancel)
        needed_type = pa.large_string() if over_53 else pa.float64()
    else:
        needed_type = pa.large_string()

    if needed_type != cur_arrow_type:
        cur_path, cur_schema, cur_writer = widen_single_col_sidecar(
            old_path=cur_path,
            old_writer=cur_writer,
            physical_name=physical_name,
            new_arrow_type=needed_type,
            temp_store=temp_store,
            cancel=cancel,
        )
        cur_arrow_type = needed_type

    if pa.types.is_string(cur_arrow_type) or pa.types.is_large_string(cur_arrow_type):
        if series.dtype == pl.Boolean:
            str_s = (
                pl.DataFrame({"_v": series})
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
            arr = str_s.to_arrow().cast(cur_arrow_type)
        else:
            arr = series.cast(pl.String, strict=False).to_arrow().cast(cur_arrow_type)
    elif pa.types.is_float64(cur_arrow_type):
        arr = series.cast(pl.Float64, strict=False).to_arrow().cast(pa.float64())
    elif pa.types.is_int64(cur_arrow_type):
        arr = series.cast(pl.Int64, strict=False).to_arrow().cast(pa.int64())
    elif pa.types.is_boolean(cur_arrow_type):
        arr = series.cast(pl.Boolean, strict=False).to_arrow().cast(pa.bool_())
    else:
        arr = series.to_arrow().cast(cur_arrow_type)

    cur_writer.write_batch(pa.RecordBatch.from_arrays([arr], schema=cur_schema))
    return cur_path, cur_schema, cur_writer, cur_arrow_type


# ---------------------------------------------------------------------------
# Preview & Out-of-Core Column Type Conversion Operation
# ---------------------------------------------------------------------------


def _convert_scalar_to_target(
    val: Any,
    target_type: ColumnTargetType,
    decimal_separator: DecimalSeparatorMode,
    on_unparsable: UnparsableNumberPolicy,
) -> tuple[Any, bool]:
    """Convert one scalar, returning `(converted_value, was_unparsable)`."""
    if val is None:
        return None, False
    if target_type == "text":
        return (val if isinstance(val, str) else str(val)), False

    if isinstance(val, str) and not val.strip():
        return None, False

    if target_type == "integer":
        iv = parse_int_scalar(val, decimal_separator=decimal_separator)
        if iv is not None:
            return iv, False
        return (str(val) if on_unparsable == "keep_text" else None), True

    if target_type == "float":
        fv = parse_number_scalar(
            val, decimal_separator=decimal_separator, allow_large_int_as_float=True
        )
        if fv is not None:
            return float(fv), False
        return (str(val) if on_unparsable == "keep_text" else None), True

    # target_type == "number"
    num = parse_number_scalar(
        val, decimal_separator=decimal_separator, allow_large_int_as_float=False
    )
    if num is not None:
        return num, False
    return (str(val) if on_unparsable == "keep_text" else None), True


def preview_column_type_conversion_from_snapshot(
    snapshot: TableSnapshot,
    temp_store: TempStore,
    overlay: Mapping[str, Mapping[int, Any]],
    config: ColumnTypeConversionConfig,
    max_samples: int = 20,
    *,
    samples_cache: dict[str, list[Any]] | None = None,
) -> list[tuple[Any, Any]]:
    """Return up to `max_samples` non-empty `(original, converted)` pairs for live preview."""
    if not config.col_ids or snapshot.visible_rows <= 0:
        return []

    col_by_id = {c.col_id: c for c in snapshot.columns}
    target_col = col_by_id.get(config.col_ids[0])
    if target_col is None:
        return []

    cached = samples_cache.get(target_col.col_id) if samples_cache is not None else None
    if cached is not None:
        samples = cached[:max_samples]
    else:
        samples = []
        seen: set[str] = set()
        row_ids_path = (
            snapshot.view_row_ids_path
            if snapshot.view_row_ids_path is not None
            else snapshot.base_row_ids_path
        )

        scan_limit = min(snapshot.visible_rows, 2_000)
        offset = 0
        chunk = 256
        while offset < scan_limit and len(samples) < max_samples:
            take = min(chunk, scan_limit - offset)
            phys_ids: Sequence[int] = (
                read_row_ids_slice(row_ids_path, offset, take, temp_store)
                if row_ids_path is not None
                else range(offset, offset + take)
            )
            data = read_columns_for_physical_ids(
                [target_col], phys_ids, temp_store, overlay=overlay
            )
            for val in data.get(target_col.col_id, []):
                if val is None:
                    continue
                s_val = str(val).strip()
                if not s_val or s_val in seen:
                    continue
                seen.add(s_val)
                samples.append(val)
                if len(samples) >= max_samples:
                    break
            offset += take
        if samples_cache is not None:
            samples_cache[target_col.col_id] = list(samples)

    eff_sep = detect_column_decimal_separator(samples, config.decimal_separator)
    pairs: list[tuple[Any, Any]] = []
    for raw in samples:
        conv, _ = _convert_scalar_to_target(
            raw,
            target_type=config.target_type,
            decimal_separator=eff_sep,
            on_unparsable=config.on_unparsable,
        )
        pairs.append((raw, conv))
    return pairs


def apply_column_type_conversion_op(
    snapshot: TableSnapshot,
    temp_store: TempStore,
    overlay: EditOverlay,
    config: ColumnTypeConversionConfig,
    progress: ProgressCallback = noop_progress,
    cancel: CancelToken | None = None,
) -> tuple[TableSnapshot, EditOverlay, int]:
    """Stream-convert columns between `pl.String`, `pl.Int64`, and `pl.Float64` in 65k batches."""
    target_set_ids = [
        cid for cid in config.col_ids if any(c.col_id == cid for c in snapshot.columns)
    ]
    if not target_set_ids:
        return snapshot, overlay, 0

    phys_count = snapshot.physical_row_count
    num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE if phys_count > 0 else 0

    live_phys_mask = None
    live_inserted_set: set[int] | None = None
    if snapshot.base_row_ids_path is not None:
        live_phys_mask, live_inserted_set = build_pid_membership(
            snapshot.base_row_ids_path,
            snapshot.total_rows,
            phys_count,
            temp_store,
            cancel=cancel,
        )

    existing_col_ids = {c.col_id for c in snapshot.columns}
    existing_names = {c.name for c in snapshot.columns}

    def _alloc_col_id(base_id: str) -> str:
        idx = 1
        while True:
            cand = f"{base_id}_typ{idx}"
            if cand not in existing_col_ids:
                existing_col_ids.add(cand)
                return cand
            idx += 1

    def _alloc_col_name(base_name: str, requested: str | None) -> str:
        suffix_lbl = "text" if config.target_type == "text" else "zahl"
        cand = (requested or "").strip() or f"{base_name}_{suffix_lbl}"
        if cand not in existing_names:
            existing_names.add(cand)
            return cand
        idx = 2
        while True:
            cand_n = f"{cand}_{idx}"
            if cand_n not in existing_names:
                existing_names.add(cand_n)
                return cand_n
            idx += 1

    updated_cols: list[ColumnRef] = []
    cur_overlay = overlay
    processed_cols = 0
    total_unparsable = 0
    created_sidecars: list[Path] = []

    progress(0, t("engine.numbers.converting"))

    try:
        for col in snapshot.columns:
            if col.col_id not in target_set_ids:
                updated_cols.append(col)
                continue

            col_edits = cur_overlay.get(col.col_id) or {}
            edits_by_batch: dict[int, list[tuple[int, Any]]] = {}
            inserted_updates: dict[int, Any] = {}

            eff_sep = config.decimal_separator
            if eff_sep == "auto" and config.target_type != "text":
                col_sample: list[Any] = []
                for pid, val in col_edits.items():
                    if (
                        live_phys_mask is not None
                        and 0 <= pid < phys_count
                        and not live_phys_mask[pid]
                    ):
                        continue
                    if (
                        live_inserted_set is not None
                        and pid >= INSERTED_ROW_BIT
                        and pid not in live_inserted_set
                    ):
                        continue
                    if val is not None:
                        col_sample.append(val)
                    if len(col_sample) >= 512:
                        break
                if len(col_sample) < 512 and col.ipc_path is not None and phys_count > 0:
                    s_reader = temp_store.open_reader(col.ipc_path)
                    if s_reader.num_record_batches > 0:
                        b0 = temp_store.get_column_batch(
                            col.ipc_path, 0, col.physical_name, use_cache=False
                        )
                        take_n = min(len(b0), min(phys_count, 2048))
                        for off, v in enumerate(b0.slice(0, take_n).to_pylist()):
                            if live_phys_mask is not None and not live_phys_mask[off]:
                                continue
                            if v is not None:
                                col_sample.append(v)
                            if len(col_sample) >= 512:
                                break
                eff_sep = detect_column_decimal_separator(col_sample, "auto")

            for pid, val in col_edits.items():
                if 0 <= pid < phys_count:
                    b_idx = pid // BATCH_SIZE
                    b_off = pid % BATCH_SIZE
                    edits_by_batch.setdefault(b_idx, []).append((b_off, val))
                elif pid >= INSERTED_ROW_BIT:
                    is_live_ins = live_inserted_set is None or pid in live_inserted_set
                    conv_ins, bad_ins = _convert_scalar_to_target(
                        val,
                        target_type=config.target_type,
                        decimal_separator=eff_sep,
                        on_unparsable=config.on_unparsable,
                    )
                    if bad_ins and is_live_ins:
                        total_unparsable += 1
                    inserted_updates[pid] = conv_ins

            new_col_id = col.col_id if config.in_place else _alloc_col_id(col.col_id)
            requested_name = config.new_col_name if len(target_set_ids) == 1 else None
            new_col_name = (
                col.name if config.in_place else _alloc_col_name(col.name, requested_name)
            )
            physical_name = (col.physical_name or col.col_id) if config.in_place else new_col_id

            # Initial Arrow type for this column
            if config.target_type == "text":
                cur_arrow_type = pa.string()
            elif config.target_type == "float":
                cur_arrow_type = pa.float64()
            else:
                # "integer" starts as int64; "number" starts as int64 and widens if needed
                cur_arrow_type = pa.int64()

            sidecar_path: Path | None = None
            if phys_count > 0:
                sidecar_path = temp_store.next_path(prefix="sidecar", suffix=".arrow")
                schema = pa.schema([pa.field(physical_name, cur_arrow_type)])
                writer = temp_store.create_writer(sidecar_path, schema)
                src_reader = (
                    temp_store.open_reader(col.ipc_path) if col.ipc_path is not None else None
                )
                src_col_idx = (
                    src_reader.schema.get_field_index(col.physical_name)
                    if src_reader is not None
                    else -1
                )

                sidecar_has_over53 = False
                try:
                    for b_idx in range(num_batches):
                        if cancel is not None:
                            cancel.raise_if_cancelled()

                        expected_rows = min(BATCH_SIZE, phys_count - b_idx * BATCH_SIZE)
                        batch_edits = edits_by_batch.get(b_idx)

                        if (
                            src_reader is not None
                            and col.ipc_path is not None
                            and src_col_idx >= 0
                            and b_idx < src_reader.num_record_batches
                        ):
                            src_col = temp_store.get_column_batch(
                                col.ipc_path, b_idx, col.physical_name, use_cache=False
                            )
                            if len(src_col) > expected_rows:
                                src_col = src_col.slice(0, expected_rows)
                            if batch_edits or len(src_col) < expected_rows:
                                vals = src_col.to_pylist()
                                if len(vals) < expected_rows:
                                    vals.extend([None] * (expected_rows - len(vals)))
                                if batch_edits:
                                    for b_off, edit_val in batch_edits:
                                        if 0 <= b_off < expected_rows:
                                            vals[b_off] = edit_val
                                in_series = pl.Series(
                                    physical_name,
                                    [None if v is None else str(v) for v in vals],
                                    dtype=pl.String,
                                )
                            else:
                                s_raw = pl.from_arrow(src_col)
                                if not isinstance(s_raw, pl.Series):
                                    s_raw = pl.Series(physical_name, src_col.to_pylist())
                                in_series = s_raw.rename(physical_name)
                        else:
                            vals = [None] * expected_rows
                            if batch_edits:
                                for b_off, edit_val in batch_edits:
                                    if 0 <= b_off < expected_rows:
                                        vals[b_off] = edit_val
                            in_series = pl.Series(
                                physical_name,
                                [None if v is None else str(v) for v in vals],
                                dtype=pl.String,
                            )

                        if config.target_type == "text":
                            out_s = in_series.cast(pl.String, strict=False)
                            arr = out_s.to_arrow().cast(pa.string())
                            writer.write_batch(pa.RecordBatch.from_arrays([arr], schema=schema))
                        else:
                            if live_phys_mask is not None:
                                b_start = b_idx * BATCH_SIZE
                                sub_live_s = pl.Series(
                                    "_live", live_phys_mask[b_start : b_start + expected_rows]
                                )
                                df_b = pl.DataFrame({physical_name: in_series, "_live": sub_live_s})
                                live_expr = pl.col("_live")
                            else:
                                df_b = pl.DataFrame({physical_name: in_series})
                                live_expr = pl.lit(True)

                            raw_orig_s = pl.col(physical_name).cast(pl.String, strict=False)
                            orig_s_expr = (
                                pl.when(live_expr).then(raw_orig_s).otherwise(None)
                                if live_phys_mask is not None
                                else raw_orig_s
                            )
                            non_blank_expr = (
                                pl.col("_s").is_not_null()
                                & (pl.col("_s").str.strip_chars().str.len_chars() > 0)
                            )
                            allow_large_f = config.target_type == "float"
                            raw_f_expr = build_parse_float_expr(
                                pl.col(physical_name),
                                decimal_separator=eff_sep,
                                allow_large_int_as_float=allow_large_f,
                            )
                            f_stage_expr = (
                                pl.when(live_expr).then(raw_f_expr).otherwise(None)
                                if live_phys_mask is not None
                                else raw_f_expr
                            )

                            if config.target_type == "integer":
                                raw_i_expr = _build_parse_int_from_float_expr(
                                    pl.col(physical_name), pl.col("_f"), decimal_separator=eff_sep
                                )
                                i_stage_expr = (
                                    pl.when(live_expr).then(raw_i_expr).otherwise(None)
                                    if live_phys_mask is not None
                                    else raw_i_expr
                                )
                                staged = (
                                    df_b.lazy()
                                    .with_columns(
                                        orig_s_expr.alias("_s"),
                                        f_stage_expr.alias("_f"),
                                    )
                                    .with_columns(i_stage_expr.alias("_i"))
                                    .select(["_i", "_s"])
                                    .collect()
                                )
                                bad_cnt = int(
                                    staged.lazy()
                                    .select((non_blank_expr & pl.col("_i").is_null()).sum())
                                    .collect()
                                    .item()
                                    or 0
                                )
                                total_unparsable += bad_cnt
                                if bad_cnt > 0 and config.on_unparsable == "keep_text":
                                    out_s = (
                                        staged.lazy()
                                        .select(
                                            pl.coalesce(
                                                [pl.col("_i").cast(pl.String), pl.col("_s")]
                                            ).alias("_out")
                                        )
                                        .collect()["_out"]
                                    )
                                    sidecar_path, schema, writer, cur_arrow_type = (
                                        safe_series_to_sidecar_batch(
                                            out_s,
                                            physical_name,
                                            sidecar_path,
                                            schema,
                                            writer,
                                            cur_arrow_type,
                                            temp_store,
                                            cancel=cancel,
                                        )
                                    )
                                elif pa.types.is_int64(cur_arrow_type):
                                    arr = staged.get_column("_i").to_arrow().cast(pa.int64())
                                    writer.write_batch(
                                        pa.RecordBatch.from_arrays([arr], schema=schema)
                                    )
                                else:
                                    sidecar_path, schema, writer, cur_arrow_type = (
                                        safe_series_to_sidecar_batch(
                                            staged.get_column("_i"),
                                            physical_name,
                                            sidecar_path,
                                            schema,
                                            writer,
                                            cur_arrow_type,
                                            temp_store,
                                            cancel=cancel,
                                        )
                                    )

                            elif config.target_type == "float":
                                staged = (
                                    df_b.lazy()
                                    .with_columns(
                                        orig_s_expr.alias("_s"),
                                        f_stage_expr.alias("_f"),
                                    )
                                    .select(["_f", "_s"])
                                    .collect()
                                )
                                bad_cnt = int(
                                    staged.lazy()
                                    .select((non_blank_expr & pl.col("_f").is_null()).sum())
                                    .collect()
                                    .item()
                                    or 0
                                )
                                total_unparsable += bad_cnt
                                if bad_cnt > 0 and config.on_unparsable == "keep_text":
                                    out_s = (
                                        staged.lazy()
                                        .select(
                                            pl.coalesce(
                                                [pl.col("_f").cast(pl.String), pl.col("_s")]
                                            ).alias("_out")
                                        )
                                        .collect()["_out"]
                                    )
                                    sidecar_path, schema, writer, cur_arrow_type = (
                                        safe_series_to_sidecar_batch(
                                            out_s,
                                            physical_name,
                                            sidecar_path,
                                            schema,
                                            writer,
                                            cur_arrow_type,
                                            temp_store,
                                            cancel=cancel,
                                        )
                                    )
                                elif pa.types.is_float64(cur_arrow_type):
                                    arr = staged.get_column("_f").to_arrow().cast(pa.float64())
                                    writer.write_batch(
                                        pa.RecordBatch.from_arrays([arr], schema=schema)
                                    )
                                else:
                                    sidecar_path, schema, writer, cur_arrow_type = (
                                        safe_series_to_sidecar_batch(
                                            staged.get_column("_f"),
                                            physical_name,
                                            sidecar_path,
                                            schema,
                                            writer,
                                            cur_arrow_type,
                                            temp_store,
                                            cancel=cancel,
                                        )
                                    )

                            else:
                                # target_type == "number": Int64 while integral, else Float64/String
                                raw_i_expr = _build_parse_int_from_float_expr(
                                    pl.col(physical_name), pl.col("_f"), decimal_separator=eff_sep
                                )
                                i_stage_expr = (
                                    pl.when(live_expr).then(raw_i_expr).otherwise(None)
                                    if live_phys_mask is not None
                                    else raw_i_expr
                                )
                                staged = (
                                    df_b.lazy()
                                    .with_columns(
                                        orig_s_expr.alias("_s"),
                                        f_stage_expr.alias("_f"),
                                    )
                                    .with_columns(i_stage_expr.alias("_i"))
                                    .select(["_i", "_f", "_s"])
                                    .collect()
                                )
                                stats_row = (
                                    staged.lazy()
                                    .select(
                                        (pl.col("_f").is_not_null() & pl.col("_i").is_null())
                                        .any()
                                        .alias("_has_frac"),
                                        (
                                            pl.col("_i").is_not_null()
                                            & (
                                                (pl.col("_i") > MAX_SAFE_FLOAT_INT)
                                                | (pl.col("_i") < -MAX_SAFE_FLOAT_INT)
                                            )
                                        )
                                        .any()
                                        .alias("_has_over53"),
                                        (
                                            non_blank_expr
                                            & pl.col("_f").is_null()
                                            & pl.col("_i").is_null()
                                        )
                                        .sum()
                                        .alias("_bad"),
                                    )
                                    .collect()
                                    .row(0)
                                )
                                has_frac = bool(stats_row[0])
                                has_over53 = bool(stats_row[1])
                                bad_cnt = int(stats_row[2] or 0)
                                if has_over53:
                                    sidecar_has_over53 = True
                                total_unparsable += bad_cnt

                                if bad_cnt > 0 and config.on_unparsable == "keep_text":
                                    out_s = (
                                        staged.lazy()
                                        .select(
                                            pl.coalesce(
                                                [
                                                    pl.col("_i").cast(pl.String),
                                                    pl.col("_f").cast(pl.String),
                                                    pl.col("_s"),
                                                ]
                                            ).alias("_out")
                                        )
                                        .collect()["_out"]
                                    )
                                    sidecar_path, schema, writer, cur_arrow_type = (
                                        safe_series_to_sidecar_batch(
                                            out_s,
                                            physical_name,
                                            sidecar_path,
                                            schema,
                                            writer,
                                            cur_arrow_type,
                                            temp_store,
                                            cancel=cancel,
                                            known_over53=sidecar_has_over53,
                                        )
                                    )
                                elif pa.types.is_string(cur_arrow_type) or pa.types.is_large_string(
                                    cur_arrow_type
                                ):
                                    out_s = (
                                        staged.lazy()
                                        .select(
                                            pl.coalesce(
                                                [
                                                    pl.col("_i").cast(pl.String),
                                                    pl.col("_f").cast(pl.String),
                                                ]
                                            ).alias("_out")
                                        )
                                        .collect()["_out"]
                                    )
                                    sidecar_path, schema, writer, cur_arrow_type = (
                                        safe_series_to_sidecar_batch(
                                            out_s,
                                            physical_name,
                                            sidecar_path,
                                            schema,
                                            writer,
                                            cur_arrow_type,
                                            temp_store,
                                            cancel=cancel,
                                            known_over53=sidecar_has_over53,
                                        )
                                    )
                                elif has_frac or pa.types.is_float64(cur_arrow_type):
                                    widen_to_str = sidecar_has_over53
                                    if pa.types.is_int64(cur_arrow_type):
                                        target_t = (
                                            pa.large_string() if widen_to_str else pa.float64()
                                        )
                                        sidecar_path, schema, writer = widen_single_col_sidecar(
                                            old_path=sidecar_path,
                                            old_writer=writer,
                                            physical_name=physical_name,
                                            new_arrow_type=target_t,
                                            temp_store=temp_store,
                                            cancel=cancel,
                                        )
                                        cur_arrow_type = target_t
                                    elif widen_to_str:
                                        sidecar_path, schema, writer = widen_single_col_sidecar(
                                            old_path=sidecar_path,
                                            old_writer=writer,
                                            physical_name=physical_name,
                                            new_arrow_type=pa.large_string(),
                                            temp_store=temp_store,
                                            cancel=cancel,
                                        )
                                        cur_arrow_type = pa.large_string()

                                    if pa.types.is_string(
                                        cur_arrow_type
                                    ) or pa.types.is_large_string(cur_arrow_type):
                                        out_s = (
                                            staged.lazy()
                                            .select(
                                                pl.coalesce(
                                                    [
                                                        pl.col("_i").cast(pl.String),
                                                        pl.col("_f").cast(pl.String),
                                                    ]
                                                ).alias("_out")
                                            )
                                            .collect()["_out"]
                                        )
                                        sidecar_path, schema, writer, cur_arrow_type = (
                                            safe_series_to_sidecar_batch(
                                                out_s,
                                                physical_name,
                                                sidecar_path,
                                                schema,
                                                writer,
                                                cur_arrow_type,
                                                temp_store,
                                                cancel=cancel,
                                                known_over53=sidecar_has_over53,
                                            )
                                        )
                                    else:
                                        arr = staged.get_column("_f").to_arrow().cast(pa.float64())
                                        writer.write_batch(
                                            pa.RecordBatch.from_arrays([arr], schema=schema)
                                        )
                                else:
                                    arr = staged.get_column("_i").to_arrow().cast(pa.int64())
                                    writer.write_batch(
                                        pa.RecordBatch.from_arrays([arr], schema=schema)
                                    )

                        done_units = processed_cols * max(1, num_batches) + (b_idx + 1)
                        total_units = len(target_set_ids) * max(1, num_batches)
                        pct = min(99, int((done_units * 100) // total_units))
                        progress(
                            pct,
                            t(
                                "engine.numbers.batch_progress",
                                col=col.name,
                                batch=b_idx + 1,
                                total=num_batches,
                            ),
                        )
                except BaseException:
                    writer.abort()
                    raise
                else:
                    writer.close()
                    created_sidecars.append(sidecar_path)
            else:
                # Physical row count is 0: infer dtype from inserted_updates if "number"
                if config.target_type == "number" and any(
                    isinstance(v, float) for v in inserted_updates.values()
                ):
                    cur_arrow_type = pa.float64()
                if any(isinstance(v, str) for v in inserted_updates.values()) and (
                    config.target_type != "text"
                ):
                    cur_arrow_type = pa.string()

            if pa.types.is_int64(cur_arrow_type):
                final_dtype: pl.DataType = pl.Int64()
            elif pa.types.is_float64(cur_arrow_type):
                final_dtype = pl.Float64()
            else:
                final_dtype = pl.String()

            new_col = ColumnRef(
                col_id=new_col_id,
                name=new_col_name,
                ipc_path=sidecar_path,
                physical_name=physical_name,
                dtype=final_dtype,
                is_date=False,
            )

            if config.in_place:
                updated_cols.append(new_col)
                cur_overlay = cur_overlay.without_columns([col.col_id])
                if inserted_updates:
                    cur_overlay = cur_overlay.with_edits({col.col_id: inserted_updates})
            else:
                updated_cols.append(col)
                updated_cols.append(new_col)
                if inserted_updates:
                    cur_overlay = cur_overlay.with_edits({new_col_id: inserted_updates})

            processed_cols += 1

    except BaseException:
        for p_sc in created_sidecars:
            temp_store.remove_file(p_sc)
        raise

    type_labels = {
        "text": t("engine.numbers.short_types.text"),
        "number": t("engine.numbers.short_types.number"),
        "float": t("engine.numbers.short_types.float"),
        "integer": t("engine.numbers.short_types.integer"),
    }
    t_lbl = type_labels.get(config.target_type, config.target_type)
    desc = t("engine.numbers.desc", type=t_lbl)
    new_snap = TableSnapshot(
        description=desc,
        physical_row_count=snapshot.physical_row_count,
        columns=tuple(updated_cols),
        base_row_ids_path=snapshot.base_row_ids_path,
        total_rows=snapshot.total_rows,
        view_row_ids_path=snapshot.view_row_ids_path,
        visible_rows=snapshot.visible_rows,
        active_filters=snapshot.active_filters,
        active_sorts=snapshot.active_sorts,
        overlay_version=snapshot.overlay_version,
    )
    progress(100, desc)
    return new_snap, cur_overlay, total_unparsable
