"""Calc row-wise date functions (scalar & vectorized Polars) for Phase 34e.

Supports DE & EN LibreOffice Calc date functions:
- `TODAY` / `HEUTE`, `NOW` / `JETZT`
- `YEAR` / `JAHR`, `MONTH` / `MONAT`, `DAY` / `TAG`
- `WEEKDAY` / `WOCHENTAG`, `ISOWEEKNUM` / `KALENDERWOCHE`
- `DATE` / `DATUM`, `DAYS` / `TAGE`

No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

import datetime
import math
import re
from collections.abc import Callable
from typing import Any

import polars as pl

from csv_editor.engine.calc_parser import (
    ERR_NUM,
    ERR_VALUE,
    CalcError,
    is_calc_error_value,
)
from csv_editor.engine.dates import (
    apply_tz_utc_normalization,
    build_parse_datetime_expr,
    coalesce_datetime_formats_expr,
    parse_datetime_series_adaptive,
)
from csv_editor.engine.numbers import parse_number_scalar
from csv_editor.i18n import t

# Excel/Calc serial date epoch: 1899-12-30 (matches Excel 1900 leap-year convention)
_EXCEL_EPOCH_DATE = datetime.date(1899, 12, 30)
_MIN_DATE_ORD = datetime.date(1, 1, 1).toordinal()
_MAX_DATE_ORD = datetime.date(9999, 12, 31).toordinal()
# Days between 1970-01-01 (Arrow Date32 epoch) and 1899-12-30
_EXCEL_TO_UNIX_DAYS = (_EXCEL_EPOCH_DATE - datetime.date(1970, 1, 1)).days  # -25569
_MIN_DATE32 = (datetime.date(1, 1, 1) - datetime.date(1970, 1, 1)).days
_MAX_DATE32 = (datetime.date(9999, 12, 31) - datetime.date(1970, 1, 1)).days

_FRAC_SEC_RE = re.compile(r"(\d{2}:\d{2}:\d{2})\.\d+")
_TZ_OFFSET_EXTRACT_RE = re.compile(r"\d{2}:\d{2}(?::\d{2})?([+-])(\d{2}):?(\d{2})$")
_TZ_SUFFIX_RE = re.compile(r"(\d{2}:\d{2}(?::\d{2})?)(?:[Zz]|[+-]\d{2}:?\d{2})$")
_COMPACT_YMD_RE = re.compile(r"^\d{8}$")

# Format order matching `dates.py` (`auto_dmy`: YMD -> DMY -> MDY)
_SCALAR_DATE_FORMATS: tuple[str, ...] = (
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
    "%Y/%m/%d %H:%M:%S",
    "%Y/%m/%d %H:%M",
    "%Y/%m/%d",
    "%Y.%m.%d %H:%M:%S",
    "%Y.%m.%d %H:%M",
    "%Y.%m.%d",
    "%d.%m.%Y %H:%M:%S",
    "%d.%m.%Y %H:%M",
    "%d.%m.%Y",
    "%d.%m.%y %H:%M:%S",
    "%d.%m.%y %H:%M",
    "%d.%m.%y",
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%d/%m/%Y",
    "%d/%m/%y %H:%M:%S",
    "%d/%m/%y %H:%M",
    "%d/%m/%y",
    "%d-%m-%Y %H:%M:%S",
    "%d-%m-%Y %H:%M",
    "%d-%m-%Y",
    "%d-%m-%y %H:%M:%S",
    "%d-%m-%y %H:%M",
    "%d-%m-%y",
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y %H:%M",
    "%m/%d/%Y",
    "%m/%d/%y %H:%M:%S",
    "%m/%d/%y %H:%M",
    "%m/%d/%y",
    "%m-%d-%Y %H:%M:%S",
    "%m-%d-%Y %H:%M",
    "%m-%d-%Y",
    "%m-%d-%y %H:%M:%S",
    "%m-%d-%y %H:%M",
    "%m-%d-%y",
    "%m.%d.%Y %H:%M:%S",
    "%m.%d.%Y %H:%M",
    "%m.%d.%Y",
    "%m.%d.%y %H:%M:%S",
    "%m.%d.%y %H:%M",
    "%m.%d.%y",
)

VALID_WEEKDAY_TYPES: frozenset[int] = frozenset({1, 2, 3, 11, 12, 13, 14, 15, 16, 17})
VALID_WEEKNUM_TYPES: frozenset[int] = frozenset({1, 2, 11, 12, 13, 14, 15, 16, 17, 21})

# Map WEEKNUM return_type (System 1) to ISO weekday of week start (Mon=1 .. Sun=7)
_WEEKNUM_START_ISO_WD: dict[int, int] = {
    1: 7,
    2: 1,
    11: 1,
    12: 2,
    13: 3,
    14: 4,
    15: 5,
    16: 6,
    17: 7,
}


def _to_finite_float(val: Any) -> float:
    if is_calc_error_value(val):
        raise CalcError(str(val), str(val))
    if val is None:
        return 0.0
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        f = float(val)
        if not math.isfinite(f):
            raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
        return f
    if isinstance(val, str):
        if not val.strip():
            return 0.0
        parsed = parse_number_scalar(val)
        if parsed is not None:
            f = float(parsed)
            if math.isfinite(f):
                return f
    raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))


def _excel_serial_to_date(days: int) -> datetime.date | None:
    """Convert Excel 1900 serial day number to `datetime.date` (correcting serial 1..59)."""
    if days < 1 or days > 2_958_465 or days == 60:
        return None
    if days < 60:
        return datetime.date(1899, 12, 31) + datetime.timedelta(days=days)
    return _EXCEL_EPOCH_DATE + datetime.timedelta(days=days)


def parse_calc_date_scalar(val: Any) -> datetime.date | None:
    """Parse a Calc cell value (ISO/DMY/MDY text or Excel serial number) into `datetime.date`."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, datetime.datetime):
        return val.date()
    if isinstance(val, datetime.date):
        return val
    if isinstance(val, (int, float)):
        f = float(val)
        if not math.isfinite(f):
            return None
        days = int(math.floor(f))
        if days == 0:
            return _EXCEL_EPOCH_DATE
        return _excel_serial_to_date(days)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        cleaned = _FRAC_SEC_RE.sub(r"\1", s)
        tz_match = _TZ_OFFSET_EXTRACT_RE.search(cleaned)
        tz_offset_min = 0
        if tz_match is not None:
            sign = 1 if tz_match.group(1) == "+" else -1
            tz_offset_min = sign * (int(tz_match.group(2)) * 60 + int(tz_match.group(3)))
        cleaned = _TZ_SUFFIX_RE.sub(r"\1", cleaned)
        for fmt in _SCALAR_DATE_FORMATS:
            try:
                parsed_dt = datetime.datetime.strptime(cleaned, fmt)
                if tz_offset_min != 0:
                    parsed_dt = parsed_dt - datetime.timedelta(minutes=tz_offset_min)
                return parsed_dt.date()
            except (ValueError, OverflowError):
                continue
        if _COMPACT_YMD_RE.match(cleaned):
            try:
                return datetime.datetime.strptime(cleaned, "%Y%m%d").date()
            except ValueError:
                pass
        # Optional Excel serial number stored as text (only if <= 7 digits and >= 1)
        num = parse_number_scalar(cleaned)
        if num is not None:
            f = float(num)
            if math.isfinite(f):
                days = int(math.floor(f))
                if days == 0:
                    return _EXCEL_EPOCH_DATE
                return _excel_serial_to_date(days)
    return None


def _require_calc_date(val: Any) -> datetime.date:
    if is_calc_error_value(val):
        raise CalcError(str(val), str(val))
    d = parse_calc_date_scalar(val)
    if d is None:
        raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
    return d


def build_parse_calc_date_expr(
    val_expr: pl.Expr,
    kind: str,
    *,
    stage_fn: Callable[[pl.Expr], pl.Expr] | None = None,
) -> pl.Expr:
    """Build a vectorized Polars `pl.Date` expression matching `parse_calc_date_scalar`."""
    if kind == "bool":
        return pl.lit(None, dtype=pl.Date)

    def _s(e: pl.Expr) -> pl.Expr:
        return stage_fn(e) if stage_fn is not None else e

    if kind == "num":
        f = _s(val_expr.cast(pl.Float64, strict=False))
        in_range = f.is_finite() & (f >= 0.0) & (f <= 2_958_465.0)
        days = _s(pl.when(in_range).then(f.floor()).otherwise(None).cast(pl.Int32, strict=False))
        adj_days = (
            pl.when((days >= 1) & (days < 60))
            .then(days + 1)
            .when(days == 60)
            .then(None)
            .otherwise(days)
        )
        return (adj_days + pl.lit(_EXCEL_TO_UNIX_DAYS, dtype=pl.Int32)).cast(pl.Date)

    # String or mixed column: reuse dates.py vectorized UTC-offset normalization, plus Excel serial
    # fallback for arbitrary expressions (including literals or nested string formulas).
    raw_str = _s(val_expr.cast(pl.String, strict=False).str.strip_chars())
    cleaned = _s(
        raw_str.str.replace(r"(\d{2}:\d{2}:\d{2})\.\d+", "$1").str.replace(
            r"(\d{2}:\d{2}(?::\d{2})?)(?:[Zz]|[+-]\d{2}:?\d{2})$", "$1"
        )
    )
    cleaned = _s(pl.when(cleaned.str.len_chars() == 0).then(None).otherwise(cleaned))

    dt_parsed = _s(coalesce_datetime_formats_expr(cleaned, _SCALAR_DATE_FORMATS))
    dt_candidates: list[pl.Expr] = [
        apply_tz_utc_normalization(dt_parsed, raw_str).cast(pl.Date),
        pl.when(cleaned.str.contains(r"^\d{8}$"))
        .then(cleaned.str.to_date("%Y%m%d", strict=False))
        .otherwise(None),
    ]
    serial_num = _s(cleaned.str.replace(",", ".", literal=True).cast(pl.Float64, strict=False))
    s_in_range = serial_num.is_finite() & (serial_num >= 0.0) & (serial_num <= 2_958_465.0)
    s_days = _s(
        pl.when(s_in_range)
        .then(serial_num.floor())
        .otherwise(None)
        .cast(pl.Int32, strict=False)
    )
    s_adj = (
        pl.when((s_days >= 1) & (s_days < 60))
        .then(s_days + 1)
        .when(s_days == 60)
        .then(None)
        .otherwise(s_days)
    )
    serial_date = (s_adj + pl.lit(_EXCEL_TO_UNIX_DAYS, dtype=pl.Int32)).cast(pl.Date)
    dt_candidates.append(serial_date)
    return pl.coalesce(dt_candidates)


def build_parse_calc_date_col_expr(col_name: str) -> pl.Expr:
    """Fast vectorized parser for a raw string column via `dates.build_parse_datetime_expr`."""
    return build_parse_datetime_expr(col_name, source_mode="auto_dmy").cast(pl.Date)


def parse_calc_date_series_adaptive(
    series: pl.Series,
    kind: str,
    *,
    format_hint: list[str] | None = None,
) -> pl.Series:
    """Adaptive short-circuit `pl.Date` batch parser matching `parse_calc_date_scalar`.

    Uses `dates.parse_datetime_series_adaptive()` (format cache + null-subset short-circuit +
    time-format skip when no `':'`), then checks only remaining unparsed rows for Excel
    serial numbers.
    """
    out_name = series.name or "_calc_date"
    n = len(series)
    if n == 0 or series.null_count() == n or kind == "bool":
        return pl.repeat(None, n, dtype=pl.Date, eager=True).alias(out_name)

    if kind == "num":
        return (
            pl.DataFrame({"_v": series})
            .lazy()
            .select(build_parse_calc_date_expr(pl.col("_v"), "num").alias(out_name))
            .collect()[out_name]
        )

    if series.dtype == pl.Date:
        return series.rename(out_name)
    if series.dtype == pl.Datetime or isinstance(series.dtype, pl.Datetime):
        return series.cast(pl.Date).rename(out_name)

    dt_s = parse_datetime_series_adaptive(
        series,
        source_mode="auto_dmy",
        normalize_tz=True,
        format_hint=format_hint,
    ).cast(pl.Date)

    raw_s = series.cast(pl.String, strict=False)
    still = dt_s.is_null() & raw_s.is_not_null()
    if bool(still.any()):
        rem_idx = still.arg_true()
        rem_s = raw_s.gather(rem_idx).str.strip_chars()
        serial_expr = pl.col("_s").str.replace(",", ".", literal=True).cast(
            pl.Float64, strict=False
        )
        s_in_range = (
            (pl.col("_s").str.len_chars() > 0)
            & serial_expr.is_finite()
            & (serial_expr >= 0.0)
            & (serial_expr <= 2_958_465.0)
        )
        s_days = (
            pl.when(s_in_range)
            .then(serial_expr.floor())
            .otherwise(None)
            .cast(pl.Int32, strict=False)
        )
        s_adj = (
            pl.when((s_days >= 1) & (s_days < 60))
            .then(s_days + 1)
            .when(s_days == 60)
            .then(None)
            .otherwise(s_days)
        )
        serial_date_s = (
            pl.DataFrame({"_s": rem_s})
            .lazy()
            .select(
                (s_adj + pl.lit(_EXCEL_TO_UNIX_DAYS, dtype=pl.Int32))
                .cast(pl.Date)
                .alias("_sd")
            )
            .collect()["_sd"]
        )
        hit = serial_date_s.is_not_null()
        if bool(hit.any()):
            dt_s = dt_s.scatter(rem_idx.filter(hit), serial_date_s.filter(hit))

    return dt_s.rename(out_name)


def compute_weekday_scalar(d: datetime.date, return_type: int) -> int:
    """Compute LibreOffice Calc `WEEKDAY(date; return_type)`."""
    if return_type not in VALID_WEEKDAY_TYPES:
        raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
    iso_wd = d.isoweekday()  # Monday=1 .. Sunday=7
    if return_type == 1:
        return (iso_wd % 7) + 1
    if return_type in (2, 11):
        return iso_wd
    if return_type == 3:
        return iso_wd - 1
    return ((iso_wd - (return_type - 10)) % 7) + 1


def compute_weekday_expr(date_expr: pl.Expr, return_type: int) -> pl.Expr:
    """Vectorized Polars expression for `WEEKDAY(date; return_type)`."""
    iso_wd = date_expr.dt.weekday().cast(pl.Int64)  # Monday=1 .. Sunday=7
    if return_type == 1:
        return (iso_wd % 7) + 1
    if return_type in (2, 11):
        return iso_wd
    if return_type == 3:
        return iso_wd - 1
    return ((iso_wd - (return_type - 10)) % 7) + 1


def compute_weeknum_scalar(d: datetime.date, return_type: int) -> int:
    """Compute LibreOffice Calc / Excel `WEEKNUM(date; [return_type=1])`."""
    if return_type not in VALID_WEEKNUM_TYPES:
        raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
    if return_type == 21:
        return int(d.isocalendar().week)
    start_iso = _WEEKNUM_START_ISO_WD[return_type]
    jan1_iso = datetime.date(d.year, 1, 1).isoweekday()
    doy = d.timetuple().tm_yday
    offset = (jan1_iso - start_iso) % 7
    return ((doy - 1 + offset) // 7) + 1


def compute_weeknum_expr(date_expr: pl.Expr, return_type: int) -> pl.Expr:
    """Vectorized Polars expression for `WEEKNUM(date; [return_type=1])`."""
    if return_type == 21:
        return date_expr.dt.week().cast(pl.Int64)
    start_iso = _WEEKNUM_START_ISO_WD[return_type]
    jan1 = pl.date(date_expr.dt.year(), 1, 1)
    jan1_iso = jan1.dt.weekday().cast(pl.Int64)
    doy = date_expr.dt.ordinal_day().cast(pl.Int64)
    offset = (jan1_iso - start_iso) % 7
    return ((doy - 1 + offset) // 7) + 1


def compute_date_from_ymd_scalar(year: int, month: int, day: int) -> str:
    """Compute LibreOffice Calc `DATE(year; month; day)` with overflow/underflow support."""
    if year < 0 or year > 9999:
        raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
    # Adjust month overflow/underflow (e.g. month=13 -> next year Jan, month=0 -> prev year Dec)
    y_delta, m_rem = divmod(month - 1, 12)
    adj_y = year + y_delta
    adj_m = m_rem + 1
    if adj_y < 1 or adj_y > 9999:
        raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
    base = datetime.date(adj_y, adj_m, 1)
    target_ord = base.toordinal() + (day - 1)
    if target_ord < _MIN_DATE_ORD or target_ord > _MAX_DATE_ORD:
        raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
    return datetime.date.fromordinal(target_ord).isoformat()


def build_date_from_ymd_expr(
    y_expr: pl.Expr,
    m_expr: pl.Expr,
    d_expr: pl.Expr,
    *,
    stage_fn: Callable[[pl.Expr], pl.Expr] | None = None,
) -> tuple[pl.Expr, pl.Expr]:
    """Vectorized Polars `DATE(year; month; day)` -> `(iso_str_expr, num_err_expr)`."""

    def _s(e: pl.Expr) -> pl.Expr:
        return stage_fn(e) if stage_fn is not None else e

    y_f = _s(y_expr.cast(pl.Float64, strict=False))
    m_f = _s(m_expr.cast(pl.Float64, strict=False))
    d_f = _s(d_expr.cast(pl.Float64, strict=False))
    in_bounds = _s(
        y_f.is_finite()
        & m_f.is_finite()
        & d_f.is_finite()
        & (y_f >= 0.0)
        & (y_f <= 9999.0)
        & (m_f.abs() <= 1e7)
        & (d_f.abs() <= 1e7)
    )
    y_i = _s(pl.when(in_bounds).then(y_f).otherwise(2000.0).cast(pl.Int64, strict=False))
    m_i = _s(pl.when(in_bounds).then(m_f).otherwise(1.0).cast(pl.Int64, strict=False))
    d_i = _s(pl.when(in_bounds).then(d_f).otherwise(1.0).cast(pl.Int64, strict=False))

    # Euclidean floor division for month overflow/underflow
    m_zero = _s(m_i - 1)
    y_delta = _s((m_zero.cast(pl.Float64) / 12.0).floor().cast(pl.Int64))
    adj_y = _s(y_i + y_delta)
    adj_m = _s(m_zero - y_delta * 12 + 1)

    valid_ym = _s(in_bounds & (y_i >= 0) & (y_i <= 9999) & (adj_y >= 1) & (adj_y <= 9999))
    safe_y = pl.when(valid_ym).then(adj_y).otherwise(2000).cast(pl.Int32)
    safe_m = pl.when(valid_ym).then(adj_m).otherwise(1).cast(pl.Int8)
    base_d32 = pl.date(safe_y, safe_m, pl.lit(1, dtype=pl.Int8)).cast(pl.Int32).cast(pl.Int64)
    target_d32 = _s(base_d32 + (d_i - 1))
    valid_all = _s(valid_ym & (target_d32 >= _MIN_DATE32) & (target_d32 <= _MAX_DATE32))

    safe_d32 = _s(pl.when(valid_all).then(target_d32).otherwise(0).cast(pl.Int32).cast(pl.Date))
    iso_str = pl.when(valid_all).then(safe_d32.dt.strftime("%Y-%m-%d")).otherwise(None)
    num_err = pl.when(~valid_all).then(pl.lit(ERR_NUM)).otherwise(None)
    return iso_str, num_err


def eval_date_func_scalar(canon: str, orig_name: str, args: list[Any]) -> Any:
    """Evaluate a Calc date function on already-evaluated scalar arguments."""
    if canon == "TODAY":
        if len(args) != 0:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        return datetime.date.today().isoformat()

    if canon == "NOW":
        if len(args) != 0:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if canon == "YEAR":
        if len(args) != 1:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        return _require_calc_date(args[0]).year

    if canon == "MONTH":
        if len(args) != 1:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        return _require_calc_date(args[0]).month

    if canon == "DAY":
        if len(args) != 1:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        return _require_calc_date(args[0]).day

    if canon == "WEEKDAY":
        if not (1 <= len(args) <= 2):
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        d = _require_calc_date(args[0])
        rt = (
            int(math.trunc(_to_finite_float(args[1])))
            if len(args) == 2 and args[1] is not None
            else 1
        )
        return compute_weekday_scalar(d, rt)

    if canon == "WEEKNUM":
        if not (1 <= len(args) <= 2):
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        d = _require_calc_date(args[0])
        rt = (
            int(math.trunc(_to_finite_float(args[1])))
            if len(args) == 2 and args[1] is not None
            else 1
        )
        return compute_weeknum_scalar(d, rt)

    if canon == "ISOWEEKNUM":
        if len(args) != 1:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        d = _require_calc_date(args[0])
        return int(d.isocalendar().week)

    if canon == "DATE":
        if len(args) != 3:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        yf = _to_finite_float(args[0])
        mf = _to_finite_float(args[1])
        df = _to_finite_float(args[2])
        if not (0.0 <= yf <= 9999.0) or abs(mf) > 1e7 or abs(df) > 1e7:
            raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
        y = int(math.trunc(yf))
        m = int(math.trunc(mf))
        day = int(math.trunc(df))
        return compute_date_from_ymd_scalar(y, m, day)

    if canon == "DAYS":
        if len(args) != 2:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        d_end = _require_calc_date(args[0])
        d_start = _require_calc_date(args[1])
        return (d_end - d_start).days

    raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
