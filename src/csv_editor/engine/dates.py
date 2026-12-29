"""Vectorized out-of-core date parsing, formatting, and chronological sort detection.

100% Qt-free engine module operating strictly on 65,536-row batches via `TempStore`.
Supports LibreOffice Calc-style date format codes (`TT.MM.JJJJ`, `JJJJ-MM-TT`,
`DD.MM.YYYY`, `HH:MM:SS`) as well as `strftime` (`%d.%m.%Y`), ambiguous DMY/MDY/YMD
source modes, Excel serial dates, Unix timestamps, German/English month names, and
lossless preservation of unparsable text cells (`keep_unparsed=True`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import polars as pl
import pyarrow as pa

from csv_editor.engine._arrow_utils import build_pid_membership
from csv_editor.engine.exporter import read_columns_for_physical_ids, read_row_ids_slice
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    INSERTED_ROW_BIT,
    CancelToken,
    ColumnRef,
    DateConversionConfig,
    DateOrderMode,
    ImportColumnType,
    ProgressCallback,
    TableSnapshot,
    noop_progress,
)
from csv_editor.i18n import t

# ---------------------------------------------------------------------------
# LibreOffice Calc Presets & Localized Month Names
# ---------------------------------------------------------------------------

DATE_FORMAT_PRESETS: tuple[tuple[str, str], ...] = (
    ("31.12.1999 (TT.MM.JJJJ)", "TT.MM.JJJJ"),
    ("31.12.99 (TT.MM.JJ)", "TT.MM.JJ"),
    ("1999-12-31 (JJJJ-MM-TT)", "JJJJ-MM-TT"),
    ("12/31/1999 (MM/TT/JJJJ)", "MM/TT/JJJJ"),
    ("31/12/1999 (TT/MM/JJJJ)", "TT/MM/JJJJ"),
    ("31.12.1999 13:37 (TT.MM.JJJJ HH:MM)", "TT.MM.JJJJ HH:MM"),
    ("31.12.1999 13:37:00 (TT.MM.JJJJ HH:MM:SS)", "TT.MM.JJJJ HH:MM:SS"),
    ("1999-12-31 13:37:00 (JJJJ-MM-TT HH:MM:SS)", "JJJJ-MM-TT HH:MM:SS"),
    ("31. Dez 1999 (TT. MMM JJJJ)", "TT. MMM JJJJ"),
    ("Dezember 1999 (MMMM JJJJ)", "MMMM JJJJ"),
    ("Q4 1999 (Q JJJJ)", "Q JJJJ"),
    ("KW 52 / 1999 (KW / JJJJ)", "KW / JJJJ"),
)


def get_date_format_presets() -> tuple[tuple[str, str], ...]:
    """Return localized LibreOffice Calc date format preset `(label, pattern)` pairs."""
    return (
        (t("engine.dates.presets.dmy_4"), "TT.MM.JJJJ"),
        (t("engine.dates.presets.dmy_2"), "TT.MM.JJ"),
        (t("engine.dates.presets.ymd"), "JJJJ-MM-TT"),
        (t("engine.dates.presets.mdy_slash"), "MM/TT/JJJJ"),
        (t("engine.dates.presets.dmy_slash"), "TT/MM/JJJJ"),
        (t("engine.dates.presets.dmy_hm"), "TT.MM.JJJJ HH:MM"),
        (t("engine.dates.presets.dmy_hms"), "TT.MM.JJJJ HH:MM:SS"),
        (t("engine.dates.presets.ymd_hms"), "JJJJ-MM-TT HH:MM:SS"),
        (t("engine.dates.presets.dmy_abbr"), "TT. MMM JJJJ"),
        (t("engine.dates.presets.month_year"), "MMMM JJJJ"),
        (t("engine.dates.presets.quarter_year"), "Q JJJJ"),
        (t("engine.dates.presets.iso_week"), "KW / JJJJ"),
    )


SOURCE_MODE_OPTIONS: tuple[tuple[str, DateOrderMode], ...] = (
    ("Automatisch — Europa (TMJ bevorzugt)", "auto_dmy"),
    ("Tag-Monat-Jahr (TMJ / Deutsch)", "dmy"),
    ("Monat-Tag-Jahr (MTJ / US)", "mdy"),
    ("Jahr-Monat-Tag (1999-12-31 · JJJJ-MM-TT)", "ymd"),
    ("Excel-Serienzahl (z. B. 45658)", "excel_serial"),
    ("Unix-Zeitstempel (Sek. / Millisek.)", "unix_ts"),
    ("Benutzerdefiniertes Quellformat", "custom"),
)


def get_source_mode_options() -> tuple[tuple[str, DateOrderMode], ...]:
    """Return localized `(label, DateOrderMode)` choices for date parsing."""
    return (
        (t("engine.dates.source_modes.auto_dmy"), "auto_dmy"),
        (t("engine.dates.source_modes.dmy"), "dmy"),
        (t("engine.dates.source_modes.mdy"), "mdy"),
        (t("engine.dates.source_modes.ymd"), "ymd"),
        (t("engine.dates.source_modes.excel_serial"), "excel_serial"),
        (t("engine.dates.source_modes.unix_ts"), "unix_ts"),
        (t("engine.dates.source_modes.custom"), "custom"),
    )


IMPORT_COLUMN_TYPE_OPTIONS: tuple[tuple[str, ImportColumnType], ...] = (
    ("Standard", "auto"),
    ("Text", "text"),
    ("Zahl (Auto: Ganz-/Dezimalzahl)", "number"),
    ("Ganzzahl (Int64)", "integer"),
    ("Dezimalzahl (Float64)", "float"),
    ("Datum (TMJ)", "date_dmy"),
    ("Datum (MTJ / US)", "date_mdy"),
    ("Datum (JMT)", "date_ymd"),
)


def get_import_column_type_options() -> tuple[tuple[str, ImportColumnType], ...]:
    """Return localized `(label, ImportColumnType)` choices for the Import Wizard."""
    return (
        (t("engine.dates.import_col_types.auto"), "auto"),
        (t("engine.dates.import_col_types.text"), "text"),
        (t("engine.dates.import_col_types.number"), "number"),
        (t("engine.dates.import_col_types.integer"), "integer"),
        (t("engine.dates.import_col_types.float"), "float"),
        (t("engine.dates.import_col_types.date_dmy"), "date_dmy"),
        (t("engine.dates.import_col_types.date_mdy"), "date_mdy"),
        (t("engine.dates.import_col_types.date_ymd"), "date_ymd"),
    )

_EN_TO_DE_MONTH_FULL: tuple[tuple[str, str], ...] = (
    ("January", "Januar"),
    ("February", "Februar"),
    ("March", "März"),
    ("May", "Mai"),
    ("June", "Juni"),
    ("July", "Juli"),
    ("October", "Oktober"),
    ("December", "Dezember"),
)

_EN_TO_DE_MONTH_ABBR: tuple[tuple[str, str], ...] = (
    ("Mar", "Mär"),
    ("May", "Mai"),
    ("Oct", "Okt"),
    ("Dec", "Dez"),
)

# Format candidate lists per source mode (longest / most specific first)
_YMD_DATETIME_FORMATS: tuple[str, ...] = (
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
)

_DMY_DATETIME_FORMATS: tuple[str, ...] = (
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
)

_MDY_DATETIME_FORMATS: tuple[str, ...] = (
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

_YMD_2Y_DATETIME_FORMATS: tuple[str, ...] = (
    "%y-%m-%dT%H:%M:%S",
    "%y-%m-%d %H:%M:%S",
    "%y-%m-%dT%H:%M",
    "%y-%m-%d %H:%M",
    "%y-%m-%d",
    "%y/%m/%d %H:%M:%S",
    "%y/%m/%d %H:%M",
    "%y/%m/%d",
    "%y.%m.%d %H:%M:%S",
    "%y.%m.%d %H:%M",
    "%y.%m.%d",
)

_YMD_2Y_AUTO_DATETIME_FORMATS: tuple[str, ...] = tuple(
    f for f in _YMD_2Y_DATETIME_FORMATS if "." not in f
)

_DMY_DATETIME_FORMATS_SET: frozenset[str] = frozenset(_DMY_DATETIME_FORMATS)
_MDY_DATETIME_FORMATS_SET: frozenset[str] = frozenset(_MDY_DATETIME_FORMATS)
_COMPACT_YMD_TOKEN: str = "__COMPACT_YMD__"

# Pre-filtered date-only format subsets (used when a batch contains no ':')
_YMD_DATE_ONLY_FORMATS: tuple[str, ...] = tuple(f for f in _YMD_DATETIME_FORMATS if ":" not in f)
_YMD_2Y_DATE_ONLY_FORMATS: tuple[str, ...] = tuple(
    f for f in _YMD_2Y_DATETIME_FORMATS if ":" not in f
)
_DMY_DATE_ONLY_FORMATS: tuple[str, ...] = tuple(f for f in _DMY_DATETIME_FORMATS if ":" not in f)
_MDY_DATE_ONLY_FORMATS: tuple[str, ...] = tuple(f for f in _MDY_DATETIME_FORMATS if ":" not in f)

_CALC_TOKEN_RE = re.compile(
    r"(JJJJ|YYYY|JJ|YY|MMMM|MMM|MM|mm|TT|DD|HH|hh|SS|ss|WW|KW|(?<![A-Za-z0-9])Q(?![A-Za-z0-9]))"
)

# Sentinel for quarter replacement in formatted output (not a valid strftime code)
_QUARTER_SENTINEL = "__CSV_ED_Q__"

# Regex to pre-screen non-empty strings for chronological date sort detection
_SORT_DATE_RE = re.compile(
    r"^(?:"
    r"\d{1,2}\.\d{1,2}\.(?:\d{2}|\d{4})(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?"
    r"|\d{4}-\d{1,2}-\d{1,2}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?"
    r"|\d{1,2}/\d{1,2}/(?:\d{2}|\d{4})(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?"
    r"|\d{1,2}-\d{1,2}-(?:\d{2}|\d{4})(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?"
    r")$",
    re.IGNORECASE,
)

# Year-width guard patterns so Polars/chrono '%Y' never silently accepts 2-digit years (e.g.
# '01.02.24' -> year 0024 or 0001) and '%y' only matches 2-digit years.
_YMD_FMT_HEAD_RE = re.compile(r"^%Y([./-])%m\1%d")
_YMD_2Y_FMT_HEAD_RE = re.compile(r"^%y([./-])%m\1%d")
_DMY_OR_MDY_4Y_HEAD_RE = re.compile(r"^%(?:d|m)([./-])%(?:m|d)\1%Y")
_DMY_OR_MDY_2Y_HEAD_RE = re.compile(r"^%(?:d|m)([./-])%(?:m|d)\1%y")
_YEAR_GUARD_CACHE: dict[str, str | None] = {}


def _get_year_width_guard_regex(fmt: str) -> str | None:
    """Return a Rust-compatible regex enforcing 4-digit `%Y` vs 2-digit `%y` for `fmt`."""
    if fmt in _YEAR_GUARD_CACHE:
        return _YEAR_GUARD_CACHE[fmt]
    guard: str | None = None
    m = _YMD_FMT_HEAD_RE.match(fmt)
    if m is not None:
        sep = re.escape(m.group(1))
        guard = rf"^\d{{4}}{sep}\d{{1,2}}{sep}\d{{1,2}}(?:[ T]|$)"
    else:
        m = _YMD_2Y_FMT_HEAD_RE.match(fmt)
        if m is not None:
            sep = re.escape(m.group(1))
            guard = rf"^\d{{2}}{sep}\d{{1,2}}{sep}\d{{1,2}}(?:[ T]|$)"
        else:
            m = _DMY_OR_MDY_4Y_HEAD_RE.match(fmt)
            if m is not None:
                sep = re.escape(m.group(1))
                guard = rf"^\d{{1,2}}{sep}\d{{1,2}}{sep}\d{{4}}(?:[ T]|$)"
            else:
                m = _DMY_OR_MDY_2Y_HEAD_RE.match(fmt)
                if m is not None:
                    sep = re.escape(m.group(1))
                    guard = rf"^\d{{1,2}}{sep}\d{{1,2}}{sep}\d{{2}}(?:[ T]|$)"
                elif "%Y" in fmt and "%y" not in fmt and "%Y%" not in fmt:
                    # Custom format with separated 4-digit year (e.g. '%d. %b %Y')
                    guard = r"(?:^|\D)\d{4}(?:\D|$)"
    _YEAR_GUARD_CACHE[fmt] = guard
    return guard

# Excel serial epoch: 1899-12-30 accounts for Excel's 1900 leap-year bug (serial >= 61)
_EXCEL_EPOCH_US = int(
    (datetime(1899, 12, 30) - datetime(1970, 1, 1)).total_seconds() * 1_000_000
)
_ONE_DAY_US: int = 86_400_000_000
_MIN_DATETIME_US: int = -62_135_596_800_000_000  # 0001-01-01T00:00:00
_MAX_DATETIME_US: int = 253_402_300_799_999_999  # 9999-12-31T23:59:59.999999
_ExtendedDateOrderMode = DateOrderMode | Literal["auto", "auto_mdy", "auto_ymd"]
_TWO_PART_DATE_RE = re.compile(r"^(\d{1,2})([./-])(\d{1,2})\2(\d{2}|\d{4})(?:[ T]|$)")
_ISO_YMD_DATE_RE = re.compile(r"^\d{4}([./-])\d{1,2}\1\d{1,2}(?:[ T]|$)")


def _is_valid_iso_ymd_sample(s: str) -> bool:
    if _ISO_YMD_DATE_RE.match(s) is not None:
        return True
    if len(s) == 8 and s.isdigit():
        try:
            datetime.strptime(s, "%Y%m%d")
            return True
        except ValueError:
            return False
    return False


def resolve_column_date_mode(
    samples: Sequence[Any],
    requested_mode: DateOrderMode = "auto_dmy",
) -> _ExtendedDateOrderMode:
    """Resolve column-wide DMY vs MDY order in `auto_dmy` mode to prevent row-wise flipping.

    When ISO/YMD dates coexist with DMY or MDY dates in the same column, keeps an `auto_*`
    mode (`"auto_dmy"` / `"auto_mdy"`) so ISO rows are preserved instead of dropped.
    """
    if requested_mode != "auto_dmy":
        return requested_mode
    dmy_only = 0
    mdy_only = 0
    has_ymd = False
    for val in samples:
        if val is None:
            continue
        s = str(val).strip()
        if not s:
            continue
        if _is_valid_iso_ymd_sample(s):
            has_ymd = True
            continue
        m = _TWO_PART_DATE_RE.match(s)
        if m is None:
            continue
        p1 = int(m.group(1))
        p2 = int(m.group(3))
        if p1 > 12 and 1 <= p2 <= 12:
            dmy_only += 1
        elif p2 > 12 and 1 <= p1 <= 12:
            mdy_only += 1
    if mdy_only > 0 and dmy_only == 0:
        return "auto_mdy" if has_ymd else "mdy"
    if dmy_only > 0 and mdy_only == 0:
        return "auto_dmy" if has_ymd else "dmy"
    return "auto_dmy"


# ---------------------------------------------------------------------------
# LibreOffice Calc Format Pattern Translator
# ---------------------------------------------------------------------------


def translate_calc_date_pattern(pattern: str) -> str:
    """Translate German/English LibreOffice Calc date format tokens to `strftime` codes.

    If `pattern` already contains `%`-directives (e.g. `%d.%m.%Y`), it is returned as-is.
    Supports:
    - `JJJJ` / `YYYY` -> `%Y`, `JJ` / `YY` -> `%y`
    - `MMMM` -> `%B`, `MMM` -> `%b`
    - `MM` -> `%M` when adjacent to `:` (minutes in `HH:MM` / `MM:SS`), else `%m` (month)
    - `mm` -> `%M` (minute)
    - `TT` / `DD` -> `%d`
    - `HH` / `hh` -> `%H`
    - `SS` / `ss` -> `%S`
    - `WW` -> `%V`, `KW` -> `KW %V` (unless `WW` is also present in the pattern)
    - `Q` -> `Q__CSV_ED_Q__` (substituted with quarter 1..4 during formatting)
    """
    raw = pattern.strip()
    if not raw:
        return "%d.%m.%Y"
    if "%" in raw:
        return raw

    has_ww = "WW" in raw

    def _replace(match: re.Match[str]) -> str:
        tok = match.group(0)
        start, end = match.span()
        if tok in ("JJJJ", "YYYY"):
            return "%Y"
        if tok in ("JJ", "YY"):
            return "%y"
        if tok == "MMMM":
            return "%B"
        if tok == "MMM":
            return "%b"
        if tok == "MM":
            prev_ch = raw[start - 1] if start > 0 else ""
            next_ch = raw[end] if end < len(raw) else ""
            if prev_ch == ":" or next_ch == ":":
                return "%M"
            return "%m"
        if tok == "mm":
            return "%M"
        if tok in ("TT", "DD"):
            return "%d"
        if tok in ("HH", "hh"):
            return "%H"
        if tok in ("SS", "ss"):
            return "%S"
        if tok == "WW":
            return "%V"
        if tok == "KW":
            return "KW" if has_ww else "KW %V"
        if tok == "Q":
            return f"Q{_QUARTER_SENTINEL}"
        return tok

    return _CALC_TOKEN_RE.sub(_replace, raw)


# ---------------------------------------------------------------------------
# Vectorized Polars Parsing & Formatting (Batch-Level)
# ---------------------------------------------------------------------------


def _clean_date_string_expr(col_expr: pl.Expr) -> pl.Expr:
    """Trim whitespace, strip trailing ISO timezone / fractional seconds, map empty to null."""
    cleaned = col_expr.cast(pl.String).str.strip_chars()
    cleaned = cleaned.str.replace(r"(\d{2}:\d{2}:\d{2})\.\d+", "$1")
    cleaned = cleaned.str.replace(r"(\d{2}:\d{2}(?::\d{2})?)(?:[Zz]|[+-]\d{2}:?\d{2})$", "$1")
    return pl.when(cleaned.str.len_chars() == 0).then(None).otherwise(cleaned)


def _extract_tz_offset_us_expr(col_expr: pl.Expr) -> pl.Expr:
    """Extract ISO timezone offset (`+HH:MM` / `-HHMM`) as signed microseconds, else 0."""
    raw = col_expr.cast(pl.String).str.strip_chars()
    groups = raw.str.extract_groups(
        r"\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?<sign>[+-])(?<hh>\d{2}):?(?<mm>\d{2})$"
    )
    sign_str = groups.struct.field("sign")
    hh = groups.struct.field("hh").cast(pl.Int64, strict=False).fill_null(0)
    mm = groups.struct.field("mm").cast(pl.Int64, strict=False).fill_null(0)
    total_us = (hh * 60 + mm) * 60_000_000
    return (
        pl.when(sign_str == "+")
        .then(total_us)
        .when(sign_str == "-")
        .then(-total_us)
        .otherwise(0)
    )


def apply_tz_utc_normalization(dt_expr: pl.Expr, raw_col: pl.Expr) -> pl.Expr:
    """Convert parsed naive datetime with an explicit ISO `[+-]HH:MM` suffix to UTC."""
    # Single evaluation of `dt_expr` and `offset_us` (null - offset == null, dt - 0 == dt)
    offset_us = _extract_tz_offset_us_expr(raw_col)
    return (dt_expr.cast(pl.Int64) - offset_us).cast(pl.Datetime("us"))


def coalesce_datetime_formats_expr(
    cleaned: pl.Expr,
    formats: tuple[str, ...],
    *,
    include_compact_ymd: bool = False,
) -> pl.Expr:
    """Build a `pl.coalesce(...)` expression across candidate formats with `%Y`/`%y` guards."""
    exprs: list[pl.Expr] = []
    for fmt in formats:
        parsed_fmt = cleaned.str.to_datetime(fmt, strict=False, time_unit="us")
        guard_re = _get_year_width_guard_regex(fmt)
        if guard_re is not None:
            parsed_fmt = (
                pl.when(cleaned.str.contains(guard_re)).then(parsed_fmt).otherwise(None)
            )
        exprs.append(parsed_fmt)
    if include_compact_ymd:
        exprs.append(
            pl.when(cleaned.str.contains(r"^\d{8}$"))
            .then(cleaned.str.to_date("%Y%m%d", strict=False).cast(pl.Datetime("us")))
            .otherwise(None)
        )
    return pl.coalesce(exprs)


def _coalesce_datetime_formats(
    cleaned: pl.Expr,
    formats: tuple[str, ...],
    *,
    include_compact_ymd: bool = False,
) -> pl.Expr:
    """Build a single `pl.coalesce(...)` expression across candidate `strftime` formats."""
    return coalesce_datetime_formats_expr(
        cleaned, formats, include_compact_ymd=include_compact_ymd
    )


def build_parse_datetime_expr(
    col_name: str,
    source_mode: DateOrderMode | Literal["auto", "auto_mdy", "auto_ymd"] = "auto_dmy",
    custom_source_format: str = "",
    *,
    normalize_tz: bool = True,
) -> pl.Expr:
    """Build a vectorized Polars expression parsing `col_name` into `pl.Datetime('us')`."""
    raw_col = pl.col(col_name)
    cleaned = _clean_date_string_expr(raw_col)

    if source_mode == "dmy":
        parsed = _coalesce_datetime_formats(cleaned, _DMY_DATETIME_FORMATS)
        return apply_tz_utc_normalization(parsed, raw_col) if normalize_tz else parsed

    if source_mode == "mdy":
        parsed = _coalesce_datetime_formats(cleaned, _MDY_DATETIME_FORMATS)
        return apply_tz_utc_normalization(parsed, raw_col) if normalize_tz else parsed

    if source_mode == "ymd":
        parsed = _coalesce_datetime_formats(
            cleaned, _YMD_DATETIME_FORMATS, include_compact_ymd=True
        )
        return apply_tz_utc_normalization(parsed, raw_col) if normalize_tz else parsed

    if source_mode == "auto_mdy":
        parsed = _coalesce_datetime_formats(
            cleaned,
            _YMD_DATETIME_FORMATS + _MDY_DATETIME_FORMATS + _DMY_DATETIME_FORMATS,
            include_compact_ymd=True,
        )
        return apply_tz_utc_normalization(parsed, raw_col) if normalize_tz else parsed

    if source_mode == "auto_ymd":
        parsed = _coalesce_datetime_formats(
            cleaned,
            _YMD_DATETIME_FORMATS
            + _YMD_2Y_AUTO_DATETIME_FORMATS
            + _DMY_DATETIME_FORMATS
            + _MDY_DATETIME_FORMATS,
            include_compact_ymd=True,
        )
        return apply_tz_utc_normalization(parsed, raw_col) if normalize_tz else parsed

    if source_mode == "auto_dmy":
        parsed = _coalesce_datetime_formats(
            cleaned,
            _YMD_DATETIME_FORMATS + _DMY_DATETIME_FORMATS + _MDY_DATETIME_FORMATS,
            include_compact_ymd=True,
        )
        return apply_tz_utc_normalization(parsed, raw_col) if normalize_tz else parsed

    if source_mode == "excel_serial":
        num = cleaned.str.replace(",", ".", literal=True).cast(pl.Float64, strict=False)
        valid = (
            pl.when(
                num.is_finite()
                & (num >= 1.0)
                & (num <= 2_958_465.0)
                & ~((num >= 60.0) & (num < 61.0))
            )
            .then(num)
            .otherwise(None)
        )
        adj_us = pl.when(valid < 60.0).then(pl.lit(_ONE_DAY_US, dtype=pl.Int64)).otherwise(0)
        epoch_us = (
            pl.lit(_EXCEL_EPOCH_US, dtype=pl.Int64)
            + adj_us
            + (valid * 86_400_000_000.0).round(0).cast(pl.Int64)
        )
        return epoch_us.cast(pl.Datetime("us"))

    if source_mode == "unix_ts":
        num = cleaned.str.replace(",", ".", literal=True).cast(pl.Float64, strict=False)
        fin = pl.when(num.is_finite()).then(num).otherwise(None)
        abs_n = fin.abs()
        # Handle nanoseconds (>=1e17), microseconds (>=1e14), milliseconds (>=1e11), else seconds
        us_f = (
            pl.when(abs_n >= 1e17)
            .then((fin / 1_000.0).round(0))
            .when(abs_n >= 1e14)
            .then(fin.round(0))
            .when(abs_n >= 1e11)
            .then((fin * 1_000.0).round(0))
            .otherwise((fin * 1_000_000.0).round(0))
        )
        valid_us = (
            pl.when(
                us_f.is_finite()
                & (us_f >= float(_MIN_DATETIME_US))
                & (us_f <= float(_MAX_DATETIME_US))
            )
            .then(us_f.cast(pl.Int64))
            .otherwise(None)
        )
        return valid_us.cast(pl.Datetime("us"))

    if source_mode == "custom":
        fmt = translate_calc_date_pattern(custom_source_format)
        dt_expr = cleaned.str.to_datetime(fmt, strict=False, time_unit="us")
        d_expr = cleaned.str.to_date(fmt, strict=False).cast(pl.Datetime("us"))
        parsed = pl.coalesce([dt_expr, d_expr])
        guard_re = _get_year_width_guard_regex(fmt)
        if guard_re is not None:
            parsed = pl.when(cleaned.str.contains(guard_re)).then(parsed).otherwise(None)
        return apply_tz_utc_normalization(parsed, raw_col) if normalize_tz else parsed

    parsed = _coalesce_datetime_formats(
        cleaned,
        _YMD_DATETIME_FORMATS + _DMY_DATETIME_FORMATS + _MDY_DATETIME_FORMATS,
        include_compact_ymd=True,
    )
    return apply_tz_utc_normalization(parsed, raw_col) if normalize_tz else parsed


def format_datetime_expr(
    dt_expr: pl.Expr,
    target_format: str = "TT.MM.JJJJ",
    locale: Literal["de", "en"] = "de",
) -> pl.Expr:
    """Format a `pl.Datetime` expression using Calc or `strftime` format patterns."""
    strftime_fmt = translate_calc_date_pattern(target_format)
    formatted = dt_expr.dt.strftime(strftime_fmt)

    if _QUARTER_SENTINEL in strftime_fmt:
        q_str = dt_expr.dt.quarter().cast(pl.String)
        parts = strftime_fmt.split(_QUARTER_SENTINEL)
        # Reconstruct formatted string with vectorized quarter number
        expr_parts: list[pl.Expr] = []
        for idx, part in enumerate(parts):
            if part:
                expr_parts.append(dt_expr.dt.strftime(part))
            if idx < len(parts) - 1:
                expr_parts.append(q_str)
        formatted = pl.concat_str(expr_parts) if len(expr_parts) > 1 else expr_parts[0]

    if locale == "de":
        if "%B" in strftime_fmt:
            for en_name, de_name in _EN_TO_DE_MONTH_FULL:
                formatted = formatted.str.replace_all(en_name, de_name, literal=True)
        if "%b" in strftime_fmt:
            for en_abbr, de_abbr in _EN_TO_DE_MONTH_ABBR:
                formatted = formatted.str.replace_all(en_abbr, de_abbr, literal=True)

    return formatted


def _try_parse_single_format_unguarded(
    s_sub: pl.Series,
    fmt: str,
    *,
    is_custom: bool = False,
) -> pl.Series:
    """Parse a string Series with one format, using faster `str.to_date` for date-only formats."""
    if fmt == _COMPACT_YMD_TOKEN:
        if not bool(s_sub.str.contains(r"^\d{8}$").any()):
            return pl.repeat(None, len(s_sub), dtype=pl.Datetime("us"), eager=True)
        return (
            pl.DataFrame({"_c": s_sub})
            .lazy()
            .select(
                pl.when(pl.col("_c").str.contains(r"^\d{8}$"))
                .then(pl.col("_c").str.to_date("%Y%m%d", strict=False).cast(pl.Datetime("us")))
                .otherwise(None)
                .alias("_dt")
            )
            .collect()["_dt"]
        )
    if is_custom:
        has_time_tok = any(tok in fmt for tok in ("%H", "%I", "%M", "%S", "%T", "%R"))
        if has_time_tok:
            p = s_sub.str.to_datetime(fmt, strict=False, time_unit="us")
            still = p.is_null() & s_sub.is_not_null()
            if bool(still.any()):
                rem_idx = still.arg_true()
                p2 = s_sub.gather(rem_idx).str.to_date(fmt, strict=False).cast(pl.Datetime("us"))
                hit2 = p2.is_not_null()
                if bool(hit2.any()):
                    p = p.scatter(rem_idx.filter(hit2), p2.filter(hit2))
            return p
        p = s_sub.str.to_date(fmt, strict=False).cast(pl.Datetime("us"))
        still = p.is_null() & s_sub.is_not_null()
        if bool(still.any()):
            rem_idx = still.arg_true()
            p2 = s_sub.gather(rem_idx).str.to_datetime(fmt, strict=False, time_unit="us")
            hit2 = p2.is_not_null()
            if bool(hit2.any()):
                p = p.scatter(rem_idx.filter(hit2), p2.filter(hit2))
        return p
    if ":" not in fmt:
        return s_sub.str.to_date(fmt, strict=False).cast(pl.Datetime("us"))
    return s_sub.str.to_datetime(fmt, strict=False, time_unit="us")


def _try_parse_single_format(
    s_sub: pl.Series,
    fmt: str,
    *,
    is_custom: bool = False,
) -> pl.Series:
    """Parse a string Series with one format, strictly separating 4-digit `%Y` from 2-digit `%y`."""
    if fmt != _COMPACT_YMD_TOKEN:
        guard_re = _get_year_width_guard_regex(fmt)
        if guard_re is not None:
            mask = s_sub.str.contains(guard_re)
            if not bool(mask.any()):
                return pl.repeat(None, len(s_sub), dtype=pl.Datetime("us"), eager=True)
            if not bool(mask.all()):
                idx = mask.arg_true()
                sub_parsed = _try_parse_single_format_unguarded(
                    s_sub.gather(idx), fmt, is_custom=is_custom
                )
                hit = sub_parsed.is_not_null()
                out = pl.repeat(None, len(s_sub), dtype=pl.Datetime("us"), eager=True)
                if bool(hit.any()):
                    return out.scatter(idx.filter(hit), sub_parsed.filter(hit))
                return out
    return _try_parse_single_format_unguarded(s_sub, fmt, is_custom=is_custom)


def parse_datetime_series_adaptive(
    series: pl.Series,
    source_mode: DateOrderMode | Literal["auto", "auto_mdy", "auto_ymd"] = "auto_dmy",
    custom_source_format: str = "",
    *,
    normalize_tz: bool = True,
    format_hint: list[str] | None = None,
) -> pl.Series:
    """Adaptive short-circuit batch date parser (50-100x faster than eager 38-format coalesce).

    - Checks the last successful format (`format_hint`) first when precedence-safe.
    - Passes only still-null non-empty rows (`s.gather(rem_idx)`) to subsequent formats.
    - Stops immediately once `remaining == 0`.
    - Skips all 21 time formats, time regexes, and TZ normalization when the batch has no `":"`.
    """
    out_name = series.name or "_dt"
    n = len(series)
    if n == 0 or series.null_count() == n:
        return pl.repeat(None, n, dtype=pl.Datetime("us"), eager=True).alias(out_name)

    if series.dtype in (pl.Date, pl.Datetime) or isinstance(series.dtype, pl.Datetime):
        return series.cast(pl.Datetime("us")).rename(out_name)

    if source_mode in ("excel_serial", "unix_ts"):
        return (
            pl.DataFrame({"_v": series})
            .lazy()
            .select(
                build_parse_datetime_expr(
                    "_v", source_mode, custom_source_format, normalize_tz=False
                ).alias(out_name)
            )
            .collect()[out_name]
        )

    raw_s = series.cast(pl.String)
    has_colon = bool(raw_s.str.contains(":", literal=True).any())

    if has_colon:
        cleaned = (
            pl.DataFrame({"_v": raw_s})
            .lazy()
            .select(_clean_date_string_expr(pl.col("_v")).alias("_c"))
            .collect()["_c"]
        )
    else:
        cleaned = raw_s.str.strip_chars()
        if bool((cleaned == "").any()):
            cleaned = (
                pl.DataFrame({"_c": cleaned})
                .lazy()
                .select(
                    pl.when(pl.col("_c").str.len_chars() == 0)
                    .then(None)
                    .otherwise(pl.col("_c"))
                    .alias("_c")
                )
                .collect()["_c"]
            )

    rem_non_null = n - cleaned.null_count()
    if rem_non_null <= 0:
        return pl.repeat(None, n, dtype=pl.Datetime("us"), eager=True).alias(out_name)

    is_custom = source_mode == "custom"
    if is_custom:
        candidates: tuple[str, ...] = (translate_calc_date_pattern(custom_source_format),)
    elif source_mode == "dmy":
        candidates = _DMY_DATETIME_FORMATS if has_colon else _DMY_DATE_ONLY_FORMATS
    elif source_mode == "mdy":
        candidates = _MDY_DATETIME_FORMATS if has_colon else _MDY_DATE_ONLY_FORMATS
    elif source_mode == "ymd":
        candidates = (
            (*_YMD_DATETIME_FORMATS, _COMPACT_YMD_TOKEN)
            if has_colon
            else (*_YMD_DATE_ONLY_FORMATS, _COMPACT_YMD_TOKEN)
        )
    elif source_mode == "auto_mdy":
        candidates = (
            (
                *_YMD_DATETIME_FORMATS,
                *_MDY_DATETIME_FORMATS,
                *_DMY_DATETIME_FORMATS,
                _COMPACT_YMD_TOKEN,
            )
            if has_colon
            else (
                *_YMD_DATE_ONLY_FORMATS,
                *_MDY_DATE_ONLY_FORMATS,
                *_DMY_DATE_ONLY_FORMATS,
                _COMPACT_YMD_TOKEN,
            )
        )
    elif source_mode == "auto_ymd":
        candidates = (
            (
                *_YMD_DATETIME_FORMATS,
                *_YMD_2Y_DATETIME_FORMATS,
                *_DMY_DATETIME_FORMATS,
                *_MDY_DATETIME_FORMATS,
                _COMPACT_YMD_TOKEN,
            )
            if has_colon
            else (
                *_YMD_DATE_ONLY_FORMATS,
                *_YMD_2Y_DATE_ONLY_FORMATS,
                *_DMY_DATE_ONLY_FORMATS,
                *_MDY_DATE_ONLY_FORMATS,
                _COMPACT_YMD_TOKEN,
            )
        )
    else:
        candidates = (
            (
                *_YMD_DATETIME_FORMATS,
                *_DMY_DATETIME_FORMATS,
                *_MDY_DATETIME_FORMATS,
                _COMPACT_YMD_TOKEN,
            )
            if has_colon
            else (
                *_YMD_DATE_ONLY_FORMATS,
                *_DMY_DATE_ONLY_FORMATS,
                *_MDY_DATE_ONLY_FORMATS,
                _COMPACT_YMD_TOKEN,
            )
        )

    # Promote cached hint format to front only when 100% precedence-safe
    def _is_hint_unsafe(fmt: str) -> bool:
        if source_mode in ("auto_dmy", "auto"):
            return fmt in _MDY_DATETIME_FORMATS_SET
        if source_mode == "auto_mdy":
            return fmt in _DMY_DATETIME_FORMATS_SET
        if source_mode == "auto_ymd":
            return fmt in _DMY_DATETIME_FORMATS_SET or fmt in _MDY_DATETIME_FORMATS_SET
        return False

    promoted_fmt: str | None = None
    if format_hint and not is_custom:
        hint = format_hint[0]
        if hint in candidates and not _is_hint_unsafe(hint):
            promoted_fmt = hint
    elif not is_custom and rem_non_null > 512 and len(candidates) > 1:
        # Probe a 16-row sample (<0.2 ms) so cold batches hit the right format on try #1
        sample_s = cleaned.drop_nulls().head(16)
        s_dash = bool(sample_s.str.contains("-", literal=True).any())
        s_dot = bool(sample_s.str.contains(".", literal=True).any())
        s_slash = bool(sample_s.str.contains("/", literal=True).any())
        best_fmt: str | None = None
        best_hits = 0
        for cand_fmt in candidates:
            if _is_hint_unsafe(cand_fmt):
                continue
            if cand_fmt != _COMPACT_YMD_TOKEN:
                if "-" in cand_fmt and not s_dash:
                    continue
                if "." in cand_fmt and not s_dot:
                    continue
                if "/" in cand_fmt and not s_slash:
                    continue
            sp = _try_parse_single_format(sample_s, cand_fmt, is_custom=False)
            hits = len(sp) - sp.null_count()
            if hits > best_hits:
                best_hits = hits
                best_fmt = cand_fmt
                if hits == len(sample_s):
                    break
        if best_fmt is not None:
            promoted_fmt = best_fmt

    if promoted_fmt is not None:
        candidates = (promoted_fmt, *(f for f in candidates if f != promoted_fmt))

    def _sep_flags(s: pl.Series) -> tuple[bool, bool, bool]:
        if is_custom:
            return True, True, True
        return (
            bool(s.str.contains("-", literal=True).any()),
            bool(s.str.contains(".", literal=True).any()),
            bool(s.str.contains("/", literal=True).any()),
        )

    has_dash, has_dot, has_slash = _sep_flags(cleaned)
    result_s: pl.Series | None = None
    rem_idx: pl.Series | None = None
    rem_s: pl.Series = cleaned

    for fmt in candidates:
        if rem_non_null <= 0:
            break
        if not is_custom and fmt != _COMPACT_YMD_TOKEN:
            if "-" in fmt and not has_dash:
                continue
            if "." in fmt and not has_dot:
                continue
            if "/" in fmt and not has_slash:
                continue

        if result_s is None:
            parsed = _try_parse_single_format(cleaned, fmt, is_custom=is_custom)
            matched = n - parsed.null_count()
            if matched == 0:
                continue
            if format_hint is not None and not is_custom and matched * 2 >= rem_non_null:
                format_hint[:] = [fmt]
            result_s = parsed
            if matched >= rem_non_null:
                rem_non_null = 0
                break
            still_null = parsed.is_null() & cleaned.is_not_null()
            rem_idx = still_null.arg_true()
            rem_s = cleaned.gather(rem_idx)
            rem_non_null = len(rem_idx)
            if rem_non_null > 0:
                has_dash, has_dot, has_slash = _sep_flags(rem_s)
        else:
            parsed_sub = _try_parse_single_format(rem_s, fmt, is_custom=is_custom)
            hit_mask = parsed_sub.is_not_null()
            if not bool(hit_mask.any()):
                continue
            assert rem_idx is not None
            result_s = result_s.scatter(rem_idx.filter(hit_mask), parsed_sub.filter(hit_mask))
            miss_mask = ~hit_mask
            if not bool(miss_mask.any()):
                rem_non_null = 0
                break
            rem_idx = rem_idx.filter(miss_mask)
            rem_s = rem_s.filter(miss_mask)
            rem_non_null = len(rem_idx)
            has_dash, has_dot, has_slash = _sep_flags(rem_s)

    if result_s is None:
        return pl.repeat(None, n, dtype=pl.Datetime("us"), eager=True).alias(out_name)

    if (
        has_colon
        and normalize_tz
        and bool(
            raw_s.str.contains(
                r"\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?[+-]\d{2}:?\d{2}\s*$"
            ).any()
        )
    ):
        result_s = (
            pl.DataFrame({"_raw": raw_s, "_dt": result_s})
            .lazy()
            .select(apply_tz_utc_normalization(pl.col("_dt"), pl.col("_raw")).alias(out_name))
            .collect()[out_name]
        )

    return result_s.rename(out_name)


def convert_series_date_format(
    series: pl.Series,
    *,
    source_mode: _ExtendedDateOrderMode = "auto_dmy",
    custom_source_format: str = "",
    target_format: str = "TT.MM.JJJJ",
    locale: Literal["de", "en"] = "de",
    keep_unparsed: bool = True,
    format_hint: list[str] | None = None,
) -> tuple[pl.Series, int]:
    """Convert a single Polars Series batch to the target date string format.

    Returns `(converted_series, changed_count)`.
    Empty / null cells remain null/empty; unparsable text stays untouched when
    `keep_unparsed=True`.
    """
    col_name = series.name or "_v"
    dt_series = parse_datetime_series_adaptive(
        series,
        source_mode=source_mode,
        custom_source_format=custom_source_format,
        normalize_tz=True,
        format_hint=format_hint,
    )
    df = pl.DataFrame({col_name: series, "__csv_ed_dt__": dt_series})
    orig_str = pl.col(col_name).cast(pl.String)

    fmt_col = pl.col("__csv_ed_fmt__")
    if keep_unparsed:
        out_expr = pl.coalesce([fmt_col, orig_str]).alias(col_name)
        changed_cond = fmt_col.is_not_null() & (fmt_col != orig_str.fill_null(""))
    else:
        out_expr = fmt_col.alias(col_name)
        changed_cond = (
            (fmt_col.is_not_null() & (fmt_col != orig_str.fill_null("")))
            | (fmt_col.is_null() & orig_str.is_not_null() & (orig_str != ""))
        )

    changed_expr = changed_cond.sum().alias("_changed")

    res = (
        df.lazy()
        .with_columns(
            format_datetime_expr(
                pl.col("__csv_ed_dt__"),
                target_format=target_format,
                locale=locale,
            ).alias("__csv_ed_fmt__")
        )
        .select([out_expr, changed_expr])
        .collect()
    )
    out_series = res.get_column(col_name)
    changed_count = int(res.get_column("_changed")[0] or 0)
    return out_series, changed_count


def import_column_type_to_date_mode(col_type: ImportColumnType) -> DateOrderMode | None:
    """Map an `ImportColumnType` to its corresponding `DateOrderMode`, or `None`."""
    mapping: dict[ImportColumnType, DateOrderMode] = {
        "date_dmy": "dmy",
        "date_mdy": "mdy",
        "date_ymd": "ymd",
    }
    return mapping.get(col_type)


def convert_single_date_value(
    value: Any,
    *,
    source_mode: _ExtendedDateOrderMode = "auto_dmy",
    custom_source_format: str = "",
    target_format: str = "TT.MM.JJJJ",
    locale: Literal["de", "en"] = "de",
    keep_unparsed: bool = True,
) -> Any:
    """Convert a single scalar cell value (used for inserted overlay rows)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return value
    s = pl.Series("_v", [str(value)], dtype=pl.String)
    out, _ = convert_series_date_format(
        s,
        source_mode=source_mode,
        custom_source_format=custom_source_format,
        target_format=target_format,
        locale=locale,
        keep_unparsed=keep_unparsed,
    )
    return out[0]


# ---------------------------------------------------------------------------
# Chronological Date Detection for Sorting
# ---------------------------------------------------------------------------


def detect_date_sort_mode(sample_values: list[str]) -> _ExtendedDateOrderMode | None:
    """Detect whether a sample of non-empty string values represents chronological dates.

    Returns a `DateOrderMode` (`"dmy"` or `"ymd"`) if at least 70% of non-empty sample
    values match a recognized date/datetime format, otherwise `None`.
    """
    non_empty = [v.strip() for v in sample_values if v and v.strip()]
    if not non_empty:
        return None

    matched = [v for v in non_empty if _SORT_DATE_RE.match(v)]
    if len(matched) / len(non_empty) < 0.7:
        return None

    # Resolve column-wide DMY vs MDY before validating
    resolved_mode = resolve_column_date_mode(non_empty, "auto_dmy")
    # Validate that Polars can actually parse >= 70% of the sample as real dates
    s = pl.Series("_s", non_empty, dtype=pl.String)
    parsed = parse_datetime_series_adaptive(s, resolved_mode)
    valid_count = int(parsed.is_not_null().sum())
    if valid_count / len(non_empty) < 0.7:
        return None
    return resolved_mode


def parse_series_to_sort_timestamp(
    series: pl.Series,
    mode: _ExtendedDateOrderMode = "auto_dmy",
    *,
    format_hint: list[str] | None = None,
) -> pl.Series:
    """Convert a string Series batch to nullable Int64 epoch-microseconds for chronological sort."""
    col_name = series.name or "_s"
    dt_s = parse_datetime_series_adaptive(series, mode, format_hint=format_hint)
    return dt_s.dt.epoch("us").rename(col_name)


# ---------------------------------------------------------------------------
# Preview & Out-of-Core Snapshot Operation
# ---------------------------------------------------------------------------


def preview_date_conversion_from_snapshot(
    snapshot: TableSnapshot,
    temp_store: TempStore,
    overlay: Mapping[str, Mapping[int, Any]],
    config: DateConversionConfig,
    max_samples: int = 20,
    *,
    samples_cache: dict[str, list[Any]] | None = None,
) -> list[tuple[Any, Any]]:
    """Collect up to `max_samples` non-empty `(original, converted)` pairs for live preview."""
    if not config.col_ids or snapshot.visible_rows == 0:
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
            if row_ids_path is not None:
                phys_ids: Any = read_row_ids_slice(row_ids_path, offset, take, temp_store)
            else:
                phys_ids = range(offset, offset + take)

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

    if not samples:
        return []

    eff_mode = resolve_column_date_mode(samples, config.source_mode)
    in_series = pl.Series("_p", [str(v) for v in samples], dtype=pl.String)
    out_series, _ = convert_series_date_format(
        in_series,
        source_mode=eff_mode,
        custom_source_format=config.custom_source_format,
        target_format=config.target_format,
        locale=config.locale,
        keep_unparsed=config.keep_unparsed,
    )
    return list(zip(samples, out_series.to_list(), strict=True))


def apply_date_conversion_op(
    snapshot: TableSnapshot,
    temp_store: TempStore,
    overlay: EditOverlay,
    config: DateConversionConfig,
    progress: ProgressCallback = noop_progress,
    cancel: CancelToken | None = None,
) -> tuple[TableSnapshot, EditOverlay, int]:
    """Stream-convert one or more columns to the target date format into new sidecar IPC files.

    Returns `(new_snapshot, new_overlay, total_changed_cells)`.
    """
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
            cand = f"{base_id}_dt{idx}"
            if cand not in existing_col_ids:
                existing_col_ids.add(cand)
                return cand
            idx += 1

    def _alloc_col_name(base_name: str, requested: str | None) -> str:
        cand = (requested or "").strip() or f"{base_name}_datum"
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
    total_changed = 0

    progress(0, t("engine.dates.converting"))

    created_sidecars: list[Path] = []
    try:
        for col in snapshot.columns:
            if col.col_id not in target_set_ids:
                updated_cols.append(col)
                continue

            col_edits = cur_overlay.get(col.col_id) or {}
            edits_by_batch: dict[int, list[tuple[int, Any]]] = {}
            inserted_updates: dict[int, Any] = {}

            # Column-wide DMY vs MDY resolution in auto_dmy mode (prevents per-row flipping)
            eff_source_mode: _ExtendedDateOrderMode = config.source_mode
            if eff_source_mode == "auto_dmy":
                col_date_sample: list[Any] = []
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
                        col_date_sample.append(val)
                    if len(col_date_sample) >= 512:
                        break
                if len(col_date_sample) < 512 and col.ipc_path is not None and phys_count > 0:
                    s_reader = temp_store.open_reader(col.ipc_path)
                    if s_reader.num_record_batches > 0:
                        b0 = temp_store.get_column_batch(col.ipc_path, 0, col.physical_name)
                        take_n = min(len(b0), min(phys_count, 2048))
                        for off, v in enumerate(b0.slice(0, take_n).to_pylist()):
                            if live_phys_mask is not None and not live_phys_mask[off]:
                                continue
                            if v is not None:
                                col_date_sample.append(v)
                            if len(col_date_sample) >= 512:
                                break
                eff_source_mode = resolve_column_date_mode(col_date_sample, config.source_mode)

            for pid, val in col_edits.items():
                if 0 <= pid < phys_count:
                    b_idx = pid // BATCH_SIZE
                    b_off = pid % BATCH_SIZE
                    bucket = edits_by_batch.get(b_idx)
                    if bucket is None:
                        edits_by_batch[b_idx] = [(b_off, val)]
                    else:
                        bucket.append((b_off, val))
                elif pid >= INSERTED_ROW_BIT:
                    conv_ins = convert_single_date_value(
                        val,
                        source_mode=eff_source_mode,
                        custom_source_format=config.custom_source_format,
                        target_format=config.target_format,
                        locale=config.locale,
                        keep_unparsed=config.keep_unparsed,
                    )
                    if conv_ins != val and (
                        live_inserted_set is None or pid in live_inserted_set
                    ):
                        total_changed += 1
                    inserted_updates[pid] = conv_ins

            new_col_id = col.col_id if config.in_place else _alloc_col_id(col.col_id)
            requested_name = config.new_col_name if len(target_set_ids) == 1 else None
            new_col_name = (
                col.name if config.in_place else _alloc_col_name(col.name, requested_name)
            )
            physical_name = (col.physical_name or col.col_id) if config.in_place else new_col_id

            sidecar_path: Any = None
            if phys_count > 0:
                schema = pa.schema([pa.field(physical_name, pa.string())])
                sidecar_path = temp_store.next_path(prefix="sidecar", suffix=".arrow")
                src_reader = (
                    temp_store.open_reader(col.ipc_path) if col.ipc_path is not None else None
                )
                src_col_idx = (
                    src_reader.schema.get_field_index(col.physical_name)
                    if src_reader is not None
                    else -1
                )

                col_format_hint: list[str] = []
                with temp_store.create_writer(sidecar_path, schema) as writer:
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
                                arrow_obj = pl.from_arrow(src_col)
                                if isinstance(arrow_obj, pl.Series):
                                    in_series = arrow_obj.rename(physical_name)
                                else:
                                    in_series = pl.Series(physical_name, src_col.to_pylist())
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

                        out_series, batch_changed = convert_series_date_format(
                            in_series,
                            source_mode=eff_source_mode,
                            custom_source_format=config.custom_source_format,
                            target_format=config.target_format,
                            locale=config.locale,
                            keep_unparsed=config.keep_unparsed,
                            format_hint=col_format_hint,
                        )
                        if live_phys_mask is not None:
                            b_start = b_idx * BATCH_SIZE
                            sub_live = live_phys_mask[b_start : b_start + expected_rows]
                            orig_s = in_series.cast(pl.String)
                            conv_s = out_series.cast(pl.String)
                            if config.keep_unparsed:
                                changed_mask = conv_s.is_not_null() & (
                                    conv_s != orig_s.fill_null("")
                                )
                            else:
                                changed_mask = (
                                    (conv_s.is_not_null() & (conv_s != orig_s.fill_null("")))
                                    | (conv_s.is_null() & orig_s.is_not_null() & (orig_s != ""))
                                )
                            total_changed += int(
                                changed_mask.filter(pl.Series("_m", sub_live)).sum() or 0
                            )
                        else:
                            total_changed += batch_changed

                        out_arrow = out_series.cast(pl.String).to_arrow()
                        if isinstance(out_arrow, pa.ChunkedArray):
                            out_arrow = out_arrow.combine_chunks()
                        writer.write_batch(pa.RecordBatch.from_arrays([out_arrow], schema=schema))

                        done_units = processed_cols * max(1, num_batches) + (b_idx + 1)
                        total_units = len(target_set_ids) * max(1, num_batches)
                        pct = min(99, int((done_units * 100) // total_units))
                        progress(
                            pct,
                            t(
                                "engine.dates.batch_progress",
                                col=col.name,
                                batch=b_idx + 1,
                                total=num_batches,
                            ),
                        )
                created_sidecars.append(sidecar_path)

            new_col = ColumnRef(
                col_id=new_col_id,
                name=new_col_name,
                ipc_path=sidecar_path,
                physical_name=physical_name,
                dtype=pl.String(),
                is_date=True,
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

    desc = (
        t("engine.dates.desc_single", fmt=config.target_format, changed=total_changed)
        if len(target_set_ids) == 1
        else t("engine.dates.desc_multi", count=len(target_set_ids), fmt=config.target_format)
    )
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
    return new_snap, cur_overlay, total_changed

# ---------------------------------------------------------------------------
# Phase 23: Calc-style Auto-Fill date series (format-preserving)
# ---------------------------------------------------------------------------

_DATE_SERIES_RE = re.compile(
    r"^(\d{1,4})([./-])(\d{1,2})\2(\d{1,4})"
    r"(?:([ T])(\d{1,2}):(\d{2})(?::(\d{2}))?)?$"
)


class _DateSeriesSpec:
    """Detected textual layout of a date column cell (order, separator, time, padding)."""

    __slots__ = ("order", "sep", "time_sep", "has_seconds", "pad")

    def __init__(
        self,
        order: str,
        sep: str,
        time_sep: str | None,
        has_seconds: bool,
        pad: bool,
    ) -> None:
        self.order = order  # "ymd" | "dmy" | "mdy"
        self.sep = sep
        self.time_sep = time_sep  # None = date only, else " " or "T"
        self.has_seconds = has_seconds
        self.pad = pad

    def format(self, dt: datetime) -> str:
        day = f"{dt.day:02d}" if self.pad else str(dt.day)
        mon = f"{dt.month:02d}" if self.pad else str(dt.month)
        year = f"{dt.year:04d}"
        if self.order == "ymd":
            parts = (year, f"{dt.month:02d}", f"{dt.day:02d}")
        elif self.order == "dmy":
            parts = (day, mon, year)
        else:
            parts = (mon, day, year)
        out = self.sep.join(parts)
        if self.time_sep is not None:
            out += f"{self.time_sep}{dt.hour:02d}:{dt.minute:02d}"
            if self.has_seconds:
                out += f":{dt.second:02d}"
        return out


def _parse_series_date(
    text: str, order: str
) -> tuple[datetime, str, str | None, bool, bool] | None:
    m = _DATE_SERIES_RE.match(text)
    if m is None:
        return None
    g1, sep, g2, g3, tsep, hh, mm, ss = m.groups()
    try:
        if order == "ymd":
            if len(g1) != 4 or len(g3) > 2:
                return None
            y, mo, d = int(g1), int(g2), int(g3)
            pad = True
        else:
            if len(g3) != 4 or len(g1) > 2:
                return None
            y = int(g3)
            if order == "dmy":
                d, mo = int(g1), int(g2)
            else:
                mo, d = int(g1), int(g2)
            pad = len(g1) == 2 and len(g2) == 2
        dt = datetime(
            y, mo, d, int(hh) if hh else 0, int(mm) if mm else 0, int(ss) if ss else 0
        )
    except ValueError:
        return None
    return dt, sep, tsep if hh else None, ss is not None, pad


def _add_months(dt: datetime, months: int) -> datetime:
    import calendar

    total = dt.year * 12 + (dt.month - 1) + months
    year, month0 = divmod(total, 12)
    if not (1 <= year <= 9999):
        raise ValueError("year out of range")
    day = min(dt.day, calendar.monthrange(year, month0 + 1)[1])
    return dt.replace(year=year, month=month0 + 1, day=day)


def build_date_series_fn(values: list[Any]) -> Any:
    """Return `fn(k) -> str | None` continuing a date series, or None if not a date series.

    `k` is the offset (in rows) relative to the first source value. A single date
    advances by +1 day; two or more dates use a constant day/time delta or a constant
    month step (month ends are clamped: 31.01. -> 28.02. -> 31.03.). Output keeps the
    exact source format (separator, order, zero padding, optional time part).
    """
    if not values or not all(isinstance(v, str) and v.strip() for v in values):
        return None
    texts = [v.strip() for v in values]
    first = _DATE_SERIES_RE.match(texts[0])
    if first is None:
        return None
    g1, sep0, _g2, g3, _ts, _hh, _mm, _ss = first.groups()
    if len(g1) == 4:
        orders: tuple[str, ...] = ("ymd",)
    elif sep0 == ".":
        orders = ("dmy",)
    else:
        orders = ("dmy", "mdy")

    for order in orders:
        parsed = [_parse_series_date(t, order) for t in texts]
        if any(p is None for p in parsed):
            continue
        items = [p for p in parsed if p is not None]
        sep, time_sep, has_sec = items[0][1], items[0][2], items[0][3]
        if any(p[1] != sep or p[2] != time_sep or p[3] != has_sec for p in items):
            continue
        spec = _DateSeriesSpec(order, sep, time_sep, has_sec, all(p[4] for p in items))
        dts = [p[0] for p in items]
        base = dts[0]

        month_step: int | None = None
        delta = None
        if len(dts) == 1:
            from datetime import timedelta

            delta = timedelta(days=1)
        else:
            idx = [d.year * 12 + d.month for d in dts]
            mdiffs = {idx[i] - idx[i - 1] for i in range(1, len(idx))}
            mstep = next(iter(mdiffs)) if len(mdiffs) == 1 else 0
            if (
                mstep != 0
                and all(d.time() == base.time() for d in dts)
                and all(_add_months(base, i * mstep) == dts[i] for i in range(1, len(dts)))
            ):
                month_step = mstep
            else:
                deltas = {dts[i] - dts[i - 1] for i in range(1, len(dts))}
                if len(deltas) != 1:
                    return None
                delta = next(iter(deltas))

        def _fn(k: int, _b=base, _ms=month_step, _d=delta, _s=spec) -> str | None:
            try:
                if _ms is not None:
                    return _s.format(_add_months(_b, k * _ms))
                return _s.format(_b + _d * k)
            except (OverflowError, ValueError):
                return None

        return _fn
    return None
