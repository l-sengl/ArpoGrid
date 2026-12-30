"""Jagged-row structural repair engine: Weg 1 (Grid actions) & Weg 2 (Streaming import solver).

100% Qt-free engine module operating strictly on `BATCH_SIZE` (65,536) streams via `TempStore`.
Provides:
- Weg 1A: Collapse selected cells or trim overlong rows to a target width & shift right cells left.
- Weg 1B: Merge an unquoted-newline split row with the next *unfiltered* `base_row_ids` row
  (with overwrite conflict detection and full Undo/Redo).
- Weg 2: Deterministic streaming solver on raw CSV records with free-text column markers,
  anchor rules/regexes (including two-stage Calc Date/Time pattern -> exact regex translation),
  honest traffic-light status (Green/Yellow/Red), live preview, and 65k-batch Arrow IPC import.
"""

from __future__ import annotations

import csv
import io
import re
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc

from csv_editor.engine._arrow_utils import (
    MAX_SAFE_FLOAT_INT,
    active_row_ids_path,
    arrow_to_polars_type,
    cast_arrow_array_lossless,
    coerce_for_arrow,
    drop_formulas_for_columns,
    drop_formulas_for_edits,
    is_filtered_unsorted,
    iter_row_id_chunks,
    iter_view_row_id_and_base_idx_chunks,
    polars_to_arrow_type,
    resolve_visual_rows,
    write_row_id_chunks,
    write_view_row_id_chunks_with_base_idx,
)
from csv_editor.engine._columns import materialize_extra_columns
from csv_editor.engine._jagged_quotes import (
    ParsedFieldSpan,
    QuoteStreamStats,
    analyze_same_width_quote_record,
    merge_spans_across_newline,
    open_weg2_strict_csv_records,
    parse_record_with_spans,
    reconstruct_freetext_span,
    try_strip_broken_outer_quotes,
)
from csv_editor.engine.dates import get_date_format_presets
from csv_editor.engine.exporter import (
    read_columns_as_polars_frame,
    read_columns_for_physical_ids,
    read_row_ids_slice,
    read_row_ids_slice_numpy,
)
from csv_editor.engine.importer import (
    RawCsvStreamStats,
    import_row_iterator_to_ipc,
    open_raw_csv_rows,
)
from csv_editor.engine.operations import reconcile_view_after_column_drop
from csv_editor.engine.overlay import (
    EditOverlay,
    global_overlay_limit_for_mode,
    promote_oversized_columns,
)
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    INSERTED_ROW_BIT,
    OVERLAY_PROMOTION_THRESHOLD,
    CancelToken,
    ColumnRef,
    CsvImportConfig,
    ImportDiagnostics,
    ProgressCallback,
    RowMemoryLimitError,
    TableSnapshot,
    noop_progress,
)
from csv_editor.i18n import t

# ---------------------------------------------------------------------------
# Types & Contracts
# ---------------------------------------------------------------------------

AnchorRuleKind = Literal[
    "none",
    "not_empty",
    "integer",
    "decimal",
    "date_time",
    "starts_with",
    "value_list",
    "regex",
]
AmbiguityPolicy = Literal["leave_unchanged", "first_match"]
RepairStrategy = Literal["auto", "newlines_first"]
RepairStatus = Literal["clean", "repaired", "ambiguous", "unresolved"]
RepairStatusCode = Literal[
    "clean",
    "repaired_delimiter",
    "repaired_newline",
    "repaired_combined",
    "repaired_unescaped_quote",
    "ambiguous_split",
    "ambiguous_quote",
    "anchor_failed",
    "no_freetext",
    "no_valid_split",
    "too_short_unmatched",
]
CollapseMode = Literal["selection", "to_target_width"]
CollapseScope = Literal["selected", "visible", "all"]


@dataclass(frozen=True, slots=True)
class ColumnRepairRule:
    """Per-column rule for Weg 2 structural CSV repair."""

    col_idx: int
    is_freetext: bool = False
    anchor_kind: AnchorRuleKind = "none"
    anchor_param: str = ""
    allow_empty: bool = False


@dataclass(frozen=True, slots=True)
class JaggedRepairConfig:
    """Configuration for Weg 2 streaming structural repair."""

    column_rules: tuple[ColumnRepairRule, ...] = ()
    joiner: str | None = None
    max_lookahead: int = 5
    ambiguity_policy: AmbiguityPolicy = "leave_unchanged"
    expected_col_count: int | None = None
    repair_strategy: RepairStrategy = "auto"
    include_repair_status_cols: bool = False
    ignore_quotes: bool = False


@dataclass(frozen=True, slots=True)
class JaggedPreviewItem:
    """Single problem row (or merged group) captured for Weg 2 live Before -> After preview."""

    source_line: int
    lines_consumed: int
    status: RepairStatus
    raw_rows: tuple[tuple[str, ...], ...]
    repaired_row: tuple[str, ...] | None
    candidate_count: int
    alternative_rows: tuple[tuple[str, ...], ...] = ()
    reason: str = ""
    status_code: RepairStatusCode = "clean"


@dataclass(frozen=True, slots=True)
class JaggedRepairSummary:
    """Aggregate traffic-light counts produced by preview or full streaming repair."""

    header_col_count: int = 0
    total_raw_rows: int = 0
    total_output_rows: int = 0
    clean_count: int = 0
    repaired_count: int = 0
    ambiguous_count: int = 0
    unresolved_count: int = 0
    scan_truncated: bool = False
    skipped_leading_rows: int = 0
    window_start_line: int = 0
    window_end_line: int = 0
    status_col_names: tuple[str, str] | tuple[()] = ()
    unclosed_quote_detected: bool = False
    suspicious_multiline_count: int = 0


PREVIEW_CACHE_MAX_ROWS: int = 25_000
PREVIEW_CACHE_MAX_BYTES: int = 32 * 1024 * 1024
_PREVIEW_CACHE_LOOKAHEAD_PAD: int = 64
CLEAN_SAMPLE_MAX_ROWS: int = 50
CLEAN_SAMPLE_MAX_BYTES: int = 256 * 1024
RAW_SNIPPET_MAX_BYTES: int = 65_536


@dataclass(frozen=True, slots=True)
class DateAutoDetectResult:
    """Result of safe 100%-match column date format auto-recognition."""

    matched_pattern: str | None = None
    ambiguous_patterns: tuple[str, ...] = ()
    checked_count: int = 0


@dataclass(frozen=True, slots=True)
class RawCsvSnippet:
    """Bounded raw-text snippet read via O(1) seek around a target CSV line."""

    source_line: int
    start_byte_offset: int
    raw_text: str
    visible_text: str
    bytes_read: int
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class ColumnSampleSummary:
    """Compact summary of typical cell values observed in unaffected sample rows."""

    col_idx: int
    examples: tuple[str, ...] = ()
    non_empty_count: int = 0
    total_sample_rows: int = 0


@dataclass(frozen=True, slots=True)
class RawCsvPreviewCache:
    """Capped in-memory raw CSV sample (up to `PREVIEW_CACHE_MAX_ROWS`) for fast dialog previews."""

    headers: tuple[str, ...]
    initial_buffered: tuple[tuple[int, list[str]], ...]
    next_line_no: int
    rows: tuple[list[str], ...]
    cached_limit: int
    eof_reached: bool
    expected_col_count: int | None = None
    skipped_leading_rows: int = 0
    window_start_line: int = 0
    clean_sample_rows: tuple[tuple[int, tuple[str, ...]], ...] = ()
    row_byte_offsets: tuple[int, ...] = ()
    window_start_byte_offset: int = 0
    raw_records: Mapping[int, tuple[str | None, bool]] = field(default_factory=dict)
    unclosed_quote_detected: bool = False
    suspicious_multiline_count: int = 0
    ignore_quotes: bool = False

    def byte_offset_for_line(self, source_line: int) -> int | None:
        """Return the exact recorded file byte offset for `source_line` if within cache window."""
        if not self.row_byte_offsets or self.window_start_line <= 0:
            return None
        idx = source_line - self.window_start_line
        if 0 <= idx < len(self.row_byte_offsets):
            off = self.row_byte_offsets[idx]
            return off if off >= 0 else None
        return None


@dataclass(frozen=True, slots=True)
class JaggedPreviewResult:
    """Live preview payload for `JaggedRepairDialog`."""

    headers: tuple[str, ...]
    items: tuple[JaggedPreviewItem, ...]
    summary: JaggedRepairSummary
    rule_errors: dict[int, str]
    clean_sample_rows: tuple[tuple[int, tuple[str, ...]], ...] = ()


@dataclass(frozen=True, slots=True)
class OverwriteConflict:
    """Describes a non-empty destination cell that would be overwritten by a newline row merge."""

    col_idx: int
    col_name: str
    existing_value: Any
    incoming_value: Any


@dataclass(frozen=True, slots=True)
class MergeRowPreview:
    """Preflight inspection result for Weg 1B ('Merge next unfiltered row')."""

    has_next_row: bool
    target_pid: int
    next_pid: int | None = None
    next_is_hidden_by_filter: bool = False
    target_cell_before: Any = None
    next_first_cell: Any = None
    merged_cell_preview: str = ""
    overwrite_conflicts: tuple[OverwriteConflict, ...] = ()
    extra_cols_needed: int = 0


class MergeOverwriteConflictError(ValueError):
    """Raised when merging the next unfiltered row would overwrite non-empty cells."""

    def __init__(self, conflicts: Sequence[OverwriteConflict]) -> None:
        self.conflicts: tuple[OverwriteConflict, ...] = tuple(conflicts)
        col_list = ", ".join(c.col_name for c in self.conflicts)
        super().__init__(t("engine.jagged.err_overwrite_conflict", cols=col_list))


# ---------------------------------------------------------------------------
# Anchor Presets & Two-Stage Calc Date/Time Pattern -> Regex Translator
# ---------------------------------------------------------------------------

_DATE_TOKEN_RE = re.compile(
    r"(%Y|%y|%m|%d|%H|%M|%S|%B|%b|%V|JJJJ|YYYY|JJ|YY|MMMM|MMM|MM|mm|TT|DD|HH|hh|SS|ss|WW|KW|(?<![A-Za-z0-9])Q(?![A-Za-z0-9]))"
)
_ISO_8601_REGEX = (
    r"^\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])"
    r"(?:[T ](?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:\.\d+)?)?"
    r"(?:Z|[+-](?:[01]\d|2[0-3]):?[0-5]\d)?)?$"
)
_VALUE_LIST_SPLIT_RE = re.compile(r"[,;|]+")


def get_anchor_rule_kind_options() -> tuple[tuple[str, AnchorRuleKind], ...]:
    """Return localized Stage-1 anchor rule `(label, AnchorRuleKind)` choices."""
    return (
        (t("engine.jagged.anchor_kinds.none"), "none"),
        (t("engine.jagged.anchor_kinds.not_empty"), "not_empty"),
        (t("engine.jagged.anchor_kinds.integer"), "integer"),
        (t("engine.jagged.anchor_kinds.decimal"), "decimal"),
        (t("engine.jagged.anchor_kinds.date_time"), "date_time"),
        (t("engine.jagged.anchor_kinds.starts_with"), "starts_with"),
        (t("engine.jagged.anchor_kinds.value_list"), "value_list"),
        (t("engine.jagged.anchor_kinds.regex"), "regex"),
    )


def _parse_starts_with_prefixes(param: str) -> tuple[str, ...]:
    """Split comma-separated literal prefixes (preserving regex metacharacters verbatim)."""
    if not param or not param.strip():
        return ()
    if "," in param:
        return tuple(tok.strip() for tok in param.split(",") if tok.strip())
    stripped = param.strip()
    return (stripped,) if stripped else ()


def get_anchor_date_format_presets() -> tuple[tuple[str, str], ...]:
    """Return localized Stage-2 Date/Time format `(label, pattern)` presets."""
    base_presets = list(get_date_format_presets())
    extra_presets = [
        (t("engine.jagged.date_presets.hms"), "HH:MM:SS"),
        (t("engine.jagged.date_presets.hm"), "HH:MM"),
        (t("engine.jagged.date_presets.iso8601"), "ISO-8601"),
    ]
    return tuple(base_presets + extra_presets)


def date_pattern_to_regex(pattern: str) -> str:
    """Translate a Calc date/time pattern (or ISO-8601 / strftime) into an exact `^...$` regex."""
    raw = pattern.strip()
    if not raw:
        raise ValueError(t("engine.jagged.err_empty_date_pattern"))
    if raw.upper() in ("ISO-8601", "ISO8601"):
        return _ISO_8601_REGEX

    has_ww = "WW" in raw or "%V" in raw
    has_sep = any(ch in raw for ch in (".", "-", "/", " ", ":", "T"))
    parts: list[str] = ["^"]
    pos = 0
    for match in _DATE_TOKEN_RE.finditer(raw):
        start, end = match.span()
        if start > pos:
            parts.append(re.escape(raw[pos:start]))
        tok = match.group(0)
        if tok in ("JJJJ", "YYYY", "%Y"):
            parts.append(r"\d{4}")
        elif tok in ("JJ", "YY", "%y"):
            parts.append(r"\d{2}")
        elif tok in ("MMMM", "%B"):
            parts.append(r"[A-Za-zÄÖÜäöüß]+")
        elif tok in ("MMM", "%b"):
            parts.append(r"[A-Za-zÄÖÜäöüß]{3,4}\.?")
        elif tok == "MM":
            prev_ch = raw[start - 1] if start > 0 else ""
            next_ch = raw[end] if end < len(raw) else ""
            if prev_ch == ":" or next_ch == ":":
                parts.append(r"[0-5]\d")
            elif has_sep:
                parts.append(r"(?:0?[1-9]|1[0-2])")
            else:
                parts.append(r"(?:0[1-9]|1[0-2])")
        elif tok in ("mm", "%M"):
            parts.append(r"[0-5]\d")
        elif tok == "%m":
            parts.append(r"(?:0?[1-9]|1[0-2])" if has_sep else r"(?:0[1-9]|1[0-2])")
        elif tok in ("TT", "DD", "%d"):
            parts.append(
                r"(?:0?[1-9]|[12]\d|3[01])" if has_sep else r"(?:0[1-9]|[12]\d|3[01])"
            )
        elif tok in ("HH", "hh", "%H"):
            parts.append(r"(?:[01]?\d|2[0-3])" if has_sep else r"(?:[01]\d|2[0-3])")
        elif tok in ("SS", "ss", "%S"):
            parts.append(r"[0-5]\d(?:\.\d+)?" if has_sep else r"[0-5]\d")
        elif tok == "KW":
            parts.append(r"KW" if has_ww else r"KW\s+(?:0[1-9]|[1-4]\d|5[0-3])")
        elif tok in ("WW", "%V"):
            parts.append(r"(?:0[1-9]|[1-4]\d|5[0-3])")
        elif tok == "Q":
            parts.append(r"Q[1-4]")
        else:
            parts.append(re.escape(tok))
        pos = end

    if pos < len(raw):
        parts.append(re.escape(raw[pos:]))
    parts.append("$")
    return "".join(parts)


_AUTODETECT_DATE_CANDIDATES: tuple[str, ...] = (
    "TT.MM.JJJJ",
    "TT.MM.JJJJ HH:MM:SS",
    "TT.MM.JJJJ HH:MM",
    "JJJJ-MM-TT",
    "JJJJ-MM-TT HH:MM:SS",
    "JJJJ-MM-TT HH:MM",
    "ISO-8601",
    "TT/MM/JJJJ",
    "MM/TT/JJJJ",
    "TT/MM/JJJJ HH:MM:SS",
    "MM/TT/JJJJ HH:MM:SS",
    "TT-MM-JJJJ",
    "MM-TT-JJJJ",
    "TT.MM.JJ",
    "TT/MM/JJ",
    "MM/TT/JJ",
    "JJ-MM-TT",
    "HH:MM:SS",
    "HH:MM",
)
_TWO_DIGIT_YEAR_CANDIDATES: frozenset[str] = frozenset(
    {"TT.MM.JJ", "TT/MM/JJ", "MM/TT/JJ", "JJ-MM-TT"}
)
_THREE_INT_PARTS_RE = re.compile(r"^(\d{1,2})[./-](\d{1,2})[./-](\d{1,2})")


def detect_column_date_format(values: Sequence[str]) -> DateAutoDetectResult:
    """Safely auto-recognize a column's date/time preset on 100% of non-empty values.

    - Explicitly excludes compact 8-digit numbers like `20261223`.
    - Never guesses on genuine ambiguities (`TT/MM/JJJJ` vs `MM/TT/JJJJ`, or 2-digit years
      without a proving value `> 12` for day and `> 31` for year): reports them via
      `ambiguous_patterns` instead so the UI can show a review hint.
    """
    non_empty = [v.strip() for v in values if isinstance(v, str) and v.strip()]
    if not non_empty:
        return DateAutoDetectResult(matched_pattern=None, ambiguous_patterns=(), checked_count=0)

    has_iso_t_or_tz = any(
        ("T" in v) or v.endswith("Z") or ("+" in v[10:]) or ("-" in v[10:])
        for v in non_empty
    )

    matched: list[str] = []
    for cand in _AUTODETECT_DATE_CANDIDATES:
        rx = re.compile(date_pattern_to_regex(cand))
        if all(rx.match(v) is not None for v in non_empty):
            matched.append(cand)

    # Prefer concrete YYYY-MM-DD[ HH:MM:SS] over generic ISO-8601 when no T/timezone is present
    if "ISO-8601" in matched and len(matched) > 1 and not has_iso_t_or_tz:
        matched = [m for m in matched if m != "ISO-8601"]
    # If all values have T/timezone, ISO-8601 is the only match anyway; if mixed date+T-datetime,
    # ISO-8601 is the only 100% match.

    if not matched:
        return DateAutoDetectResult(
            matched_pattern=None, ambiguous_patterns=(), checked_count=len(non_empty)
        )

    if len(matched) > 1:
        return DateAutoDetectResult(
            matched_pattern=None,
            ambiguous_patterns=tuple(matched),
            checked_count=len(non_empty),
        )

    winner = matched[0]
    if winner in _TWO_DIGIT_YEAR_CANDIDATES:
        # Require proving values: year > 31 (or 00) AND day > 12 so 2-digit year / DMY vs MDY
        # are never silently guessed.
        has_proving_year = False
        has_proving_day = False
        for v in non_empty:
            m = _THREE_INT_PARTS_RE.match(v)
            if m is None:
                continue
            p0, p1, p2 = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if winner == "JJ-MM-TT":
                if p0 > 31 or p0 == 0:
                    has_proving_year = True
                if p2 > 12:
                    has_proving_day = True
            elif winner == "MM/TT/JJ":
                if p2 > 31 or p2 == 0:
                    has_proving_year = True
                if p1 > 12:
                    has_proving_day = True
            else:  # TT.MM.JJ, TT/MM/JJ
                if p2 > 31 or p2 == 0:
                    has_proving_year = True
                if p0 > 12:
                    has_proving_day = True
        if not (has_proving_year and has_proving_day):
            return DateAutoDetectResult(
                matched_pattern=None,
                ambiguous_patterns=(winner,),
                checked_count=len(non_empty),
            )

    return DateAutoDetectResult(
        matched_pattern=winner,
        ambiguous_patterns=(),
        checked_count=len(non_empty),
    )


def anchor_rule_to_regex_pattern(rule: ColumnRepairRule) -> tuple[str | None, str | None]:
    """Return `(regex_source, error_message)` for `rule` (without raising)."""
    kind = rule.anchor_kind
    if kind == "none":
        return None, None
    if kind == "not_empty":
        return r"^\s*\S.*$", None
    if kind == "integer":
        return r"^[+-]?\d+$", None
    if kind == "decimal":
        return (
            r"^[+-]?(?:"
            r"\d{1,3}(?:\.\d{3})+(?:,\d+)?"
            r"|\d{1,3}(?:,\d{3})+(?:\.\d+)?"
            r"|\d+(?:[.,]\d+)?"
            r"|[.,]\d+"
            r")$",
            None,
        )
    if kind == "date_time":
        param = rule.anchor_param.strip() or "TT.MM.JJJJ"
        try:
            return date_pattern_to_regex(param), None
        except ValueError as exc:
            return None, str(exc)
    if kind == "starts_with":
        prefixes = _parse_starts_with_prefixes(rule.anchor_param)
        if not prefixes:
            return None, t("engine.jagged.err_empty_starts_with")
        alts = "|".join(re.escape(p) for p in prefixes)
        return f"^(?:{alts})", None
    if kind == "value_list":
        items = [
            tok.strip() for tok in _VALUE_LIST_SPLIT_RE.split(rule.anchor_param) if tok.strip()
        ]
        if not items:
            return None, t("engine.jagged.err_empty_value_list")
        alts = "|".join(re.escape(v) for v in items)
        return f"^(?:{alts})$", None
    if kind == "regex":
        raw = rule.anchor_param
        if not raw:
            return None, t("engine.jagged.err_empty_regex")
        return raw, None
    return None, None


def compile_anchor_rule(rule: ColumnRepairRule) -> tuple[re.Pattern[str] | None, str | None]:
    """Compile a `ColumnRepairRule` into `(re.Pattern | None, error_message | None)`."""
    pat_src, err = anchor_rule_to_regex_pattern(rule)
    if err is not None:
        return None, err
    if pat_src is None:
        return None, None
    flags = re.DOTALL if rule.anchor_kind == "not_empty" else 0
    try:
        return re.compile(pat_src, flags), None
    except re.error as exc:
        return None, t("engine.jagged.err_invalid_regex", detail=str(exc))


def validate_repair_rules(rules: Sequence[ColumnRepairRule]) -> dict[int, str]:
    """Validate all column rules and return `{col_idx: error_message}` for invalid ones."""
    errors: dict[int, str] = {}
    for rule in rules:
        _pat, err = compile_anchor_rule(rule)
        if err is not None:
            errors[rule.col_idx] = err
    return errors


# ---------------------------------------------------------------------------
# Weg 2: Deterministic Streaming Solver (O(max_lookahead) Memory)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _CompiledRule:
    col_idx: int
    col_name: str
    is_freetext: bool
    anchor_kind: AnchorRuleKind
    pattern: re.Pattern[str] | None
    allow_empty: bool
    value_set: frozenset[str] | None = None
    starts_with_prefixes: tuple[str, ...] | None = None


def _cell_matches_rule(
    value: str,
    rule: _CompiledRule,
    *,
    trim: bool,
    strict_empty: bool,
) -> bool:
    pat = rule.pattern
    if pat is None:
        return True
    s = value.strip() if trim else value
    kind = rule.anchor_kind
    if kind == "not_empty":
        return bool(s if trim else s.strip())
    if s == "":
        return rule.allow_empty if strict_empty else True
    if kind == "starts_with" and rule.starts_with_prefixes is not None:
        return s.startswith(rule.starts_with_prefixes)
    if kind == "value_list" and rule.value_set is not None:
        return s in rule.value_set
    if kind == "integer" and s.isascii() and s.isdigit():
        return True
    return pat.match(s) is not None


def _first_anchor_failure(
    row: Sequence[str],
    compiled_rules: Sequence[_CompiledRule],
    *,
    trim: bool,
    strict_empty: bool,
) -> _CompiledRule | None:
    row_len = len(row)
    for idx, rule in enumerate(compiled_rules):
        if rule.pattern is None:
            continue
        if idx >= row_len:
            return rule
        if not _cell_matches_rule(row[idx], rule, trim=trim, strict_empty=strict_empty):
            return rule
    return None


_MAX_SOLVER_STEPS: int = 50_000


def _solve_delimiter_excess(
    raw: list[str],
    break_positions: frozenset[int],
    compiled_rules: Sequence[_CompiledRule],
    freetext_cols: tuple[int, ...],
    *,
    joiner: str,
    trim: bool,
    max_solutions: int = 3,
    cancel: CancelToken | None = None,
    max_solver_steps: int | None = None,
    cutoff_out: list[bool] | None = None,
    quote_char: str | None = None,
    raw_record: str | None = None,
    spans: Sequence[ParsedFieldSpan] | None = None,
    used_quote_repair_out: list[bool] | None = None,
    ambiguous_quote_out: list[bool] | None = None,
) -> list[list[str]]:
    """Find up to `max_solutions` valid N-column assignments for `raw` obeying all anchors."""
    if cancel is not None:
        cancel.raise_if_cancelled()
    n_cols = len(compiled_rules)
    m_fields = len(raw)
    excess = m_fields - n_cols
    if excess < 0:
        return []

    freetext_set = set(freetext_cols)
    strict_empty = True
    has_span_ctx = bool(quote_char and raw_record is not None and spans is not None)

    def _resolve_non_freetext_cell(r_idx: int) -> tuple[str | None, bool]:
        if has_span_ctx and spans is not None and raw_record is not None and r_idx < len(spans):
            sp = spans[r_idx]
            if sp.quote_flag == "UNCLOSED_QUOTE":
                return None, True
            if sp.quote_flag == "UNESCAPED_QUOTE":
                stripped = try_strip_broken_outer_quotes(
                    raw_record[sp.raw_start : sp.raw_end], quote_char
                )
                if stripped is None:
                    return None, True
                return stripped, True
        return raw[r_idx], False

    if excess == 0:
        for b_pos in break_positions:
            if b_pos not in freetext_set:
                return []
        if not has_span_ctx:
            if (
                _first_anchor_failure(raw, compiled_rules, trim=trim, strict_empty=strict_empty)
                is None
            ):
                return [list(raw)]
            return []
        out_eq: list[str] = []
        eq_used_quote = False
        for c in range(n_cols):
            if c in freetext_set and (
                c in break_positions
                or (
                    spans is not None
                    and c < len(spans)
                    and spans[c].quote_flag in ("UNESCAPED_QUOTE", "UNCLOSED_QUOTE")
                )
            ):
                val, used_q = reconstruct_freetext_span(
                    raw,
                    c,
                    c,
                    joiner=joiner,
                    quote_char=quote_char,
                    raw_record=raw_record,
                    spans=spans,
                    break_positions=break_positions,
                )
            else:
                val, used_q = _resolve_non_freetext_cell(c)
            if val is None:
                if ambiguous_quote_out is not None:
                    ambiguous_quote_out.append(True)
                return []
            if used_q:
                eq_used_quote = True
            out_eq.append(val)
        if (
            _first_anchor_failure(out_eq, compiled_rules, trim=trim, strict_empty=strict_empty)
            is None
        ):
            if eq_used_quote and used_quote_repair_out is not None:
                used_quote_repair_out.append(True)
            return [out_eq]
        return []

    if not freetext_cols:
        return []

    # Pre-check fixed prefix before the first free-text column
    first_f = freetext_cols[0]
    prefix_vals: list[str] = []
    prefix_used_quote = False
    for c in range(first_f):
        if c in break_positions:
            return []
        p_val, p_used_q = _resolve_non_freetext_cell(c)
        if p_val is None:
            if ambiguous_quote_out is not None:
                ambiguous_quote_out.append(True)
            return []
        if p_used_q:
            prefix_used_quote = True
        if not _cell_matches_rule(p_val, compiled_rules[c], trim=trim, strict_empty=strict_empty):
            return []
        prefix_vals.append(p_val)

    solutions: list[list[str]] = []
    any_sol_used_quote = False
    saw_ambiguous_quote = False
    k = len(freetext_cols)
    chosen_excess = [0] * k
    chosen_ft_vals: list[tuple[str, bool]] = [("", False)] * k
    dead_states: set[tuple[int, int]] = set()
    eff_max_steps = _MAX_SOLVER_STEPS if max_solver_steps is None else max(1, int(max_solver_steps))
    steps = 0

    def _build_row() -> tuple[list[str], bool]:
        out: list[str] = list(prefix_vals)
        used_q = prefix_used_quote
        offset = 0
        ft_ptr = 0
        for c in range(first_f, n_cols):
            if ft_ptr < k and c == freetext_cols[ft_ptr]:
                e = chosen_excess[ft_ptr]
                ft_val, ft_used_q = chosen_ft_vals[ft_ptr]
                out.append(ft_val)
                if ft_used_q:
                    used_q = True
                offset += e
                ft_ptr += 1
            else:
                cell_val, cell_used_q = _resolve_non_freetext_cell(c + offset)
                out.append(raw[c + offset] if cell_val is None else cell_val)
                if cell_used_q:
                    used_q = True
        return out, used_q

    def _backtrack(ft_idx: int, prev_offset: int, rem_excess: int) -> bool:
        nonlocal steps, any_sol_used_quote, saw_ambiguous_quote
        if len(solutions) >= max_solutions or steps >= eff_max_steps:
            return False
        state = (ft_idx, rem_excess)
        if state in dead_states:
            return False

        f_col = freetext_cols[ft_idx]
        next_limit = freetext_cols[ft_idx + 1] if ft_idx + 1 < k else n_cols
        e_min = rem_excess if ft_idx == k - 1 else 0
        e_max = rem_excess

        f_rule = compiled_rules[f_col]
        found_any = False
        for e in range(e_min, e_max + 1):
            steps += 1
            if (steps & 1023) == 0 and cancel is not None:
                cancel.raise_if_cancelled()
            if steps >= eff_max_steps:
                return found_any
            new_offset = prev_offset + e

            # Verify fixed columns strictly between f_col and next_limit
            ok = True
            for c in range(f_col + 1, next_limit):
                r_idx = c + new_offset
                if r_idx in break_positions:
                    ok = False
                    break
                c_val, _c_used_q = _resolve_non_freetext_cell(r_idx)
                if c_val is None:
                    saw_ambiguous_quote = True
                    ok = False
                    break
                if not _cell_matches_rule(
                    c_val, compiled_rules[c], trim=trim, strict_empty=strict_empty
                ):
                    ok = False
                    break
            if not ok:
                continue

            # Reconstruct free-text span (applying surgical quote repair only when needed)
            start_r = f_col + prev_offset
            end_r = start_r + e
            if has_span_ctx:
                ft_val, ft_used_q = reconstruct_freetext_span(
                    raw,
                    start_r,
                    end_r,
                    joiner=joiner,
                    quote_char=quote_char,
                    raw_record=raw_record,
                    spans=spans,
                    break_positions=break_positions,
                )
                if ft_val is None:
                    saw_ambiguous_quote = True
                    continue
            else:
                ft_val = raw[start_r] if e == 0 else joiner.join(raw[start_r : end_r + 1])
                ft_used_q = False

            # Verify anchor on the freetext column itself if configured
            if f_rule.pattern is not None:
                if not _cell_matches_rule(ft_val, f_rule, trim=trim, strict_empty=strict_empty):
                    continue

            chosen_excess[ft_idx] = e
            chosen_ft_vals[ft_idx] = (ft_val, ft_used_q)
            if ft_idx == k - 1:
                built_row, row_used_q = _build_row()
                solutions.append(built_row)
                if row_used_q:
                    any_sol_used_quote = True
                found_any = True
                if len(solutions) >= max_solutions:
                    return True
            else:
                if _backtrack(ft_idx + 1, new_offset, rem_excess - e):
                    found_any = True
                if len(solutions) >= max_solutions or steps >= eff_max_steps:
                    return found_any

        if not found_any and steps < eff_max_steps:
            dead_states.add(state)
        return found_any

    _backtrack(0, 0, excess)
    if cutoff_out is not None and steps >= eff_max_steps and len(solutions) < max_solutions:
        cutoff_out.append(True)
    if solutions:
        if any_sol_used_quote and used_quote_repair_out is not None:
            used_quote_repair_out.append(True)
    elif saw_ambiguous_quote and ambiguous_quote_out is not None:
        ambiguous_quote_out.append(True)
    return solutions


def _build_compiled_rules(
    headers: Sequence[str],
    repair_cfg: JaggedRepairConfig,
) -> tuple[list[_CompiledRule], tuple[int, ...], dict[int, str]]:
    rule_by_idx = {r.col_idx: r for r in repair_cfg.column_rules}
    compiled: list[_CompiledRule] = []
    freetext: list[int] = []
    errors: dict[int, str] = {}
    for idx, col_name in enumerate(headers):
        rule = rule_by_idx.get(idx, ColumnRepairRule(col_idx=idx))
        pat, err = compile_anchor_rule(rule)
        if err is not None:
            errors[idx] = err
        if rule.is_freetext:
            freetext.append(idx)
        val_set: frozenset[str] | None = None
        sw_prefixes: tuple[str, ...] | None = None
        if rule.anchor_kind == "value_list" and err is None:
            val_set = frozenset(
                tok.strip() for tok in _VALUE_LIST_SPLIT_RE.split(rule.anchor_param) if tok.strip()
            )
        elif rule.anchor_kind == "starts_with" and err is None:
            sw_prefixes = _parse_starts_with_prefixes(rule.anchor_param)
        compiled.append(
            _CompiledRule(
                col_idx=idx,
                col_name=col_name,
                is_freetext=rule.is_freetext,
                anchor_kind=rule.anchor_kind,
                pattern=pat,
                allow_empty=rule.allow_empty,
                value_set=val_set,
                starts_with_prefixes=sw_prefixes,
            )
        )
    return compiled, tuple(freetext), errors


def _read_header_and_initial_rows(
    reader: Iterator[list[str]],
    import_cfg: CsvImportConfig,
    repair_cfg: JaggedRepairConfig,
) -> tuple[list[str], int, list[tuple[int, list[str]]]]:
    """Consume `skip_rows` and optional header, returning `(headers, first_data_line, buffered)`."""
    col_prefix = t("common.column_prefix")
    skipped = 0
    line_no = 0
    for row in reader:
        line_no += 1
        if skipped < import_cfg.skip_rows:
            skipped += 1
            continue
        if import_cfg.has_header:
            headers = [
                cell.strip() if cell.strip() else f"{col_prefix}_{i + 1}"
                for i, cell in enumerate(row)
            ]
            if repair_cfg.expected_col_count is not None and repair_cfg.expected_col_count > 0:
                target = repair_cfg.expected_col_count
                if len(headers) > target:
                    headers = headers[:target]
                while len(headers) < target:
                    headers.append(f"{col_prefix}_{len(headers) + 1}")
            return headers, line_no + 1, []
        # No header: derive column count from expected_col_count or first data row
        target_n = (
            repair_cfg.expected_col_count
            if (repair_cfg.expected_col_count is not None and repair_cfg.expected_col_count > 0)
            else len(row)
        )
        headers = [f"{col_prefix}_{i + 1}" for i in range(target_n)]
        return headers, line_no + 1, [(line_no, row)]
    return [], line_no + 1, []


def _prefix_start_anchor_rules(
    compiled_rules: Sequence[_CompiledRule],
    freetext_cols: tuple[int, ...],
) -> tuple[_CompiledRule, ...]:
    """Return all anchored rules strictly before the first free-text column."""
    first_ft = freetext_cols[0] if freetext_cols else len(compiled_rules)
    return tuple(r for r in compiled_rules[:first_ft] if r.pattern is not None)


def _matches_prefix_start_anchors(
    row: Sequence[str],
    prefix_anchors: Sequence[_CompiledRule],
    *,
    trim: bool,
) -> bool:
    """Return True if `row` matches every non-empty anchor rule before the first free-text col."""
    if not prefix_anchors:
        return False
    row_len = len(row)
    for rule in prefix_anchors:
        if rule.col_idx >= row_len:
            return False
        raw_val = row[rule.col_idx]
        val = raw_val.strip() if trim else raw_val
        if val == "":
            return False
        if not _cell_matches_rule(val, rule, trim=False, strict_empty=True):
            return False
    return True


def _is_standalone_next_record(
    nxt_row: list[str],
    compiled_rules: Sequence[_CompiledRule],
    freetext_cols: tuple[int, ...],
    *,
    has_any_anchor: bool,
    joiner: str,
    trim: bool,
    cancel: CancelToken | None = None,
) -> bool:
    """Return True if `nxt_row` looks like an intact or self-contained new record."""
    n_cols = len(compiled_rules)
    m_nxt = len(nxt_row)
    if m_nxt == n_cols:
        # Safety guard (Phase 52g): when NO anchor column is configured at all, never blindly
        # swallow an intact M == N following row as a green continuation at k = 1.
        if not has_any_anchor:
            return True
        if (
            _first_anchor_failure(nxt_row, compiled_rules, trim=trim, strict_empty=False)
            is None
        ):
            return True
    elif m_nxt > n_cols:
        if (
            has_any_anchor
            and freetext_cols
            and _solve_delimiter_excess(
                nxt_row,
                frozenset(),
                compiled_rules,
                freetext_cols,
                joiner=joiner,
                trim=trim,
                max_solutions=1,
                cancel=cancel,
            )
        ):
            return True
    if m_nxt >= n_cols and compiled_rules:
        strict_prefix = tuple(
            r
            for r in _prefix_start_anchor_rules(compiled_rules, freetext_cols)
            if r.anchor_kind != "not_empty"
        )
        if strict_prefix and _matches_prefix_start_anchors(nxt_row, strict_prefix, trim=trim):
            return True
    return False


def _looks_like_full_row_with_bad_prefix_anchor(
    nxt_row: Sequence[str],
    compiled_rules: Sequence[_CompiledRule],
    *,
    trim: bool,
) -> bool:
    """Return True if `nxt_row` has exact width `N` with a bad prefix anchor.

    Protects both:
    - Multi-anchor configs where 1 anchor fails while >=1 other strong anchor matches, and
    - Single-anchor configs (only 1 anchor rule total), where an `M == N` row with a failed
      anchor (e.g. typo `102a;Müller;Neukunde` or repeated header) must never be silently
      swallowed as green into the preceding record.
    """
    if len(nxt_row) != len(compiled_rules):
        return False
    total_anchored = sum(1 for r in compiled_rules if r.pattern is not None)
    if total_anchored == 0:
        return True
    matched_strong = 0
    failed_count = 0
    for idx, rule in enumerate(compiled_rules):
        if rule.pattern is None:
            continue
        if _cell_matches_rule(nxt_row[idx], rule, trim=trim, strict_empty=False):
            if rule.anchor_kind != "not_empty":
                s = nxt_row[idx].strip() if trim else nxt_row[idx]
                if s != "":
                    matched_strong += 1
        else:
            failed_count += 1
    if total_anchored == 1 and failed_count == 1:
        return True
    return failed_count == 1 and matched_strong >= 1


def _try_lookahead_merge(
    buf: deque[tuple[int, list[str], str | None, bool]],
    compiled_rules: Sequence[_CompiledRule],
    freetext_cols: tuple[int, ...],
    *,
    has_any_anchor: bool,
    joiner: str,
    lookahead_cap: int,
    trim: bool,
    delimiter: str = ",",
    quote_char: str | None = None,
    cancel: CancelToken | None = None,
) -> tuple[RepairStatus | None, list[list[str]], int, list[tuple[str, ...]], int, bool, bool]:
    """Try merging `buf[0]` with `1..max_k` following rows via unquoted `\\n`."""
    n_cols = len(compiled_rules)
    _line0, row0, raw0, err0 = buf[0]
    if not freetext_cols or lookahead_cap <= 0 or len(buf) <= 1:
        return None, [], 0, [tuple(row0)], 0, False, False

    combined: list[str] = list(row0) if row0 else [""]
    break_positions: set[int] = set()
    consumed_raw: list[tuple[str, ...]] = [tuple(row0)]
    had_any_quote_err = bool(err0)
    combined_raw: str | None = raw0 if quote_char else None
    combined_spans: list[ParsedFieldSpan] | None = (
        parse_record_with_spans(raw0, delimiter, quote_char)
        if (quote_char and raw0 is not None)
        else None
    )

    max_k = min(lookahead_cap, len(buf) - 1)
    for k_lines in range(1, max_k + 1):
        if cancel is not None:
            cancel.raise_if_cancelled()
        _nxt_line, nxt_row, nxt_raw, nxt_err = buf[k_lines]
        if _is_standalone_next_record(
            nxt_row,
            compiled_rules,
            freetext_cols,
            has_any_anchor=has_any_anchor,
            joiner=joiner,
            trim=trim,
            cancel=cancel,
        ):
            break

        had_any_quote_err = had_any_quote_err or bool(nxt_err)
        eff_next = nxt_row if nxt_row else [""]
        break_pos = len(combined) - 1
        break_positions.add(break_pos)
        combined[-1] = f"{combined[-1]}\n{eff_next[0]}"
        if len(eff_next) > 1:
            combined.extend(eff_next[1:])
        consumed_raw.append(tuple(nxt_row))

        if (
            quote_char
            and combined_raw is not None
            and combined_spans is not None
            and nxt_raw is not None
        ):
            nxt_spans = parse_record_with_spans(nxt_raw, delimiter, quote_char)
            combined_spans, combined_raw = merge_spans_across_newline(
                combined_spans, combined_raw, nxt_spans, nxt_raw
            )
        else:
            combined_spans = None
            combined_raw = None

        if len(combined) < n_cols:
            continue

        if quote_char and had_any_quote_err and combined_raw is None:
            return "ambiguous", [], k_lines, consumed_raw, len(combined) - n_cols, False, True

        cutoff: list[bool] = []
        used_q: list[bool] = []
        amb_q: list[bool] = []
        sols = _solve_delimiter_excess(
            combined,
            frozenset(break_positions),
            compiled_rules,
            freetext_cols,
            joiner=joiner,
            trim=trim,
            cancel=cancel,
            cutoff_out=cutoff,
            quote_char=quote_char,
            raw_record=combined_raw,
            spans=combined_spans,
            used_quote_repair_out=used_q,
            ambiguous_quote_out=amb_q,
        )
        excess = len(combined) - n_cols
        if len(sols) == 1 and not cutoff:
            return "repaired", sols, k_lines, consumed_raw, excess, bool(used_q), False
        if len(sols) > 1 or (len(sols) == 1 and cutoff):
            return "ambiguous", sols, k_lines, consumed_raw, excess, bool(used_q), False
        if amb_q:
            return "ambiguous", [], k_lines, consumed_raw, excess, False, True

    return None, [], 0, consumed_raw, 0, False, False


def _try_newlines_first_merge(
    buf: deque[tuple[int, list[str], str | None, bool]],
    compiled_rules: Sequence[_CompiledRule],
    freetext_cols: tuple[int, ...],
    prefix_anchors: Sequence[_CompiledRule],
    *,
    has_any_anchor: bool,
    joiner: str,
    lookahead_cap: int,
    trim: bool,
    delimiter: str = ",",
    quote_char: str | None = None,
    cancel: CancelToken | None = None,
) -> tuple[RepairStatus | None, list[list[str]], int, list[tuple[str, ...]], int, bool, bool]:
    """Bundle continuation lines failing prefix anchors (before first free-text col) first."""
    n_cols = len(compiled_rules)
    _line0, row0, raw0, err0 = buf[0]
    if (
        not prefix_anchors
        or not freetext_cols
        or lookahead_cap <= 0
        or len(buf) <= 1
    ):
        return None, [], 0, [tuple(row0)], 0, False, False

    combined: list[str] = list(row0) if row0 else [""]
    break_positions: set[int] = set()
    consumed_raw: list[tuple[str, ...]] = [tuple(row0)]
    had_any_quote_err = bool(err0)
    combined_raw: str | None = raw0 if quote_char else None
    combined_spans: list[ParsedFieldSpan] | None = (
        parse_record_with_spans(raw0, delimiter, quote_char)
        if (quote_char and raw0 is not None)
        else None
    )
    prefixes: list[
        tuple[
            list[str],
            frozenset[int],
            int,
            list[tuple[str, ...]],
            str | None,
            list[ParsedFieldSpan] | None,
            bool,
        ]
    ] = []

    max_k = min(lookahead_cap, len(buf) - 1)
    for k_lines in range(1, max_k + 1):
        if cancel is not None:
            cancel.raise_if_cancelled()
        _nxt_line, nxt_row, nxt_raw, nxt_err = buf[k_lines]
        if _matches_prefix_start_anchors(nxt_row, prefix_anchors, trim=trim):
            break
        if _is_standalone_next_record(
            nxt_row,
            compiled_rules,
            freetext_cols,
            has_any_anchor=has_any_anchor,
            joiner=joiner,
            trim=trim,
            cancel=cancel,
        ):
            break
        if _looks_like_full_row_with_bad_prefix_anchor(nxt_row, compiled_rules, trim=trim):
            break

        had_any_quote_err = had_any_quote_err or bool(nxt_err)
        eff_next = nxt_row if nxt_row else [""]
        break_pos = len(combined) - 1
        break_positions.add(break_pos)
        combined[-1] = f"{combined[-1]}\n{eff_next[0]}"
        if len(eff_next) > 1:
            combined.extend(eff_next[1:])
        consumed_raw.append(tuple(nxt_row))

        if (
            quote_char
            and combined_raw is not None
            and combined_spans is not None
            and nxt_raw is not None
        ):
            nxt_spans = parse_record_with_spans(nxt_raw, delimiter, quote_char)
            combined_spans, combined_raw = merge_spans_across_newline(
                combined_spans, combined_raw, nxt_spans, nxt_raw
            )
        else:
            combined_spans = None
            combined_raw = None

        prefixes.append(
            (
                list(combined),
                frozenset(break_positions),
                k_lines,
                list(consumed_raw),
                combined_raw,
                list(combined_spans) if combined_spans is not None else None,
                had_any_quote_err,
            )
        )

    # Prefer the longest valid continuation bundle (handles multi-line trailing free-text cleanly)
    for (
        cand_combined,
        cand_breaks,
        k_lines,
        cand_raw,
        cand_raw_str,
        cand_spans,
        cand_q_err,
    ) in reversed(prefixes):
        if quote_char and cand_q_err and cand_raw_str is None:
            return "ambiguous", [], k_lines, cand_raw, len(cand_combined) - n_cols, False, True
        if len(cand_combined) < n_cols:
            continue
        cutoff_nf: list[bool] = []
        used_q: list[bool] = []
        amb_q: list[bool] = []
        sols = _solve_delimiter_excess(
            cand_combined,
            cand_breaks,
            compiled_rules,
            freetext_cols,
            joiner=joiner,
            trim=trim,
            cancel=cancel,
            cutoff_out=cutoff_nf,
            quote_char=quote_char,
            raw_record=cand_raw_str,
            spans=cand_spans,
            used_quote_repair_out=used_q,
            ambiguous_quote_out=amb_q,
        )
        excess = len(cand_combined) - n_cols
        if len(sols) == 1 and not cutoff_nf:
            return "repaired", sols, k_lines, cand_raw, excess, bool(used_q), False
        if len(sols) > 1 or (len(sols) == 1 and cutoff_nf):
            return "ambiguous", sols, k_lines, cand_raw, excess, bool(used_q), False
        if amb_q:
            return "ambiguous", [], k_lines, cand_raw, excess, False, True

    return None, [], 0, [tuple(row0)], 0, False, False


def _stream_solve_rows(
    reader: Iterator[tuple[list[str], str | None, bool]],
    initial_buffered: Sequence[tuple[int, list[str], str | None, bool]],
    next_line_no: int,
    compiled_rules: Sequence[_CompiledRule],
    freetext_cols: tuple[int, ...],
    *,
    joiner: str,
    max_lookahead: int,
    ambiguity_policy: AmbiguityPolicy,
    trim: bool,
    repair_strategy: RepairStrategy = "auto",
    delimiter: str = ",",
    quote_char: str | None = None,
    cancel: CancelToken | None = None,
    build_preview_items: bool = True,
    max_preview_items: int | None = None,
) -> Iterator[
    tuple[RepairStatus, RepairStatusCode, int, list[str], JaggedPreviewItem | None, int]
]:
    """Yield `(status, status_code, source_line, output_row, preview_item, raw_lines_consumed)`."""
    n_cols = len(compiled_rules)
    # Precompile compact anchor-only check tuples to avoid scanning unanchored columns on clean rows
    # Entry: (col_idx, kind_code, pat_match, value_set, sw_prefixes)
    # kind_code: 0=not_empty, 1=value_list, 2=integer, 3=generic regex, 4=starts_with
    anchored_checks: list[
        tuple[int, int, Any, frozenset[str] | None, tuple[str, ...] | None]
    ] = []
    for idx, r in enumerate(compiled_rules):
        if r.pattern is None:
            continue
        if r.anchor_kind == "not_empty":
            kcode = 0
        elif r.anchor_kind == "value_list" and r.value_set is not None:
            kcode = 1
        elif r.anchor_kind == "integer":
            kcode = 2
        elif r.anchor_kind == "starts_with" and r.starts_with_prefixes is not None:
            kcode = 4
        else:
            kcode = 3
        anchored_checks.append((idx, kcode, r.pattern.match, r.value_set, r.starts_with_prefixes))
    anchored_checks_t = tuple(anchored_checks)
    has_any_anchor = bool(anchored_checks_t)

    prefix_anchors = _prefix_start_anchor_rules(compiled_rules, freetext_cols)
    use_newlines_first = repair_strategy == "newlines_first" and bool(prefix_anchors)
    lookahead_cap = max(0, int(max_lookahead))
    buf: deque[tuple[int, list[str], str | None, bool]] = deque(initial_buffered)
    buf_popleft = buf.popleft
    buf_append = buf.append
    reader_next = reader.__next__
    cur_line = next_line_no
    eof = False
    structural_items_built = 0
    anchor_items_built = 0

    def _want_item(*, structural: bool = True) -> bool:
        if not build_preview_items:
            return False
        if max_preview_items is None:
            return True
        return (structural_items_built if structural else anchor_items_built) < max_preview_items

    def _fill_buffer() -> None:
        nonlocal cur_line, eof
        target_len = lookahead_cap + 1
        while not eof and len(buf) < target_len:
            try:
                nxt_row, nxt_raw, nxt_err = reader_next()
            except StopIteration:
                eof = True
                break
            buf_append((cur_line, nxt_row, nxt_raw, nxt_err))
            cur_line += 1

    def _emit_ambiguous_quote(
        line_no: int,
        row_val: list[str],
        consumed_raw: Sequence[tuple[str, ...]] | None = None,
    ) -> tuple[RepairStatus, RepairStatusCode, int, list[str], JaggedPreviewItem | None, int]:
        nonlocal structural_items_built
        buf_popleft()
        if use_newlines_first:
            _fill_buffer()
        item_aq: JaggedPreviewItem | None = None
        if _want_item(structural=True):
            structural_items_built += 1
            item_aq = JaggedPreviewItem(
                source_line=line_no,
                lines_consumed=1,
                status="ambiguous",
                raw_rows=tuple(consumed_raw) if consumed_raw else (tuple(row_val),),
                repaired_row=None,
                candidate_count=0,
                reason=t("engine.jagged.reason_ambiguous_quote"),
                status_code="ambiguous_quote",
            )
        return ("ambiguous", "ambiguous_quote", line_no, row_val, item_aq, 1)

    def _emit_merged_outcome(
        line_no: int,
        row0: list[str],
        status: RepairStatus,
        sols: list[list[str]],
        k_lines: int,
        consumed_raw: list[tuple[str, ...]],
        excess: int,
        used_quote_repair: bool = False,
        ambiguous_quote: bool = False,
    ) -> tuple[RepairStatus, RepairStatusCode, int, list[str], JaggedPreviewItem | None, int]:
        nonlocal structural_items_built
        if ambiguous_quote and not sols:
            return _emit_ambiguous_quote(line_no, row0, consumed_raw)
        if status == "repaired":
            for _ in range(k_lines + 1):
                buf_popleft()
            if buf or use_newlines_first:
                _fill_buffer()
            code: RepairStatusCode = (
                "repaired_unescaped_quote"
                if used_quote_repair
                else ("repaired_combined" if excess > 0 else "repaired_newline")
            )
            item: JaggedPreviewItem | None = None
            if _want_item(structural=True):
                structural_items_built += 1
                if used_quote_repair:
                    reason = t("engine.jagged.reason_repaired_unescaped_quote")
                elif excess > 0:
                    reason = t(
                        "engine.jagged.reason_repaired_combined", lines=k_lines + 1, extra=excess
                    )
                else:
                    reason = t("engine.jagged.reason_repaired_newline", lines=k_lines + 1)
                item = JaggedPreviewItem(
                    source_line=line_no,
                    lines_consumed=k_lines + 1,
                    status="repaired",
                    raw_rows=tuple(consumed_raw),
                    repaired_row=tuple(sols[0]),
                    candidate_count=1,
                    reason=reason,
                    status_code=code,
                )
            return ("repaired", code, line_no, sols[0], item, k_lines + 1)

        if ambiguity_policy == "first_match":
            for _ in range(k_lines + 1):
                buf_popleft()
            out_row = sols[0]
            consumed_cnt = k_lines + 1
        else:
            buf_popleft()
            out_row = row0
            consumed_cnt = 1
        if buf or use_newlines_first:
            _fill_buffer()
        item_amb: JaggedPreviewItem | None = None
        if _want_item(structural=True):
            structural_items_built += 1
            amb_count_lbl: int | str = f"{len(sols)}+" if len(sols) == 1 else len(sols)
            item_amb = JaggedPreviewItem(
                source_line=line_no,
                lines_consumed=consumed_cnt,
                status="ambiguous",
                raw_rows=tuple(consumed_raw),
                repaired_row=(tuple(sols[0]) if ambiguity_policy == "first_match" else None),
                candidate_count=len(sols),
                alternative_rows=tuple(tuple(s) for s in sols),
                reason=t("engine.jagged.reason_ambiguous", count=amb_count_lbl),
                status_code="ambiguous_split",
            )
        return ("ambiguous", "ambiguous_split", line_no, out_row, item_amb, consumed_cnt)

    step_counter = 0
    if use_newlines_first or buf:
        _fill_buffer()

    while True:
        # Fast zero-deque path (auto mode when lookahead buffer is empty):
        # 95-99.9% of rows in large files are clean M == N and bypass the deque completely!
        if not use_newlines_first and not buf:
            if eof:
                break
            while True:
                if (step_counter & 4095) == 0 and cancel is not None:
                    cancel.raise_if_cancelled()
                try:
                    row0, raw0, err0 = reader_next()
                except StopIteration:
                    eof = True
                    break
                line_no = cur_line
                cur_line += 1
                step_counter += 1
                if not err0 and len(row0) == n_cols:
                    all_ok = True
                    for c_idx, kcode, pat_match, val_set, sw_pref in anchored_checks_t:
                        s = row0[c_idx].strip() if trim else row0[c_idx]
                        if kcode == 0:
                            if not (s if trim else s.strip()):
                                all_ok = False
                                break
                        elif s == "":
                            continue
                        elif kcode == 1:
                            if val_set is not None and s not in val_set:
                                all_ok = False
                                break
                        elif kcode == 2:
                            if not (s.isascii() and s.isdigit()) and pat_match(s) is None:
                                all_ok = False
                                break
                        elif kcode == 4:
                            if sw_pref is not None and not s.startswith(sw_pref):
                                all_ok = False
                                break
                        else:
                            if pat_match(s) is None:
                                all_ok = False
                                break
                    if all_ok:
                        yield ("clean", "clean", line_no, row0, None, 1)
                        continue
                # Problematic row -> push into lookahead buffer and enter full solver
                buf_append((line_no, row0, raw0, err0))
                _fill_buffer()
                break
            if not buf:
                break
        elif not buf:
            break
        else:
            if (step_counter & 4095) == 0 and cancel is not None:
                cancel.raise_if_cancelled()
            step_counter += 1

        line_no, row0, raw0, err0 = buf[0]
        m0 = len(row0)

        # Optional strategy: Newlines-first (group continuation rows failing prefix start anchors)
        if use_newlines_first and not (err0 and raw0 is None and quote_char):
            # Fast skip: if next buffered row already matches all prefix anchors, no continuation!
            if len(buf) > 1 and not _matches_prefix_start_anchors(
                buf[1][1], prefix_anchors, trim=trim
            ):
                nf_status, nf_sols, nf_k, nf_raw, nf_excess, nf_used_q, nf_amb_q = (
                    _try_newlines_first_merge(
                        buf,
                        compiled_rules,
                        freetext_cols,
                        prefix_anchors,
                        has_any_anchor=has_any_anchor,
                        joiner=joiner,
                        lookahead_cap=lookahead_cap,
                        trim=trim,
                        delimiter=delimiter,
                        quote_char=quote_char,
                        cancel=cancel,
                    )
                )
                if nf_status in ("repaired", "ambiguous"):
                    yield _emit_merged_outcome(
                        line_no,
                        row0,
                        nf_status,
                        nf_sols,
                        nf_k,
                        nf_raw,
                        nf_excess,
                        nf_used_q,
                        nf_amb_q,
                    )
                    continue

        # Case 1: Exact expected column count (M == N)
        if m0 == n_cols:
            if err0 and quote_char:
                if raw0 is None:
                    yield _emit_ambiguous_quote(line_no, row0)
                    continue
                q_outcome, q_row = analyze_same_width_quote_record(raw0, delimiter, quote_char)
                if q_outcome == "ambiguous":
                    yield _emit_ambiguous_quote(line_no, q_row)
                    continue
                if q_outcome == "repaired":
                    q_fail = _first_anchor_failure(
                        q_row, compiled_rules, trim=trim, strict_empty=False
                    )
                    if q_fail is None:
                        buf_popleft()
                        if use_newlines_first:
                            _fill_buffer()
                        item_qrep: JaggedPreviewItem | None = None
                        if _want_item(structural=True):
                            structural_items_built += 1
                            item_qrep = JaggedPreviewItem(
                                source_line=line_no,
                                lines_consumed=1,
                                status="repaired",
                                raw_rows=(tuple(row0),),
                                repaired_row=tuple(q_row),
                                candidate_count=1,
                                reason=t("engine.jagged.reason_repaired_unescaped_quote"),
                                status_code="repaired_unescaped_quote",
                            )
                        yield ("repaired", "repaired_unescaped_quote", line_no, q_row, item_qrep, 1)
                        continue
                    row0 = q_row
                else:
                    # Pure TRAILING_WS (`207`): preserve Gang-2 parity and continue to clean check
                    row0 = q_row

            fail_rule = _first_anchor_failure(row0, compiled_rules, trim=trim, strict_empty=False)
            if fail_rule is None:
                buf_popleft()
                if use_newlines_first:
                    _fill_buffer()
                yield ("clean", "clean", line_no, row0, None, 1)
                continue

            # Auto fallback: M == N with failed anchor may be a combined delimiter + newline split
            if has_any_anchor:
                if len(buf) < lookahead_cap + 1:
                    _fill_buffer()
                fb_status, fb_sols, fb_k, fb_raw, fb_excess, fb_used_q, fb_amb_q = (
                    _try_lookahead_merge(
                        buf,
                        compiled_rules,
                        freetext_cols,
                        has_any_anchor=has_any_anchor,
                        joiner=joiner,
                        lookahead_cap=lookahead_cap,
                        trim=trim,
                        delimiter=delimiter,
                        quote_char=quote_char,
                        cancel=cancel,
                    )
                )
                if fb_status in ("repaired", "ambiguous"):
                    yield _emit_merged_outcome(
                        line_no,
                        row0,
                        fb_status,
                        fb_sols,
                        fb_k,
                        fb_raw,
                        fb_excess,
                        fb_used_q,
                        fb_amb_q,
                    )
                    continue

            buf_popleft()
            if use_newlines_first:
                _fill_buffer()
            item_unres: JaggedPreviewItem | None = None
            if _want_item(structural=False):
                anchor_items_built += 1
                reason = t("engine.jagged.reason_anchor_failed", col=fail_rule.col_name)
                item_unres = JaggedPreviewItem(
                    source_line=line_no,
                    lines_consumed=1,
                    status="unresolved",
                    raw_rows=(tuple(row0),),
                    repaired_row=None,
                    candidate_count=0,
                    reason=reason,
                    status_code="anchor_failed",
                )
            yield ("unresolved", "anchor_failed", line_no, row0, item_unres, 1)
            continue

        # Parse spans lazily for M != N records (cold path only)
        spans0: list[ParsedFieldSpan] | None = (
            parse_record_with_spans(raw0, delimiter, quote_char)
            if (quote_char and raw0 is not None)
            else None
        )
        if err0 and quote_char and (
            raw0 is None
            or (spans0 is not None and any(sp.quote_flag == "UNCLOSED_QUOTE" for sp in spans0))
        ):
            yield _emit_ambiguous_quote(line_no, row0)
            continue

        # Case 2: Overlong row (M > N) -> test delimiter-excess splits across freetext columns
        if m0 > n_cols:
            cutoff_c2: list[bool] = []
            used_q_c2: list[bool] = []
            amb_q_c2: list[bool] = []
            sols = _solve_delimiter_excess(
                row0,
                frozenset(),
                compiled_rules,
                freetext_cols,
                joiner=joiner,
                trim=trim,
                cancel=cancel,
                cutoff_out=cutoff_c2,
                quote_char=quote_char,
                raw_record=raw0,
                spans=spans0,
                used_quote_repair_out=used_q_c2,
                ambiguous_quote_out=amb_q_c2,
            )
            if len(sols) == 1 and not cutoff_c2:
                buf_popleft()
                if use_newlines_first:
                    _fill_buffer()
                c2_code: RepairStatusCode = (
                    "repaired_unescaped_quote" if used_q_c2 else "repaired_delimiter"
                )
                item_rep: JaggedPreviewItem | None = None
                if _want_item(structural=True):
                    structural_items_built += 1
                    c2_reason = (
                        t("engine.jagged.reason_repaired_unescaped_quote")
                        if used_q_c2
                        else t("engine.jagged.reason_repaired_delimiter", extra=m0 - n_cols)
                    )
                    item_rep = JaggedPreviewItem(
                        source_line=line_no,
                        lines_consumed=1,
                        status="repaired",
                        raw_rows=(tuple(row0),),
                        repaired_row=tuple(sols[0]),
                        candidate_count=1,
                        reason=c2_reason,
                        status_code=c2_code,
                    )
                yield ("repaired", c2_code, line_no, sols[0], item_rep, 1)
                continue
            if len(sols) > 1 or (len(sols) == 1 and cutoff_c2):
                buf_popleft()
                if use_newlines_first:
                    _fill_buffer()
                chosen_out = sols[0] if ambiguity_policy == "first_match" else row0
                item_amb2: JaggedPreviewItem | None = None
                if _want_item(structural=True):
                    structural_items_built += 1
                    amb2_count_lbl: int | str = f"{len(sols)}+" if cutoff_c2 else len(sols)
                    item_amb2 = JaggedPreviewItem(
                        source_line=line_no,
                        lines_consumed=1,
                        status="ambiguous",
                        raw_rows=(tuple(row0),),
                        repaired_row=(
                            tuple(sols[0]) if ambiguity_policy == "first_match" else None
                        ),
                        candidate_count=len(sols),
                        alternative_rows=tuple(tuple(s) for s in sols),
                        reason=t("engine.jagged.reason_ambiguous", count=amb2_count_lbl),
                        status_code="ambiguous_split",
                    )
                yield ("ambiguous", "ambiguous_split", line_no, chosen_out, item_amb2, 1)
                continue
            if amb_q_c2:
                yield _emit_ambiguous_quote(line_no, row0)
                continue

            # Auto fallback: M > N with 0 single-line solutions may also have an unquoted `\n`
            if has_any_anchor:
                if len(buf) < lookahead_cap + 1:
                    _fill_buffer()
                fb_status, fb_sols, fb_k, fb_raw, fb_excess, fb_used_q, fb_amb_q = (
                    _try_lookahead_merge(
                        buf,
                        compiled_rules,
                        freetext_cols,
                        has_any_anchor=has_any_anchor,
                        joiner=joiner,
                        lookahead_cap=lookahead_cap,
                        trim=trim,
                        delimiter=delimiter,
                        quote_char=quote_char,
                        cancel=cancel,
                    )
                )
                if fb_status in ("repaired", "ambiguous"):
                    yield _emit_merged_outcome(
                        line_no,
                        row0,
                        fb_status,
                        fb_sols,
                        fb_k,
                        fb_raw,
                        fb_excess,
                        fb_used_q,
                        fb_amb_q,
                    )
                    continue

            buf_popleft()
            if use_newlines_first:
                _fill_buffer()
            unres2_code: RepairStatusCode = (
                "no_freetext" if not freetext_cols else "no_valid_split"
            )
            item_unres2: JaggedPreviewItem | None = None
            if _want_item(structural=True):
                structural_items_built += 1
                reason = (
                    t("engine.jagged.reason_no_freetext")
                    if not freetext_cols
                    else t("engine.jagged.reason_no_valid_split", actual=m0, expected=n_cols)
                )
                item_unres2 = JaggedPreviewItem(
                    source_line=line_no,
                    lines_consumed=1,
                    status="unresolved",
                    raw_rows=(tuple(row0),),
                    repaired_row=None,
                    candidate_count=0,
                    reason=reason,
                    status_code=unres2_code,
                )
            yield ("unresolved", unres2_code, line_no, row0, item_unres2, 1)
            continue

        # Case 3: Short row (M < N) -> look ahead up to `max_lookahead` lines for unquoted `\n`
        if len(buf) < lookahead_cap + 1:
            _fill_buffer()
        if not freetext_cols or lookahead_cap <= 0 or len(buf) <= 1:
            buf_popleft()
            if use_newlines_first:
                _fill_buffer()
            short_code: RepairStatusCode = (
                "no_freetext" if not freetext_cols else "too_short_unmatched"
            )
            item_short: JaggedPreviewItem | None = None
            if _want_item(structural=True):
                structural_items_built += 1
                reason = (
                    t("engine.jagged.reason_no_freetext")
                    if not freetext_cols
                    else t("engine.jagged.reason_too_short_unmatched", actual=m0, expected=n_cols)
                )
                item_short = JaggedPreviewItem(
                    source_line=line_no,
                    lines_consumed=1,
                    status="unresolved",
                    raw_rows=(tuple(row0),),
                    repaired_row=None,
                    candidate_count=0,
                    reason=reason,
                    status_code=short_code,
                )
            yield ("unresolved", short_code, line_no, row0, item_short, 1)
            continue

        (
            resolved_status,
            resolved_sols,
            resolved_k,
            consumed_raw,
            resolved_excess,
            resolved_used_q,
            resolved_amb_q,
        ) = _try_lookahead_merge(
            buf,
            compiled_rules,
            freetext_cols,
            has_any_anchor=has_any_anchor,
            joiner=joiner,
            lookahead_cap=lookahead_cap,
            trim=trim,
            delimiter=delimiter,
            quote_char=quote_char,
            cancel=cancel,
        )
        if resolved_status in ("repaired", "ambiguous"):
            yield _emit_merged_outcome(
                line_no,
                row0,
                resolved_status,
                resolved_sols,
                resolved_k,
                consumed_raw,
                resolved_excess,
                resolved_used_q,
                resolved_amb_q,
            )
        else:
            buf_popleft()
            if use_newlines_first:
                _fill_buffer()
            item_short2: JaggedPreviewItem | None = None
            if _want_item(structural=True):
                structural_items_built += 1
                item_short2 = JaggedPreviewItem(
                    source_line=line_no,
                    lines_consumed=1,
                    status="unresolved",
                    raw_rows=(tuple(row0),),
                    repaired_row=None,
                    candidate_count=0,
                    reason=t(
                        "engine.jagged.reason_too_short_unmatched", actual=m0, expected=n_cols
                    ),
                    status_code="too_short_unmatched",
                )
            yield ("unresolved", "too_short_unmatched", line_no, row0, item_short2, 1)


_BOUNDED_HEADER_LINE_CAP_CHARS: int = 262_144
_BOUNDED_HEADER_CELL_CAP_CHARS: int = 4_096


def _read_csv_preview_headers_bounded_fallback(
    import_cfg: CsvImportConfig,
    *,
    expected_col_count: int | None = None,
    cancel: CancelToken | None = None,
) -> tuple[str, ...]:
    """Bounded O(1)-RAM header probe (`quote_char=None`) when normal header read overflows."""
    if cancel is not None:
        cancel.raise_if_cancelled()
    file_path = Path(import_cfg.path)
    norm_enc = import_cfg.encoding.strip().lower().replace("_", "-")
    strip_bom = norm_enc in {
        "utf-8",
        "utf8",
        "utf-8-sig",
        "utf8-sig",
        "utf-16-le",
        "utf-16-be",
        "utf-32-le",
        "utf-32-be",
    }
    col_prefix = t("common.column_prefix")
    line_term = import_cfg.line_terminator
    target_line_idx = max(0, int(import_cfg.skip_rows))

    with open(file_path, "rb") as raw_fh:
        text_stream = io.TextIOWrapper(
            raw_fh,
            encoding=import_cfg.encoding,
            errors="replace",
            newline="",
        )
        try:
            if line_term == "\r":
                # Read bounded prefix and split on CR
                buf = ""
                first_chunk = True
                lines: list[str] = []
                while len(lines) <= target_line_idx:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    chunk = text_stream.read(65_536)
                    if not chunk:
                        break
                    if first_chunk:
                        first_chunk = False
                        if strip_bom and chunk.startswith("\ufeff"):
                            chunk = chunk[1:]
                    chunk = chunk.replace("\x00", "\ufffd")
                    buf += chunk
                    if "\r" in buf:
                        parts = buf.split("\r")
                        lines.extend(parts[:-1])
                        buf = parts[-1]
                    if len(buf) >= _BOUNDED_HEADER_LINE_CAP_CHARS:
                        lines.append(buf[:_BOUNDED_HEADER_LINE_CAP_CHARS])
                        buf = ""
                        if len(lines) > target_line_idx:
                            break
                if buf and len(lines) <= target_line_idx:
                    lines.append(buf[:_BOUNDED_HEADER_LINE_CAP_CHARS])
                raw_line = lines[target_line_idx] if target_line_idx < len(lines) else ""
            else:
                skipped = 0
                raw_line = ""
                first_read = True
                while True:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    seg = text_stream.readline(_BOUNDED_HEADER_LINE_CAP_CHARS)
                    if not seg:
                        break
                    if first_read:
                        first_read = False
                        if strip_bom and seg.startswith("\ufeff"):
                            seg = seg[1:]
                    seg = seg.replace("\x00", "\ufffd")
                    if skipped < target_line_idx:
                        # Consume rest of overlong skipped line in bounded chunks
                        while seg and not seg.endswith(("\n", "\r")):
                            if cancel is not None:
                                cancel.raise_if_cancelled()
                            seg = text_stream.readline(_BOUNDED_HEADER_LINE_CAP_CHARS)
                        skipped += 1
                        continue
                    raw_line = seg.rstrip("\r\n")
                    break
        finally:
            text_stream.close()

    if not raw_line:
        if expected_col_count is not None and expected_col_count > 0:
            return tuple(f"{col_prefix}_{i + 1}" for i in range(expected_col_count))
        return ()

    fields = raw_line.split(import_cfg.delimiter)
    if import_cfg.has_header:
        headers = []
        for i, cell in enumerate(fields):
            cleaned = cell.strip()
            if len(cleaned) > _BOUNDED_HEADER_CELL_CAP_CHARS:
                cleaned = cleaned[:_BOUNDED_HEADER_CELL_CAP_CHARS]
            headers.append(cleaned if cleaned else f"{col_prefix}_{i + 1}")
        if expected_col_count is not None and expected_col_count > 0:
            if len(headers) > expected_col_count:
                headers = headers[:expected_col_count]
            while len(headers) < expected_col_count:
                headers.append(f"{col_prefix}_{len(headers) + 1}")
        return tuple(headers)

    target_n = (
        expected_col_count
        if (expected_col_count is not None and expected_col_count > 0)
        else len(fields)
    )
    return tuple(f"{col_prefix}_{i + 1}" for i in range(target_n))


def read_csv_preview_headers(
    import_cfg: CsvImportConfig,
    *,
    expected_col_count: int | None = None,
    cancel: CancelToken | None = None,
) -> tuple[str, ...]:
    """Read only `skip_rows` + header/first row (< 1 ms) so the repair dialog opens instantly."""
    probe_cfg = JaggedRepairConfig(expected_col_count=expected_col_count)
    try:
        with open_raw_csv_rows(import_cfg, cancel=cancel, report_progress=False) as reader:
            headers, _next_line_no, _initial_buf = _read_header_and_initial_rows(
                reader, import_cfg, probe_cfg
            )
        return tuple(headers)
    except (RowMemoryLimitError, csv.Error):
        return _read_csv_preview_headers_bounded_fallback(
            import_cfg,
            expected_col_count=expected_col_count,
            cancel=cancel,
        )


def summarize_clean_sample_columns(
    headers: Sequence[str],
    clean_samples: Sequence[tuple[int, Sequence[str]]],
    *,
    max_examples: int = 6,
    max_cell_len: int = 40,
) -> tuple[ColumnSampleSummary, ...]:
    """Summarize typical non-empty cell values per column from unaffected sample rows."""
    n_cols = len(headers)
    if n_cols == 0:
        return ()
    total = len(clean_samples)
    cap_ex = max(1, int(max_examples))
    cap_len = max(4, int(max_cell_len))

    seen_sets: list[set[str]] = [set() for _ in range(n_cols)]
    examples_lists: list[list[str]] = [[] for _ in range(n_cols)]
    non_empty_counts: list[int] = [0] * n_cols

    for _line_no, row in clean_samples:
        row_len = len(row)
        for col_idx in range(min(n_cols, row_len)):
            raw_cell = row[col_idx]
            norm = raw_cell.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "↵").strip()
            if not norm:
                continue
            non_empty_counts[col_idx] += 1
            if len(examples_lists[col_idx]) < cap_ex:
                display = norm if len(norm) <= cap_len else (norm[: cap_len - 1] + "…")
                if display not in seen_sets[col_idx]:
                    seen_sets[col_idx].add(display)
                    examples_lists[col_idx].append(display)

    return tuple(
        ColumnSampleSummary(
            col_idx=i,
            examples=tuple(examples_lists[i]),
            non_empty_count=non_empty_counts[i],
            total_sample_rows=total,
        )
        for i in range(n_cols)
    )


def _estimate_raw_row_bytes(row: Sequence[str]) -> int:
    """Approximate heap footprint of a parsed Python `list[str]` row for cache budgeting."""
    return 64 + 64 * len(row) + sum(len(cell) for cell in row)


def _is_ascii_compatible_encoding(encoding: str) -> bool:
    norm = encoding.strip().lower().replace("_", "-")
    if norm.startswith(("utf-16", "utf-32", "utf16", "utf32")):
        return False
    if norm.startswith(("iso-2022", "iso2022", "utf-7", "utf7", "hz-gb", "hz")):
        return False
    if norm in {
        "cp037",
        "cp273",
        "cp424",
        "cp500",
        "cp875",
        "cp1026",
        "cp1140",
        "ibm037",
        "ibm500",
        "ibm1026",
        "ibm1140",
        "ebcdic-cp-be",
        "ebcdic-cp-ch",
        "ebcdic-cp-us",
        "ebcdic-cp-wt",
    }:
        return False
    return True


def _read_header_and_initial_strict_records(
    reader: Iterator[tuple[list[str], int, str | None, bool]],
    import_cfg: CsvImportConfig,
    repair_cfg: JaggedRepairConfig,
    expected_col_count_ref: list[int],
) -> tuple[list[str], int, list[tuple[int, list[str], str | None, bool]]]:
    """Consume `skip_rows` + optional header from a Weg-2 strict record stream."""
    col_prefix = t("common.column_prefix")
    skipped = 0
    line_no = 0
    for row, _byte_off, raw_rec, had_err in reader:
        line_no += 1
        if skipped < import_cfg.skip_rows:
            skipped += 1
            continue
        if import_cfg.has_header:
            headers = [
                cell.strip() if cell.strip() else f"{col_prefix}_{i + 1}"
                for i, cell in enumerate(row)
            ]
            if repair_cfg.expected_col_count is not None and repair_cfg.expected_col_count > 0:
                target = repair_cfg.expected_col_count
                if len(headers) > target:
                    headers = headers[:target]
                while len(headers) < target:
                    headers.append(f"{col_prefix}_{len(headers) + 1}")
            expected_col_count_ref[0] = len(headers)
            return headers, line_no + 1, []
        target_n = (
            repair_cfg.expected_col_count
            if (repair_cfg.expected_col_count is not None and repair_cfg.expected_col_count > 0)
            else len(row)
        )
        headers = [f"{col_prefix}_{i + 1}" for i in range(target_n)]
        expected_col_count_ref[0] = len(headers)
        return headers, line_no + 1, [(line_no, row, raw_rec, had_err)]
    return [], line_no + 1, []


def format_raw_snippet_visible(raw_text: str) -> str:
    """Render raw CSV text with explicit visible markers for CRLF/LF/CR, TAB, and NUL."""
    out: list[str] = []
    i = 0
    n = len(raw_text)
    while i < n:
        ch = raw_text[i]
        if ch == "\r":
            if i + 1 < n and raw_text[i + 1] == "\n":
                out.append("↵[CRLF]\n")
                i += 2
                continue
            out.append("↵[CR]\n")
            i += 1
            continue
        if ch == "\n":
            out.append("↵[LF]\n")
            i += 1
            continue
        if ch == "\t":
            out.append("→[TAB]")
            i += 1
            continue
        if ch == "\x00":
            out.append("␀[NUL]")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def read_raw_csv_snippet(
    import_cfg: CsvImportConfig,
    *,
    source_line: int,
    start_byte_offset: int | None = None,
    max_bytes: int = RAW_SNIPPET_MAX_BYTES,
    context_lines_before: int = 2,
    context_lines_after: int = 8,
    cancel: CancelToken | None = None,
) -> RawCsvSnippet:
    """Read a strictly bounded (`<= 64 KB`) raw CSV snippet around `source_line` via O(1) seek.

    Never performs an unbounded `readline()` or full-file rescan on 5-GB files:
    reads at most `max_bytes` bytes starting near `start_byte_offset`, decodes with
    `errors="replace"`, and renders quotes, delimiters, CRLF/LF/CR, tabs, and NUL bytes.
    """
    if cancel is not None:
        cancel.raise_if_cancelled()

    cap = max(256, min(int(max_bytes), RAW_SNIPPET_MAX_BYTES))
    file_path = Path(import_cfg.path)
    file_size = file_path.stat().st_size
    base_offset = max(0, int(start_byte_offset)) if (
        start_byte_offset is not None and start_byte_offset >= 0
    ) else 0

    # Optionally step back slightly to include a few preceding context lines without scanning
    ascii_compat = _is_ascii_compatible_encoding(import_cfg.encoding)
    seek_pos = base_offset
    if ascii_compat and base_offset > 0 and context_lines_before > 0:
        back_window = min(base_offset, min(4096, cap // 4))
        probe_start = base_offset - back_window
        with open(file_path, "rb") as fh:
            fh.seek(probe_start)
            prefix_bytes = fh.read(back_window)
        if cancel is not None:
            cancel.raise_if_cancelled()
        # Walk backwards across up to `context_lines_before` line breaks in prefix_bytes
        found_breaks = 0
        cut_idx = 0
        pos = len(prefix_bytes) - 1
        while pos >= 0:
            if prefix_bytes[pos] in (0x0A, 0x0D):
                if (
                    prefix_bytes[pos] == 0x0A
                    and pos > 0
                    and prefix_bytes[pos - 1] == 0x0D
                ):
                    pos -= 1
                found_breaks += 1
                if found_breaks > context_lines_before:
                    cut_idx = pos + (2 if prefix_bytes[pos : pos + 2] == b"\r\n" else 1)
                    break
            pos -= 1
        if found_breaks <= context_lines_before and probe_start > 0:
            # Skip partial leading line if we did not reach byte 0
            first_nl = -1
            for j, b in enumerate(prefix_bytes):
                if b in (0x0A, 0x0D):
                    first_nl = j + (2 if prefix_bytes[j : j + 2] == b"\r\n" else 1)
                    break
            cut_idx = first_nl if first_nl >= 0 else len(prefix_bytes)
        seek_pos = probe_start + cut_idx
        # Skip UTF-8 continuation bytes ONLY for UTF-8 (CP1252/Latin-1 use 0x80..0xBF for €£§°)
        norm_enc = import_cfg.encoding.strip().lower().replace("_", "-")
        if (
            norm_enc in ("utf-8", "utf8", "utf-8-sig", "utf8-sig")
            and seek_pos > 0
            and seek_pos < base_offset
        ):
            with open(file_path, "rb") as fh:
                fh.seek(seek_pos)
                peek = fh.read(min(4, base_offset - seek_pos))
            adv = 0
            while adv < len(peek) and (peek[adv] & 0xC0) == 0x80:
                adv += 1
            seek_pos += adv

    with open(file_path, "rb") as fh:
        fh.seek(seek_pos)
        raw_bytes = fh.read(cap)

    if cancel is not None:
        cancel.raise_if_cancelled()

    bytes_read = len(raw_bytes)
    truncated = (seek_pos + bytes_read) < file_size
    decoded = raw_bytes.decode(import_cfg.encoding, errors="replace")

    # Trim to target + context_lines_after lines when we have plenty of lines in the 64 KB cap
    max_lines = max(1, context_lines_before + 1 + max(0, int(context_lines_after)))
    lines_kept: list[str] = []
    i = 0
    n = len(decoded)
    while i < n and len(lines_kept) < max_lines:
        start_i = i
        while i < n and decoded[i] not in ("\r", "\n"):
            i += 1
        if i < n:
            if decoded[i] == "\r" and i + 1 < n and decoded[i + 1] == "\n":
                i += 2
            else:
                i += 1
        lines_kept.append(decoded[start_i:i])
    if i < n:
        truncated = True
    raw_text = "".join(lines_kept)
    visible_text = format_raw_snippet_visible(raw_text)
    return RawCsvSnippet(
        source_line=source_line,
        start_byte_offset=seek_pos,
        raw_text=raw_text,
        visible_text=visible_text,
        bytes_read=bytes_read,
        truncated=truncated,
    )


def filter_clean_samples_by_rules(
    samples: Sequence[tuple[int, tuple[str, ...]]],
    headers: Sequence[str],
    repair_cfg: JaggedRepairConfig,
    *,
    trim: bool = False,
) -> tuple[tuple[int, tuple[str, ...]], ...]:
    """Filter reference sample rows against active anchor rules (keeping only matching rows)."""
    if not samples or not headers:
        return tuple(samples)
    compiled, _ft, rule_errors = _build_compiled_rules(headers, repair_cfg)
    if rule_errors or not any(r.pattern is not None for r in compiled):
        return tuple(samples)
    return tuple(
        (ln, row)
        for ln, row in samples
        if len(row) == len(compiled)
        and _first_anchor_failure(row, compiled, trim=trim, strict_empty=False) is None
    )


def load_raw_csv_preview_cache(
    import_cfg: CsvImportConfig,
    *,
    max_cache_rows: int = PREVIEW_CACHE_MAX_ROWS,
    max_cache_bytes: int = PREVIEW_CACHE_MAX_BYTES,
    expected_col_count: int | None = None,
    start_at_first_jagged: bool = True,
    context_rows_before: int = 2,
    max_clean_samples: int = CLEAN_SAMPLE_MAX_ROWS,
    ignore_quotes: bool = False,
    cancel: CancelToken | None = None,
) -> RawCsvPreviewCache:
    """Read up to `max_cache_rows` (+ lookahead pad) and `max_cache_bytes` raw CSV rows.

    When `start_at_first_jagged=True`, locates the first row whose field count differs from
    `len(headers)` OR that triggers a strict RFC-4180 quote error (`had_quote_error`), and anchors
    the cache window `context_rows_before` lines before it. Stores `raw_records` sparsely ONLY for
    `csv.Error` / `M != N` rows (0 entries for clean rows).
    """
    cap = max(1, min(int(max_cache_rows), PREVIEW_CACHE_MAX_ROWS))
    byte_cap = max(4096, int(max_cache_bytes))
    target_read = cap + _PREVIEW_CACHE_LOOKAHEAD_PAD
    ctx_before = max(0, int(context_rows_before))
    clean_cap = max(0, min(int(max_clean_samples), CLEAN_SAMPLE_MAX_ROWS))
    probe_cfg = JaggedRepairConfig(
        expected_col_count=expected_col_count, ignore_quotes=ignore_quotes
    )
    exp_ref = [
        int(expected_col_count)
        if (expected_col_count is not None and expected_col_count > 0)
        else 0
    ]
    q_stats = QuoteStreamStats()

    with open_weg2_strict_csv_records(
        import_cfg,
        expected_col_count_ref=exp_ref,
        ignore_quotes=ignore_quotes,
        cancel=cancel,
        quote_stats=q_stats,
    ) as record_reader:
        col_prefix = t("common.column_prefix")
        skipped = 0
        line_no = 0
        headers: list[str] = []
        initial_buf: list[tuple[int, list[str], int, str | None, bool]] = []
        for row, byte_off, raw_rec, had_err in record_reader:
            line_no += 1
            if skipped < import_cfg.skip_rows:
                skipped += 1
                continue
            if import_cfg.has_header:
                headers = list(row)
                if probe_cfg.expected_col_count is not None and probe_cfg.expected_col_count > 0:
                    target_n = probe_cfg.expected_col_count
                    if len(headers) < target_n:
                        headers.extend(
                            f"{col_prefix}_{i + 1}" for i in range(len(headers), target_n)
                        )
                    elif len(headers) > target_n:
                        headers = headers[:target_n]
                exp_ref[0] = len(headers)
                next_line_no = line_no + 1
                break
            target_n = (
                probe_cfg.expected_col_count
                if probe_cfg.expected_col_count is not None and probe_cfg.expected_col_count > 0
                else len(row)
            )
            headers = [f"{col_prefix}_{i + 1}" for i in range(target_n)]
            exp_ref[0] = len(headers)
            initial_buf = [(line_no, row, byte_off, raw_rec, had_err)]
            next_line_no = line_no + 1
            break
        else:
            next_line_no = line_no + 1

        expected_n = len(headers)

        def _iter_data_rows() -> Iterator[tuple[int, list[str], int, str | None, bool]]:
            yield from initial_buf
            ln = next_line_no
            for r, boff, rrec, herr in record_reader:
                yield ln, r, boff, rrec, herr
                ln += 1

        fallback_start_line = initial_buf[0][0] if initial_buf else next_line_no
        fallback_rows: list[list[str]] = []
        fallback_offsets: list[int] = []
        fallback_raw_records: dict[int, tuple[str | None, bool]] = {}
        fallback_bytes = 0
        fallback_eof = True
        ring: deque[tuple[int, list[str], int, str | None, bool]] = deque(maxlen=ctx_before)
        found_jagged = False
        window_rows: list[list[str]] = []
        window_offsets: list[int] = []
        window_raw_records: dict[int, tuple[str | None, bool]] = {}
        window_bytes = 0
        window_start_line = fallback_start_line
        skipped_leading = 0
        eof_reached = True

        clean_samples: list[tuple[int, tuple[str, ...]]] = []
        clean_bytes = 0
        pending_clean: tuple[int, tuple[str, ...]] | None = None
        prev_row_was_clean = True

        def _commit_pending_clean() -> None:
            nonlocal pending_clean, clean_bytes
            if pending_clean is None or len(clean_samples) >= clean_cap:
                pending_clean = None
                return
            row_b = _estimate_raw_row_bytes(pending_clean[1])
            if not clean_samples or clean_bytes + row_b <= CLEAN_SAMPLE_MAX_BYTES:
                clean_samples.append(pending_clean)
                clean_bytes += row_b
            pending_clean = None

        for data_idx, (ln, row, boff, raw_rec, had_err) in enumerate(_iter_data_rows()):
            if (data_idx & 4095) == 0 and cancel is not None:
                cancel.raise_if_cancelled()

            # Structurally unaffected sample rows must have M == N and NO strict quote error
            row_is_clean = expected_n > 0 and len(row) == expected_n and not had_err
            if clean_cap > 0 and expected_n > 0:
                if pending_clean is not None:
                    if row_is_clean:
                        _commit_pending_clean()
                    else:
                        pending_clean = None
                if len(clean_samples) < clean_cap and row_is_clean and prev_row_was_clean:
                    pending_clean = (ln, tuple(row))
            prev_row_was_clean = row_is_clean

            is_trigger = expected_n > 0 and (len(row) != expected_n or had_err)
            if not found_jagged:
                if start_at_first_jagged and is_trigger:
                    found_jagged = True
                    fallback_rows.clear()
                    fallback_offsets.clear()
                    fallback_raw_records.clear()
                    fallback_bytes = 0
                    skipped_leading = max(0, data_idx - len(ring))
                    window_start_line = ring[0][0] if ring else ln
                    for cln, crow, cboff, craw, cerr in ring:
                        window_rows.append(crow)
                        window_offsets.append(cboff)
                        if cerr or craw is not None:
                            window_raw_records[cln] = (craw, cerr)
                        window_bytes += _estimate_raw_row_bytes(crow)
                    window_rows.append(row)
                    window_offsets.append(boff)
                    if had_err or raw_rec is not None:
                        window_raw_records[ln] = (raw_rec, had_err)
                    window_bytes += _estimate_raw_row_bytes(row)
                    if len(window_rows) >= target_read or window_bytes >= byte_cap:
                        eof_reached = False
                        break
                else:
                    row_b = _estimate_raw_row_bytes(row)
                    if len(fallback_rows) < target_read and (
                        not fallback_rows or fallback_bytes + row_b <= byte_cap
                    ):
                        fallback_rows.append(row)
                        fallback_offsets.append(boff)
                        if had_err or raw_rec is not None:
                            fallback_raw_records[ln] = (raw_rec, had_err)
                        fallback_bytes += row_b
                    else:
                        fallback_eof = False
                    if ctx_before > 0:
                        ring.append((ln, row, boff, raw_rec, had_err))
            else:
                row_b = _estimate_raw_row_bytes(row)
                if len(window_rows) >= target_read or (
                    window_rows and window_bytes + row_b > byte_cap
                ):
                    eof_reached = False
                    break
                window_rows.append(row)
                window_offsets.append(boff)
                if had_err or raw_rec is not None:
                    window_raw_records[ln] = (raw_rec, had_err)
                window_bytes += row_b

        _commit_pending_clean()

        if found_jagged:
            win_start_off = window_offsets[0] if window_offsets and window_offsets[0] >= 0 else 0
            return RawCsvPreviewCache(
                headers=tuple(headers),
                initial_buffered=(),
                next_line_no=window_start_line,
                rows=tuple(window_rows),
                cached_limit=cap,
                eof_reached=eof_reached,
                expected_col_count=expected_col_count,
                skipped_leading_rows=skipped_leading,
                window_start_line=window_start_line,
                clean_sample_rows=tuple(clean_samples),
                row_byte_offsets=tuple(window_offsets),
                window_start_byte_offset=win_start_off,
                raw_records=window_raw_records,
                unclosed_quote_detected=q_stats.unclosed_quote_detected,
                suspicious_multiline_count=q_stats.suspicious_multiline_count,
                ignore_quotes=ignore_quotes,
            )

        fb_start_off = fallback_offsets[0] if fallback_offsets and fallback_offsets[0] >= 0 else 0
        return RawCsvPreviewCache(
            headers=tuple(headers),
            initial_buffered=(),
            next_line_no=fallback_start_line,
            rows=tuple(fallback_rows),
            cached_limit=cap,
            eof_reached=fallback_eof,
            expected_col_count=expected_col_count,
            skipped_leading_rows=0,
            window_start_line=fallback_start_line,
            clean_sample_rows=tuple(clean_samples),
            row_byte_offsets=tuple(fallback_offsets),
            window_start_byte_offset=fb_start_off,
            raw_records=fallback_raw_records,
            unclosed_quote_detected=q_stats.unclosed_quote_detected,
            suspicious_multiline_count=q_stats.suspicious_multiline_count,
            ignore_quotes=ignore_quotes,
        )


def _run_preview_from_stream(
    headers: Sequence[str],
    reader: Iterator[tuple[list[str], str | None, bool]],
    initial_buf: Sequence[tuple[int, list[str], str | None, bool]],
    next_line_no: int,
    import_cfg: CsvImportConfig,
    repair_cfg: JaggedRepairConfig,
    *,
    max_preview_problems: int,
    max_scan_rows: int,
    cancel: CancelToken | None,
    skipped_leading_rows: int = 0,
    window_start_line: int = 0,
    cached_clean_samples: Sequence[tuple[int, tuple[str, ...]]] = (),
    quote_stats: QuoteStreamStats | None = None,
    unclosed_quote_detected: bool = False,
    suspicious_multiline_count: int = 0,
) -> JaggedPreviewResult:
    joiner = repair_cfg.joiner if repair_cfg.joiner is not None else import_cfg.delimiter
    eff_quote = None if repair_cfg.ignore_quotes else import_cfg.quote_char
    compiled, freetext_cols, rule_errors = _build_compiled_rules(headers, repair_cfg)
    n_cols = len(headers)

    if not headers or rule_errors:
        return JaggedPreviewResult(
            headers=tuple(headers),
            items=(),
            summary=JaggedRepairSummary(
                header_col_count=len(headers),
                unclosed_quote_detected=unclosed_quote_detected,
                suspicious_multiline_count=suspicious_multiline_count,
            ),
            rule_errors=rule_errors,
            clean_sample_rows=tuple(cached_clean_samples),
        )

    eff_start_line = (
        window_start_line
        if window_start_line > 0
        else (initial_buf[0][0] if initial_buf else next_line_no)
    )

    structural_items: list[JaggedPreviewItem] = []
    anchor_items: list[JaggedPreviewItem] = []
    stream_clean_samples: list[tuple[int, tuple[str, ...]]] = []
    stream_clean_bytes = 0
    collect_clean = not cached_clean_samples and n_cols > 0
    raw_seen = 0
    out_seen = 0
    clean_cnt = 0
    repaired_cnt = 0
    ambiguous_cnt = 0
    unresolved_cnt = 0
    truncated = False

    for status, _status_code, row_source_line, out_row, item, consumed in _stream_solve_rows(
        reader,
        initial_buf,
        next_line_no,
        compiled,
        freetext_cols,
        joiner=joiner,
        max_lookahead=repair_cfg.max_lookahead,
        ambiguity_policy=repair_cfg.ambiguity_policy,
        trim=import_cfg.trim_whitespace,
        repair_strategy=repair_cfg.repair_strategy,
        delimiter=import_cfg.delimiter,
        quote_char=eff_quote,
        cancel=cancel,
        build_preview_items=True,
        max_preview_items=max_preview_problems,
    ):
        row_start_line = row_source_line
        raw_seen += consumed
        out_seen += 1
        if status == "clean":
            clean_cnt += 1
            if (
                collect_clean
                and len(stream_clean_samples) < CLEAN_SAMPLE_MAX_ROWS
                and len(out_row) == n_cols
            ):
                sample_cells = tuple(out_row)
                row_b = _estimate_raw_row_bytes(sample_cells)
                if not stream_clean_samples or stream_clean_bytes + row_b <= CLEAN_SAMPLE_MAX_BYTES:
                    stream_clean_samples.append((row_start_line, sample_cells))
                    stream_clean_bytes += row_b
        elif status == "repaired":
            repaired_cnt += 1
        elif status == "ambiguous":
            ambiguous_cnt += 1
        else:
            unresolved_cnt += 1

        if item is not None:
            is_structural = (
                item.lines_consumed > 1
                or (bool(item.raw_rows) and len(item.raw_rows[0]) != n_cols)
                or item.status_code in ("repaired_unescaped_quote", "ambiguous_quote")
            )
            if is_structural:
                if len(structural_items) < max_preview_problems:
                    structural_items.append(item)
            elif len(anchor_items) < max_preview_problems:
                anchor_items.append(item)

        if raw_seen >= max_scan_rows:
            truncated = True
            break

    # Prioritize genuine structural (M != N / multi-line / quote) problems over anchor-only rows
    selected_items = list(structural_items[:max_preview_problems])
    rem_slots = max_preview_problems - len(selected_items)
    if rem_slots > 0 and anchor_items:
        selected_items.extend(anchor_items[:rem_slots])
        selected_items.sort(key=lambda it: it.source_line)

    eff_end_line = (eff_start_line + raw_seen - 1) if raw_seen > 0 else eff_start_line
    raw_clean_samples = (
        tuple(cached_clean_samples) if cached_clean_samples else tuple(stream_clean_samples)
    )
    final_clean_samples = filter_clean_samples_by_rules(
        raw_clean_samples, headers, repair_cfg, trim=import_cfg.trim_whitespace
    )

    eff_unclosed = unclosed_quote_detected or (
        quote_stats is not None and quote_stats.unclosed_quote_detected
    )
    eff_susp_ml = max(
        suspicious_multiline_count,
        quote_stats.suspicious_multiline_count if quote_stats is not None else 0,
    )

    return JaggedPreviewResult(
        headers=tuple(headers),
        items=tuple(selected_items),
        summary=JaggedRepairSummary(
            header_col_count=len(headers),
            total_raw_rows=raw_seen,
            total_output_rows=out_seen,
            clean_count=clean_cnt,
            repaired_count=repaired_cnt,
            ambiguous_count=ambiguous_cnt,
            unresolved_count=unresolved_cnt,
            scan_truncated=truncated,
            skipped_leading_rows=skipped_leading_rows,
            window_start_line=eff_start_line if raw_seen > 0 else 0,
            window_end_line=eff_end_line if raw_seen > 0 else 0,
            unclosed_quote_detected=eff_unclosed,
            suspicious_multiline_count=eff_susp_ml,
        ),
        rule_errors={},
        clean_sample_rows=final_clean_samples,
    )


def preview_jagged_repair(
    import_cfg: CsvImportConfig,
    repair_cfg: JaggedRepairConfig,
    *,
    max_preview_problems: int = 100,
    max_scan_rows: int = 10_000,
    cancel: CancelToken | None = None,
    raw_cache: RawCsvPreviewCache | None = None,
) -> JaggedPreviewResult:
    """Stream-scan up to `max_scan_rows` raw rows and build the live traffic-light preview.

    If a compatible `raw_cache` covers `max_scan_rows` (or reached EOF), evaluates purely in-RAM
    with zero disk I/O; otherwise streams seamlessly from disk starting at the same window offset
    with bounded O(max_lookahead) RAM.
    """
    cache_compatible = (
        raw_cache is not None
        and raw_cache.ignore_quotes == repair_cfg.ignore_quotes
        and (
            (repair_cfg.expected_col_count is None and raw_cache.expected_col_count is None)
            or (
                repair_cfg.expected_col_count is not None
                and repair_cfg.expected_col_count == len(raw_cache.headers)
            )
        )
    )
    cache_usable = cache_compatible and (
        raw_cache is not None
        and (raw_cache.eof_reached or max_scan_rows <= raw_cache.cached_limit)
    )
    if cache_usable and raw_cache is not None:
        raw_map = raw_cache.raw_records
        cached_init = [
            (ln, row, *raw_map.get(ln, (None, False))) for ln, row in raw_cache.initial_buffered
        ]

        def _cached_record_iter() -> Iterator[tuple[list[str], str | None, bool]]:
            ln = raw_cache.next_line_no
            for r in raw_cache.rows:
                raw_rec, had_err = raw_map.get(ln, (None, False))
                yield r, raw_rec, had_err
                ln += 1

        return _run_preview_from_stream(
            raw_cache.headers,
            _cached_record_iter(),
            cached_init,
            raw_cache.next_line_no,
            import_cfg,
            repair_cfg,
            max_preview_problems=max_preview_problems,
            max_scan_rows=max_scan_rows,
            cancel=cancel,
            skipped_leading_rows=raw_cache.skipped_leading_rows,
            window_start_line=raw_cache.window_start_line,
            cached_clean_samples=raw_cache.clean_sample_rows,
            unclosed_quote_detected=raw_cache.unclosed_quote_detected,
            suspicious_multiline_count=raw_cache.suspicious_multiline_count,
        )

    skip_leading = (
        raw_cache.skipped_leading_rows if (cache_compatible and raw_cache is not None) else 0
    )
    cached_clean = (
        raw_cache.clean_sample_rows if (cache_compatible and raw_cache is not None) else ()
    )
    exp_ref = [
        int(repair_cfg.expected_col_count)
        if (repair_cfg.expected_col_count is not None and repair_cfg.expected_col_count > 0)
        else 0
    ]
    q_stats = QuoteStreamStats()
    with open_weg2_strict_csv_records(
        import_cfg,
        expected_col_count_ref=exp_ref,
        ignore_quotes=repair_cfg.ignore_quotes,
        cancel=cancel,
        report_progress=False,
        quote_stats=q_stats,
    ) as record_reader:
        headers, next_line_no, initial_buf = _read_header_and_initial_strict_records(
            record_reader, import_cfg, repair_cfg, exp_ref
        )
        eff_initial = list(initial_buf)
        eff_next_line = next_line_no
        if skip_leading > 0:
            to_skip = skip_leading
            while to_skip > 0 and eff_initial:
                eff_initial.pop(0)
                to_skip -= 1
            for s_idx in range(to_skip):
                if (s_idx & 4095) == 0 and cancel is not None:
                    cancel.raise_if_cancelled()
                try:
                    next(record_reader)
                except StopIteration:
                    break
                eff_next_line += 1
        win_start = (
            raw_cache.window_start_line
            if (cache_compatible and raw_cache is not None and raw_cache.window_start_line > 0)
            else (eff_initial[0][0] if eff_initial else eff_next_line)
        )
        return _run_preview_from_stream(
            headers,
            ((r, rrec, herr) for r, _boff, rrec, herr in record_reader),
            eff_initial,
            eff_next_line,
            import_cfg,
            repair_cfg,
            max_preview_problems=max_preview_problems,
            max_scan_rows=max_scan_rows,
            cancel=cancel,
            skipped_leading_rows=skip_leading,
            window_start_line=win_start,
            cached_clean_samples=cached_clean,
            quote_stats=q_stats,
        )


def _resolve_repair_status_col_names(headers: Sequence[str]) -> tuple[str, str]:
    """Return collision-free names for front helper columns (`_source_line`, `_repair_status`)."""
    existing = set(headers)

    def _unique(base: str) -> str:
        if base not in existing:
            existing.add(base)
            return base
        idx = 2
        while f"{base}_{idx}" in existing:
            idx += 1
        chosen = f"{base}_{idx}"
        existing.add(chosen)
        return chosen

    return _unique("_source_line"), _unique("_repair_status")


def import_repaired_csv_to_ipc(
    import_cfg: CsvImportConfig,
    repair_cfg: JaggedRepairConfig,
    temp_store: TempStore,
    *,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    batch_size: int = BATCH_SIZE,
    unparsable_overrides_out: dict[str, dict[int, str]] | None = None,
    unparsable_overlay_limit: int = OVERLAY_PROMOTION_THRESHOLD,
    diagnostics_out: list[ImportDiagnostics] | None = None,
    summary_out: list[JaggedRepairSummary] | None = None,
) -> TableSnapshot:
    """Stream-repair a jagged CSV file directly into 65k-row Arrow IPC batches via `TempStore`."""
    rule_errors = validate_repair_rules(repair_cfg.column_rules)
    if rule_errors:
        first_err = next(iter(rule_errors.values()))
        raise ValueError(first_err)

    joiner = repair_cfg.joiner if repair_cfg.joiner is not None else import_cfg.delimiter
    eff_quote = None if repair_cfg.ignore_quotes else import_cfg.quote_char
    file_path = Path(import_cfg.path)
    progress(0, t("engine.jagged.importing_repaired", name=file_path.name))

    counts = {
        "raw": 0,
        "out": 0,
        "clean": 0,
        "repaired": 0,
        "ambiguous": 0,
        "unresolved": 0,
    }
    status_col_names: tuple[str, str] | tuple[()] = ()

    stream_stats = RawCsvStreamStats()
    q_stats = QuoteStreamStats()
    exp_ref = [
        int(repair_cfg.expected_col_count)
        if (repair_cfg.expected_col_count is not None and repair_cfg.expected_col_count > 0)
        else 0
    ]
    with open_weg2_strict_csv_records(
        import_cfg,
        expected_col_count_ref=exp_ref,
        ignore_quotes=repair_cfg.ignore_quotes,
        cancel=cancel,
        progress=progress,
        report_progress=True,
        quote_stats=q_stats,
        stream_stats=stream_stats,
    ) as record_reader:
        headers, next_line_no, initial_buf = _read_header_and_initial_strict_records(
            record_reader, import_cfg, repair_cfg, exp_ref
        )
        compiled, freetext_cols, comp_errors = _build_compiled_rules(headers, repair_cfg)
        if comp_errors:
            raise ValueError(next(iter(comp_errors.values())))

        include_status = bool(repair_cfg.include_repair_status_cols and headers)
        effective_import_cfg = import_cfg
        if include_status:
            src_col_name, status_col_name = _resolve_repair_status_col_names(headers)
            status_col_names = (src_col_name, status_col_name)
            effective_headers = [src_col_name, status_col_name, *headers]
            if not import_cfg.all_as_text:
                shifted_types = {k + 2: v for k, v in import_cfg.column_types.items()}
                shifted_types[0] = "integer"
                shifted_types[1] = "text"
                effective_import_cfg = replace(import_cfg, column_types=shifted_types)
        else:
            effective_headers = headers

        def _repaired_row_gen() -> Iterator[list[str]]:
            if not headers:
                return
            for status, status_code, row_source_line, out_row, _item, consumed in (
                _stream_solve_rows(
                    ((r, rrec, herr) for r, _boff, rrec, herr in record_reader),
                    initial_buf,
                    next_line_no,
                    compiled,
                    freetext_cols,
                    joiner=joiner,
                    max_lookahead=repair_cfg.max_lookahead,
                    ambiguity_policy=repair_cfg.ambiguity_policy,
                    trim=import_cfg.trim_whitespace,
                    repair_strategy=repair_cfg.repair_strategy,
                    delimiter=import_cfg.delimiter,
                    quote_char=eff_quote,
                    cancel=cancel,
                    build_preview_items=False,
                )
            ):
                counts["raw"] += consumed
                counts["out"] += 1
                counts[status] += 1
                if include_status:
                    yield [str(row_source_line), status_code, *out_row]
                else:
                    yield out_row

        snap = import_row_iterator_to_ipc(
            _repaired_row_gen(),
            effective_import_cfg,
            temp_store,
            initial_headers=effective_headers,
            header_col_count_override=len(effective_headers),
            consume_header_and_skip=False,
            cancel=cancel,
            progress=progress,
            batch_size=batch_size,
            unparsable_overrides_out=unparsable_overrides_out,
            unparsable_overlay_limit=unparsable_overlay_limit,
            diagnostics_out=diagnostics_out,
            snapshot_description=t("engine.jagged.repaired_opened", name=file_path.name),
            stream_stats=stream_stats,
        )

    if summary_out is not None:
        summary_out.append(
            JaggedRepairSummary(
                header_col_count=len(headers),
                total_raw_rows=counts["raw"],
                total_output_rows=counts["out"],
                clean_count=counts["clean"],
                repaired_count=counts["repaired"],
                ambiguous_count=counts["ambiguous"],
                unresolved_count=counts["unresolved"],
                scan_truncated=False,
                status_col_names=status_col_names,
                unclosed_quote_detected=q_stats.unclosed_quote_detected,
                suspicious_multiline_count=q_stats.suspicious_multiline_count,
            )
        )
    return snap


# ---------------------------------------------------------------------------
# Weg 1A: Collapse Cells / Trim Overlong Rows & Shift Right Cells Left
# ---------------------------------------------------------------------------


def _normalize_row_slices(row_ranges: Sequence[slice], limit: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for sl in row_ranges:
        s, e, _ = sl.indices(limit)
        if s < e:
            spans.append((s, e))
    if not spans:
        return []
    spans.sort()
    merged: list[tuple[int, int]] = []
    cur_s, cur_e = spans[0]
    for s, e in spans[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))
    return merged


def _column_is_all_empty(
    snapshot: TableSnapshot,
    col_ref: ColumnRef,
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
) -> bool:
    """Stream-check whether `col_ref` is completely empty/null across ALL `total_rows`."""
    total = snapshot.total_rows
    if total <= 0:
        return True
    base_path = snapshot.base_row_ids_path
    pos = 0
    while pos < total:
        if cancel is not None:
            cancel.raise_if_cancelled()
        chunk_len = min(BATCH_SIZE, total - pos)
        pids: Sequence[int] = (
            read_row_ids_slice(base_path, pos, chunk_len, temp_store)
            if base_path is not None
            else range(pos, pos + chunk_len)
        )
        df = read_columns_as_polars_frame(
            [col_ref], pids, temp_store, overlay=overlay, use_cache=False
        )
        s = df[col_ref.col_id]
        if s.null_count() < s.len():
            non_null = s.drop_nulls()
            if non_null.dtype == pl.String:
                if bool((non_null != "").any()):
                    return False
            else:
                return False
        pos += chunk_len
    return True


def _is_empty_cell(val: Any) -> bool:
    return val is None or (isinstance(val, str) and val == "")


def _common_shifted_arrow_type(
    cols: Sequence[ColumnRef],
    *,
    force_string: bool,
    overlay: EditOverlay | None = None,
    temp_store: TempStore | None = None,
    cancel: CancelToken | None = None,
    over53_cache: dict[str, bool] | None = None,
) -> pa.DataType:
    if force_string:
        return pa.string()
    from csv_editor.engine._arrow_utils import resolve_target_arrow_type

    types: list[pa.DataType] = []
    has_over53_int = False
    for c in cols:
        base_dt = polars_to_arrow_type(c.dtype)
        if overlay is not None:
            col_edits = overlay.get(c.col_id)
            if col_edits:
                if not has_over53_int and any(
                    isinstance(v, int)
                    and not isinstance(v, bool)
                    and abs(v) > MAX_SAFE_FLOAT_INT
                    for v in col_edits.values()
                ):
                    has_over53_int = True
                base_dt = resolve_target_arrow_type(base_dt, col_edits.values())
        types.append(base_dt)
    if any(pa.types.is_string(dt) or pa.types.is_large_string(dt) for dt in types):
        return pa.string()
    if any(pa.types.is_boolean(dt) for dt in types):
        if all(pa.types.is_boolean(dt) for dt in types):
            return pa.bool_()
        return pa.string()
    if any(pa.types.is_float64(dt) for dt in types):
        if has_over53_int:
            return pa.string()
        if temp_store is not None:
            use_batch_cache = temp_store.memory_mode != "eco"
            for c in cols:
                if c.ipc_path is None or not pa.types.is_int64(polars_to_arrow_type(c.dtype)):
                    continue
                if over53_cache is not None and c.col_id in over53_cache:
                    if over53_cache[c.col_id]:
                        return pa.string()
                    continue
                found_over53 = False
                probe_reader = temp_store.open_reader(c.ipc_path)
                for pb_idx in range(probe_reader.num_record_batches):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    p_arr = temp_store.get_column_batch(
                        c.ipc_path,
                        pb_idx,
                        c.physical_name,
                        use_cache=use_batch_cache,
                    )
                    if pa.types.is_int64(p_arr.type) and len(p_arr) > 0:
                        mm = pc.min_max(p_arr).as_py()
                        if mm is not None:
                            lo, hi = mm.get("min"), mm.get("max")
                            if (lo is not None and abs(int(lo)) > MAX_SAFE_FLOAT_INT) or (
                                hi is not None and abs(int(hi)) > MAX_SAFE_FLOAT_INT
                            ):
                                found_over53 = True
                                break
                if over53_cache is not None:
                    over53_cache[c.col_id] = found_over53
                if found_over53:
                    return pa.string()
        return pa.float64()
    if all(pa.types.is_int64(dt) for dt in types):
        return pa.int64()
    return pa.string()


def collapse_cells_and_shift_left_op(
    snapshot: TableSnapshot,
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    temp_store: TempStore,
    *,
    mode: CollapseMode,
    start_col_idx: int,
    end_col_idx: int | None = None,
    target_col_count: int | None = None,
    scope: CollapseScope = "selected",
    row_ranges: Sequence[slice] = (),
    joiner: str = ";",
    drop_empty_overhang_cols: bool = False,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> (
    tuple[
        TableSnapshot,
        EditOverlay,
        dict[str, dict[int, str]],
        int,
        int,
    ]
    | None
):
    """Weg 1A: Collapse selected cells or trim overlong rows to `target_col_count` & shift left.

    Returns `(new_snapshot_tpl, new_overlay, new_formulas, modified_rows, dropped_cols)`
    or `None` if no cells were modified and no empty overhang columns were removed.
    """
    n_cols = len(snapshot.columns)
    if n_cols <= 1 or snapshot.total_rows <= 0:
        return None
    if not (0 <= start_col_idx < n_cols):
        raise IndexError(f"Column index out of bounds: {start_col_idx}")

    if mode == "selection":
        if end_col_idx is None or end_col_idx <= start_col_idx or end_col_idx >= n_cols:
            raise ValueError(
                f"Selection collapse requires start_col_idx < end_col_idx < {n_cols}"
            )
        fixed_k = end_col_idx - start_col_idx
        eff_target_cols = target_col_count if target_col_count is not None else n_cols - fixed_k
    else:
        if target_col_count is None:
            raise ValueError("target_col_count is required for mode='to_target_width'")
        if not (start_col_idx < target_col_count < n_cols):
            return None
        fixed_k = 0
        eff_target_cols = target_col_count

    affected_col_indices = list(range(start_col_idx, n_cols))
    affected_cols = [snapshot.columns[i] for i in affected_col_indices]
    affected_col_ids = [c.col_id for c in affected_cols]
    n_aff = len(affected_cols)
    min_overhang_rel = eff_target_cols - start_col_idx  # relative index in affected_cols

    # Determine row source & spans
    if mode == "selection" or scope == "selected":
        row_ids_path = active_row_ids_path(snapshot)
        row_limit = snapshot.visible_rows
        spans = _normalize_row_slices(row_ranges, row_limit)
    elif scope == "visible":
        row_ids_path = active_row_ids_path(snapshot)
        row_limit = snapshot.visible_rows
        spans = [(0, row_limit)] if row_limit > 0 else []
    else:  # scope == "all"
        row_ids_path = snapshot.base_row_ids_path
        row_limit = snapshot.total_rows
        spans = [(0, row_limit)] if row_limit > 0 else []

    total_candidate_rows = sum(e - s for s, e in spans)
    if total_candidate_rows <= 0:
        return None

    created_sidecars: list[Path] = []
    modified_rows = 0
    phys_count = snapshot.physical_row_count
    global_limit = global_overlay_limit_for_mode(temp_store.memory_mode)
    is_full_identity = (
        mode == "to_target_width"
        and scope == "all"
        and snapshot.base_row_ids_path is None
        and snapshot.total_rows == phys_count
        and total_candidate_rows > 20_000
    )
    needs_sidecar_stream = phys_count > 0 and (
        is_full_identity
        or total_candidate_rows > OVERLAY_PROMOTION_THRESHOLD
        or any(
            total_candidate_rows + cur_overlay.col_edit_count(cid) > OVERLAY_PROMOTION_THRESHOLD
            for cid in affected_col_ids
        )
        or cur_overlay.total_edit_count() + total_candidate_rows * n_aff > global_limit
    )
    overhang_non_empty = [False] * n_aff
    overhang_non_empty_valid = False

    try:
        new_cols_list = list(snapshot.columns)
        working_overlay = cur_overlay

        if needs_sidecar_stream:
            # Single O(N) 65k-batch streaming sidecar pass (identity, filtered & selection)
            use_batch_cache = temp_store.memory_mode != "eco"
            target_arrow_types: list[pa.DataType] = []
            over53_cache: dict[str, bool] = {}
            for rel_i in range(n_aff):
                dst_abs = start_col_idx + rel_i
                force_str = rel_i == 0
                target_arrow_types.append(
                    _common_shifted_arrow_type(
                        snapshot.columns[dst_abs:],
                        force_string=force_str,
                        overlay=cur_overlay,
                        temp_store=temp_store,
                        cancel=cancel,
                        over53_cache=over53_cache,
                    )
                )

            # Build candidate row selection (zero-mask fast path for single identity span)
            contig_span: tuple[int, int] | None = None
            cand_mask: np.ndarray | None = None
            cand_ins_pids: list[int] = []
            if row_ids_path is None and len(spans) == 1:
                contig_span = spans[0]
            else:
                cand_mask = np.zeros(phys_count, dtype=np.bool_)
                ins_bit = np.uint32(INSERTED_ROW_BIT)
                phys_lim = np.uint32(phys_count)
                for span_s, span_e in spans:
                    if row_ids_path is None:
                        s_clamped = max(0, min(span_s, phys_count))
                        e_clamped = max(s_clamped, min(span_e, phys_count))
                        if s_clamped < e_clamped:
                            cand_mask[s_clamped:e_clamped] = True
                        continue
                    pos = span_s
                    while pos < span_e:
                        if cancel is not None:
                            cancel.raise_if_cancelled()
                        chunk_len = min(BATCH_SIZE, span_e - pos)
                        arr = read_row_ids_slice_numpy(
                            row_ids_path, pos, chunk_len, temp_store, use_cache=use_batch_cache
                        )
                        ins_sel = arr >= ins_bit
                        if np.any(ins_sel):
                            cand_ins_pids.extend(int(x) for x in arr[ins_sel].tolist())
                            p_arr = arr[~ins_sel]
                        else:
                            p_arr = arr
                        if p_arr.size > 0:
                            valid = p_arr[p_arr < phys_lim]
                            if valid.size > 0:
                                cand_mask[valid] = True
                        pos += chunk_len

            track_overhang = (
                snapshot.base_row_ids_path is None and snapshot.total_rows == phys_count
            )
            sidecar_path = temp_store.next_path("sidecar")
            sidecar_schema = pa.schema(
                [
                    pa.field(col.physical_name or col.col_id, dt)
                    for col, dt in zip(affected_cols, target_arrow_types, strict=True)
                ]
            )
            num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE

            def _series_non_empty_mask(s: pl.Series) -> pl.Series:
                if s.dtype == pl.String:
                    return s.is_not_null() & (s != "")
                return s.is_not_null()

            def _write_passthrough_df(
                writer_obj: Any, df_batch: pl.DataFrame
            ) -> None:
                pa_arrays: list[pa.Array] = []
                for rel_c, (cid, dt) in enumerate(
                    zip(affected_col_ids, target_arrow_types, strict=True)
                ):
                    s_col = df_batch[cid]
                    if (
                        track_overhang
                        and rel_c >= min_overhang_rel
                        and not overhang_non_empty[rel_c]
                    ):
                        if bool(_series_non_empty_mask(s_col).any()):
                            overhang_non_empty[rel_c] = True
                    arr_c = s_col.to_arrow()
                    if isinstance(arr_c, pa.ChunkedArray):
                        arr_c = arr_c.combine_chunks()
                    pa_arrays.append(cast_arrow_array_lossless(arr_c, dt))
                writer_obj.write_batch(pa.RecordBatch.from_arrays(pa_arrays, schema=sidecar_schema))

            with temp_store.create_writer(sidecar_path, sidecar_schema) as writer:
                for b_idx in range(num_batches):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    b_start = b_idx * BATCH_SIZE
                    b_len = min(BATCH_SIZE, phys_count - b_start)
                    b_end = b_start + b_len

                    # Determine candidate rows in this batch
                    if contig_span is not None:
                        if contig_span[1] <= b_start or contig_span[0] >= b_end:
                            batch_has_cands = False
                            full_batch_cands = False
                            sub_cand_mask: np.ndarray | None = None
                        elif contig_span[0] <= b_start and contig_span[1] >= b_end:
                            batch_has_cands = True
                            full_batch_cands = True
                            sub_cand_mask = None
                        else:
                            batch_has_cands = True
                            full_batch_cands = False
                            sub_cand_mask = np.zeros(b_len, dtype=np.bool_)
                            sub_cand_mask[
                                max(b_start, contig_span[0]) - b_start : min(b_end, contig_span[1])
                                - b_start
                            ] = True
                    else:
                        assert cand_mask is not None
                        sub_cand_mask = cand_mask[b_start:b_end]
                        hits = int(np.count_nonzero(sub_cand_mask))
                        batch_has_cands = hits > 0
                        full_batch_cands = hits == b_len

                    df_batch = read_columns_as_polars_frame(
                        affected_cols,
                        range(b_start, b_end),
                        temp_store,
                        overlay=cur_overlay,
                        use_cache=use_batch_cache,
                    )

                    # Fast path 1: no candidate rows in this batch -> zero-copy pass-through
                    if not batch_has_cands:
                        _write_passthrough_df(writer, df_batch)
                        pct = min(95, int(((b_idx + 1) * 95) // max(1, num_batches)))
                        progress(pct, t("engine.jagged.collapsing_progress", pct=pct))
                        continue

                    # Fast path 2: to_target_width with zero non-empty overhang cells -> skip loop
                    hit_offs: np.ndarray | None = None
                    if mode == "to_target_width":
                        overhang_any: pl.Series | None = None
                        for rel_c in range(min_overhang_rel, n_aff):
                            m_c = _series_non_empty_mask(df_batch[affected_col_ids[rel_c]])
                            overhang_any = m_c if overhang_any is None else (overhang_any | m_c)
                        if overhang_any is None or not bool(overhang_any.any()):
                            _write_passthrough_df(writer, df_batch)
                            pct = min(95, int(((b_idx + 1) * 95) // max(1, num_batches)))
                            progress(pct, t("engine.jagged.collapsing_progress", pct=pct))
                            continue
                        ov_np = overhang_any.to_numpy()
                        if sub_cand_mask is not None and not full_batch_cands:
                            ov_np = ov_np & sub_cand_mask
                        hit_offs = np.flatnonzero(ov_np)
                        if hit_offs.size == 0:
                            _write_passthrough_df(writer, df_batch)
                            pct = min(95, int(((b_idx + 1) * 95) // max(1, num_batches)))
                            progress(pct, t("engine.jagged.collapsing_progress", pct=pct))
                            continue

                    in_cols = [df_batch[cid].to_list() for cid in affected_col_ids]
                    out_cols = [list(col_vals) for col_vals in in_cols]

                    if mode == "to_target_width":
                        assert hit_offs is not None
                        for r_off in hit_offs.tolist():
                            last_present = -1
                            for rel_c in range(n_aff - 1, min_overhang_rel - 1, -1):
                                if not _is_empty_cell(in_cols[rel_c][r_off]):
                                    last_present = rel_c
                                    break
                            if last_present >= min_overhang_rel:
                                k = last_present - min_overhang_rel + 1
                                out_cols[0][r_off] = joiner.join(
                                    "" if in_cols[c][r_off] is None else str(in_cols[c][r_off])
                                    for c in range(0, k + 1)
                                )
                                for dst_rel in range(1, n_aff):
                                    src_rel = dst_rel + k
                                    out_cols[dst_rel][r_off] = (
                                        in_cols[src_rel][r_off] if src_rel < n_aff else None
                                    )
                                modified_rows += 1
                    else:
                        cand_iter = (
                            range(b_len)
                            if full_batch_cands
                            else np.flatnonzero(sub_cand_mask).tolist()  # type: ignore[arg-type]
                        )
                        k = fixed_k
                        for r_off in cand_iter:
                            if all(_is_empty_cell(in_cols[c][r_off]) for c in range(0, k + 1)):
                                if all(
                                    _is_empty_cell(in_cols[c][r_off]) for c in range(k + 1, n_aff)
                                ):
                                    continue
                                joined_val: Any = None
                            else:
                                joined_val = joiner.join(
                                    "" if in_cols[c][r_off] is None else str(in_cols[c][r_off])
                                    for c in range(0, k + 1)
                                )
                            out_cols[0][r_off] = joined_val
                            for dst_rel in range(1, n_aff):
                                src_rel = dst_rel + k
                                out_cols[dst_rel][r_off] = (
                                    in_cols[src_rel][r_off] if src_rel < n_aff else None
                                )
                            modified_rows += 1

                    if track_overhang:
                        for rel_c in range(min_overhang_rel, n_aff):
                            if not overhang_non_empty[rel_c]:
                                if any(not _is_empty_cell(v) for v in out_cols[rel_c]):
                                    overhang_non_empty[rel_c] = True

                    pa_arrays = [
                        pa.array(
                            [coerce_for_arrow(v, dt) for v in out_cols[rel_c]],
                            type=dt,
                        )
                        for rel_c, dt in enumerate(target_arrow_types)
                    ]
                    writer.write_batch(pa.RecordBatch.from_arrays(pa_arrays, schema=sidecar_schema))
                    pct = min(95, int(((b_idx + 1) * 95) // max(1, num_batches)))
                    progress(pct, t("engine.jagged.collapsing_progress", pct=pct))

            if track_overhang:
                overhang_non_empty_valid = True

            if modified_rows > 0:
                created_sidecars.append(sidecar_path)
                for rel_c, col_ref in enumerate(affected_cols):
                    abs_c = start_col_idx + rel_c
                    dt = target_arrow_types[rel_c]
                    new_cols_list[abs_c] = replace(
                        col_ref,
                        ipc_path=sidecar_path,
                        physical_name=col_ref.physical_name or col_ref.col_id,
                        dtype=arrow_to_polars_type(dt),
                    )
                    working_overlay = working_overlay.without_physical_edits(
                        col_ref.col_id, phys_count
                    )
            else:
                temp_store.remove_file(sidecar_path)

            # Apply collapse to any synthetic inserted rows (`pid >= INSERTED_ROW_BIT`)
            if cand_ins_pids:
                ins_data = read_columns_for_physical_ids(
                    affected_cols, cand_ins_pids, temp_store, overlay=cur_overlay
                )
                in_ins = [ins_data[cid] for cid in affected_col_ids]
                ins_edits: dict[str, dict[int, Any]] = {cid: {} for cid in affected_col_ids}
                for r_off, pid in enumerate(cand_ins_pids):
                    if mode == "selection":
                        k = fixed_k
                        if all(_is_empty_cell(in_ins[c][r_off]) for c in range(0, k + 1)):
                            if all(_is_empty_cell(in_ins[c][r_off]) for c in range(k + 1, n_aff)):
                                continue
                            joined_ins: Any = None
                        else:
                            joined_ins = joiner.join(
                                "" if in_ins[c][r_off] is None else str(in_ins[c][r_off])
                                for c in range(0, k + 1)
                            )
                    else:
                        last_present = -1
                        for rel_c in range(n_aff - 1, min_overhang_rel - 1, -1):
                            if not _is_empty_cell(in_ins[rel_c][r_off]):
                                last_present = rel_c
                                break
                        if last_present < min_overhang_rel:
                            continue
                        k = last_present - min_overhang_rel + 1
                        joined_ins = joiner.join(
                            "" if in_ins[c][r_off] is None else str(in_ins[c][r_off])
                            for c in range(0, k + 1)
                        )
                    ins_edits[affected_col_ids[0]][pid] = joined_ins
                    for dst_rel in range(1, n_aff):
                        src_rel = dst_rel + k
                        ins_edits[affected_col_ids[dst_rel]][pid] = (
                            in_ins[src_rel][r_off] if src_rel < n_aff else None
                        )
                    modified_rows += 1
                non_empty_ins = {cid: m for cid, m in ins_edits.items() if m}
                if non_empty_ins:
                    working_overlay = working_overlay.with_edits(non_empty_ins)
        else:
            # Small EditOverlay update path + single end-of-op sidecar promotion (no O(N^2) loop)
            processed = 0
            new_cols_tuple = snapshot.columns
            cur_affected_cols = affected_cols
            for span_s, span_e in spans:
                pos = span_s
                while pos < span_e:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    chunk_len = min(BATCH_SIZE, span_e - pos)
                    chunk_pids: Sequence[int] = (
                        read_row_ids_slice(row_ids_path, pos, chunk_len, temp_store)
                        if row_ids_path is not None
                        else range(pos, pos + chunk_len)
                    )
                    batch_data = read_columns_for_physical_ids(
                        cur_affected_cols, chunk_pids, temp_store, overlay=working_overlay
                    )
                    in_cols = [batch_data[cid] for cid in affected_col_ids]
                    chunk_edits: dict[str, dict[int, Any]] = {cid: {} for cid in affected_col_ids}

                    for r_off, pid in enumerate(chunk_pids):
                        joined_val_o: Any
                        if mode == "selection":
                            k = fixed_k
                            if all(_is_empty_cell(in_cols[c][r_off]) for c in range(0, k + 1)):
                                if all(
                                    _is_empty_cell(in_cols[c][r_off]) for c in range(k + 1, n_aff)
                                ):
                                    continue
                                joined_val_o = None
                            else:
                                joined_val_o = joiner.join(
                                    "" if in_cols[c][r_off] is None else str(in_cols[c][r_off])
                                    for c in range(0, k + 1)
                                )
                        else:
                            last_present = -1
                            for rel_c in range(n_aff - 1, min_overhang_rel - 1, -1):
                                if not _is_empty_cell(in_cols[rel_c][r_off]):
                                    last_present = rel_c
                                    break
                            if last_present < min_overhang_rel:
                                continue
                            k = last_present - min_overhang_rel + 1
                            joined_val_o = joiner.join(
                                "" if in_cols[c][r_off] is None else str(in_cols[c][r_off])
                                for c in range(0, k + 1)
                            )

                        chunk_edits[affected_col_ids[0]][pid] = joined_val_o
                        for dst_rel in range(1, n_aff):
                            src_rel = dst_rel + k
                            val = in_cols[src_rel][r_off] if src_rel < n_aff else None
                            chunk_edits[affected_col_ids[dst_rel]][pid] = val
                        modified_rows += 1

                    non_empty_edits = {cid: m for cid, m in chunk_edits.items() if m}
                    if non_empty_edits:
                        working_overlay = working_overlay.with_edits(non_empty_edits)

                    pos += chunk_len
                    processed += chunk_len
                    pct = min(90, int((processed * 90) // max(1, total_candidate_rows)))
                    progress(pct, t("engine.jagged.collapsing_progress", pct=pct))

            if working_overlay.columns_exceeding(
                OVERLAY_PROMOTION_THRESHOLD,
                physical_row_count=phys_count,
                global_threshold=global_limit,
            ):
                pre_p = {c.ipc_path for c in new_cols_tuple if c.ipc_path is not None}
                new_cols_tuple, working_overlay = promote_oversized_columns(
                    columns=new_cols_tuple,
                    physical_row_count=phys_count,
                    overlay=working_overlay,
                    temp_store=temp_store,
                    cancel=cancel,
                    progress=progress,
                )
                for c in new_cols_tuple:
                    if c.ipc_path is not None and c.ipc_path not in pre_p:
                        created_sidecars.append(c.ipc_path)
                cur_affected_cols = [new_cols_tuple[i] for i in affected_col_indices]

            new_cols_list = list(new_cols_tuple)

        # Optional removal of trailing completely empty overhang columns (c >= eff_target_cols)
        dropped_col_ids: list[str] = []
        if drop_empty_overhang_cols and eff_target_cols < len(new_cols_list):
            temp_snap = replace(snapshot, columns=tuple(new_cols_list))
            for check_idx in range(len(new_cols_list) - 1, eff_target_cols - 1, -1):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                col_ref = new_cols_list[check_idx]
                rel_idx = check_idx - start_col_idx
                if overhang_non_empty_valid and 0 <= rel_idx < n_aff:
                    is_empty_col = not overhang_non_empty[rel_idx]
                else:
                    is_empty_col = _column_is_all_empty(
                        temp_snap, col_ref, working_overlay, temp_store, cancel
                    )
                if is_empty_col:
                    dropped_col_ids.append(col_ref.col_id)
                else:
                    break

        if modified_rows == 0 and not dropped_col_ids:
            for p in created_sidecars:
                temp_store.remove_file(p)
            return None

        if dropped_col_ids:
            drop_set = set(dropped_col_ids)
            new_cols_list = [c for c in new_cols_list if c.col_id not in drop_set]
            working_overlay = working_overlay.without_columns(drop_set)

        cleaned_formulas = drop_formulas_for_columns(
            cur_formulas, set(affected_col_ids) | set(dropped_col_ids)
        )
        desc = (
            t("engine.jagged.collapse_selection_desc", count=modified_rows)
            if mode == "selection"
            else t(
                "engine.jagged.collapse_width_desc",
                count=modified_rows,
                cols=eff_target_cols,
            )
        )
        candidate_snap = replace(
            snapshot,
            description=desc,
            columns=tuple(new_cols_list),
        )
        reconciled_snap = reconcile_view_after_column_drop(
            candidate_snap,
            working_overlay,
            temp_store,
            cancel=cancel,
            progress=progress,
        )
        if (
            reconciled_snap.view_row_ids_path is not None
            and reconciled_snap.view_row_ids_path is not snapshot.view_row_ids_path
        ):
            created_sidecars.append(reconciled_snap.view_row_ids_path)

        progress(100, t("engine.jagged.collapse_done", count=modified_rows))
        return (
            reconciled_snap,
            working_overlay,
            cleaned_formulas if cleaned_formulas is not None else cur_formulas,
            modified_rows,
            len(dropped_col_ids),
        )
    except BaseException:
        for p in created_sidecars:
            temp_store.remove_file(p)
        raise


# ---------------------------------------------------------------------------
# Weg 1B: Merge Broken Newline Row with Next *Unfiltered* Base Row
# ---------------------------------------------------------------------------


def _find_next_pid_in_base(
    snapshot: TableSnapshot,
    target_pid: int,
    temp_store: TempStore,
) -> tuple[int | None, int | None]:
    """Return `(base_pos, next_pid)` for `target_pid` in the unfiltered `base_row_ids`."""
    if snapshot.total_rows <= 0:
        return None, None
    if snapshot.base_row_ids_path is None:
        if 0 <= target_pid < snapshot.total_rows:
            next_pid = target_pid + 1 if target_pid + 1 < snapshot.total_rows else None
            return target_pid, next_pid
        return None, None

    base_pos = 0
    found_pos: int | None = None
    for chunk in iter_row_id_chunks(snapshot.base_row_ids_path, snapshot.total_rows, temp_store):
        if found_pos is not None:
            # First element of the next chunk is our immediate successor!
            if chunk.size > 0:
                return found_pos, int(chunk[0])
            continue
        matches = np.flatnonzero(chunk == np.uint32(target_pid))
        if matches.size > 0:
            local_i = int(matches[0])
            found_pos = base_pos + local_i
            if local_i + 1 < chunk.size:
                return found_pos, int(chunk[local_i + 1])
        base_pos += int(chunk.size)
    return found_pos, None


def _pid_in_row_ids(
    row_ids_path: Path | None,
    total_rows: int,
    pid: int,
    temp_store: TempStore,
) -> bool:
    if row_ids_path is None:
        return 0 <= pid < total_rows
    target = np.uint32(pid)
    for chunk in iter_row_id_chunks(row_ids_path, total_rows, temp_store):
        if np.any(chunk == target):
            return True
    return False


def inspect_merge_next_unfiltered_row(
    snapshot: TableSnapshot,
    visual_row: int,
    col_idx: int,
    cur_overlay: EditOverlay,
    temp_store: TempStore,
) -> MergeRowPreview:
    """Inspect merging `(visual_row, col_idx)` with the next physical/unfiltered base row."""
    if not (0 <= visual_row < snapshot.visible_rows):
        raise IndexError(f"Visual row out of bounds: {visual_row}")
    if not (0 <= col_idx < len(snapshot.columns)):
        raise IndexError(f"Column index out of bounds: {col_idx}")

    target_pid = resolve_visual_rows(snapshot, [visual_row], temp_store)[0]
    _base_pos, next_pid = _find_next_pid_in_base(snapshot, target_pid, temp_store)
    if next_pid is None:
        return MergeRowPreview(has_next_row=False, target_pid=target_pid)

    next_hidden = False
    if snapshot.view_row_ids_path is not None:
        next_hidden = not _pid_in_row_ids(
            snapshot.view_row_ids_path, snapshot.visible_rows, next_pid, temp_store
        )

    data = read_columns_for_physical_ids(
        snapshot.columns, [target_pid, next_pid], temp_store, overlay=cur_overlay
    )
    cur_vals = [data[c.col_id][0] for c in snapshot.columns]
    next_vals = [data[c.col_id][1] for c in snapshot.columns]

    cur_cell = cur_vals[col_idx]
    next_first = next_vals[0] if next_vals else None
    cur_str = "" if cur_cell is None else str(cur_cell)
    next_str = "" if next_first is None else str(next_first)
    merged_preview = f"{cur_str}\n{next_str}"

    # Determine rightmost populated column in `next_vals` (skipping None / empty padding)
    last_next_col = 0
    for idx in range(len(next_vals) - 1, 0, -1):
        if not _is_empty_cell(next_vals[idx]):
            last_next_col = idx
            break

    n_cols = len(snapshot.columns)
    conflicts: list[OverwriteConflict] = []
    for offset in range(1, last_next_col + 1):
        dst_c = col_idx + offset
        incoming = next_vals[offset]
        if dst_c < n_cols:
            existing = cur_vals[dst_c]
            if not _is_empty_cell(existing):
                conflicts.append(
                    OverwriteConflict(
                        col_idx=dst_c,
                        col_name=snapshot.columns[dst_c].name,
                        existing_value=existing,
                        incoming_value=incoming,
                    )
                )

    needed_cols = col_idx + last_next_col + 1
    extra_cols = max(0, needed_cols - n_cols)

    return MergeRowPreview(
        has_next_row=True,
        target_pid=target_pid,
        next_pid=next_pid,
        next_is_hidden_by_filter=next_hidden,
        target_cell_before=cur_cell,
        next_first_cell=next_first,
        merged_cell_preview=merged_preview,
        overwrite_conflicts=tuple(conflicts),
        extra_cols_needed=extra_cols,
    )


def _remove_single_pid_from_index(
    row_ids_path: Path | None,
    total_rows: int,
    remove_pid: int,
    temp_store: TempStore,
    prefix: str,
    cancel: CancelToken | None = None,
) -> tuple[Path, int, int]:
    target = np.uint32(remove_pid)
    removed_pos = -1

    def _chunks() -> Iterator[np.ndarray]:
        nonlocal removed_pos
        pos = 0
        for chunk in iter_row_id_chunks(row_ids_path, total_rows, temp_store):
            mask = chunk != target
            if np.all(mask):
                yield chunk
            else:
                if removed_pos < 0:
                    hit_indices = np.flatnonzero(~mask)
                    if hit_indices.size > 0:
                        removed_pos = pos + int(hit_indices[0])
                kept = chunk[mask]
                if kept.size > 0:
                    yield kept
            pos += int(chunk.size)

    out_path, written = write_row_id_chunks(_chunks(), temp_store, prefix=prefix, cancel=cancel)
    return out_path, written, removed_pos


def merge_next_unfiltered_row_op(
    snapshot: TableSnapshot,
    visual_row: int,
    col_idx: int,
    cur_overlay: EditOverlay,
    cur_formulas: dict[str, dict[int, str]],
    temp_store: TempStore,
    *,
    allow_overwrite: bool = False,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> (
    tuple[TableSnapshot, EditOverlay, dict[str, dict[int, str]], MergeRowPreview] | None
):
    """Weg 1B: Merge `(visual_row, col_idx)` with the next unfiltered row in `base_row_ids`.

    Concatenates the successor row's first field with `\\n` onto `(visual_row, col_idx)`, copies
    remaining populated successor fields to the right (materializing extra columns if needed so
    zero data is lost), and deletes the successor row from `base_row_ids` (and `view_row_ids`
    if currently visible).
    """
    preview = inspect_merge_next_unfiltered_row(
        snapshot, visual_row, col_idx, cur_overlay, temp_store
    )
    if not preview.has_next_row or preview.next_pid is None:
        return None
    if preview.overwrite_conflicts and not allow_overwrite:
        raise MergeOverwriteConflictError(preview.overwrite_conflicts)

    if cancel is not None:
        cancel.raise_if_cancelled()

    progress(10, t("engine.jagged.merging_row_progress"))

    target_pid = preview.target_pid
    next_pid = preview.next_pid

    # Read successor row values before any column materialization
    data = read_columns_for_physical_ids(
        snapshot.columns, [target_pid, next_pid], temp_store, overlay=cur_overlay
    )
    next_vals = [data[c.col_id][1] for c in snapshot.columns]

    last_next_col = 0
    for idx in range(len(next_vals) - 1, 0, -1):
        if not _is_empty_cell(next_vals[idx]):
            last_next_col = idx
            break

    needed_cols = max(len(snapshot.columns), col_idx + last_next_col + 1)
    cols_list, _col_steps = materialize_extra_columns(snapshot, needed_cols)

    edits_by_col: dict[str, dict[int, Any]] = {
        cols_list[col_idx].col_id: {target_pid: preview.merged_cell_preview}
    }
    for offset in range(1, last_next_col + 1):
        dst_col = cols_list[col_idx + offset]
        edits_by_col[dst_col.col_id] = {target_pid: next_vals[offset]}

    created_paths: list[Path] = []
    try:
        new_base_path, new_total, removed_base_idx = _remove_single_pid_from_index(
            snapshot.base_row_ids_path,
            snapshot.total_rows,
            next_pid,
            temp_store,
            prefix="rows",
            cancel=cancel,
        )
        created_paths.append(new_base_path)

        if snapshot.view_row_ids_path is None:
            new_view_path: Path | None = None
            new_visible = new_total
        elif is_filtered_unsorted(snapshot) and removed_base_idx >= 0:
            view_src_path = snapshot.view_row_ids_path
            target_u32 = np.uint32(next_pid)
            rem_u32 = np.uint32(removed_base_idx)

            def _adjusted_view_chunks() -> Iterator[tuple[np.ndarray, np.ndarray]]:
                for ids_chunk, base_chunk in iter_view_row_id_and_base_idx_chunks(
                    view_src_path, temp_store
                ):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    keep_m = ids_chunk != target_u32
                    if not np.any(keep_m):
                        continue
                    k_ids = ids_chunk if np.all(keep_m) else ids_chunk[keep_m]
                    k_base = base_chunk if np.all(keep_m) else base_chunk[keep_m]
                    adj_base = np.where(k_base > rem_u32, k_base - np.uint32(1), k_base).astype(
                        np.uint32, copy=False
                    )
                    yield k_ids, adj_base

            new_view_path, new_visible = write_view_row_id_chunks_with_base_idx(
                _adjusted_view_chunks(),
                temp_store,
                prefix="view_row_ids",
                cancel=cancel,
            )
            created_paths.append(new_view_path)
        elif preview.next_is_hidden_by_filter:
            # Next row wasn't visible under active filter (sorted mode) -> keep view unchanged!
            new_view_path = snapshot.view_row_ids_path
            new_visible = snapshot.visible_rows
        else:
            new_view_path, new_visible, _ = _remove_single_pid_from_index(
                snapshot.view_row_ids_path,
                snapshot.visible_rows,
                next_pid,
                temp_store,
                prefix="view",
                cancel=cancel,
            )
            created_paths.append(new_view_path)

        new_overlay = cur_overlay.with_edits(edits_by_col)
        new_cols_tuple = tuple(cols_list)
        if new_overlay.columns_exceeding(
            OVERLAY_PROMOTION_THRESHOLD,
            physical_row_count=snapshot.physical_row_count,
            global_threshold=global_overlay_limit_for_mode(temp_store.memory_mode),
        ):
            pre_p = {c.ipc_path for c in new_cols_tuple if c.ipc_path is not None}
            new_cols_tuple, new_overlay = promote_oversized_columns(
                columns=new_cols_tuple,
                physical_row_count=snapshot.physical_row_count,
                overlay=new_overlay,
                temp_store=temp_store,
                cancel=cancel,
                progress=progress,
            )
            for c in new_cols_tuple:
                if c.ipc_path is not None and c.ipc_path not in pre_p:
                    created_paths.append(c.ipc_path)

        cleaned_formulas = drop_formulas_for_edits(cur_formulas, edits_by_col)
        new_snap_tpl = replace(
            snapshot,
            description=t("engine.jagged.merge_row_desc"),
            columns=new_cols_tuple,
            base_row_ids_path=new_base_path,
            total_rows=new_total,
            view_row_ids_path=new_view_path,
            visible_rows=new_visible,
        )
        progress(100, t("engine.jagged.merge_row_done"))
        return (
            new_snap_tpl,
            new_overlay,
            cleaned_formulas if cleaned_formulas is not None else cur_formulas,
            preview,
        )
    except BaseException:
        for p in created_paths:
            temp_store.remove_file(p)
        raise
