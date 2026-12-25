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

import re
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import pyarrow as pa

from csv_editor.engine._arrow_utils import (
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
    "value_list",
    "regex",
]
AmbiguityPolicy = Literal["leave_unchanged", "first_match"]
RepairStrategy = Literal["auto", "newlines_first"]
RepairStatus = Literal["clean", "repaired", "ambiguous", "unresolved"]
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


PREVIEW_CACHE_MAX_ROWS: int = 25_000
PREVIEW_CACHE_MAX_BYTES: int = 32 * 1024 * 1024
_PREVIEW_CACHE_LOOKAHEAD_PAD: int = 64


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


@dataclass(frozen=True, slots=True)
class JaggedPreviewResult:
    """Live preview payload for `JaggedRepairDialog`."""

    headers: tuple[str, ...]
    items: tuple[JaggedPreviewItem, ...]
    summary: JaggedRepairSummary
    rule_errors: dict[int, str]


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
    r"(%Y|%y|%m|%d|%H|%M|%S|%B|%b|%V|JJJJ|YYYY|JJ|YY|MMMM|MMM|MM|mm|TT|DD|HH|hh|SS|ss|WW|KW|Q)"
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
        (t("engine.jagged.anchor_kinds.value_list"), "value_list"),
        (t("engine.jagged.anchor_kinds.regex"), "regex"),
    )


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
            else:
                parts.append(r"(?:0[1-9]|1[0-2])")
        elif tok in ("mm", "%M"):
            parts.append(r"[0-5]\d")
        elif tok == "%m":
            parts.append(r"(?:0[1-9]|1[0-2])")
        elif tok in ("TT", "DD", "%d"):
            parts.append(r"(?:0[1-9]|[12]\d|3[01])")
        elif tok in ("HH", "hh", "%H"):
            parts.append(r"(?:[01]\d|2[0-3])")
        elif tok in ("SS", "ss", "%S"):
            parts.append(r"[0-5]\d")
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
        return r"^[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)$", None
    if kind == "date_time":
        param = rule.anchor_param.strip() or "TT.MM.JJJJ"
        try:
            return date_pattern_to_regex(param), None
        except ValueError as exc:
            return None, str(exc)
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

    if excess == 0:
        for b_pos in break_positions:
            if b_pos not in freetext_set:
                return []
        if _first_anchor_failure(raw, compiled_rules, trim=trim, strict_empty=strict_empty) is None:
            return [list(raw)]
        return []

    if not freetext_cols:
        return []

    # Pre-check fixed prefix before the first free-text column
    first_f = freetext_cols[0]
    for c in range(first_f):
        if c in break_positions:
            return []
        if not _cell_matches_rule(raw[c], compiled_rules[c], trim=trim, strict_empty=strict_empty):
            return []

    solutions: list[list[str]] = []
    k = len(freetext_cols)
    chosen_excess = [0] * k
    dead_states: set[tuple[int, int]] = set()
    max_solver_steps = 50_000
    steps = 0

    def _build_row() -> list[str]:
        out: list[str] = []
        offset = 0
        ft_ptr = 0
        for c in range(n_cols):
            if ft_ptr < k and c == freetext_cols[ft_ptr]:
                e = chosen_excess[ft_ptr]
                if e == 0:
                    out.append(raw[c + offset])
                else:
                    out.append(joiner.join(raw[c + offset : c + offset + e + 1]))
                offset += e
                ft_ptr += 1
            else:
                out.append(raw[c + offset])
        return out

    def _backtrack(ft_idx: int, prev_offset: int, rem_excess: int) -> bool:
        nonlocal steps
        if len(solutions) >= max_solutions or steps >= max_solver_steps:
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
            if steps >= max_solver_steps:
                return found_any
            new_offset = prev_offset + e

            # Verify fixed columns strictly between f_col and next_limit
            ok = True
            for c in range(f_col + 1, next_limit):
                r_idx = c + new_offset
                if r_idx in break_positions:
                    ok = False
                    break
                if not _cell_matches_rule(
                    raw[r_idx], compiled_rules[c], trim=trim, strict_empty=strict_empty
                ):
                    ok = False
                    break
            if not ok:
                continue

            # Verify anchor on the freetext column itself if configured
            if f_rule.pattern is not None:
                start_r = f_col + prev_offset
                joined_val = raw[start_r] if e == 0 else joiner.join(raw[start_r : start_r + e + 1])
                if not _cell_matches_rule(joined_val, f_rule, trim=trim, strict_empty=strict_empty):
                    continue

            chosen_excess[ft_idx] = e
            if ft_idx == k - 1:
                solutions.append(_build_row())
                found_any = True
                if len(solutions) >= max_solutions:
                    return True
            else:
                if _backtrack(ft_idx + 1, new_offset, rem_excess - e):
                    found_any = True
                if len(solutions) >= max_solutions or steps >= max_solver_steps:
                    return found_any

        if not found_any and steps < max_solver_steps:
            dead_states.add(state)
        return found_any

    _backtrack(0, 0, excess)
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
        if rule.anchor_kind == "value_list" and err is None:
            val_set = frozenset(
                tok.strip() for tok in _VALUE_LIST_SPLIT_RE.split(rule.anchor_param) if tok.strip()
            )
        compiled.append(
            _CompiledRule(
                col_idx=idx,
                col_name=col_name,
                is_freetext=rule.is_freetext,
                anchor_kind=rule.anchor_kind,
                pattern=pat,
                allow_empty=rule.allow_empty,
                value_set=val_set,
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
        if (
            has_any_anchor
            and _first_anchor_failure(nxt_row, compiled_rules, trim=trim, strict_empty=False)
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
    """Return True if `nxt_row` has exact width `N` with 1 bad anchor & >=1 other strong match."""
    if len(nxt_row) != len(compiled_rules):
        return False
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
    return failed_count == 1 and matched_strong >= 1


def _try_lookahead_merge(
    buf: deque[tuple[int, list[str]]],
    compiled_rules: Sequence[_CompiledRule],
    freetext_cols: tuple[int, ...],
    *,
    has_any_anchor: bool,
    joiner: str,
    lookahead_cap: int,
    trim: bool,
    cancel: CancelToken | None = None,
) -> tuple[RepairStatus | None, list[list[str]], int, list[tuple[str, ...]], int]:
    """Try merging `buf[0]` with `1..max_k` following rows via unquoted `\\n`."""
    n_cols = len(compiled_rules)
    _line0, row0 = buf[0]
    if not freetext_cols or lookahead_cap <= 0 or len(buf) <= 1:
        return None, [], 0, [tuple(row0)], 0

    combined: list[str] = list(row0) if row0 else [""]
    break_positions: set[int] = set()
    consumed_raw: list[tuple[str, ...]] = [tuple(row0)]

    max_k = min(lookahead_cap, len(buf) - 1)
    for k_lines in range(1, max_k + 1):
        if cancel is not None:
            cancel.raise_if_cancelled()
        _nxt_line, nxt_row = buf[k_lines]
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

        eff_next = nxt_row if nxt_row else [""]
        break_pos = len(combined) - 1
        break_positions.add(break_pos)
        combined[-1] = f"{combined[-1]}\n{eff_next[0]}"
        if len(eff_next) > 1:
            combined.extend(eff_next[1:])
        consumed_raw.append(tuple(nxt_row))

        if len(combined) < n_cols:
            continue

        sols = _solve_delimiter_excess(
            combined,
            frozenset(break_positions),
            compiled_rules,
            freetext_cols,
            joiner=joiner,
            trim=trim,
            cancel=cancel,
        )
        excess = len(combined) - n_cols
        if len(sols) == 1:
            return "repaired", sols, k_lines, consumed_raw, excess
        if len(sols) > 1:
            return "ambiguous", sols, k_lines, consumed_raw, excess

    return None, [], 0, consumed_raw, 0


def _try_newlines_first_merge(
    buf: deque[tuple[int, list[str]]],
    compiled_rules: Sequence[_CompiledRule],
    freetext_cols: tuple[int, ...],
    prefix_anchors: Sequence[_CompiledRule],
    *,
    has_any_anchor: bool,
    joiner: str,
    lookahead_cap: int,
    trim: bool,
    cancel: CancelToken | None = None,
) -> tuple[RepairStatus | None, list[list[str]], int, list[tuple[str, ...]], int]:
    """Bundle continuation lines failing prefix anchors (before first free-text col) first."""
    n_cols = len(compiled_rules)
    _line0, row0 = buf[0]
    if (
        not prefix_anchors
        or not freetext_cols
        or lookahead_cap <= 0
        or len(buf) <= 1
    ):
        return None, [], 0, [tuple(row0)], 0

    combined: list[str] = list(row0) if row0 else [""]
    break_positions: set[int] = set()
    consumed_raw: list[tuple[str, ...]] = [tuple(row0)]
    prefixes: list[tuple[list[str], frozenset[int], int, list[tuple[str, ...]]]] = []

    max_k = min(lookahead_cap, len(buf) - 1)
    for k_lines in range(1, max_k + 1):
        if cancel is not None:
            cancel.raise_if_cancelled()
        _nxt_line, nxt_row = buf[k_lines]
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

        eff_next = nxt_row if nxt_row else [""]
        break_pos = len(combined) - 1
        break_positions.add(break_pos)
        combined[-1] = f"{combined[-1]}\n{eff_next[0]}"
        if len(eff_next) > 1:
            combined.extend(eff_next[1:])
        consumed_raw.append(tuple(nxt_row))
        prefixes.append((list(combined), frozenset(break_positions), k_lines, list(consumed_raw)))

    # Prefer the longest valid continuation bundle (handles multi-line trailing free-text cleanly)
    for cand_combined, cand_breaks, k_lines, cand_raw in reversed(prefixes):
        if len(cand_combined) < n_cols:
            continue
        sols = _solve_delimiter_excess(
            cand_combined,
            cand_breaks,
            compiled_rules,
            freetext_cols,
            joiner=joiner,
            trim=trim,
            cancel=cancel,
        )
        excess = len(cand_combined) - n_cols
        if len(sols) == 1:
            return "repaired", sols, k_lines, cand_raw, excess
        if len(sols) > 1:
            return "ambiguous", sols, k_lines, cand_raw, excess

    return None, [], 0, [tuple(row0)], 0


def _stream_solve_rows(
    reader: Iterator[list[str]],
    initial_buffered: Sequence[tuple[int, list[str]]],
    next_line_no: int,
    compiled_rules: Sequence[_CompiledRule],
    freetext_cols: tuple[int, ...],
    *,
    joiner: str,
    max_lookahead: int,
    ambiguity_policy: AmbiguityPolicy,
    trim: bool,
    repair_strategy: RepairStrategy = "auto",
    cancel: CancelToken | None = None,
    build_preview_items: bool = True,
    max_preview_items: int | None = None,
) -> Iterator[tuple[RepairStatus, list[str], JaggedPreviewItem | None, int]]:
    """Yield `(status, output_row, preview_item_if_problem, raw_lines_consumed)` per output row."""
    n_cols = len(compiled_rules)
    # Precompile compact anchor-only check tuples to avoid scanning unanchored columns on clean rows
    # Entry: (col_idx, kind_code, pat_match, value_set)
    # kind_code: 0=not_empty, 1=value_list, 2=integer, 3=generic regex
    anchored_checks: list[tuple[int, int, Any, frozenset[str] | None]] = []
    for idx, r in enumerate(compiled_rules):
        if r.pattern is None:
            continue
        if r.anchor_kind == "not_empty":
            kcode = 0
        elif r.anchor_kind == "value_list" and r.value_set is not None:
            kcode = 1
        elif r.anchor_kind == "integer":
            kcode = 2
        else:
            kcode = 3
        anchored_checks.append((idx, kcode, r.pattern.match, r.value_set))
    anchored_checks_t = tuple(anchored_checks)
    has_any_anchor = bool(anchored_checks_t)

    prefix_anchors = _prefix_start_anchor_rules(compiled_rules, freetext_cols)
    use_newlines_first = repair_strategy == "newlines_first" and bool(prefix_anchors)
    lookahead_cap = max(0, int(max_lookahead))
    buf: deque[tuple[int, list[str]]] = deque(initial_buffered)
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
                nxt = reader_next()
            except StopIteration:
                eof = True
                break
            buf_append((cur_line, nxt))
            cur_line += 1

    def _emit_merged_outcome(
        line_no: int,
        row0: list[str],
        status: RepairStatus,
        sols: list[list[str]],
        k_lines: int,
        consumed_raw: list[tuple[str, ...]],
        excess: int,
    ) -> tuple[RepairStatus, list[str], JaggedPreviewItem | None, int]:
        nonlocal structural_items_built
        if status == "repaired":
            for _ in range(k_lines + 1):
                buf_popleft()
            if buf or use_newlines_first:
                _fill_buffer()
            item: JaggedPreviewItem | None = None
            if _want_item(structural=True):
                structural_items_built += 1
                reason = (
                    t("engine.jagged.reason_repaired_combined", lines=k_lines + 1, extra=excess)
                    if excess > 0
                    else t("engine.jagged.reason_repaired_newline", lines=k_lines + 1)
                )
                item = JaggedPreviewItem(
                    source_line=line_no,
                    lines_consumed=k_lines + 1,
                    status="repaired",
                    raw_rows=tuple(consumed_raw),
                    repaired_row=tuple(sols[0]),
                    candidate_count=1,
                    reason=reason,
                )
            return ("repaired", sols[0], item, k_lines + 1)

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
            item_amb = JaggedPreviewItem(
                source_line=line_no,
                lines_consumed=consumed_cnt,
                status="ambiguous",
                raw_rows=tuple(consumed_raw),
                repaired_row=(tuple(sols[0]) if ambiguity_policy == "first_match" else None),
                candidate_count=len(sols),
                alternative_rows=tuple(tuple(s) for s in sols),
                reason=t("engine.jagged.reason_ambiguous", count=len(sols)),
            )
        return ("ambiguous", out_row, item_amb, consumed_cnt)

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
                    row0 = reader_next()
                except StopIteration:
                    eof = True
                    break
                line_no = cur_line
                cur_line += 1
                step_counter += 1
                if len(row0) == n_cols:
                    all_ok = True
                    for c_idx, kcode, pat_match, val_set in anchored_checks_t:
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
                        else:
                            if pat_match(s) is None:
                                all_ok = False
                                break
                    if all_ok:
                        yield ("clean", row0, None, 1)
                        continue
                # Problematic row -> push into lookahead buffer and enter full solver
                buf_append((line_no, row0))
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

        line_no, row0 = buf[0]
        m0 = len(row0)

        # Optional strategy: Newlines-first (group continuation rows failing prefix start anchors)
        if use_newlines_first:
            # Fast skip: if next buffered row already matches all prefix anchors, no continuation!
            if len(buf) > 1 and not _matches_prefix_start_anchors(
                buf[1][1], prefix_anchors, trim=trim
            ):
                nf_status, nf_sols, nf_k, nf_raw, nf_excess = _try_newlines_first_merge(
                    buf,
                    compiled_rules,
                    freetext_cols,
                    prefix_anchors,
                    has_any_anchor=has_any_anchor,
                    joiner=joiner,
                    lookahead_cap=lookahead_cap,
                    trim=trim,
                    cancel=cancel,
                )
                if nf_status in ("repaired", "ambiguous"):
                    yield _emit_merged_outcome(
                        line_no, row0, nf_status, nf_sols, nf_k, nf_raw, nf_excess
                    )
                    continue

        # Case 1: Exact expected column count (M == N)
        if m0 == n_cols:
            fail_rule = _first_anchor_failure(row0, compiled_rules, trim=trim, strict_empty=False)
            if fail_rule is None:
                buf_popleft()
                if use_newlines_first:
                    _fill_buffer()
                yield ("clean", row0, None, 1)
                continue

            # Auto fallback: M == N with failed anchor may be a combined delimiter + newline split
            if has_any_anchor:
                if len(buf) < lookahead_cap + 1:
                    _fill_buffer()
                fb_status, fb_sols, fb_k, fb_raw, fb_excess = _try_lookahead_merge(
                    buf,
                    compiled_rules,
                    freetext_cols,
                    has_any_anchor=has_any_anchor,
                    joiner=joiner,
                    lookahead_cap=lookahead_cap,
                    trim=trim,
                    cancel=cancel,
                )
                if fb_status in ("repaired", "ambiguous"):
                    yield _emit_merged_outcome(
                        line_no, row0, fb_status, fb_sols, fb_k, fb_raw, fb_excess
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
                )
            yield ("unresolved", row0, item_unres, 1)
            continue

        # Case 2: Overlong row (M > N) -> test delimiter-excess splits across freetext columns
        if m0 > n_cols:
            sols = _solve_delimiter_excess(
                row0,
                frozenset(),
                compiled_rules,
                freetext_cols,
                joiner=joiner,
                trim=trim,
                cancel=cancel,
            )
            if len(sols) == 1:
                buf_popleft()
                if use_newlines_first:
                    _fill_buffer()
                item_rep: JaggedPreviewItem | None = None
                if _want_item(structural=True):
                    structural_items_built += 1
                    item_rep = JaggedPreviewItem(
                        source_line=line_no,
                        lines_consumed=1,
                        status="repaired",
                        raw_rows=(tuple(row0),),
                        repaired_row=tuple(sols[0]),
                        candidate_count=1,
                        reason=t("engine.jagged.reason_repaired_delimiter", extra=m0 - n_cols),
                    )
                yield ("repaired", sols[0], item_rep, 1)
                continue
            if len(sols) > 1:
                buf_popleft()
                if use_newlines_first:
                    _fill_buffer()
                chosen_out = sols[0] if ambiguity_policy == "first_match" else row0
                item_amb2: JaggedPreviewItem | None = None
                if _want_item(structural=True):
                    structural_items_built += 1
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
                        reason=t("engine.jagged.reason_ambiguous", count=len(sols)),
                    )
                yield ("ambiguous", chosen_out, item_amb2, 1)
                continue

            # Auto fallback: M > N with 0 single-line solutions may also have an unquoted `\n`
            if has_any_anchor:
                if len(buf) < lookahead_cap + 1:
                    _fill_buffer()
                fb_status, fb_sols, fb_k, fb_raw, fb_excess = _try_lookahead_merge(
                    buf,
                    compiled_rules,
                    freetext_cols,
                    has_any_anchor=has_any_anchor,
                    joiner=joiner,
                    lookahead_cap=lookahead_cap,
                    trim=trim,
                    cancel=cancel,
                )
                if fb_status in ("repaired", "ambiguous"):
                    yield _emit_merged_outcome(
                        line_no, row0, fb_status, fb_sols, fb_k, fb_raw, fb_excess
                    )
                    continue

            buf_popleft()
            if use_newlines_first:
                _fill_buffer()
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
                )
            yield ("unresolved", row0, item_unres2, 1)
            continue

        # Case 3: Short row (M < N) -> look ahead up to `max_lookahead` lines for unquoted `\n`
        if len(buf) < lookahead_cap + 1:
            _fill_buffer()
        if not freetext_cols or lookahead_cap <= 0 or len(buf) <= 1:
            buf_popleft()
            if use_newlines_first:
                _fill_buffer()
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
                )
            yield ("unresolved", row0, item_short, 1)
            continue

        resolved_status, resolved_sols, resolved_k, consumed_raw, resolved_excess = (
            _try_lookahead_merge(
                buf,
                compiled_rules,
                freetext_cols,
                has_any_anchor=has_any_anchor,
                joiner=joiner,
                lookahead_cap=lookahead_cap,
                trim=trim,
                cancel=cancel,
            )
        )
        if resolved_status in ("repaired", "ambiguous"):
            yield _emit_merged_outcome(
                line_no, row0, resolved_status, resolved_sols, resolved_k, consumed_raw,
                resolved_excess,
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
                )
            yield ("unresolved", row0, item_short2, 1)


def read_csv_preview_headers(
    import_cfg: CsvImportConfig,
    *,
    expected_col_count: int | None = None,
    cancel: CancelToken | None = None,
) -> tuple[str, ...]:
    """Read only `skip_rows` + header/first row (< 1 ms) so the repair dialog opens instantly."""
    probe_cfg = JaggedRepairConfig(expected_col_count=expected_col_count)
    with open_raw_csv_rows(import_cfg, cancel=cancel, report_progress=False) as reader:
        headers, _next_line_no, _initial_buf = _read_header_and_initial_rows(
            reader, import_cfg, probe_cfg
        )
    return tuple(headers)


def _estimate_raw_row_bytes(row: Sequence[str]) -> int:
    """Approximate heap footprint of a parsed Python `list[str]` row for cache budgeting."""
    return 64 + 64 * len(row) + sum(len(cell) for cell in row)


def load_raw_csv_preview_cache(
    import_cfg: CsvImportConfig,
    *,
    max_cache_rows: int = PREVIEW_CACHE_MAX_ROWS,
    max_cache_bytes: int = PREVIEW_CACHE_MAX_BYTES,
    expected_col_count: int | None = None,
    start_at_first_jagged: bool = True,
    context_rows_before: int = 2,
    cancel: CancelToken | None = None,
) -> RawCsvPreviewCache:
    """Read up to `max_cache_rows` (+ lookahead pad) and `max_cache_bytes` raw CSV rows.

    When `start_at_first_jagged=True`, locates the first row whose field count differs from
    `len(headers)` and anchors the cache window `context_rows_before` lines before it (with O(1)
    context memory beyond the initial fallback sample, falling back to the start of the file if
    no row has a mismatched column count).
    """
    cap = max(1, min(int(max_cache_rows), PREVIEW_CACHE_MAX_ROWS))
    byte_cap = max(4096, int(max_cache_bytes))
    target_read = cap + _PREVIEW_CACHE_LOOKAHEAD_PAD
    ctx_before = max(0, int(context_rows_before))
    probe_cfg = JaggedRepairConfig(expected_col_count=expected_col_count)

    with open_raw_csv_rows(import_cfg, cancel=cancel, report_progress=False) as reader:
        headers, next_line_no, initial_buf = _read_header_and_initial_rows(
            reader, import_cfg, probe_cfg
        )
        expected_n = len(headers)

        def _iter_data_rows() -> Iterator[tuple[int, list[str]]]:
            yield from initial_buf
            ln = next_line_no
            for r in reader:
                yield ln, r
                ln += 1

        fallback_start_line = initial_buf[0][0] if initial_buf else next_line_no
        fallback_rows: list[list[str]] = []
        fallback_bytes = 0
        fallback_eof = True
        ring: deque[tuple[int, list[str]]] = deque(maxlen=ctx_before)
        found_jagged = False
        window_rows: list[list[str]] = []
        window_bytes = 0
        window_start_line = fallback_start_line
        skipped_leading = 0
        eof_reached = True

        for data_idx, (ln, row) in enumerate(_iter_data_rows()):
            if (data_idx & 4095) == 0 and cancel is not None:
                cancel.raise_if_cancelled()

            if not found_jagged:
                if start_at_first_jagged and expected_n > 0 and len(row) != expected_n:
                    found_jagged = True
                    fallback_rows.clear()
                    fallback_bytes = 0
                    skipped_leading = max(0, data_idx - len(ring))
                    window_start_line = ring[0][0] if ring else ln
                    for _cln, crow in ring:
                        window_rows.append(crow)
                        window_bytes += _estimate_raw_row_bytes(crow)
                    window_rows.append(row)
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
                        fallback_bytes += row_b
                    else:
                        fallback_eof = False
                    if ctx_before > 0:
                        ring.append((ln, row))
            else:
                row_b = _estimate_raw_row_bytes(row)
                if len(window_rows) >= target_read or (
                    window_rows and window_bytes + row_b > byte_cap
                ):
                    eof_reached = False
                    break
                window_rows.append(row)
                window_bytes += row_b

        if found_jagged:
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
            )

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
        )


def _run_preview_from_stream(
    headers: Sequence[str],
    reader: Iterator[list[str]],
    initial_buf: Sequence[tuple[int, list[str]]],
    next_line_no: int,
    import_cfg: CsvImportConfig,
    repair_cfg: JaggedRepairConfig,
    *,
    max_preview_problems: int,
    max_scan_rows: int,
    cancel: CancelToken | None,
    skipped_leading_rows: int = 0,
    window_start_line: int = 0,
) -> JaggedPreviewResult:
    joiner = repair_cfg.joiner if repair_cfg.joiner is not None else import_cfg.delimiter
    compiled, freetext_cols, rule_errors = _build_compiled_rules(headers, repair_cfg)
    n_cols = len(headers)

    if not headers or rule_errors:
        return JaggedPreviewResult(
            headers=tuple(headers),
            items=(),
            summary=JaggedRepairSummary(header_col_count=len(headers)),
            rule_errors=rule_errors,
        )

    structural_items: list[JaggedPreviewItem] = []
    anchor_items: list[JaggedPreviewItem] = []
    raw_seen = 0
    out_seen = 0
    clean_cnt = 0
    repaired_cnt = 0
    ambiguous_cnt = 0
    unresolved_cnt = 0
    truncated = False

    for status, _out_row, item, consumed in _stream_solve_rows(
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
        cancel=cancel,
        build_preview_items=True,
        max_preview_items=max_preview_problems,
    ):
        raw_seen += consumed
        out_seen += 1
        if status == "clean":
            clean_cnt += 1
        elif status == "repaired":
            repaired_cnt += 1
        elif status == "ambiguous":
            ambiguous_cnt += 1
        else:
            unresolved_cnt += 1

        if item is not None:
            is_structural = item.lines_consumed > 1 or (
                bool(item.raw_rows) and len(item.raw_rows[0]) != n_cols
            )
            if is_structural:
                if len(structural_items) < max_preview_problems:
                    structural_items.append(item)
            elif len(anchor_items) < max_preview_problems:
                anchor_items.append(item)

        if raw_seen >= max_scan_rows:
            truncated = True
            break

    # Prioritize genuine structural (M != N / multi-line) problems over M == N anchor-only rows
    selected_items = list(structural_items[:max_preview_problems])
    rem_slots = max_preview_problems - len(selected_items)
    if rem_slots > 0 and anchor_items:
        selected_items.extend(anchor_items[:rem_slots])
        selected_items.sort(key=lambda it: it.source_line)

    eff_start_line = (
        window_start_line
        if window_start_line > 0
        else (initial_buf[0][0] if initial_buf else next_line_no)
    )
    eff_end_line = (eff_start_line + raw_seen - 1) if raw_seen > 0 else eff_start_line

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
        ),
        rule_errors={},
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
    cache_compatible = raw_cache is not None and (
        repair_cfg.expected_col_count is None
        or repair_cfg.expected_col_count == len(raw_cache.headers)
    )
    cache_usable = cache_compatible and (
        raw_cache is not None
        and (raw_cache.eof_reached or max_scan_rows <= raw_cache.cached_limit)
    )
    if cache_usable and raw_cache is not None:
        return _run_preview_from_stream(
            raw_cache.headers,
            iter(raw_cache.rows),
            raw_cache.initial_buffered,
            raw_cache.next_line_no,
            import_cfg,
            repair_cfg,
            max_preview_problems=max_preview_problems,
            max_scan_rows=max_scan_rows,
            cancel=cancel,
            skipped_leading_rows=raw_cache.skipped_leading_rows,
            window_start_line=raw_cache.window_start_line,
        )

    skip_leading = (
        raw_cache.skipped_leading_rows if (cache_compatible and raw_cache is not None) else 0
    )
    with open_raw_csv_rows(import_cfg, cancel=cancel, report_progress=False) as reader:
        headers, next_line_no, initial_buf = _read_header_and_initial_rows(
            reader, import_cfg, repair_cfg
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
                    next(reader)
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
            reader,
            eff_initial,
            eff_next_line,
            import_cfg,
            repair_cfg,
            max_preview_problems=max_preview_problems,
            max_scan_rows=max_scan_rows,
            cancel=cancel,
            skipped_leading_rows=skip_leading,
            window_start_line=win_start,
        )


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

    stream_stats = RawCsvStreamStats()
    with open_raw_csv_rows(
        import_cfg, cancel=cancel, progress=progress, stream_stats=stream_stats
    ) as reader:
        headers, next_line_no, initial_buf = _read_header_and_initial_rows(
            reader, import_cfg, repair_cfg
        )
        compiled, freetext_cols, comp_errors = _build_compiled_rules(headers, repair_cfg)
        if comp_errors:
            raise ValueError(next(iter(comp_errors.values())))

        def _repaired_row_gen() -> Iterator[list[str]]:
            if not headers:
                return
            for status, out_row, _item, consumed in _stream_solve_rows(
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
                cancel=cancel,
                build_preview_items=False,
            ):
                counts["raw"] += consumed
                counts["out"] += 1
                counts[status] += 1
                yield out_row

        snap = import_row_iterator_to_ipc(
            _repaired_row_gen(),
            import_cfg,
            temp_store,
            initial_headers=headers,
            header_col_count_override=len(headers),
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
) -> pa.DataType:
    if force_string:
        return pa.string()
    from csv_editor.engine._arrow_utils import resolve_target_arrow_type

    types: list[pa.DataType] = []
    for c in cols:
        base_dt = polars_to_arrow_type(c.dtype)
        if overlay is not None:
            col_edits = overlay.get(c.col_id)
            if col_edits:
                base_dt = resolve_target_arrow_type(base_dt, col_edits.values())
        types.append(base_dt)
    if any(pa.types.is_string(dt) or pa.types.is_large_string(dt) for dt in types):
        return pa.string()
    if any(pa.types.is_boolean(dt) for dt in types):
        if all(pa.types.is_boolean(dt) for dt in types):
            return pa.bool_()
        return pa.string()
    if any(pa.types.is_float64(dt) for dt in types):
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
            for rel_i in range(n_aff):
                dst_abs = start_col_idx + rel_i
                force_str = rel_i == 0
                target_arrow_types.append(
                    _common_shifted_arrow_type(
                        snapshot.columns[dst_abs:],
                        force_string=force_str,
                        overlay=cur_overlay,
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
